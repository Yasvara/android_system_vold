// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `secdiscard` binary (`bin/secdiscard.rs`).
//!
//! Full parity with `src/system/vold/secdiscard.cpp` and `FileDeviceUtils.cpp`:
//! - CLI: `secdiscard [--no-unlink] -- <absolute path> ...`
//! - Pins file via `F2FS_IOC_SET_PIN_FILE` (1 -> ... -> 0)
//! - Invokes `F2FS_IOC_SEC_TRIM_FILE` (`DISCARD | ZEROOUT`, falling back to `ZEROOUT` on `EOPNOTSUPP`)
//! - On non-F2FS / failure, falls back to `FS_IOC_FIEMAP` (up to 32 extents) + `/proc/mounts`
//!   block device resolution + `BLKSECDISCARD` with zero-overwrite + `fsync` fallback
//! - Unlinks target unless `--no-unlink` was specified.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::env;
use std::ffi::{c_char, c_int, c_long, c_ulong, c_void, CString};
use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;

// ============================================================================
// Linux ABI Constants & Structures
// ============================================================================

const MAX_EXTENTS: u32 = 32;

const O_RDONLY: c_int = 0;
const O_WRONLY: c_int = 1;
const O_RDWR: c_int = 2;
const O_CLOEXEC: c_int = 0o2000000;
const SEEK_SET: c_int = 0;

const ENOENT: i32 = 2;
const EINTR: i32 = 4;
const ENOTTY: i32 = 25;
const EOPNOTSUPP: i32 = 95;

// Linux ioctl numbers (identical on AArch64 and x86_64)
// _IOW(0xf5, 13, __u32)
const F2FS_IOC_SET_PIN_FILE: c_ulong = 0x4004_f50d;
// _IOW(0xf5, 20, struct f2fs_sectrim_range { u64, u64, u64 })
const F2FS_IOC_SEC_TRIM_FILE: c_ulong = 0x4018_f514;
const F2FS_TRIM_FILE_DISCARD: u64 = 0x1;
const F2FS_TRIM_FILE_ZEROOUT: u64 = 0x2;

// _IOWR('f', 11, struct fiemap [32 bytes])
const FS_IOC_FIEMAP: c_ulong = 0xc020_660b;
// _IO(0x12, 125)
const BLKSECDISCARD: c_ulong = 0x0000_127d;

const FIEMAP_EXTENT_LAST: u32 = 0x0000_0001;
const FIEMAP_EXTENT_UNKNOWN: u32 = 0x0000_0002;
const FIEMAP_EXTENT_DELALLOC: u32 = 0x0000_0004;
const FIEMAP_EXTENT_NOT_ALIGNED: u32 = 0x0000_0100;

#[repr(C)]
struct F2fsSectrimRange {
    start: u64,
    len: u64,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FiemapExtent {
    fe_logical: u64,
    fe_physical: u64,
    fe_length: u64,
    fe_reserved64: [u64; 2],
    fe_flags: u32,
    fe_reserved: [u32; 3],
}

#[repr(C)]
struct FiemapBuffer {
    fm_start: u64,
    fm_length: u64,
    fm_flags: u32,
    fm_mapped_extents: u32,
    fm_extent_count: u32,
    fm_reserved: u32,
    fm_extents: [FiemapExtent; MAX_EXTENTS as usize],
}

impl FiemapBuffer {
    fn new(extent_count: u32) -> Self {
        Self {
            fm_start: 0,
            fm_length: u64::MAX,
            fm_flags: 0,
            fm_mapped_extents: 0,
            fm_extent_count: extent_count,
            fm_reserved: 0,
            fm_extents: [FiemapExtent::default(); MAX_EXTENTS as usize],
        }
    }
}

extern "C" {
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn unlink(pathname: *const c_char) -> c_int;
    fn lseek(fd: c_int, offset: c_long, whence: c_int) -> c_long;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn fsync(fd: c_int) -> c_int;
}

struct OwnedFd(c_int);

impl OwnedFd {
    fn open_retry(path: &str, flags: c_int) -> Result<Self, i32> {
        let c_path = CString::new(path).map_err(|_| 22)?;
        loop {
            let fd = unsafe { open(c_path.as_ptr(), flags, 0) };
            if fd >= 0 {
                return Ok(Self(fd));
            }
            let err = last_errno();
            if err != EINTR {
                return Err(err);
            }
        }
    }

    #[inline]
    fn raw(&self) -> c_int {
        self.0
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                let _ = close(self.0);
            }
        }
    }
}

#[inline]
fn last_errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(5)
}

// ============================================================================
// CLI Parsing
// ============================================================================

struct Options {
    targets: Vec<String>,
    unlink: bool,
}

fn read_command_line(args: &[String]) -> Option<Options> {
    let mut unlink_flag = true;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--no-unlink" {
            unlink_flag = false;
            i += 1;
        } else if args[i] == "--" {
            let mut targets = Vec::new();
            for t in &args[i + 1..] {
                if !t.starts_with('/') {
                    return None; // Must be absolute path
                }
                targets.push(t.clone());
            }
            if targets.is_empty() {
                return None;
            }
            return Some(Options {
                targets,
                unlink: unlink_flag,
            });
        } else {
            return None; // Unknown option
        }
    }
    None // "--" not found
}

fn usage(progname: &str) {
    let _ = writeln!(
        io::stderr(),
        "Usage: {} [--no-unlink] -- <absolute path> ...",
        progname
    );
}

// ============================================================================
// FileDeviceUtils Parity (/proc/mounts + FIEMAP)
// ============================================================================

/// Unescapes octal mountpoint sequences (`\040`, `\011`, `\012`, `\134`) from `/proc/mounts`.
fn unescape_mount_field(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            let d0 = bytes[i + 1];
            let d1 = bytes[i + 2];
            let d2 = bytes[i + 3];
            if (b'0'..=b'7').contains(&d0)
                && (b'0'..=b'7').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
            {
                let val = ((d0 - b'0') << 6) | ((d1 - b'0') << 3) | (d2 - b'0');
                out.push(val);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Finds the block device backing `path` by matching the longest mountpoint in `/proc/mounts`.
fn block_device_for_path(path: &str) -> Option<String> {
    let content = fs::read_to_string("/proc/mounts").ok()?;
    let mut best_dev: Option<String> = None;
    let mut best_len = 0usize;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(fsname) = parts.next() else { continue };
        let Some(raw_dir) = parts.next() else { continue };
        let mnt_dir = unescape_mount_field(raw_dir);
        let l = mnt_dir.len();
        if l > best_len
            && path.len() > l
            && path.as_bytes()[l] == b'/'
            && path.starts_with(&mnt_dir)
        {
            best_len = l;
            best_dev = Some(unescape_mount_field(fsname));
        }
    }
    best_dev
}

fn path_fiemap(path: &str) -> Option<FiemapBuffer> {
    let fd = OwnedFd::open_retry(path, O_RDONLY | O_CLOEXEC).ok()?;
    let mut buf = FiemapBuffer::new(MAX_EXTENTS);
    let rc = unsafe { ioctl(fd.raw(), FS_IOC_FIEMAP, &mut buf as *mut FiemapBuffer) };
    if rc != 0 {
        let _ = writeln!(io::stderr(), "secdiscard: Unable to FIEMAP {}", path);
        return None;
    }
    if buf.fm_mapped_extents < 1 || buf.fm_mapped_extents > MAX_EXTENTS {
        let _ = writeln!(
            io::stderr(),
            "secdiscard: Extent count not in bounds 1 <= {} <= {} in {}",
            buf.fm_mapped_extents,
            MAX_EXTENTS,
            path
        );
        return None;
    }
    Some(buf)
}

fn check_fiemap(fiemap: &FiemapBuffer, path: &str) -> bool {
    let mapped = fiemap.fm_mapped_extents as usize;
    if mapped == 0 || mapped > MAX_EXTENTS as usize {
        return false;
    }
    if (fiemap.fm_extents[mapped - 1].fe_flags & FIEMAP_EXTENT_LAST) == 0 {
        let _ = writeln!(
            io::stderr(),
            "secdiscard: Extent {} was not the last in {}",
            mapped - 1,
            path
        );
        return false;
    }
    for i in 0..mapped {
        let flags = fiemap.fm_extents[i].fe_flags;
        if (flags & (FIEMAP_EXTENT_UNKNOWN | FIEMAP_EXTENT_DELALLOC | FIEMAP_EXTENT_NOT_ALIGNED))
            != 0
        {
            let _ = writeln!(
                io::stderr(),
                "secdiscard: Extent {} has unexpected flags 0x{:x}: {}",
                i,
                flags,
                path
            );
            return false;
        }
    }
    true
}

fn overwrite_with_zeros(fd: c_int, start: u64, mut length: u64) -> bool {
    let off = start as c_long;
    if unsafe { lseek(fd, off, SEEK_SET) } != off {
        let _ = writeln!(io::stderr(), "secdiscard: Seek failed for zero overwrite");
        return false;
    }
    let buf = [0u8; 8192];
    while length > 0 {
        let wlen = (buf.len() as u64).min(length) as usize;
        let written = unsafe { write(fd, buf.as_ptr() as *const c_void, wlen) };
        if written < 1 {
            let _ = writeln!(io::stderr(), "secdiscard: Write of zeroes failed");
            return false;
        }
        length -= written as u64;
    }
    true
}

fn secdiscard_path(path: &str) -> bool {
    let Some(fiemap) = path_fiemap(path) else {
        return false;
    };
    if !check_fiemap(&fiemap, path) {
        return false;
    }
    let Some(block_device) = block_device_for_path(path) else {
        let _ = writeln!(
            io::stderr(),
            "secdiscard: Didn't find a mountpoint to match path {}",
            path
        );
        return false;
    };
    let Ok(fs_fd) = OwnedFd::open_retry(&block_device, O_RDWR | O_CLOEXEC) else {
        let _ = writeln!(
            io::stderr(),
            "secdiscard: Failed to open device {}",
            block_device
        );
        return false;
    };
    for i in 0..(fiemap.fm_mapped_extents as usize) {
        let range: [u64; 2] = [
            fiemap.fm_extents[i].fe_physical,
            fiemap.fm_extents[i].fe_length,
        ];
        if unsafe { ioctl(fs_fd.raw(), BLKSECDISCARD, range.as_ptr()) } == -1 {
            if !overwrite_with_zeros(fs_fd.raw(), range[0], range[1]) {
                return false;
            }
        }
    }
    unsafe {
        let _ = fsync(fs_fd.raw());
    }
    true
}

// ============================================================================
// Entry Point
// ============================================================================

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let progname = args.first().map(|s| s.as_str()).unwrap_or("secdiscard");

    let Some(options) = read_command_line(&args) else {
        usage(progname);
        return ExitCode::from(255);
    };

    for target in &options.targets {
        let Ok(fd) = OwnedFd::open_retry(target, O_WRONLY | O_CLOEXEC) else {
            let _ = writeln!(
                io::stderr(),
                "secdiscard: Secure discard open failed for: {}",
                target
            );
            continue;
        };

        let mut pin: u32 = 1;
        unsafe {
            let _ = ioctl(fd.raw(), F2FS_IOC_SET_PIN_FILE, &mut pin as *mut u32);
        }

        let mut sec_range = F2fsSectrimRange {
            start: 0,
            len: u64::MAX,
            flags: F2FS_TRIM_FILE_DISCARD | F2FS_TRIM_FILE_ZEROOUT,
        };
        let mut ret = unsafe {
            ioctl(
                fd.raw(),
                F2FS_IOC_SEC_TRIM_FILE,
                &mut sec_range as *mut F2fsSectrimRange,
            )
        };
        if ret != 0 {
            let err = last_errno();
            if err == EOPNOTSUPP {
                sec_range.flags = F2FS_TRIM_FILE_ZEROOUT;
                ret = unsafe {
                    ioctl(
                        fd.raw(),
                        F2FS_IOC_SEC_TRIM_FILE,
                        &mut sec_range as *mut F2fsSectrimRange,
                    )
                };
            }
            if ret != 0 && last_errno() != ENOTTY {
                let _ = writeln!(
                    io::stderr(),
                    "secdiscard: F2FS_IOC_SEC_TRIM_FILE failed on {} (errno={})",
                    target,
                    last_errno()
                );
            }
        }

        if ret != 0 && !secdiscard_path(target) {
            let _ = writeln!(
                io::stderr(),
                "secdiscard: Secure discard failed for: {}",
                target
            );
        }

        if options.unlink {
            if let Ok(c_target) = CString::new(target.as_str()) {
                if unsafe { unlink(c_target.as_ptr()) } != 0 && last_errno() != ENOENT {
                    let _ = writeln!(
                        io::stderr(),
                        "secdiscard: Unable to unlink: {} (errno={})",
                        target,
                        last_errno()
                    );
                }
            }
        }

        pin = 0;
        unsafe {
            let _ = ioctl(fd.raw(), F2FS_IOC_SET_PIN_FILE, &mut pin as *mut u32);
        }
    }

    ExitCode::SUCCESS
}
