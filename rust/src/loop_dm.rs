// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Loop device (`/dev/loop-control`), backing-file matching, and block/NVMe sector alignment
//! helpers for Yasvara OS `vold` (Poco F7 `onyx` / SM8735 / Cortex-A720 ARMv9.2).
//!
//! Pure Rust `std` + raw `extern "C"` Linux libc (`open`/`close`/`ioctl`) with zero external
//! crates and panic-free `extern "C"` FFI exports.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use core::ffi::{c_char, c_int, c_ulong, c_void};
use std::io;
use std::slice;

// -----------------------------------------------------------------------------
// Raw Linux libc declarations (exact core::ffi types to avoid clashing externs)
// -----------------------------------------------------------------------------

extern "C" {
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

// -----------------------------------------------------------------------------
// Linux loop, fcntl, errno, and NVMe constants
// -----------------------------------------------------------------------------

/// Attach backing file descriptor to loop device (`<linux/loop.h>`).
pub const LOOP_SET_FD: c_ulong = 0x4C00;
/// Detach backing file descriptor from loop device (`<linux/loop.h>`).
pub const LOOP_CLR_FD: c_ulong = 0x4C01;
/// Set 64-bit loop device status (`<linux/loop.h>`).
pub const LOOP_SET_STATUS64: c_ulong = 0x4C04;
/// Get 64-bit loop device status (`<linux/loop.h>`).
pub const LOOP_GET_STATUS64: c_ulong = 0x4C05;
/// Toggle direct I/O mode on loop device (`<linux/loop.h>`).
pub const LOOP_SET_DIRECT_IO: c_ulong = 0x4C08;
/// Allocate or locate a free loop device number via `/dev/loop-control`.
pub const LOOP_CTL_GET_FREE: c_ulong = 0x4C82;

pub const LO_NAME_SIZE: usize = 64;
pub const LO_KEY_SIZE: usize = 32;

pub const LO_FLAGS_READ_ONLY: u32 = 1;
pub const LO_FLAGS_AUTOCLEAR: u32 = 4;
pub const LO_FLAGS_PARTSCAN: u32 = 8;
pub const LO_FLAGS_DIRECT_IO: u32 = 16;

pub const LOOP_CONTROL_PATH_CSTR: &[u8] = b"/dev/loop-control\0";
pub const LOOP_BLOCK_PREFIX: &[u8] = b"/dev/block/loop";
pub const VOLD_LOOP_PREFIX: &[u8] = b"vold:";

/// Standard 512-byte legacy block sector size (used by `Loop::createImageFile` / `resizeImageFile`).
pub const SECTOR_SIZE: u64 = 512;
/// Standard 4 KiB physical block / page size on UFS/NVMe storage.
pub const PAGE_SECTOR_SIZE: u64 = 4096;

/// NVMe admin command ioctl (`_IOWR('N', 0x41, struct nvme_admin_cmd)`).
pub const NVME_IOCTL_ADMIN_CMD: c_ulong = 0xC048_4E41;
pub const NVME_NSID_ALL: u32 = 0xFFFF_FFFF;
pub const NVME_ADMIN_GET_LOG_PAGE: u8 = 0x02;
pub const NVME_LID_SMART_HEALTH_INFO: u32 = 0x02;
pub const NVME_SMART_LOG_SIZE: usize = 512;
pub const NVME_SMART_PERCENTAGE_USED_OFFSET: usize = 5;

const O_RDONLY: c_int = 0;
const O_RDWR: c_int = 2;
/// `O_CLOEXEC` is `02000000` (octal) = `0x80000` on Linux x86_64 and aarch64.
const O_CLOEXEC: c_int = 0x80000;

const EIO: i32 = 5;
const EBADF: i32 = 9;
const EINVAL: i32 = 22;

// -----------------------------------------------------------------------------
// Kernel ABI structs
// -----------------------------------------------------------------------------

/// Exact Linux kernel ABI layout for `struct loop_info64` (`<linux/loop.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopInfo64 {
    pub lo_device: u64,
    pub lo_inode: u64,
    pub lo_rdevice: u64,
    pub lo_offset: u64,
    pub lo_sizelimit: u64,
    pub lo_number: u32,
    pub lo_encrypt_type: u32,
    pub lo_encrypt_key_size: u32,
    pub lo_flags: u32,
    pub lo_file_name: [u8; LO_NAME_SIZE],
    pub lo_crypt_name: [u8; LO_NAME_SIZE],
    pub lo_encrypt_key: [u8; LO_KEY_SIZE],
    pub lo_init: [u64; 2],
}

impl LoopInfo64 {
    /// Returns a zero-initialized `LoopInfo64`.
    #[inline]
    pub const fn zeroed() -> Self {
        Self {
            lo_device: 0,
            lo_inode: 0,
            lo_rdevice: 0,
            lo_offset: 0,
            lo_sizelimit: 0,
            lo_number: 0,
            lo_encrypt_type: 0,
            lo_encrypt_key_size: 0,
            lo_flags: 0,
            lo_file_name: [0u8; LO_NAME_SIZE],
            lo_crypt_name: [0u8; LO_NAME_SIZE],
            lo_encrypt_key: [0u8; LO_KEY_SIZE],
            lo_init: [0u64; 2],
        }
    }

    /// Copies `name` into `lo_crypt_name`, truncating to `LO_NAME_SIZE - 1` and NUL-terminating
    /// (matching `strlcpy` in `Loop.cpp`).
    #[inline]
    pub fn set_crypt_name(&mut self, name: &[u8]) {
        copy_cstr_field(&mut self.lo_crypt_name, name);
    }

    /// Copies `name` into `lo_file_name`, truncating to `LO_NAME_SIZE - 1` and NUL-terminating.
    #[inline]
    pub fn set_file_name(&mut self, name: &[u8]) {
        copy_cstr_field(&mut self.lo_file_name, name);
    }

    /// Returns the NUL-terminated prefix of `lo_crypt_name`.
    #[inline]
    pub fn crypt_name_bytes(&self) -> &[u8] {
        cstr_prefix(&self.lo_crypt_name)
    }

    /// Returns `true` if `lo_crypt_name` starts with `b"vold:"`.
    #[inline]
    pub fn has_vold_prefix(&self) -> bool {
        self.crypt_name_bytes().starts_with(VOLD_LOOP_PREFIX)
    }
}

/// Exact Linux kernel ABI layout for `struct nvme_admin_cmd` (`<linux/nvme_ioctl.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeAdminCmd {
    pub opcode: u8,
    pub flags: u8,
    pub rsvd1: u16,
    pub nsid: u32,
    pub cdw2: u32,
    pub cdw3: u32,
    pub metadata: u64,
    pub addr: u64,
    pub metadata_len: u32,
    pub data_len: u32,
    pub cdw10: u32,
    pub cdw11: u32,
    pub cdw12: u32,
    pub cdw13: u32,
    pub cdw14: u32,
    pub cdw15: u32,
    pub timeout_ms: u32,
    pub result: u32,
}

impl NvmeAdminCmd {
    /// Builds an NVMe `GET_LOG_PAGE` command for SMART/Health Information matching
    /// `NvmeDeviceUtils.cpp`.
    #[inline]
    pub const fn smart_health_log(buf_addr: u64, buf_len: u32) -> Self {
        let numd = if buf_len >= 4 { (buf_len / 4) - 1 } else { 0 };
        Self {
            opcode: NVME_ADMIN_GET_LOG_PAGE,
            flags: 0,
            rsvd1: 0,
            nsid: NVME_NSID_ALL,
            cdw2: 0,
            cdw3: 0,
            metadata: 0,
            addr: buf_addr,
            metadata_len: 0,
            data_len: buf_len,
            cdw10: (numd << 16) | NVME_LID_SMART_HEALTH_INFO,
            cdw11: 0,
            cdw12: 0,
            cdw13: 0,
            cdw14: 0,
            cdw15: 0,
            timeout_ms: 0,
            result: 0,
        }
    }
}

// -----------------------------------------------------------------------------
// Internal helpers & RAII file descriptor
// -----------------------------------------------------------------------------

struct OwnedFd(c_int);

impl OwnedFd {
    #[inline]
    fn open_cstr(path_nul: &[u8], flags: c_int) -> Result<Self, i32> {
        if path_nul.is_empty() || *path_nul.last().unwrap_or(&1) != 0 {
            return Err(EINVAL);
        }
        // SAFETY: `path_nul` is verified NUL-terminated.
        let fd = unsafe { open(path_nul.as_ptr() as *const c_char, flags) };
        if fd < 0 {
            Err(last_errno())
        } else {
            Ok(Self(fd))
        }
    }

    #[inline]
    fn as_raw(&self) -> c_int {
        self.0
    }
}

impl Drop for OwnedFd {
    #[inline]
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: `self.0` is an owned open file descriptor.
            unsafe {
                let _ = close(self.0);
            }
        }
    }
}

#[inline]
fn last_errno() -> i32 {
    match io::Error::last_os_error().raw_os_error() {
        Some(e) if e > 0 => e,
        _ => EIO,
    }
}

#[inline]
fn copy_cstr_field(dst: &mut [u8], src: &[u8]) {
    dst.fill(0);
    if dst.is_empty() {
        return;
    }
    let src_clean = cstr_prefix(src);
    let max_copy = dst.len() - 1;
    let n = if src_clean.len() < max_copy {
        src_clean.len()
    } else {
        max_copy
    };
    dst[..n].copy_from_slice(&src_clean[..n]);
    dst[n] = 0;
}

#[inline]
fn cstr_prefix(buf: &[u8]) -> &[u8] {
    let mut i = 0usize;
    while i < buf.len() {
        if buf[i] == 0 {
            return &buf[..i];
        }
        i += 1;
    }
    buf
}

// -----------------------------------------------------------------------------
// /dev/loop-control & loop device ioctl helpers
// -----------------------------------------------------------------------------

/// Opens `/dev/loop-control` and requests the next free loop device index via `LOOP_CTL_GET_FREE`.
pub fn loop_ctl_get_free() -> Result<i32, i32> {
    let ctl = OwnedFd::open_cstr(LOOP_CONTROL_PATH_CSTR, O_RDWR | O_CLOEXEC)?;
    // SAFETY: `ctl` is a valid open fd for `/dev/loop-control`; `LOOP_CTL_GET_FREE` takes no arg.
    let rc = unsafe { ioctl(ctl.as_raw(), LOOP_CTL_GET_FREE) };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(rc as i32)
    }
}

/// Associates `target_fd` as the backing file of `loop_fd` via `LOOP_SET_FD`.
pub fn loop_set_fd(loop_fd: c_int, target_fd: c_int) -> Result<(), i32> {
    if loop_fd < 0 || target_fd < 0 {
        return Err(EBADF);
    }
    // SAFETY: Caller supplies open fds; kernel validates both descriptors.
    let rc = unsafe { ioctl(loop_fd, LOOP_SET_FD, target_fd as c_ulong) };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(())
    }
}

/// Disassociates the backing file from `loop_fd` via `LOOP_CLR_FD`.
pub fn loop_clear_fd(loop_fd: c_int) -> Result<(), i32> {
    if loop_fd < 0 {
        return Err(EBADF);
    }
    // SAFETY: Caller supplies an open loop fd; `LOOP_CLR_FD` takes 0.
    let rc = unsafe { ioctl(loop_fd, LOOP_CLR_FD, 0 as c_ulong) };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(())
    }
}

/// Applies `LoopInfo64` metadata to `loop_fd` via `LOOP_SET_STATUS64`.
pub fn loop_set_status64(loop_fd: c_int, info: &LoopInfo64) -> Result<(), i32> {
    if loop_fd < 0 {
        return Err(EBADF);
    }
    // SAFETY: `info` points to a valid `LoopInfo64` struct for the duration of the ioctl.
    let rc = unsafe {
        ioctl(
            loop_fd,
            LOOP_SET_STATUS64,
            (info as *const LoopInfo64) as *const c_void,
        )
    };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(())
    }
}

/// Queries `LoopInfo64` metadata from `loop_fd` via `LOOP_GET_STATUS64`.
pub fn loop_get_status64(loop_fd: c_int) -> Result<LoopInfo64, i32> {
    if loop_fd < 0 {
        return Err(EBADF);
    }
    let mut info = LoopInfo64::zeroed();
    // SAFETY: `info` is valid writable memory matching `struct loop_info64`.
    let rc = unsafe {
        ioctl(
            loop_fd,
            LOOP_GET_STATUS64,
            (&mut info as *mut LoopInfo64) as *mut c_void,
        )
    };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(info)
    }
}

/// Enables or disables direct I/O on `loop_fd` via `LOOP_SET_DIRECT_IO`.
pub fn loop_set_direct_io(loop_fd: c_int, enable: bool) -> Result<(), i32> {
    if loop_fd < 0 {
        return Err(EBADF);
    }
    let arg: c_ulong = if enable { 1 } else { 0 };
    // SAFETY: Kernel validates `loop_fd` and boolean `arg` (0 or 1).
    let rc = unsafe { ioctl(loop_fd, LOOP_SET_DIRECT_IO, arg) };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(())
    }
}

/// Opens a loop device path read-only and detaches its backing file (`Loop::destroyByDevice`).
pub fn loop_destroy_by_device(path_nul: &[u8]) -> Result<(), i32> {
    let fd = OwnedFd::open_cstr(path_nul, O_RDONLY | O_CLOEXEC)?;
    loop_clear_fd(fd.as_raw())
}

// -----------------------------------------------------------------------------
// Loop path formatter & backing-file path matcher
// -----------------------------------------------------------------------------

/// Formats `/dev/block/loop{nr}` into `out` with a trailing NUL terminator, zero heap allocation.
///
/// Returns `Some(len)` where `len` is the number of bytes written excluding the NUL terminator,
/// or `None` if `nr < 0` or `out` cannot hold the formatted path plus NUL byte.
#[inline]
pub fn format_loop_path(nr: i32, out: &mut [u8]) -> Option<usize> {
    if nr < 0 {
        return None;
    }

    // Format non-negative decimal integer into a small stack buffer (max 10 digits for i32::MAX).
    let mut digits = [0u8; 12];
    let mut digit_count = 0usize;
    let mut val = nr as u32;
    loop {
        digits[digit_count] = b'0' + (val % 10) as u8;
        digit_count += 1;
        val /= 10;
        if val == 0 {
            break;
        }
    }

    let total_len = LOOP_BLOCK_PREFIX.len() + digit_count;
    // Require room for NUL terminator.
    if out.len() <= total_len {
        return None;
    }

    out[..LOOP_BLOCK_PREFIX.len()].copy_from_slice(LOOP_BLOCK_PREFIX);
    let mut idx = LOOP_BLOCK_PREFIX.len();
    while digit_count > 0 {
        digit_count -= 1;
        out[idx] = digits[digit_count];
        idx += 1;
    }
    out[total_len] = 0;

    Some(total_len)
}

/// Compares a sysfs `/sys/block/loopN/loop/backing_file` buffer against a target path.
///
/// Stops at the first NUL byte in either buffer, trims trailing `\n`/`\r` from `sysfs_backing`,
/// and rejects empty paths.
#[inline]
pub fn loop_backing_matches(sysfs_backing: &[u8], target: &[u8]) -> bool {
    let mut backing = cstr_prefix(sysfs_backing);
    while let Some(&last) = backing.last() {
        if last == b'\n' || last == b'\r' {
            backing = &backing[..backing.len() - 1];
        } else {
            break;
        }
    }

    let tgt = cstr_prefix(target);
    if backing.is_empty() || tgt.is_empty() {
        return false;
    }
    backing == tgt
}

/// Finds the block device (`mnt_fsname`) for the longest mountpoint prefix matching `path`
/// (pure-Rust equivalent of `BlockDeviceForPath` in `FileDeviceUtils.cpp`).
pub fn match_longest_mount_prefix<'a>(path: &str, mounts: &'a [(&'a str, &'a str)]) -> Option<&'a str> {
    let path_bytes = path.as_bytes();
    let mut best_len = 0usize;
    let mut best_dev: Option<&'a str> = None;

    for &(mnt_dir, mnt_fsname) in mounts {
        let dir_bytes = mnt_dir.as_bytes();
        let l = dir_bytes.len();
        if l == 0 || l <= best_len {
            continue;
        }
        if mnt_dir == "/" {
            if path_bytes.first() == Some(&b'/') {
                best_len = l;
                best_dev = Some(mnt_fsname);
            }
            continue;
        }
        if path_bytes.len() > l && path_bytes[l] == b'/' && &path_bytes[..l] == dir_bytes {
            best_len = l;
            best_dev = Some(mnt_fsname);
        }
    }

    best_dev
}

// -----------------------------------------------------------------------------
// Block & NVMe sector alignment helpers
// -----------------------------------------------------------------------------

/// Returns `true` iff `val` is a non-zero power of two (valid block/sector alignment).
#[inline]
pub const fn block_is_power_of_two(val: u64) -> bool {
    val != 0 && (val & (val - 1)) == 0
}

/// Rounds `val` up to the nearest multiple of `align` (must be a power of two).
/// Returns `None` on invalid alignment or arithmetic overflow.
#[inline]
pub const fn block_align_up(val: u64, align: u64) -> Option<u64> {
    if !block_is_power_of_two(align) {
        return None;
    }
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Rounds `val` down to the nearest multiple of `align` (must be a power of two).
/// Returns `None` if `align` is not a power of two.
#[inline]
pub const fn block_align_down(val: u64, align: u64) -> Option<u64> {
    if !block_is_power_of_two(align) {
        return None;
    }
    Some(val & !(align - 1))
}

/// Returns `true` iff `align` is a power of two and `val` is aligned to `align`.
#[inline]
pub const fn block_is_aligned(val: u64, align: u64) -> bool {
    block_is_power_of_two(align) && (val & (align - 1)) == 0
}

/// Converts a sector count to bytes using checked multiplication.
/// Requires `sector_size` to be a power of two `>= 512`.
#[inline]
pub const fn sectors_to_bytes(num_sectors: u64, sector_size: u64) -> Option<u64> {
    if sector_size < SECTOR_SIZE || !block_is_power_of_two(sector_size) {
        return None;
    }
    num_sectors.checked_mul(sector_size)
}

/// Converts a byte length to the ceiling number of sectors without overflowing on `u64::MAX`.
/// Requires `sector_size` to be a power of two `>= 512`.
#[inline]
pub const fn bytes_to_sectors_ceil(bytes: u64, sector_size: u64) -> Option<u64> {
    if sector_size < SECTOR_SIZE || !block_is_power_of_two(sector_size) {
        return None;
    }
    let q = bytes / sector_size;
    let r = bytes % sector_size;
    if r == 0 {
        Some(q)
    } else {
        q.checked_add(1)
    }
}

/// Extracts NVMe SMART Percentage Used (`smart_log[5]`) from a 512-byte SMART/Health log page.
#[inline]
pub const fn nvme_smart_lifetime_from_log(smart_log: &[u8]) -> Option<u8> {
    if smart_log.len() < NVME_SMART_LOG_SIZE {
        return None;
    }
    Some(smart_log[NVME_SMART_PERCENTAGE_USED_OFFSET])
}

// -----------------------------------------------------------------------------
// C FFI exports (panic-free)
// -----------------------------------------------------------------------------

/// Formats `/dev/block/loop{nr}` into `out` (NUL-terminated).
///
/// Returns the number of bytes written (excluding NUL) on success, or `-1` on invalid input
/// (`nr < 0`, null pointer, or insufficient `cap`).
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_loop_format_path(
    nr: i32,
    out: *mut u8,
    cap: usize,
) -> isize {
    if nr < 0 || out.is_null() || cap == 0 || cap > (isize::MAX as usize) {
        return -1;
    }
    let buf = slice::from_raw_parts_mut(out, cap);
    match format_loop_path(nr, buf) {
        Some(len) => len as isize,
        None => -1,
    }
}

/// Checks whether a sysfs `backing_file` buffer matches `target`.
///
/// Returns `false` if either pointer is null, either length is 0, or the trimmed paths differ.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_loop_backing_matches(
    sysfs_backing_buf: *const u8,
    buf_len: usize,
    target: *const u8,
    target_len: usize,
) -> bool {
    if sysfs_backing_buf.is_null()
        || target.is_null()
        || buf_len == 0
        || target_len == 0
        || buf_len > (isize::MAX as usize)
        || target_len > (isize::MAX as usize)
    {
        return false;
    }
    let backing = slice::from_raw_parts(sysfs_backing_buf, buf_len);
    let tgt = slice::from_raw_parts(target, target_len);
    loop_backing_matches(backing, tgt)
}

/// Clears the backing fd on `loop_fd` via `LOOP_CLR_FD`.
///
/// Returns `0` on success, or `-errno` on failure.
#[no_mangle]
pub extern "C" fn yasvara_vold_loop_clear_fd(loop_fd: i32) -> i32 {
    match loop_clear_fd(loop_fd as c_int) {
        Ok(()) => 0,
        Err(e) => -e,
    }
}

/// Enables or disables direct I/O on `loop_fd` via `LOOP_SET_DIRECT_IO`.
///
/// Returns `0` on success, or `-errno` on failure.
#[no_mangle]
pub extern "C" fn yasvara_vold_loop_set_direct_io(loop_fd: i32, enable: bool) -> i32 {
    match loop_set_direct_io(loop_fd as c_int, enable) {
        Ok(()) => 0,
        Err(e) => -e,
    }
}

/// Returns `true` iff `val` is a non-zero power of two.
#[no_mangle]
pub extern "C" fn yasvara_vold_block_is_power_of_two(val: u64) -> bool {
    block_is_power_of_two(val)
}

// -----------------------------------------------------------------------------
// Unit tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;
    use std::ptr;

    #[test]
    fn test_kernel_abi_struct_sizes_and_constants() {
        assert_eq!(size_of::<LoopInfo64>(), 232);
        assert_eq!(size_of::<NvmeAdminCmd>(), 72);
        assert_eq!(LOOP_SET_FD, 0x4C00);
        assert_eq!(LOOP_CLR_FD, 0x4C01);
        assert_eq!(LOOP_SET_STATUS64, 0x4C04);
        assert_eq!(LOOP_GET_STATUS64, 0x4C05);
        assert_eq!(LOOP_SET_DIRECT_IO, 0x4C08);
        assert_eq!(LOOP_CTL_GET_FREE, 0x4C82);
    }

    #[test]
    fn test_loop_info64_names_and_vold_prefix() {
        let mut info = LoopInfo64::zeroed();
        assert!(!info.has_vold_prefix());

        info.set_crypt_name(b"vold:obb_123");
        assert!(info.has_vold_prefix());
        assert_eq!(info.crypt_name_bytes(), b"vold:obb_123");

        // Truncation at LO_NAME_SIZE - 1 with NUL termination.
        let long_name = [b'x'; 100];
        info.set_file_name(&long_name);
        assert_eq!(info.lo_file_name[LO_NAME_SIZE - 1], 0);
        assert_eq!(cstr_prefix(&info.lo_file_name).len(), LO_NAME_SIZE - 1);
    }

    #[test]
    fn test_format_loop_path_valid_and_edge_cases() {
        let mut buf = [0xAAu8; 32];

        let n0 = format_loop_path(0, &mut buf).unwrap();
        assert_eq!(n0, 16);
        assert_eq!(&buf[..n0], b"/dev/block/loop0");
        assert_eq!(buf[n0], 0);

        let n42 = format_loop_path(42, &mut buf).unwrap();
        assert_eq!(n42, 17);
        assert_eq!(&buf[..n42], b"/dev/block/loop42");
        assert_eq!(buf[n42], 0);

        let nmax = format_loop_path(i32::MAX, &mut buf).unwrap();
        assert_eq!(&buf[..nmax], b"/dev/block/loop2147483647");
        assert_eq!(buf[nmax], 0);

        // Negative numbers rejected.
        assert_eq!(format_loop_path(-1, &mut buf), None);
        assert_eq!(format_loop_path(i32::MIN, &mut buf), None);

        // Exact-fit vs off-by-one capacity (NUL terminator required).
        let mut exact = [0u8; 17];
        assert_eq!(format_loop_path(0, &mut exact), Some(16));
        assert_eq!(exact[16], 0);

        let mut too_small = [0u8; 16];
        assert_eq!(format_loop_path(0, &mut too_small), None);
    }

    #[test]
    fn test_ffi_loop_format_path() {
        let mut buf = [0u8; 32];
        unsafe {
            let len = yasvara_vold_loop_format_path(7, buf.as_mut_ptr(), buf.len());
            assert_eq!(len, 16);
            assert_eq!(&buf[..16], b"/dev/block/loop7");
            assert_eq!(buf[16], 0);

            assert_eq!(yasvara_vold_loop_format_path(-5, buf.as_mut_ptr(), buf.len()), -1);
            assert_eq!(yasvara_vold_loop_format_path(0, ptr::null_mut(), 32), -1);
            assert_eq!(yasvara_vold_loop_format_path(0, buf.as_mut_ptr(), 0), -1);
            assert_eq!(yasvara_vold_loop_format_path(0, buf.as_mut_ptr(), 16), -1);
        }
    }

    #[test]
    fn test_loop_backing_matches() {
        let target = b"/data/apex/active/com.android.art.apex";
        assert!(loop_backing_matches(
            b"/data/apex/active/com.android.art.apex\n",
            target
        ));
        assert!(loop_backing_matches(
            b"/data/apex/active/com.android.art.apex\r\n",
            target
        ));
        assert!(loop_backing_matches(
            b"/data/apex/active/com.android.art.apex\n\0\0\0",
            target
        ));
        assert!(loop_backing_matches(target, target));

        // Mismatches & empty cases.
        assert!(!loop_backing_matches(
            b"/data/apex/active/com.android.art.apex (deleted)\n",
            target
        ));
        assert!(!loop_backing_matches(b"/data/apex/active/other.apex\n", target));
        assert!(!loop_backing_matches(b"\n", target));
        assert!(!loop_backing_matches(b"", b""));
        assert!(!loop_backing_matches(target, b""));
    }

    #[test]
    fn test_ffi_loop_backing_matches() {
        let backing = b"/data/media/0/test.img\n";
        let target = b"/data/media/0/test.img";
        unsafe {
            assert!(yasvara_vold_loop_backing_matches(
                backing.as_ptr(),
                backing.len(),
                target.as_ptr(),
                target.len()
            ));
            assert!(!yasvara_vold_loop_backing_matches(
                ptr::null(),
                backing.len(),
                target.as_ptr(),
                target.len()
            ));
            assert!(!yasvara_vold_loop_backing_matches(
                backing.as_ptr(),
                backing.len(),
                ptr::null(),
                target.len()
            ));
            assert!(!yasvara_vold_loop_backing_matches(
                backing.as_ptr(),
                0,
                target.as_ptr(),
                target.len()
            ));
            assert!(!yasvara_vold_loop_backing_matches(
                backing.as_ptr(),
                backing.len(),
                target.as_ptr(),
                0
            ));
        }
    }

    #[test]
    fn test_ffi_loop_ioctls_invalid_fd() {
        // Negative fd must fail cleanly with -EBADF without invoking ioctl or panicking.
        assert_eq!(yasvara_vold_loop_clear_fd(-1), -EBADF);
        assert_eq!(yasvara_vold_loop_set_direct_io(-1, true), -EBADF);
        assert_eq!(yasvara_vold_loop_set_direct_io(-42, false), -EBADF);

        // Extremely high invalid fd should fail with negative errno (typically -EBADF).
        assert!(yasvara_vold_loop_clear_fd(999_999) < 0);
        assert!(yasvara_vold_loop_set_direct_io(999_999, true) < 0);

        // Rust helpers on invalid fds.
        assert_eq!(loop_set_fd(-1, 0), Err(EBADF));
        assert_eq!(loop_set_fd(0, -1), Err(EBADF));
        assert_eq!(loop_get_status64(-1), Err(EBADF));
        assert_eq!(loop_set_status64(-1, &LoopInfo64::zeroed()), Err(EBADF));
    }

    #[test]
    fn test_block_power_of_two_and_alignment() {
        assert!(!yasvara_vold_block_is_power_of_two(0));
        assert!(yasvara_vold_block_is_power_of_two(1));
        assert!(yasvara_vold_block_is_power_of_two(2));
        assert!(!yasvara_vold_block_is_power_of_two(3));
        assert!(yasvara_vold_block_is_power_of_two(512));
        assert!(!yasvara_vold_block_is_power_of_two(513));
        assert!(yasvara_vold_block_is_power_of_two(4096));
        assert!(yasvara_vold_block_is_power_of_two(1u64 << 63));
        assert!(!yasvara_vold_block_is_power_of_two(u64::MAX));

        assert_eq!(block_align_up(0, 4096), Some(0));
        assert_eq!(block_align_up(1, 4096), Some(4096));
        assert_eq!(block_align_up(4096, 4096), Some(4096));
        assert_eq!(block_align_up(4097, 4096), Some(8192));
        assert_eq!(block_align_up(100, 3), None);
        assert_eq!(block_align_up(u64::MAX, 4096), None);

        assert_eq!(block_align_down(4095, 4096), Some(0));
        assert_eq!(block_align_down(4096, 4096), Some(4096));
        assert_eq!(block_align_down(8191, 4096), Some(4096));
        assert_eq!(block_align_down(100, 0), None);

        assert!(block_is_aligned(8192, 4096));
        assert!(!block_is_aligned(8193, 4096));
        assert!(!block_is_aligned(0, 0));
    }

    #[test]
    fn test_sector_conversions_and_nvme_helpers() {
        assert_eq!(sectors_to_bytes(0, SECTOR_SIZE), Some(0));
        assert_eq!(sectors_to_bytes(2, SECTOR_SIZE), Some(1024));
        assert_eq!(sectors_to_bytes(4, PAGE_SECTOR_SIZE), Some(16384));
        assert_eq!(sectors_to_bytes(1, 256), None);
        assert_eq!(sectors_to_bytes(u64::MAX, SECTOR_SIZE), None);

        assert_eq!(bytes_to_sectors_ceil(0, SECTOR_SIZE), Some(0));
        assert_eq!(bytes_to_sectors_ceil(1, SECTOR_SIZE), Some(1));
        assert_eq!(bytes_to_sectors_ceil(512, SECTOR_SIZE), Some(1));
        assert_eq!(bytes_to_sectors_ceil(513, SECTOR_SIZE), Some(2));
        assert_eq!(bytes_to_sectors_ceil(u64::MAX, PAGE_SECTOR_SIZE), Some(1u64 << 52));
        assert_eq!(bytes_to_sectors_ceil(1024, 300), None);

        let mut smart_log = [0u8; NVME_SMART_LOG_SIZE];
        smart_log[NVME_SMART_PERCENTAGE_USED_OFFSET] = 17;
        assert_eq!(nvme_smart_lifetime_from_log(&smart_log), Some(17));
        assert_eq!(nvme_smart_lifetime_from_log(&smart_log[..10]), None);

        let cmd = NvmeAdminCmd::smart_health_log(0x1000, NVME_SMART_LOG_SIZE as u32);
        assert_eq!(cmd.opcode, NVME_ADMIN_GET_LOG_PAGE);
        assert_eq!(cmd.nsid, NVME_NSID_ALL);
        assert_eq!(cmd.data_len, 512);
        assert_eq!(cmd.cdw10, (127u32 << 16) | NVME_LID_SMART_HEALTH_INFO);
    }

    #[test]
    fn test_match_longest_mount_prefix() {
        let mounts = [
            ("/", "/dev/block/dm-0"),
            ("/data", "/dev/block/dm-5"),
            ("/data/user/0", "/dev/block/dm-9"),
        ];
        assert_eq!(
            match_longest_mount_prefix("/data/user/0/app/file.db", &mounts),
            Some("/dev/block/dm-9")
        );
        assert_eq!(
            match_longest_mount_prefix("/data/misc/vold/test", &mounts),
            Some("/dev/block/dm-5")
        );
        // Must not partially match "/data2" against "/data".
        assert_eq!(
            match_longest_mount_prefix("/data2/foo", &mounts),
            Some("/dev/block/dm-0")
        );
    }
}
