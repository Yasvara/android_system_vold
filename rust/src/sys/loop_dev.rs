// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Full Linux `/dev/loop-control` and loop block device management for `vold`.
//!
//! Mirrors `system/vold/Loop.cpp` and extends it with `LOOP_SET_CAPACITY` and
//! `LOOP_SET_DIRECT_IO` support. Zero external crates.

use std::ffi::{c_char, c_int, c_ulong, CString};
use std::fs;
use std::thread;
use std::time::Duration;

use super::utils::wait_for_file;
use super::{VoldError, VoldResult};

/// Maximum loop device count (mirrors `Loop::LOOP_MAX`).
pub const LOOP_MAX: usize = 4096;

/// Linux `<linux/loop.h>` ioctl numbers.
pub const LOOP_SET_FD: c_ulong = 0x4C00;
pub const LOOP_CLR_FD: c_ulong = 0x4C01;
pub const LOOP_SET_STATUS64: c_ulong = 0x4C04;
pub const LOOP_GET_STATUS64: c_ulong = 0x4C05;
pub const LOOP_SET_CAPACITY: c_ulong = 0x4C07;
pub const LOOP_SET_DIRECT_IO: c_ulong = 0x4C08;
pub const LOOP_CTL_GET_FREE: c_ulong = 0x4C82;

pub const LO_NAME_SIZE: usize = 64;
pub const LO_KEY_SIZE: usize = 32;

pub const LO_FLAGS_READ_ONLY: u32 = 1;
pub const LO_FLAGS_AUTOCLEAR: u32 = 4;
pub const LO_FLAGS_PARTSCAN: u32 = 8;
pub const LO_FLAGS_DIRECT_IO: u32 = 16;

pub const SECTOR_SIZE: u64 = 512;
const VOLD_LOOP_PREFIX: &[u8] = b"vold:";
const LOOP_CONTROL_PATH: &str = "/dev/loop-control";
const LOOP_DEVICE_RETRY_ATTEMPTS: usize = 3;

const O_RDONLY: c_int = 0;
const O_WRONLY: c_int = 1;
const O_RDWR: c_int = 2;
const O_CREAT: c_int = 0o100;
const O_TRUNC: c_int = 0o1000;
const O_CLOEXEC: c_int = 0o2000000;

const ENOENT: i32 = 2;
const ENXIO: i32 = 6;
const ENOSYS: i32 = 38;
const EOPNOTSUPP: i32 = 95;

extern "C" {
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn fallocate(fd: c_int, mode: c_int, offset: i64, len: i64) -> c_int;
    fn ftruncate(fd: c_int, length: i64) -> c_int;
}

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

    /// Sets `lo_crypt_name` (NUL-terminated, truncated to `LO_NAME_SIZE - 1`).
    pub fn set_crypt_name(&mut self, name: &[u8]) {
        copy_cstr_field(&mut self.lo_crypt_name, name);
    }

    /// Sets `lo_file_name` (NUL-terminated, truncated to `LO_NAME_SIZE - 1`).
    pub fn set_file_name(&mut self, name: &[u8]) {
        copy_cstr_field(&mut self.lo_file_name, name);
    }

    /// Returns the NUL-terminated prefix of `lo_crypt_name`.
    pub fn crypt_name_bytes(&self) -> &[u8] {
        cstr_prefix(&self.lo_crypt_name)
    }

    /// Returns `true` if `lo_crypt_name` starts with `"vold:"`.
    pub fn is_vold_managed(&self) -> bool {
        self.crypt_name_bytes().starts_with(VOLD_LOOP_PREFIX)
    }
}

fn copy_cstr_field(dst: &mut [u8], src: &[u8]) {
    dst.fill(0);
    if dst.is_empty() {
        return;
    }
    let clean = cstr_prefix(src);
    let n = clean.len().min(dst.len() - 1);
    dst[..n].copy_from_slice(&clean[..n]);
    dst[n] = 0;
}

fn cstr_prefix(buf: &[u8]) -> &[u8] {
    match buf.iter().position(|&b| b == 0) {
        Some(pos) => &buf[..pos],
        None => buf,
    }
}

struct OwnedFd(c_int);

impl OwnedFd {
    fn open(path: &str, flags: c_int, mode: u32) -> VoldResult<Self> {
        let c_path = CString::new(path)
            .map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
        let fd = unsafe { open(c_path.as_ptr(), flags, mode) };
        if fd < 0 {
            Err(VoldError::last_errno())
        } else {
            Ok(Self(fd))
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

/// Namespace-style interface mirroring C++ `class Loop` plus extended ioctl controls.
pub struct LoopDevice;

impl LoopDevice {
    /// Requests the next free loop device index from `/dev/loop-control` via `LOOP_CTL_GET_FREE`.
    pub fn get_free_index() -> VoldResult<i32> {
        let ctl = OwnedFd::open(LOOP_CONTROL_PATH, O_RDWR | O_CLOEXEC, 0)?;
        let idx = unsafe { ioctl(ctl.raw(), LOOP_CTL_GET_FREE) };
        if idx < 0 {
            Err(VoldError::last_errno())
        } else {
            Ok(idx as i32)
        }
    }

    /// Creates a new loop device backed by `target_file`, tags `lo_crypt_name` with `"vold:"`,
    /// and returns the `/dev/block/loop<N>` path. Mirrors `Loop::create`.
    pub fn create(target_file: &str) -> VoldResult<String> {
        let num = Self::get_free_index()?;
        let out_device = format!("/dev/block/loop{}", num);

        // Retry opening backing file up to 3 times (50ms apart), matching Loop.cpp.
        let mut target_fd: Option<OwnedFd> = None;
        let mut last_err = VoldError::Errno(ENOENT);
        for _ in 0..LOOP_DEVICE_RETRY_ATTEMPTS {
            match OwnedFd::open(target_file, O_RDWR | O_CLOEXEC, 0) {
                Ok(fd) => {
                    target_fd = Some(fd);
                    break;
                }
                Err(e) => {
                    last_err = e;
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
        let target_fd = target_fd.ok_or(last_err)?;

        if wait_for_file(&out_device, Duration::from_secs(2)).is_err() {
            return Err(VoldError::Errno(ENOENT));
        }

        let dev_fd = OwnedFd::open(&out_device, O_RDWR | O_CLOEXEC, 0)?;

        if unsafe { ioctl(dev_fd.raw(), LOOP_SET_FD, target_fd.raw() as c_ulong) } < 0 {
            return Err(VoldError::last_errno());
        }

        let mut li = LoopInfo64::zeroed();
        li.set_crypt_name(VOLD_LOOP_PREFIX);
        if unsafe { ioctl(dev_fd.raw(), LOOP_SET_STATUS64, &li as *const LoopInfo64) } < 0 {
            let err = VoldError::last_errno();
            unsafe {
                let _ = ioctl(dev_fd.raw(), LOOP_CLR_FD, 0 as c_ulong);
            }
            return Err(err);
        }

        Ok(out_device)
    }

    /// Detaches a loop device via `LOOP_CLR_FD`. Mirrors `Loop::destroyByDevice`.
    pub fn destroy_by_device(loop_device: &str) -> VoldResult<()> {
        let dev_fd = OwnedFd::open(loop_device, O_RDONLY | O_CLOEXEC, 0)?;
        if unsafe { ioctl(dev_fd.raw(), LOOP_CLR_FD, 0 as c_ulong) } < 0 {
            return Err(VoldError::last_errno());
        }
        Ok(())
    }

    /// Scans `/dev/block/loop*` and tears down any loop device whose `lo_crypt_name`
    /// begins with `"vold:"`. Mirrors `Loop::destroyAll`.
    pub fn destroy_all() -> VoldResult<usize> {
        let entries = fs::read_dir("/dev/block").map_err(VoldError::from)?;
        let mut destroyed = 0usize;

        for entry_res in entries {
            let Ok(entry) = entry_res else {
                continue;
            };
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if !name_str.starts_with("loop") {
                continue;
            }
            let path = format!("/dev/block/{}", name_str);
            let Ok(fd) = OwnedFd::open(&path, O_RDWR | O_CLOEXEC, 0) else {
                continue;
            };

            let mut li = LoopInfo64::zeroed();
            if unsafe { ioctl(fd.raw(), LOOP_GET_STATUS64, &mut li as *mut LoopInfo64) } < 0 {
                let _ = ENXIO;
                continue;
            }

            if li.is_vold_managed() {
                if unsafe { ioctl(fd.raw(), LOOP_CLR_FD, 0 as c_ulong) } == 0 {
                    destroyed += 1;
                }
            }
        }
        Ok(destroyed)
    }

    /// Queries `LOOP_GET_STATUS64` on an existing loop device.
    pub fn get_status64(loop_device: &str) -> VoldResult<LoopInfo64> {
        let fd = OwnedFd::open(loop_device, O_RDONLY | O_CLOEXEC, 0)?;
        let mut li = LoopInfo64::zeroed();
        if unsafe { ioctl(fd.raw(), LOOP_GET_STATUS64, &mut li as *mut LoopInfo64) } < 0 {
            return Err(VoldError::last_errno());
        }
        Ok(li)
    }

    /// Updates `LOOP_SET_STATUS64` on an existing loop device.
    pub fn set_status64(loop_device: &str, info: &LoopInfo64) -> VoldResult<()> {
        let fd = OwnedFd::open(loop_device, O_RDWR | O_CLOEXEC, 0)?;
        if unsafe { ioctl(fd.raw(), LOOP_SET_STATUS64, info as *const LoopInfo64) } < 0 {
            return Err(VoldError::last_errno());
        }
        Ok(())
    }

    /// Notifies the kernel to re-read the backing file size via `LOOP_SET_CAPACITY`.
    pub fn set_capacity(loop_device: &str) -> VoldResult<()> {
        let fd = OwnedFd::open(loop_device, O_RDWR | O_CLOEXEC, 0)?;
        if unsafe { ioctl(fd.raw(), LOOP_SET_CAPACITY, 0 as c_ulong) } < 0 {
            return Err(VoldError::last_errno());
        }
        Ok(())
    }

    /// Enables or disables direct I/O on a loop device via `LOOP_SET_DIRECT_IO`.
    pub fn set_direct_io(loop_device: &str, enable: bool) -> VoldResult<()> {
        let fd = OwnedFd::open(loop_device, O_RDWR | O_CLOEXEC, 0)?;
        let arg: c_ulong = if enable { 1 } else { 0 };
        if unsafe { ioctl(fd.raw(), LOOP_SET_DIRECT_IO, arg) } < 0 {
            return Err(VoldError::last_errno());
        }
        Ok(())
    }

    /// Creates and preallocates a backing image file of `num_sectors * 512` bytes.
    /// Mirrors `Loop::createImageFile`.
    pub fn create_image_file(file: &str, num_sectors: u64) -> VoldResult<()> {
        let bytes = num_sectors
            .checked_mul(SECTOR_SIZE)
            .and_then(|v| i64::try_from(v).ok())
            .ok_or_else(|| VoldError::InvalidInput("image size overflow".to_string()))?;

        let fd = OwnedFd::open(file, O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0o600)?;
        if unsafe { fallocate(fd.raw(), 0, 0, bytes) } == -1 {
            if unsafe { ftruncate(fd.raw(), bytes) } == -1 {
                return Err(VoldError::last_errno());
            }
        }
        Ok(())
    }

    /// Resizes an existing backing image file to `num_sectors * 512` bytes.
    /// Mirrors `Loop::resizeImageFile`.
    pub fn resize_image_file(file: &str, num_sectors: u64) -> VoldResult<()> {
        let bytes = num_sectors
            .checked_mul(SECTOR_SIZE)
            .and_then(|v| i64::try_from(v).ok())
            .ok_or_else(|| VoldError::InvalidInput("image size overflow".to_string()))?;

        let fd = OwnedFd::open(file, O_RDWR | O_CLOEXEC, 0)?;
        if unsafe { fallocate(fd.raw(), 0, 0, bytes) } != 0 {
            let err = VoldError::last_errno();
            if matches!(err.raw_errno(), Some(ENOSYS) | Some(EOPNOTSUPP)) {
                if unsafe { ftruncate(fd.raw(), bytes) } < 0 {
                    return Err(VoldError::last_errno());
                }
            } else {
                return Err(err);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_info64_size_matches_kernel_abi() {
        assert_eq!(std::mem::size_of::<LoopInfo64>(), 232);
        let mut li = LoopInfo64::zeroed();
        li.set_crypt_name(b"vold:obb_1");
        assert!(li.is_vold_managed());
        assert_eq!(li.crypt_name_bytes(), b"vold:obb_1");
    }

    #[test]
    fn create_and_resize_image_file() {
        let tmp = std::env::temp_dir().join("vold_test_loop_img.bin");
        let path = tmp.to_string_lossy().to_string();
        LoopDevice::create_image_file(&path, 8).expect("create_image_file");
        assert_eq!(fs::metadata(&path).unwrap().len(), 8 * 512);
        LoopDevice::resize_image_file(&path, 16).expect("resize_image_file");
        assert_eq!(fs::metadata(&path).unwrap().len(), 16 * 512);
        let _ = fs::remove_file(&path);
    }
}
