// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust block & file device utilities for `vold`:
//! - `FileDeviceUtils` (`block_device_for_path`, `FS_IOC_FIEMAP` extent mapping)
//! - `NvmeDeviceUtils` (`NVME_IOCTL_ADMIN_CMD` SMART/Health log page & lifetime)
//!
//! Zero external crates; raw `extern "C"` libc/ioctl only; panic-free on
//! recoverable paths.

use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::fs;
use std::mem::size_of;

use super::{parse_proc_mounts, to_cstring, MaintError, MaintResult};

// ============================================================================
// POSIX / Linux Kernel Constants & FFI
// ============================================================================

const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0x80000;
const EINTR: i32 = 4;
const EINVAL: i32 = 22;

/// Linux `FS_IOC_FIEMAP` (`_IOWR('f', 11, struct fiemap)`):
/// dir=3 (RW), size=32 (0x20), type='f' (0x66), nr=11 (0x0B).
pub const FS_IOC_FIEMAP: c_ulong = 0xC020_660B;

/// Linux `NVME_IOCTL_ADMIN_CMD` (`_IOWR('N', 0x41, struct nvme_admin_cmd)`):
/// dir=3 (RW), size=72 (0x48), type='N' (0x4E), nr=0x41.
pub const NVME_IOCTL_ADMIN_CMD: c_ulong = 0xC048_4E41;

/// NVMe broadcast namespace ID (`NVME_NSID_ALL`).
pub const NVME_NSID_ALL: u32 = 0xFFFF_FFFF;

/// NVMe Admin Command opcode: Get Log Page (`0x02`).
pub const NVME_ADMIN_GET_LOG_PAGE: u8 = 0x02;

/// NVMe Log Page Identifier: SMART / Health Information (`0x02`).
pub const LID_SMART_HEALTH_INFO: u32 = 0x02;

/// `FIEMAP_FLAG_SYNC` — sync file data before mapping extents.
pub const FIEMAP_FLAG_SYNC: u32 = 0x0000_0001;
/// `FIEMAP_EXTENT_LAST` — last extent in the file.
pub const FIEMAP_EXTENT_LAST: u32 = 0x0000_0001;
/// `FIEMAP_EXTENT_UNWRITTEN` — preallocated but unwritten extent.
pub const FIEMAP_EXTENT_UNWRITTEN: u32 = 0x0000_0800;

extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

/// Simple RAII file descriptor guard.
struct OwnedFd(c_int);

impl OwnedFd {
    fn open_ro_cloexec(path: &str) -> MaintResult<Self> {
        let c_path = to_cstring(path)?;
        loop {
            let fd = unsafe { open(c_path.as_ptr(), O_RDONLY | O_CLOEXEC) };
            if fd >= 0 {
                return Ok(Self(fd));
            }
            let err = MaintError::last_errno();
            if err.raw_errno() == EINTR {
                continue;
            }
            return Err(err);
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
                close(self.0);
            }
        }
    }
}

// ============================================================================
// 1. FileDeviceUtils — /proc/mounts Lookup & FIEMAP Extent Mapping
// ============================================================================

/// Linux UAPI `struct fiemap_extent` (56 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FiemapExtent {
    pub fe_logical: u64,
    pub fe_physical: u64,
    pub fe_length: u64,
    pub fe_reserved64: [u64; 2],
    pub fe_flags: u32,
    pub fe_reserved: [u32; 3],
}

/// Linux UAPI `struct fiemap` header (32 bytes, followed by flexible array of `FiemapExtent`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FiemapHeader {
    pub fm_start: u64,
    pub fm_length: u64,
    pub fm_flags: u32,
    pub fm_mapped_extents: u32,
    pub fm_extent_count: u32,
    pub fm_reserved: u32,
}

/// Resolves the backing block device for `path` from a `/proc/mounts` text buffer.
///
/// Mirrors `FileDeviceUtils.cpp::BlockDeviceForPath`:
/// Finds the longest mount point `mnt_dir` such that `path` starts with `mnt_dir`
/// followed by `'/'` (or exact match when `mnt_dir == "/"`).
pub fn block_device_for_path_from_mounts(path: &str, mounts_content: &str) -> Option<String> {
    if path.is_empty() {
        return None;
    }
    let entries = parse_proc_mounts(mounts_content);
    let mut best_dev: Option<String> = None;
    let mut best_len: usize = 0;

    let path_bytes = path.as_bytes();
    for entry in entries {
        let dir = entry.mount_point.as_str();
        let l = dir.len();
        if l == 0 {
            continue;
        }
        let matches = if dir == "/" {
            path_bytes[0] == b'/'
        } else {
            path_bytes.len() > l && path_bytes[l] == b'/' && path.starts_with(dir)
        };
        if matches && l > best_len {
            best_len = l;
            best_dev = Some(entry.blk_device);
        }
    }

    best_dev
}

/// Looks up the corresponding block device for `path` in `/proc/mounts`.
///
/// Mirrors `android::vold::BlockDeviceForPath`.
pub fn block_device_for_path(path: &str) -> Option<String> {
    let content = fs::read_to_string("/proc/mounts").ok()?;
    block_device_for_path_from_mounts(path, &content)
}

/// Queries the physical file extents of `path` using `FS_IOC_FIEMAP`.
///
/// Mirrors `android::vold::PathFiemap(path, extent_count)`:
/// - Opens `path` with `O_RDONLY | O_CLOEXEC` (retrying on `EINTR`).
/// - Allocates an aligned `struct fiemap` buffer for `extent_count` extents.
/// - Issues `FS_IOC_FIEMAP` with `fm_start = 0`, `fm_length = u64::MAX`, `fm_flags = 0`.
/// - Validates `1 <= fm_mapped_extents <= extent_count`.
pub fn path_fiemap(path: &str, extent_count: u32) -> MaintResult<Vec<FiemapExtent>> {
    path_fiemap_with_flags(path, extent_count, 0)
}

/// Queries `FS_IOC_FIEMAP` with explicit `fm_flags` (e.g., `FIEMAP_FLAG_SYNC`).
pub fn path_fiemap_with_flags(
    path: &str,
    extent_count: u32,
    flags: u32,
) -> MaintResult<Vec<FiemapExtent>> {
    if extent_count == 0 || extent_count > 65_536 {
        return Err(MaintError::InvalidInput(format!(
            "extent_count {} out of bounds [1, 65536]",
            extent_count
        )));
    }

    let fd = OwnedFd::open_ro_cloexec(path)?;

    let hdr_size = size_of::<FiemapHeader>();
    let ext_size = size_of::<FiemapExtent>();
    let total_bytes = hdr_size
        .checked_add((extent_count as usize).checked_mul(ext_size).ok_or(MaintError::Errno(EINVAL))?)
        .ok_or(MaintError::Errno(EINVAL))?;

    // Allocate as `Vec<u64>` to guarantee 8-byte alignment for both FiemapHeader and FiemapExtent.
    let u64_words = (total_bytes + 7) / 8;
    let mut backing = vec![0u64; u64_words];
    let raw_ptr = backing.as_mut_ptr() as *mut u8;

    let hdr = FiemapHeader {
        fm_start: 0,
        fm_length: u64::MAX,
        fm_flags: flags,
        fm_mapped_extents: 0,
        fm_extent_count: extent_count,
        fm_reserved: 0,
    };

    unsafe {
        std::ptr::write(raw_ptr as *mut FiemapHeader, hdr);
    }

    let rc = unsafe { ioctl(fd.raw(), FS_IOC_FIEMAP, raw_ptr as *mut c_void) };
    if rc != 0 {
        return Err(MaintError::last_errno_msg(format!(
            "FS_IOC_FIEMAP failed on {}",
            path
        )));
    }

    let out_hdr = unsafe { std::ptr::read(raw_ptr as *const FiemapHeader) };
    let mapped = out_hdr.fm_mapped_extents;
    if mapped < 1 || mapped > extent_count {
        return Err(MaintError::ServiceSpecific {
            code: EINVAL,
            message: format!(
                "Extent count not in bounds 1 <= {} <= {} in {}",
                mapped, extent_count, path
            ),
        });
    }

    let mut extents = Vec::with_capacity(mapped as usize);
    let ext_base = unsafe { raw_ptr.add(hdr_size) as *const FiemapExtent };
    for i in 0..(mapped as usize) {
        let ext = unsafe { std::ptr::read(ext_base.add(i)) };
        extents.push(ext);
    }
    Ok(extents)
}

// ============================================================================
// 2. NvmeDeviceUtils — NVMe Admin Get Log Page (SMART / Health Info)
// ============================================================================

/// Linux UAPI `struct nvme_admin_cmd` (72 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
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

/// Parsed subset of the 512-byte NVMe SMART / Health Information Log Page (LID 0x02).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvmeSmartHealthInfo {
    /// Byte 0: Critical Warning bitmap.
    pub critical_warning: u8,
    /// Bytes 1..=2: Composite Temperature in Kelvin (little-endian).
    pub composite_temp_k: u16,
    /// Byte 3: Available Spare percentage (0..=100).
    pub available_spare: u8,
    /// Byte 4: Available Spare Threshold percentage (0..=100).
    pub available_spare_threshold: u8,
    /// Byte 5: Percentage Used (0..=255; 100..=255 means estimated endurance reached).
    pub percentage_used: u8,
}

impl NvmeSmartHealthInfo {
    /// Parses a 512-byte NVMe SMART/Health log page buffer.
    #[inline]
    pub fn from_raw_log(log: &[u8; 512]) -> Self {
        Self {
            critical_warning: log[0],
            composite_temp_k: u16::from_le_bytes([log[1], log[2]]),
            available_spare: log[3],
            available_spare_threshold: log[4],
            percentage_used: log[5],
        }
    }
}

/// Queries the NVMe SMART/Health Information log page (LID `0x02`) via `NVME_IOCTL_ADMIN_CMD`.
pub fn get_nvme_smart_health(blk_device: &str) -> MaintResult<NvmeSmartHealthInfo> {
    let fd = OwnedFd::open_ro_cloexec(blk_device)?;

    let mut smart_log = [0u8; 512];
    let numdl: u32 = ((smart_log.len() / size_of::<u32>()) as u32) - 1;
    let mut cmd = NvmeAdminCmd {
        opcode: NVME_ADMIN_GET_LOG_PAGE,
        nsid: NVME_NSID_ALL,
        addr: smart_log.as_mut_ptr() as usize as u64,
        data_len: smart_log.len() as u32,
        cdw10: (numdl << 16) | LID_SMART_HEALTH_INFO,
        ..Default::default()
    };

    let rc = unsafe { ioctl(fd.raw(), NVME_IOCTL_ADMIN_CMD, &mut cmd as *mut NvmeAdminCmd) };
    if rc != 0 {
        return Err(MaintError::last_errno_msg(format!(
            "NVME_IOCTL_ADMIN_CMD failed on {}",
            blk_device
        )));
    }

    Ok(NvmeSmartHealthInfo::from_raw_log(&smart_log))
}

/// Returns the NVMe storage lifetime (`Percentage Used`, `0..=255`), or `-1` on error.
///
/// Mirrors `NvmeDeviceUtils.cpp::GetNvmeStorageLifeTime()`.
pub fn get_nvme_storage_lifetime(blk_device: &str) -> i32 {
    match get_nvme_smart_health(blk_device) {
        Ok(info) => info.percentage_used as i32,
        Err(_) => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uapi_struct_sizes() {
        assert_eq!(size_of::<FiemapHeader>(), 32);
        assert_eq!(size_of::<FiemapExtent>(), 56);
        assert_eq!(size_of::<NvmeAdminCmd>(), 72);
    }

    #[test]
    fn test_block_device_for_path_from_mounts() {
        let mounts = "/dev/block/dm-0 / ext4 ro 0 0\n\
                      /dev/block/sda34 /data f2fs rw,noatime 0 0\n\
                      /dev/block/sda35 /data/vendor f2fs rw 0 0\n";
        assert_eq!(
            block_device_for_path_from_mounts("/data/local/tmp", mounts),
            Some(String::from("/dev/block/sda34"))
        );
        assert_eq!(
            block_device_for_path_from_mounts("/data/vendor/foo", mounts),
            Some(String::from("/dev/block/sda35"))
        );
        assert_eq!(
            block_device_for_path_from_mounts("/etc/hosts", mounts),
            Some(String::from("/dev/block/dm-0"))
        );
        assert_eq!(block_device_for_path_from_mounts("", mounts), None);
    }

    #[test]
    fn test_nvme_smart_log_parse() {
        let mut raw = [0u8; 512];
        raw[0] = 0x01;
        raw[1] = 0x3A; // 314 K (41 C)
        raw[2] = 0x01;
        raw[3] = 98;
        raw[4] = 10;
        raw[5] = 14;
        let info = NvmeSmartHealthInfo::from_raw_log(&raw);
        assert_eq!(info.critical_warning, 0x01);
        assert_eq!(info.composite_temp_k, 314);
        assert_eq!(info.available_spare, 98);
        assert_eq!(info.available_spare_threshold, 10);
        assert_eq!(info.percentage_used, 14);
    }

    #[test]
    fn test_path_fiemap_rejects_zero_extents() {
        assert!(path_fiemap("/dev/null", 0).is_err());
    }
}
