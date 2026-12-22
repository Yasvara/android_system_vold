// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust dm-verity Forward Error Correction (FEC) reporter for Android 17 `vold`.
//!
//! Mirrors `system/vold/VerityFecReporter.cpp`:
//! - Enumerates active device-mapper devices via `/dev/mapper/control`
//!   (`DM_LIST_DEVICES` + `DM_TABLE_STATUS` ioctls) with zero external crates.
//! - Parses dm-verity status strings (`V`/`C` + optional corrected block count & FEC state).
//! - Records cumulative corrected/uncorrected counts into `crate::vold_daemon_rs`
//!   atomic counters and forwards telemetry to `statslog_vold` via `vold_sys_shim`.

use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::mem::size_of;
use std::thread;

use crate::vold_daemon_rs::{yasvara_vold_fec_get_totals, yasvara_vold_fec_record_errors};

use super::{MaintError, MaintResult};

// ============================================================================
// Linux Device-Mapper UAPI Constants & Structs
// ============================================================================

const O_RDWR: c_int = 2;
const O_CLOEXEC: c_int = 0x80000;
const EINTR: i32 = 4;

const DM_CONTROL_PATH: &[u8] = b"/dev/mapper/control\0";

/// `DM_VERSION_MAJOR = 4`, `DM_VERSION_MINOR = 0`, `DM_VERSION_PATCHLEVEL = 0`.
const DM_VERSION: [u32; 3] = [4, 0, 0];

/// `DM_LIST_DEVICES` (`_IOWR(0xfd, 0x02, struct dm_ioctl)`).
const DM_LIST_DEVICES: c_ulong = 0xC138_FD02;
/// `DM_TABLE_STATUS` (`_IOWR(0xfd, 0x0C, struct dm_ioctl)`).
const DM_TABLE_STATUS: c_ulong = 0xC138_FD0C;

/// `DM_BUFFER_FULL_FLAG` (kernel indicates output buffer was too small).
const DM_BUFFER_FULL_FLAG: u32 = 1 << 8;

/// Linux UAPI `struct dm_ioctl` (312 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct DmIoctl {
    version: [u32; 3],
    data_size: u32,
    data_start: u32,
    target_count: u32,
    open_count: i32,
    flags: u32,
    event_nr: u32,
    padding: u32,
    dev: u64,
    name: [u8; 128],
    uuid: [u8; 129],
    data: [u8; 7],
}

/// Linux UAPI `struct dm_name_list` header (16 bytes, followed by NUL-terminated name).
#[repr(C)]
#[derive(Clone, Copy)]
struct DmNameList {
    dev: u64,
    next: u32,
}

/// Linux UAPI `struct dm_target_spec` (40 bytes, followed by status string).
#[repr(C)]
#[derive(Clone, Copy)]
struct DmTargetSpec {
    sector_start: u64,
    length: u64,
    status: i32,
    next: u32,
    target_type: [u8; 16],
}

extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

#[cfg(not(test))]
extern "C" {
    /// Narrow `vold_sys_shim` hook forwarding `DM_VERITY_FEC_REPORTED` to `statslog_vold`.
    fn vold_shim_stats_write_verity_fec(
        partition_enum: i32,
        verity_status: i32,
        corrected_blocks: i64,
        fec_enabled: bool,
    );
}

struct DmControlFd(c_int);

impl DmControlFd {
    fn open() -> MaintResult<Self> {
        loop {
            let fd = unsafe { open(DM_CONTROL_PATH.as_ptr() as *const c_char, O_RDWR | O_CLOEXEC) };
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

impl Drop for DmControlFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                close(self.0);
            }
        }
    }
}

// ============================================================================
// Proto Enum Mirrors & Status Parsing
// ============================================================================

/// Mirrors `android::vold::stats::DM_VERITY_FEC_REPORTED__PARTITION_NAME__*`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionName {
    Other = 0,
    System = 1,
    Vendor = 2,
    Product = 3,
    SystemExt = 4,
    SystemDlkm = 5,
    VendorDlkm = 6,
}

impl PartitionName {
    /// Maps a dm device / partition name to its `statslog_vold` enum, stripping
    /// `-verity` and A/B slot suffixes (`_a`, `_b`).
    pub fn from_dm_name(raw_name: &str) -> Self {
        let stripped = raw_name.strip_suffix("-verity").unwrap_or(raw_name);
        let base = stripped
            .strip_suffix("_a")
            .or_else(|| stripped.strip_suffix("_b"))
            .unwrap_or(stripped);
        match base {
            "system" => Self::System,
            "vendor" => Self::Vendor,
            "product" => Self::Product,
            "system_ext" => Self::SystemExt,
            "system_dlkm" => Self::SystemDlkm,
            "vendor_dlkm" => Self::VendorDlkm,
            _ => Self::Other,
        }
    }
}

/// Mirrors `android::vold::stats::DM_VERITY_FEC_REPORTED__VERITY_STATUS__*`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerityStatus {
    Unspecified = 0,
    Valid = 1,
    Corrupted = 2,
}

/// Parsed dm-verity target status info (mirrors `android::dm::DmVerityStatusInfo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerityFecStatusInfo {
    pub is_valid: bool,
    pub corrected_blocks: i64,
    pub fec_enabled: bool,
}

/// Single reported dm-verity FEC entry for a partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerityFecReport {
    pub device_name: String,
    pub partition: PartitionName,
    pub status: VerityStatus,
    pub corrected_blocks: i64,
    pub fec_enabled: bool,
}

/// Parses Linux kernel `dm-verity` target status output:
/// - `"V"` -> valid, no FEC (`fec_enabled = false`, `corrected_blocks = 0`)
/// - `"C"` -> corrupted, no FEC (`fec_enabled = false`, `corrected_blocks = 0`)
/// - `"V <corrected>"` or `"C <corrected>"` -> FEC enabled with corrected block count
/// - Also tolerates extra trailing tokens if newer kernels append metadata.
pub fn parse_verity_status_string(status: &str) -> Option<VerityFecStatusInfo> {
    let mut parts = status.split_ascii_whitespace();
    let flag = parts.next()?;
    let is_valid = match flag {
        "V" => true,
        "C" => false,
        _ => return None,
    };

    match parts.next() {
        None => Some(VerityFecStatusInfo {
            is_valid,
            corrected_blocks: 0,
            fec_enabled: false,
        }),
        Some(corrected_tok) => {
            if corrected_tok == "-" {
                return Some(VerityFecStatusInfo {
                    is_valid,
                    corrected_blocks: 0,
                    fec_enabled: false,
                });
            }
            let corrected = corrected_tok.parse::<i64>().ok()?;
            Some(VerityFecStatusInfo {
                is_valid,
                corrected_blocks: corrected.max(0),
                fec_enabled: true,
            })
        }
    }
}

// ============================================================================
// Device-Mapper Enumeration & Target Status Queries
// ============================================================================

fn extract_cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Lists active device-mapper device names via `DM_LIST_DEVICES`.
fn dm_list_devices(fd: &DmControlFd) -> MaintResult<Vec<String>> {
    let mut buf_size = 16 * 1024usize;
    let hdr_size = size_of::<DmIoctl>();

    for _ in 0..4 {
        let u64_words = (buf_size + 7) / 8;
        let mut backing = vec![0u64; u64_words];
        let raw = backing.as_mut_ptr() as *mut u8;

        let mut hdr = DmIoctl {
            version: DM_VERSION,
            data_size: buf_size as u32,
            data_start: hdr_size as u32,
            target_count: 0,
            open_count: 0,
            flags: 0,
            event_nr: 0,
            padding: 0,
            dev: 0,
            name: [0u8; 128],
            uuid: [0u8; 129],
            data: [0u8; 7],
        };
        unsafe {
            std::ptr::write(raw as *mut DmIoctl, hdr);
        }

        let rc = unsafe { ioctl(fd.raw(), DM_LIST_DEVICES, raw as *mut c_void) };
        if rc != 0 {
            return Err(MaintError::last_errno_msg("DM_LIST_DEVICES ioctl failed"));
        }

        hdr = unsafe { std::ptr::read(raw as *const DmIoctl) };
        if (hdr.flags & DM_BUFFER_FULL_FLAG) != 0 {
            buf_size = buf_size.saturating_mul(2).min(4 * 1024 * 1024);
            continue;
        }

        let data_start = hdr.data_start as usize;
        let data_size = (hdr.data_size as usize).min(buf_size);
        if data_start >= data_size || data_start + size_of::<DmNameList>() > data_size {
            return Ok(Vec::new());
        }

        let mut names = Vec::new();
        let mut offset = data_start;
        while offset + size_of::<DmNameList>() <= data_size {
            let entry = unsafe { std::ptr::read_unaligned(raw.add(offset) as *const DmNameList) };
            // Empty list sentinel has dev == 0 and next == 0 with empty name.
            let name_off = offset + size_of::<DmNameList>();
            if name_off >= data_size {
                break;
            }
            let slice = unsafe { std::slice::from_raw_parts(raw.add(name_off), data_size - name_off) };
            let name = extract_cstr(slice);
            if entry.dev == 0 && name.is_empty() {
                break;
            }
            if !name.is_empty() {
                names.push(name);
            }
            if entry.next == 0 {
                break;
            }
            let Some(next_off) = offset.checked_add(entry.next as usize) else {
                break;
            };
            if next_off <= offset {
                break;
            }
            offset = next_off;
        }
        return Ok(names);
    }

    Err(MaintError::Message(String::from(
        "DM_LIST_DEVICES buffer remained full after retries",
    )))
}

/// Queries `(target_type, status_data)` pairs for a dm device via `DM_TABLE_STATUS`.
fn dm_get_table_status(fd: &DmControlFd, device_name: &str) -> MaintResult<Vec<(String, String)>> {
    let name_bytes = device_name.as_bytes();
    if name_bytes.is_empty() || name_bytes.len() >= 128 {
        return Err(MaintError::InvalidInput(String::from("invalid dm device name")));
    }

    let mut buf_size = 16 * 1024usize;
    let hdr_size = size_of::<DmIoctl>();

    for _ in 0..4 {
        let u64_words = (buf_size + 7) / 8;
        let mut backing = vec![0u64; u64_words];
        let raw = backing.as_mut_ptr() as *mut u8;

        let mut name_arr = [0u8; 128];
        name_arr[..name_bytes.len()].copy_from_slice(name_bytes);

        let mut hdr = DmIoctl {
            version: DM_VERSION,
            data_size: buf_size as u32,
            data_start: hdr_size as u32,
            target_count: 0,
            open_count: 0,
            flags: 0,
            event_nr: 0,
            padding: 0,
            dev: 0,
            name: name_arr,
            uuid: [0u8; 129],
            data: [0u8; 7],
        };
        unsafe {
            std::ptr::write(raw as *mut DmIoctl, hdr);
        }

        let rc = unsafe { ioctl(fd.raw(), DM_TABLE_STATUS, raw as *mut c_void) };
        if rc != 0 {
            return Err(MaintError::last_errno_msg(format!(
                "DM_TABLE_STATUS failed for {}",
                device_name
            )));
        }

        hdr = unsafe { std::ptr::read(raw as *const DmIoctl) };
        if (hdr.flags & DM_BUFFER_FULL_FLAG) != 0 {
            buf_size = buf_size.saturating_mul(2).min(4 * 1024 * 1024);
            continue;
        }

        let data_start = hdr.data_start as usize;
        let data_size = (hdr.data_size as usize).min(buf_size);
        let target_count = hdr.target_count as usize;
        let mut results = Vec::with_capacity(target_count);

        let mut offset = data_start;
        for _ in 0..target_count {
            if offset + size_of::<DmTargetSpec>() > data_size {
                break;
            }
            let spec = unsafe { std::ptr::read_unaligned(raw.add(offset) as *const DmTargetSpec) };
            let target_type = extract_cstr(&spec.target_type);
            let data_off = offset + size_of::<DmTargetSpec>();
            let end_off = if spec.next != 0 {
                data_start.saturating_add(spec.next as usize).min(data_size)
            } else {
                data_size
            };
            let status_str = if data_off < end_off {
                let slice =
                    unsafe { std::slice::from_raw_parts(raw.add(data_off), end_off - data_off) };
                extract_cstr(slice)
            } else {
                String::new()
            };
            results.push((target_type, status_str));
            if spec.next == 0 {
                break;
            }
            let next_off = data_start.saturating_add(spec.next as usize);
            if next_off <= offset {
                break;
            }
            offset = next_off;
        }
        return Ok(results);
    }

    Err(MaintError::Message(String::from(
        "DM_TABLE_STATUS buffer remained full after retries",
    )))
}

// ============================================================================
// Public VerityFecReporter Entrypoints
// ============================================================================

/// Scans all active dm-verity devices, records atomic FEC error counters,
/// emits `statslog_vold` telemetry, and returns the collected reports.
///
/// Mirrors `VerityFecReporter.cpp::DoReportVerityFecStats()`.
pub fn do_report_verity_fec_stats() -> Vec<VerityFecReport> {
    let Ok(dm_fd) = DmControlFd::open() else {
        return Vec::new();
    };
    let Ok(devices) = dm_list_devices(&dm_fd) else {
        return Vec::new();
    };

    let mut reports = Vec::new();
    for dev_name in devices {
        let partition = PartitionName::from_dm_name(&dev_name);
        if partition == PartitionName::Other {
            continue;
        }
        let Ok(targets) = dm_get_table_status(&dm_fd, &dev_name) else {
            continue;
        };
        for (target_type, status_str) in targets {
            if target_type != "verity" {
                continue;
            }
            let Some(parsed) = parse_verity_status_string(&status_str) else {
                continue;
            };
            let verity_status = if parsed.is_valid {
                VerityStatus::Valid
            } else {
                VerityStatus::Corrupted
            };

            let corrected_u64 = if parsed.corrected_blocks > 0 {
                parsed.corrected_blocks as u64
            } else {
                0
            };
            let uncorrected_u64 = if parsed.is_valid { 0 } else { 1 };
            let _ = yasvara_vold_fec_record_errors(corrected_u64, uncorrected_u64);

            #[cfg(not(test))]
            unsafe {
                vold_shim_stats_write_verity_fec(
                    partition as i32,
                    verity_status as i32,
                    parsed.corrected_blocks,
                    parsed.fec_enabled,
                );
            }

            reports.push(VerityFecReport {
                device_name: dev_name.clone(),
                partition,
                status: verity_status,
                corrected_blocks: parsed.corrected_blocks,
                fec_enabled: parsed.fec_enabled,
            });
        }
    }
    reports
}

/// Returns cumulative `(corrected, uncorrected)` dm-verity FEC error totals
/// recorded across all reports in this daemon lifetime.
pub fn get_cumulative_fec_totals() -> (u64, u64) {
    let mut corrected = 0u64;
    let mut uncorrected = 0u64;
    yasvara_vold_fec_get_totals(&mut corrected as *mut u64, &mut uncorrected as *mut u64);
    (corrected, uncorrected)
}

/// Spawns a detached background thread to collect and report dm-verity FEC stats.
///
/// Mirrors `VerityFecReporter.cpp::ReportVerityFecStats()`. Never panics.
pub fn report_verity_fec_stats() {
    let _ = thread::Builder::new()
        .name(String::from("vold-verity-fec"))
        .spawn(|| {
            let _ = do_report_verity_fec_stats();
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dm_uapi_struct_sizes() {
        assert_eq!(size_of::<DmIoctl>(), 312);
        assert_eq!(size_of::<DmNameList>(), 16);
        assert_eq!(size_of::<DmTargetSpec>(), 40);
    }

    #[test]
    fn test_partition_enum_mapping() {
        assert_eq!(PartitionName::from_dm_name("system_a-verity"), PartitionName::System);
        assert_eq!(PartitionName::from_dm_name("vendor_b-verity"), PartitionName::Vendor);
        assert_eq!(PartitionName::from_dm_name("product-verity"), PartitionName::Product);
        assert_eq!(PartitionName::from_dm_name("system_ext_a"), PartitionName::SystemExt);
        assert_eq!(PartitionName::from_dm_name("system_dlkm_b-verity"), PartitionName::SystemDlkm);
        assert_eq!(PartitionName::from_dm_name("vendor_dlkm_a-verity"), PartitionName::VendorDlkm);
        assert_eq!(PartitionName::from_dm_name("userdata"), PartitionName::Other);
    }

    #[test]
    fn test_parse_verity_status_string() {
        assert_eq!(
            parse_verity_status_string("V"),
            Some(VerityFecStatusInfo {
                is_valid: true,
                corrected_blocks: 0,
                fec_enabled: false,
            })
        );
        assert_eq!(
            parse_verity_status_string("C"),
            Some(VerityFecStatusInfo {
                is_valid: false,
                corrected_blocks: 0,
                fec_enabled: false,
            })
        );
        assert_eq!(
            parse_verity_status_string("V 42"),
            Some(VerityFecStatusInfo {
                is_valid: true,
                corrected_blocks: 42,
                fec_enabled: true,
            })
        );
        assert_eq!(
            parse_verity_status_string("C 7"),
            Some(VerityFecStatusInfo {
                is_valid: false,
                corrected_blocks: 7,
                fec_enabled: true,
            })
        );
        assert_eq!(parse_verity_status_string(""), None);
        assert_eq!(parse_verity_status_string("X 10"), None);
    }
}
