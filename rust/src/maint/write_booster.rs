// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust UFS WriteBooster sysfs management for Android 17 `vold`.
//!
//! Mirrors `system/vold/WriteBooster.cpp` and `VoldUtil.cpp::GetUfsHostControllerSysfsPath`,
//! delegating numeric sysfs parsing and overflow-safe `u128` geometry math to
//! `crate::ufs_wb` and UFS host controller discovery to
//! `crate::vold_daemon_rs::resolve_ufs_controller_sysfs_path`.

use std::ffi::{c_char, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::ufs_wb::{
    yasvara_vold_wb_get_buffer_avail_pct, yasvara_vold_wb_get_buffer_size,
    yasvara_vold_wb_get_lifetime_pct,
};
use crate::vold_daemon_rs::resolve_ufs_controller_sysfs_path;

use super::block_utils::block_device_for_path;
use super::{to_cstring, write_sysfs_string};

const DATA_MNT_POINT: &str = "/data";
const SYS_ROOT: &str = "/sys";
const WB_FLUSH_ATTR: &str = "enable_wb_buf_flush";
const WB_ON_ATTR: &str = "wb_on";

#[cfg(not(test))]
extern "C" {
    /// Narrow `vold_sys_shim` helper querying `fstab_default` for `/data` `blk_device`.
    fn vold_shim_get_userdata_blk_device(out_buf: *mut u8, out_cap: usize) -> i32;
    /// Narrow `vold_sys_shim` helper wrapping `DeviceMapper::GetParentBlockDeviceByPath`.
    fn vold_shim_dm_get_parent_block_device(
        path: *const c_char,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> i32;
}

static UFS_SYSFS_PATH: OnceLock<Option<String>> = OnceLock::new();

/// Resolves the block device backing `/data` via `vold_sys_shim` or `/proc/mounts` fallback.
fn get_userdata_block_device() -> Option<String> {
    #[cfg(not(test))]
    {
        let mut buf = [0u8; 512];
        let n = unsafe { vold_shim_get_userdata_blk_device(buf.as_mut_ptr(), buf.len()) };
        if n > 0 {
            let len = (n as usize).min(buf.len());
            if let Ok(s) = std::str::from_utf8(&buf[..len]) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(String::from(trimmed));
                }
            }
        }
    }
    block_device_for_path("/data/")
}

/// Walks device-mapper parent block devices (if any) to reach the underlying physical disk/partition.
fn unwrap_dm_parents(mut real_path: String) -> String {
    #[cfg(not(test))]
    {
        for _ in 0..16 {
            let Ok(c_path) = to_cstring(&real_path) else {
                break;
            };
            let mut buf = [0u8; 512];
            let n = unsafe {
                vold_shim_dm_get_parent_block_device(c_path.as_ptr(), buf.as_mut_ptr(), buf.len())
            };
            if n <= 0 {
                break;
            }
            let len = (n as usize).min(buf.len());
            match std::str::from_utf8(&buf[..len]) {
                Ok(parent) if !parent.is_empty() && parent != real_path => {
                    real_path = String::from(parent);
                }
                _ => break,
            }
        }
    }
    // Pure sysfs fallback for dm-* devices: inspect `/sys/class/block/<dm>/slaves/*`.
    for _ in 0..16 {
        let Some(base) = Path::new(&real_path).file_name().and_then(|s| s.to_str()) else {
            break;
        };
        if !base.starts_with("dm-") {
            break;
        }
        let slaves_dir = PathBuf::from(SYS_ROOT).join("class/block").join(base).join("slaves");
        let Ok(mut rd) = fs::read_dir(&slaves_dir) else {
            break;
        };
        let Some(Ok(first)) = rd.next() else {
            break;
        };
        let slave_name = first.file_name();
        let Some(slave_str) = slave_name.to_str() else {
            break;
        };
        if slave_str.is_empty() || slave_str == base {
            break;
        }
        real_path = format!("/dev/block/{}", slave_str);
    }
    real_path
}

/// Discovers the UFS host controller sysfs directory for `/data`, matching
/// `VoldUtil.cpp::GetUfsHostControllerSysfsPathOnce`.
fn discover_ufs_host_controller_sysfs_path() -> Option<String> {
    let blk_dev = get_userdata_block_device()?;
    let real_path = fs::canonicalize(&blk_dev)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or(blk_dev);
    let underlying = unwrap_dm_parents(real_path);
    let basename = Path::new(&underlying).file_name()?.to_str()?;
    let resolved = resolve_ufs_controller_sysfs_path(basename, Path::new(SYS_ROOT))?;
    Some(resolved.to_string_lossy().into_owned())
}

/// Returns the cached UFS host controller sysfs directory for `/data`, or `None`
/// if the device does not use UFS or the path cannot be resolved.
pub fn get_ufs_host_controller_sysfs_path() -> Option<&'static str> {
    UFS_SYSFS_PATH
        .get_or_init(discover_ufs_host_controller_sysfs_path)
        .as_deref()
}

// ============================================================================
// Path-Parameterized Operations (Core Implementation & Testable Helpers)
// ============================================================================

/// Returns the UFS WriteBooster buffer size in MiB under `sysfs_root`, or `-1` on error.
pub fn get_write_booster_buffer_size_at(sysfs_root: &str) -> i32 {
    if sysfs_root.is_empty() {
        return -1;
    }
    let Ok(c_root) = CString::new(sysfs_root) else {
        return -1;
    };
    yasvara_vold_wb_get_buffer_size(c_root.as_ptr() as *const u8)
}

/// Returns the UFS WriteBooster remaining capacity percentage (`0..=100`) under
/// `sysfs_root`, or `-1` on error.
pub fn get_write_booster_buffer_available_percent_at(sysfs_root: &str) -> i32 {
    if sysfs_root.is_empty() {
        return -1;
    }
    let Ok(c_root) = CString::new(sysfs_root) else {
        return -1;
    };
    yasvara_vold_wb_get_buffer_avail_pct(c_root.as_ptr() as *const u8)
}

/// Returns the UFS WriteBooster lifetime used percentage (`0..=100`) under
/// `sysfs_root`, or `-1` if disabled/invalid.
pub fn get_write_booster_life_time_percent_at(sysfs_root: &str) -> i32 {
    if sysfs_root.is_empty() {
        return -1;
    }
    let Ok(c_root) = CString::new(sysfs_root) else {
        return -1;
    };
    yasvara_vold_wb_get_lifetime_pct(c_root.as_ptr() as *const u8)
}

/// Enables or disables UFS WriteBooster buffer flush (`<sysfs_root>/enable_wb_buf_flush`).
pub fn set_write_booster_buffer_flush_enabled_at(sysfs_root: &str, enable: bool) -> bool {
    if sysfs_root.is_empty() {
        return false;
    }
    let path = Path::new(sysfs_root).join(WB_FLUSH_ATTR);
    let val = if enable { "1" } else { "0" };
    write_sysfs_string(&path, val).is_ok()
}

/// Enables or disables UFS WriteBooster buffer (`<sysfs_root>/wb_on`).
pub fn set_write_booster_buffer_enabled_at(sysfs_root: &str, enable: bool) -> bool {
    if sysfs_root.is_empty() {
        return false;
    }
    let path = Path::new(sysfs_root).join(WB_ON_ATTR);
    let val = if enable { "1" } else { "0" };
    write_sysfs_string(&path, val).is_ok()
}

// ============================================================================
// Public WriteBooster API (Mirroring WriteBooster.cpp / IVold)
// ============================================================================

/// Returns the WriteBooster buffer size in MiB, or `-1` if unavailable.
pub fn get_write_booster_buffer_size() -> i32 {
    match get_ufs_host_controller_sysfs_path() {
        Some(path) => get_write_booster_buffer_size_at(path),
        None => -1,
    }
}

/// Returns the WriteBooster buffer's remaining capacity as a percentage (`0..=100`),
/// or `-1` if unavailable.
pub fn get_write_booster_buffer_available_percent() -> i32 {
    match get_ufs_host_controller_sysfs_path() {
        Some(path) => get_write_booster_buffer_available_percent_at(path),
        None => -1,
    }
}

/// Returns the WriteBooster buffer lifetime used as a percentage (`0..=100`),
/// or `-1` if unavailable/disabled.
pub fn get_write_booster_life_time_percent() -> i32 {
    match get_ufs_host_controller_sysfs_path() {
        Some(path) => get_write_booster_life_time_percent_at(path),
        None => -1,
    }
}

/// Alias matching `WriteBooster.cpp::GetWriteBoosterLifeTimeEstimate()`.
#[inline]
pub fn get_write_booster_life_time_estimate() -> i32 {
    get_write_booster_life_time_percent()
}

/// Toggles UFS WriteBooster buffer flush (`enable_wb_buf_flush`).
pub fn set_write_booster_buffer_flush_enabled(enable: bool) -> bool {
    match get_ufs_host_controller_sysfs_path() {
        Some(path) => set_write_booster_buffer_flush_enabled_at(path, enable),
        None => false,
    }
}

/// Toggles UFS WriteBooster buffer (`wb_on`).
pub fn set_write_booster_buffer_enabled(enable: bool) -> bool {
    match get_ufs_host_controller_sysfs_path() {
        Some(path) => set_write_booster_buffer_enabled_at(path, enable),
        None => false,
    }
}

/// Alias matching `WriteBooster.cpp::SetWriteBoosterBufferOn` / `writeBoosterBufferOn`.
#[inline]
pub fn write_booster_buffer_on(enable: bool) -> bool {
    set_write_booster_buffer_enabled(enable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static WB_TEST_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn test_write_booster_sysfs_roundtrip() {
        let id = WB_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("vold_maint_wb_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("geometry_descriptor")).unwrap();
        fs::create_dir_all(root.join("attributes")).unwrap();

        // 16 segments/AU * 1024 sectors/seg * 64 AUs = 1,048,576 sectors = 512 MiB
        fs::write(root.join("geometry_descriptor/allocation_unit_size"), "0x10\n").unwrap();
        fs::write(root.join("geometry_descriptor/segment_size"), "0x400\n").unwrap();
        fs::write(root.join("geometry_descriptor/raw_device_capacity"), "0x10000000\n").unwrap();
        fs::write(root.join("attributes/wb_cur_buf"), "0x40\n").unwrap();
        fs::write(root.join("attributes/wb_avail_buf"), "0x08\n").unwrap();
        fs::write(root.join("attributes/wb_life_time_est"), "0x03\n").unwrap();

        let root_str = root.to_str().unwrap();
        assert_eq!(get_write_booster_buffer_size_at(root_str), 512);
        assert_eq!(get_write_booster_buffer_available_percent_at(root_str), 80);
        assert_eq!(get_write_booster_life_time_percent_at(root_str), 20);

        assert!(set_write_booster_buffer_flush_enabled_at(root_str, true));
        assert_eq!(fs::read_to_string(root.join(WB_FLUSH_ATTR)).unwrap(), "1");
        assert!(set_write_booster_buffer_flush_enabled_at(root_str, false));
        assert_eq!(fs::read_to_string(root.join(WB_FLUSH_ATTR)).unwrap(), "0");

        assert!(set_write_booster_buffer_enabled_at(root_str, true));
        assert_eq!(fs::read_to_string(root.join(WB_ON_ATTR)).unwrap(), "1");
        assert!(set_write_booster_buffer_enabled_at(root_str, false));
        assert_eq!(fs::read_to_string(root.join(WB_ON_ATTR)).unwrap(), "0");

        let _ = fs::remove_dir_all(&root);
    }
}
