// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust Idle Maintenance (`IdleMaint`) engine for Android 17 `vold`.
//!
//! Mirrors `system/vold/IdleMaint.cpp`:
//! - `trim`: `FITRIM` ioctl across fstab + mounted private volumes with `WakeLockGuard`.
//! - `run_idle_maint` / `abort_idle_maint`: F2FS urgent GC loop
//!   (`/sys/fs/f2fs/*/gc_urgent` + `dirty_segments`), `FITRIM`, and UFS `manual_gc`
//!   synchronized via `Mutex` + `Condvar`.
//! - `get_storage_life_time` / `get_storage_remaining_lifetime`: NVMe SMART
//!   (via `block_utils::get_nvme_storage_lifetime`) and UFS `health_descriptor`
//!   (`life_time_estimation_c/a/b` + `pre_eol_info` fallback via `crate::idle_maint`).
//! - `set_gc_urgent_pace`, `set_max_lock_elapsed_time`, `refresh_latest_write`,
//!   `get_write_amount`.

use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::idle_maint::{
    parse_u64_bytes, ufs_lifetime_pct, DIRTY_SEGMENTS_THRESHOLD, GC_NORMAL_MODE,
    GC_URGENT_MID_MODE, KBYTES_IN_SEGMENT, ONE_MINUTE_IN_MS,
};

use super::block_utils::{block_device_for_path, get_nvme_storage_lifetime};
use super::{
    read_file_to_string, read_proc_mounts, to_cstring, write_sysfs_string, MaintError, MaintResult,
    TaskExtras, TaskListener,
};

/// Re-export the RAII `/sys/power/wake_lock` & `/sys/power/wake_unlock` guard.
pub use super::WakeLockGuard;

// ============================================================================
// Constants & POSIX / Linux ioctl FFI
// ============================================================================

const WAKE_LOCK_NAME: &str = "IdleMaint";
const DATA_MNT_POINT: &str = "/data";

/// Timing policy matching `IdleMaint.cpp`:
/// 1. F2FS_GC = 7 mins (420s)
/// 2. Trim = 1 min
/// 3. Dev GC = 2 mins (120s)
pub const GC_TIMEOUT_SECS: u64 = 420;
pub const DEVGC_TIMEOUT_SECS: u64 = 120;
const GC_POLL_INTERVAL: Duration = Duration::from_secs(10);
const DEVGC_POLL_INTERVAL: Duration = Duration::from_secs(2);

const O_RDONLY: c_int = 0;
const O_DIRECTORY: c_int = 0x10000;
const O_NOFOLLOW: c_int = 0x20000;
const O_CLOEXEC: c_int = 0x80000;
const EINTR: i32 = 4;

const MS_RDONLY: u64 = 1;
const MS_BIND: u64 = 4096;

/// Linux `FITRIM` ioctl (`_IOWR('X', 121, struct fstrim_range)`).
pub const FITRIM: c_ulong = 0xC018_5879;

/// Linux UAPI `struct fstrim_range` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FsTrimRange {
    pub start: u64,
    pub len: u64,
    pub minlen: u64,
}

extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

/// Fstab entry metadata passed from `vold_sys_shim` for `IdleMaint` traversal.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct FstabTrimEntry {
    pub blk_device: String,
    pub mount_point: String,
    pub fs_type: String,
    pub sysfs_path: String,
    pub flags: u64,
    pub vold_managed: bool,
    pub no_trim: bool,
}

#[cfg(not(test))]
#[repr(C)]
struct ShimFstabEntry {
    blk_device: [std::ffi::c_char; 256],
    mount_point: [std::ffi::c_char; 256],
    fs_type: [std::ffi::c_char; 64],
    fs_options: [std::ffi::c_char; 256],
    label: [std::ffi::c_char; 128],
    metadata_key_dir: [std::ffi::c_char; 256],
    metadata_encryption: [std::ffi::c_char; 128],
    mount_flags: u64,
    length: i64,
    reserved_size: i64,
    partnum: i32,
    fs_mgr_flags_mask: u32,
    user_device_count: u32,
}

#[cfg(not(test))]
const SHIM_FSTAB_FLAG_VOLD_MANAGED: u32 = 1 << 0;
#[cfg(not(test))]
const SHIM_FSTAB_FLAG_NO_TRIM: u32 = 1 << 8;

#[cfg(not(test))]
extern "C" {
    /// Returns the number of entries in `fstab_default`.
    fn vold_shim_fstab_count() -> usize;
    /// Populates `out_entry` for `fstab_default[index]`. Returns `0` on success.
    fn vold_shim_fstab_get_entry(index: usize, out_entry: *mut ShimFstabEntry) -> i32;
}

// ============================================================================
// VolumeManager Hook & Path Discovery
// ============================================================================

/// Path selection mode mirroring `android::vold::internal::PathTypes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathType {
    MountPoint = 1,
    BlkDevice = 2,
}

/// Hook allowing `VolumeManager` (Workstream 4) to supply mounted `PrivateVolume`
/// paths without circular crate dependencies.
pub trait VolumePathProvider: Send + Sync {
    /// Appends mounted private volume mount points or `/sys/fs/<fs>/<dev>` paths.
    fn collect_private_volume_paths(&self, out: &mut Vec<String>, path_type: PathType);
}

static VOLUME_PROVIDER: OnceLock<RwLock<Option<Arc<dyn VolumePathProvider>>>> = OnceLock::new();

#[inline]
fn volume_provider_slot() -> &'static RwLock<Option<Arc<dyn VolumePathProvider>>> {
    VOLUME_PROVIDER.get_or_init(|| RwLock::new(None))
}

/// Registers the global `VolumePathProvider` used by `trim()` and `run_idle_maint()`.
pub fn register_volume_path_provider(provider: Arc<dyn VolumePathProvider>) {
    if let Ok(mut guard) = volume_provider_slot().write() {
        *guard = Some(provider);
    }
}

#[inline]
fn is_supported_fs_type(fs_type: &str) -> bool {
    fs_type == "ext4" || fs_type == "f2fs"
}

fn buf_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Loads fstab entries via `vold_sys_shim`, falling back to `/proc/mounts` on host tests.
fn load_fstab_entries() -> Vec<FstabTrimEntry> {
    #[cfg(not(test))]
    {
        let count = unsafe { vold_shim_fstab_count() };
        if count > 0 {
            let mut entries = Vec::with_capacity(count);
            for i in 0..count {
                let mut raw: ShimFstabEntry = unsafe { std::mem::zeroed() };
                if unsafe { vold_shim_fstab_get_entry(i, &mut raw) } == 0 {
                    let cstr = |b: &[std::ffi::c_char]| -> String {
                        unsafe { std::ffi::CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned() }
                    };
                    entries.push(FstabTrimEntry {
                        blk_device: cstr(&raw.blk_device),
                        mount_point: cstr(&raw.mount_point),
                        fs_type: cstr(&raw.fs_type),
                        sysfs_path: String::new(),
                        flags: raw.mount_flags,
                        vold_managed: (raw.fs_mgr_flags_mask & SHIM_FSTAB_FLAG_VOLD_MANAGED) != 0,
                        no_trim: (raw.fs_mgr_flags_mask & SHIM_FSTAB_FLAG_NO_TRIM) != 0,
                    });
                }
            }
            return entries;
        }
    }

    // Fallback: synthesize from `/proc/mounts`
    let Ok(mounts) = read_proc_mounts() else {
        return Vec::new();
    };
    mounts
        .into_iter()
        .map(|m| {
            let ro = m.fs_options.split(',').any(|o| o == "ro");
            FstabTrimEntry {
                blk_device: m.blk_device,
                mount_point: m.mount_point,
                fs_type: m.fs_type,
                sysfs_path: String::new(),
                flags: if ro { MS_RDONLY } else { 0 },
                vold_managed: false,
                no_trim: false,
            }
        })
        .collect()
}

/// Mirrors `IdleMaint.cpp::addFromFstab`.
pub fn add_from_fstab(paths: &mut Vec<String>, path_type: PathType, only_data_part: bool) {
    let entries = load_fstab_entries();
    let mut previous_mount_point = String::new();

    for entry in entries {
        if entry.fs_type == "emmc" || entry.fs_type == "mtd" || entry.fs_type == "swap" {
            continue;
        }
        if (entry.flags & (MS_RDONLY | MS_BIND)) != 0 {
            continue;
        }
        if !entry.blk_device.starts_with('/') {
            continue;
        }
        if entry.vold_managed || entry.no_trim {
            continue;
        }
        if only_data_part && entry.mount_point != DATA_MNT_POINT {
            continue;
        }
        if entry.mount_point == previous_mount_point {
            continue;
        }

        match path_type {
            PathType::MountPoint => paths.push(entry.mount_point.clone()),
            PathType::BlkDevice => {
                if is_supported_fs_type(&entry.fs_type) {
                    let probe = format!("{}/", entry.mount_point);
                    if let Some(dev) = block_device_for_path(&probe) {
                        let real = fs::canonicalize(&dev)
                            .map(|p| p.to_string_lossy().into_owned())
                            .unwrap_or(dev);
                        if let Some(base) = Path::new(&real).file_name().and_then(|s| s.to_str()) {
                            paths.push(format!("/sys/fs/{}/{}", entry.fs_type, base));
                        }
                    }
                }
            }
        }

        previous_mount_point = entry.mount_point;
    }
}

fn add_from_volume_manager(paths: &mut Vec<String>, path_type: PathType) {
    if let Ok(guard) = volume_provider_slot().read() {
        if let Some(provider) = guard.as_ref() {
            provider.collect_private_volume_paths(paths, path_type);
        }
    }
}

fn get_dev_sysfs_path() -> Option<String> {
    for entry in load_fstab_entries() {
        if !entry.sysfs_path.is_empty() {
            return Some(entry.sysfs_path);
        }
    }
    super::write_booster::get_ufs_host_controller_sysfs_path().map(String::from)
}

// ============================================================================
// Idle Maintenance State Machine
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdleMaintState {
    Stopped,
    Running,
    Abort,
}

struct IdleMaintSync {
    state: Mutex<IdleMaintState>,
    cv_abort: Condvar,
    cv_stop: Condvar,
}

static IDLE_MAINT_SYNC: OnceLock<IdleMaintSync> = OnceLock::new();
static PREVIOUS_SEGMENT_WRITE: AtomicI32 = AtomicI32::new(0);

#[inline]
fn idle_sync() -> &'static IdleMaintSync {
    IDLE_MAINT_SYNC.get_or_init(|| IdleMaintSync {
        state: Mutex::new(IdleMaintState::Stopped),
        cv_abort: Condvar::new(),
        cv_stop: Condvar::new(),
    })
}

// ============================================================================
// FITRIM Implementation
// ============================================================================

/// Issues `FITRIM` ioctl on a single mounted directory path.
/// Returns `(trimmed_bytes, elapsed_ns)` on success.
pub fn trim_single_path(path: &str) -> MaintResult<(u64, u64)> {
    let c_path = to_cstring(path)?;
    let fd = loop {
        let f = unsafe {
            open(
                c_path.as_ptr(),
                O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW,
            )
        };
        if f >= 0 {
            break f;
        }
        let err = MaintError::last_errno();
        if err.raw_errno() == EINTR {
            continue;
        }
        return Err(err);
    };

    let mut range = FsTrimRange {
        start: 0,
        len: u64::MAX,
        minlen: 0,
    };

    let start = Instant::now();
    let rc = unsafe { ioctl(fd, FITRIM, &mut range as *mut FsTrimRange as *mut c_void) };
    let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let err = if rc != 0 {
        Some(MaintError::last_errno())
    } else {
        None
    };
    unsafe {
        close(fd);
    }

    match err {
        Some(e) => Err(e),
        None => Ok((range.len, elapsed_ns)),
    }
}

/// Runs `FITRIM` across all eligible fstab and mounted private volume mount points.
///
/// Mirrors `IdleMaint.cpp::Trim(listener)`.
pub fn trim(listener: Option<&dyn TaskListener>) {
    let Some(_wl) = WakeLockGuard::try_acquire(WAKE_LOCK_NAME) else {
        return;
    };

    let mut paths = Vec::new();
    add_from_fstab(&mut paths, PathType::MountPoint, false);
    add_from_volume_manager(&mut paths, PathType::MountPoint);

    for path in &paths {
        let mut extras = TaskExtras::new();
        extras.put_string("path", path.clone());

        match trim_single_path(path) {
            Ok((bytes, elapsed_ns)) => {
                extras.put_long("bytes", bytes.min(i64::MAX as u64) as i64);
                extras.put_long("time", elapsed_ns.min(i64::MAX as u64) as i64);
                if let Some(cb) = listener {
                    cb.on_status(0, &extras);
                }
            }
            Err(_) => {
                if let Some(cb) = listener {
                    cb.on_status(-1, &extras);
                }
            }
        }
    }

    if let Some(cb) = listener {
        cb.on_finished(0, &TaskExtras::new());
    }
}

// ============================================================================
// F2FS GC Loop & UFS Dev GC
// ============================================================================

fn read_sysfs_u64(path: &Path) -> Option<u64> {
    let content = fs::read(path).ok()?;
    parse_u64_bytes(&content)
}

fn start_gc(paths: &[String]) {
    for path in paths {
        let p = Path::new(path).join("gc_urgent");
        let _ = write_sysfs_string(&p, "1");
    }
}

fn stop_gc(paths: &[String]) {
    for path in paths {
        let p = Path::new(path).join("gc_urgent");
        let _ = write_sysfs_string(&p, "0");
    }
}

/// Polls `<path>/dirty_segments` until all filesystems drop to or below
/// `DIRTY_SEGMENTS_THRESHOLD`, `GC_TIMEOUT_SECS` expires, or `abort_idle_maint()` fires.
/// Returns `true` if aborted.
fn wait_for_gc(paths: &[String], timeout: Duration) -> bool {
    let sync = idle_sync();
    let start = Instant::now();

    loop {
        let mut all_clean = true;
        for path in paths {
            let dirty_path = Path::new(path).join("dirty_segments");
            if let Some(dirty) = read_sysfs_u64(&dirty_path) {
                if dirty > DIRTY_SEGMENTS_THRESHOLD {
                    all_clean = false;
                    break;
                }
            }
        }
        if all_clean {
            return false;
        }
        if start.elapsed() >= timeout {
            return false;
        }

        let guard = sync
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (guard, _) = sync
            .cv_abort
            .wait_timeout_while(guard, GC_POLL_INTERVAL, |st| *st != IdleMaintState::Abort)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if *guard == IdleMaintState::Abort {
            return true;
        }
    }
}

fn run_dev_gc_at(sysfs_path: &str, timeout: Duration) {
    let manual_gc = Path::new(sysfs_path).join("manual_gc");
    let start = Instant::now();

    loop {
        let Ok(raw) = read_file_to_string(&manual_gc) else {
            break;
        };
        let req = raw.trim();
        if req.is_empty() || req == "off" || req == "disabled" {
            break;
        }
        if write_sysfs_string(&manual_gc, "1").is_err() {
            break;
        }
        if start.elapsed() >= timeout {
            break;
        }
        thread::sleep(DEVGC_POLL_INTERVAL);
    }

    let _ = write_sysfs_string(&manual_gc, "0");
}

fn run_dev_gc() {
    if let Some(sysfs_path) = get_dev_sysfs_path() {
        run_dev_gc_at(&sysfs_path, Duration::from_secs(DEVGC_TIMEOUT_SECS));
    }
}

/// Runs idle maintenance (optional F2FS urgent GC, `FITRIM`, and UFS `manual_gc`).
///
/// Mirrors `IdleMaint.cpp::RunIdleMaint(needGC, listener)`.
pub fn run_idle_maint(need_gc: bool, listener: Option<&dyn TaskListener>) -> MaintResult<()> {
    let sync = idle_sync();
    {
        let mut st = sync
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if *st != IdleMaintState::Stopped {
            drop(st);
            if let Some(cb) = listener {
                cb.on_finished(0, &TaskExtras::new());
            }
            return Ok(());
        }
        *st = IdleMaintState::Running;
    }

    let wl = WakeLockGuard::try_acquire(WAKE_LOCK_NAME);
    if wl.is_none() {
        // Restore Stopped state so future callers aren't wedged (fixing C++ leak on tryGet fail).
        let mut st = sync
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *st = IdleMaintState::Stopped;
        drop(st);
        sync.cv_stop.notify_all();
        return Err(MaintError::Message(String::from(
            "failed to acquire IdleMaint wake lock",
        )));
    }

    let mut gc_aborted = false;
    if need_gc {
        let mut paths = Vec::new();
        add_from_fstab(&mut paths, PathType::BlkDevice, false);
        add_from_volume_manager(&mut paths, PathType::BlkDevice);

        start_gc(&paths);
        gc_aborted = wait_for_gc(&paths, Duration::from_secs(GC_TIMEOUT_SECS));
        stop_gc(&paths);
    }

    if !gc_aborted {
        trim(None);
        run_dev_gc();
    }

    {
        let mut st = sync
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *st = IdleMaintState::Stopped;
    }
    sync.cv_stop.notify_all();

    drop(wl);

    if let Some(cb) = listener {
        cb.on_finished(0, &TaskExtras::new());
    }
    Ok(())
}

/// Aborts an in-progress idle maintenance run and waits until it reaches `Stopped`.
///
/// Mirrors `IdleMaint.cpp::AbortIdleMaint(listener)`.
pub fn abort_idle_maint(listener: Option<&dyn TaskListener>) -> MaintResult<()> {
    let Some(_wl) = WakeLockGuard::try_acquire(WAKE_LOCK_NAME) else {
        return Err(MaintError::Message(String::from(
            "failed to acquire IdleMaint wake lock",
        )));
    };

    let sync = idle_sync();
    let mut st = sync
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if *st != IdleMaintState::Stopped {
        *st = IdleMaintState::Abort;
        drop(st);
        sync.cv_abort.notify_one();

        let guard = sync
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _guard = sync
            .cv_stop
            .wait_while(guard, |s| *s != IdleMaintState::Stopped)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }

    if let Some(cb) = listener {
        cb.on_finished(0, &TaskExtras::new());
    }
    Ok(())
}

// ============================================================================
// Storage Lifetime Estimation (NVMe SMART + UFS health_descriptor)
// ============================================================================

fn read_hex_i32(path: &Path) -> Option<i32> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    i32::from_str_radix(hex, 16).ok()
}

fn get_storage_life_time_direct() -> i32 {
    let blk_dev = load_fstab_entries()
        .into_iter()
        .find(|e| e.mount_point == DATA_MNT_POINT)
        .map(|e| e.blk_device)
        .or_else(|| block_device_for_path("/data/"));

    let Some(dev) = blk_dev else {
        return -1;
    };
    let real_path = fs::canonicalize(&dev)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or(dev);

    if Path::new(&real_path)
        .file_name()
        .and_then(|s| s.to_str())
        .map(|n| n.contains("nvme"))
        .unwrap_or(false)
    {
        return get_nvme_storage_lifetime(&real_path);
    }
    -1
}

/// Computes UFS storage lifetime used percentage from `<sysfs_root>/health_descriptor/*`.
pub fn get_ufs_storage_life_time_at(sysfs_root: &Path) -> i32 {
    let health = sysfs_root.join("health_descriptor");
    if let Some(c) = read_hex_i32(&health.join("life_time_estimation_c")) {
        if c >= 0 {
            return c;
        }
    }
    let a = read_hex_i32(&health.join("life_time_estimation_a")).unwrap_or(0);
    let b = read_hex_i32(&health.join("life_time_estimation_b")).unwrap_or(0);
    let pre_eol = read_hex_i32(&health.join("eol_info")).unwrap_or(0);

    let a_u32 = if a > 0 { a as u32 } else { 0 };
    let b_u32 = if b > 0 { b as u32 } else { 0 };
    let pre_u32 = if pre_eol > 0 { pre_eol as u32 } else { 0 };
    ufs_lifetime_pct(pre_u32, a_u32, b_u32)
}

/// Returns storage lifetime used percentage (`0..=110` for UFS, `0..=255` for NVMe),
/// or `-1` if unavailable.
///
/// Mirrors `IdleMaint.cpp::GetStorageLifeTime()`.
pub fn get_storage_life_time() -> i32 {
    let direct = get_storage_life_time_direct();
    if direct != -1 {
        return direct;
    }
    let Some(sysfs_path) = get_dev_sysfs_path() else {
        return -1;
    };
    get_ufs_storage_life_time_at(Path::new(&sysfs_path))
}

/// Returns remaining storage lifetime percentage (`0..=100`), or `-1` if unavailable.
///
/// Mirrors `IdleMaint.cpp::GetStorageRemainingLifetime()`.
pub fn get_storage_remaining_lifetime() -> i32 {
    let mut life_time = get_storage_life_time_direct();
    if life_time == -1 {
        let Some(sysfs_path) = get_dev_sysfs_path() else {
            return -1;
        };
        let health = Path::new(&sysfs_path).join("health_descriptor");
        if let Some(c) = read_hex_i32(&health.join("life_time_estimation_c")) {
            life_time = c;
        } else {
            let a = read_hex_i32(&health.join("life_time_estimation_a")).unwrap_or(-1);
            let b = read_hex_i32(&health.join("life_time_estimation_b")).unwrap_or(-1);
            let max_ab = a.max(b);
            if max_ab <= 0 {
                return -1;
            }
            // 1 = 0-10% used, 10 = 90-100% used. Subtract 1 so a brand new device looks 0% used.
            life_time = (max_ab - 1) * 10;
        }
    }
    100 - life_time.clamp(0, 100)
}

// ============================================================================
// F2FS Urgent GC Pacing, Lock Time & Lifetime Write Accounting
// ============================================================================

/// Pure helper implementing `IdleMaint.cpp::SetGCUrgentPace` on a given F2FS sysfs dir.
pub fn set_gc_urgent_pace_at(
    f2fs_sysfs: &Path,
    needed_segments: i32,
    min_segment_threshold: i32,
    dirty_reclaim_rate: f32,
    reclaim_weight: f32,
    gc_period: i32,
    min_gc_sleep_time: i32,
    target_dirty_ratio: i32,
) {
    let Some(free_seg_u64) = read_sysfs_u64(&f2fs_sysfs.join("free_segments")) else {
        return;
    };
    let Some(dirty_seg_u64) = read_sysfs_u64(&f2fs_sysfs.join("dirty_segments")) else {
        return;
    };
    let Some(ovp_seg_u64) = read_sysfs_u64(&f2fs_sysfs.join("ovp_segments")) else {
        return;
    };
    let Some(reserved_blks_u64) = read_sysfs_u64(&f2fs_sysfs.join("reserved_blocks")) else {
        return;
    };

    let reserved_segments = ovp_seg_u64.saturating_add(reserved_blks_u64 / 512);
    let free_segments = free_seg_u64.saturating_sub(reserved_segments) as i64;
    let dirty_segments = dirty_seg_u64 as i64;
    let total_segments = free_segments.saturating_add(dirty_segments);

    let mut need_gc = false;
    let mut final_target_segments: i64 = 0;

    if total_segments >= min_segment_threshold as i64 && total_segments > 0 {
        let dirty_ratio = (dirty_segments.saturating_mul(100)) / total_segments;
        let needed_for_target_ratio = if dirty_ratio > target_dirty_ratio as i64 {
            total_segments.saturating_mul(dirty_ratio - target_dirty_ratio as i64) / 100
        } else {
            0
        };
        let weighted_needed = ((needed_segments as f64) * (reclaim_weight as f64)) as i64;
        let deficit = weighted_needed.saturating_sub(free_segments).max(0);

        final_target_segments = deficit.max(needed_for_target_ratio);
        if final_target_segments > 0 {
            let max_reclaimable = ((dirty_segments as f64) * (dirty_reclaim_rate as f64)) as i64;
            final_target_segments = final_target_segments.min(max_reclaimable);
            if final_target_segments > 0 {
                need_gc = true;
            }
        }
    }

    let gc_urgent_path = f2fs_sysfs.join("gc_urgent");
    if !need_gc {
        let _ = write_sysfs_string(&gc_urgent_path, &GC_NORMAL_MODE.to_string());
        return;
    }

    let period_ms = (gc_period as i64).saturating_mul(ONE_MINUTE_IN_MS as i64);
    let mut sleep_time = period_ms / final_target_segments.max(1);
    if sleep_time < min_gc_sleep_time as i64 {
        sleep_time = min_gc_sleep_time as i64;
    }

    let gc_sleep_path = f2fs_sysfs.join("gc_urgent_sleep_time");
    if write_sysfs_string(&gc_sleep_path, &sleep_time.to_string()).is_err() {
        return;
    }
    let _ = write_sysfs_string(&gc_urgent_path, &GC_URGENT_MID_MODE.to_string());
}

/// Tunes F2FS urgent GC pacing for `/data`. Mirrors `IdleMaint.cpp::SetGCUrgentPace`.
pub fn set_gc_urgent_pace(
    needed_segments: i32,
    min_segment_threshold: i32,
    dirty_reclaim_rate: f32,
    reclaim_weight: f32,
    gc_period: i32,
    min_gc_sleep_time: i32,
    target_dirty_ratio: i32,
) {
    let mut paths = Vec::new();
    add_from_fstab(&mut paths, PathType::BlkDevice, true);
    if let Some(first) = paths.first() {
        set_gc_urgent_pace_at(
            Path::new(first),
            needed_segments,
            min_segment_threshold,
            dirty_reclaim_rate,
            reclaim_weight,
            gc_period,
            min_gc_sleep_time,
            target_dirty_ratio,
        );
    }
}

/// Updates `/sys/fs/f2fs/<data_dev>/max_lock_elapsed_time` if it differs from `max_time`.
pub fn set_max_lock_elapsed_time(max_time: i32) {
    let mut paths = Vec::new();
    add_from_fstab(&mut paths, PathType::BlkDevice, true);
    let Some(first) = paths.first() else {
        return;
    };
    let path = Path::new(first).join("max_lock_elapsed_time");
    let Ok(orig) = read_file_to_string(&path) else {
        return;
    };
    let target = max_time.to_string();
    if orig.trim() == target {
        return;
    }
    let _ = write_sysfs_string(&path, &target);
}

fn get_lifetime_write_segments() -> i32 {
    let mut paths = Vec::new();
    add_from_fstab(&mut paths, PathType::BlkDevice, true);
    let Some(first) = paths.first() else {
        return -1;
    };
    let path = Path::new(first).join("lifetime_write_kbytes");
    let Some(kbytes) = read_sysfs_u64(&path) else {
        return -1;
    };
    let segments = kbytes / KBYTES_IN_SEGMENT;
    if segments > i32::MAX as u64 {
        return -1;
    }
    segments as i32
}

/// Snapshots the current `/data` F2FS lifetime write segment count.
pub fn refresh_latest_write() {
    let seg = get_lifetime_write_segments();
    if seg != -1 {
        PREVIOUS_SEGMENT_WRITE.store(seg, Ordering::Relaxed);
    }
}

/// Returns the delta in written F2FS segments since the last `refresh_latest_write()` or
/// `get_write_amount()` call, or `-1` on error.
pub fn get_write_amount() -> i32 {
    let current = get_lifetime_write_segments();
    if current == -1 {
        return -1;
    }
    let prev = PREVIOUS_SEGMENT_WRITE.swap(current, Ordering::Relaxed);
    current.saturating_sub(prev)
}

/// Computes the total underlying physical storage device size in bytes for `/data`
/// (exact parity with `VolumeManager.cpp::GetStorageSize`).
pub fn get_storage_size() -> Result<i64, i32> {
    fn sysfs_disk_size_bytes(blk_dev: &str) -> Option<i64> {
        let resolved = fs::canonicalize(blk_dev)
            .ok()
            .and_then(|p| p.to_str().map(|s| s.to_string()))
            .unwrap_or_else(|| blk_dev.to_string());
        let name = Path::new(&resolved).file_name()?.to_str()?;
        // Try parent disk in /sys/class/block/<name>/../size first (for partition -> whole disk),
        // then /sys/class/block/<name>/size.
        let class_dir = Path::new("/sys/class/block").join(name);
        if let Ok(canon) = fs::canonicalize(&class_dir) {
            if let Some(parent) = canon.parent() {
                if let Ok(raw) = fs::read_to_string(parent.join("size")) {
                    if let Ok(sectors) = raw.trim().parse::<i64>() {
                        if sectors > 0 {
                            return Some(sectors.saturating_mul(512));
                        }
                    }
                }
            }
            if let Ok(raw) = fs::read_to_string(canon.join("size")) {
                if let Ok(sectors) = raw.trim().parse::<i64>() {
                    if sectors > 0 {
                        return Some(sectors.saturating_mul(512));
                    }
                }
            }
        }
        None
    }

    let entry = crate::crypto::metadata_crypt::fstab_get_entry("/data").map_err(|_| -22i32)?;
    let total = sysfs_disk_size_bytes(&entry.blk_device).ok_or(-22i32)?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static IM_TEST_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn test_fstrim_range_size() {
        assert_eq!(std::mem::size_of::<FsTrimRange>(), 24);
    }

    #[test]
    fn test_gc_urgent_pace_triggers_and_clears() {
        let id = IM_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vold_maint_im_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        fs::write(dir.join("free_segments"), "1000\n").unwrap();
        fs::write(dir.join("dirty_segments"), "600\n").unwrap();
        fs::write(dir.join("ovp_segments"), "100\n").unwrap();
        fs::write(dir.join("reserved_blocks"), "51200\n").unwrap(); // 100 segments -> usable free = 800

        // total = 1400, dirtyRatio = 42%, targetDirtyRatio = 20% -> triggers GC_URGENT_MID_MODE
        set_gc_urgent_pace_at(&dir, 100, 500, 0.5, 1.0, 10, 50, 20);
        assert_eq!(
            fs::read_to_string(dir.join("gc_urgent")).unwrap(),
            GC_URGENT_MID_MODE.to_string()
        );
        let sleep_ms: i32 = fs::read_to_string(dir.join("gc_urgent_sleep_time"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(sleep_ms >= 50);

        // Now raise free_segments and lower dirty_segments so GC resets to NORMAL (0)
        fs::write(dir.join("free_segments"), "5000\n").unwrap();
        fs::write(dir.join("dirty_segments"), "50\n").unwrap();
        set_gc_urgent_pace_at(&dir, 100, 500, 0.5, 1.0, 10, 50, 20);
        assert_eq!(
            fs::read_to_string(dir.join("gc_urgent")).unwrap(),
            GC_NORMAL_MODE.to_string()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ufs_lifetime_at_sysfs() {
        let id = IM_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("vold_maint_ufs_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("health_descriptor")).unwrap();

        fs::write(dir.join("health_descriptor/life_time_estimation_a"), "0x02\n").unwrap();
        fs::write(dir.join("health_descriptor/life_time_estimation_b"), "0x04\n").unwrap();
        assert_eq!(get_ufs_storage_life_time_at(&dir), 40);

        fs::write(dir.join("health_descriptor/life_time_estimation_c"), "0x19\n").unwrap();
        assert_eq!(get_ufs_storage_life_time_at(&dir), 25);

        let _ = fs::remove_dir_all(&dir);
    }
}
