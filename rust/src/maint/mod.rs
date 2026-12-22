// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Maintenance, checkpointing, WriteBooster, dm-verity FEC, block utils, and
//! storage benchmark subsystem (`maint`) for Pure Rust Android 17 `vold`.
//!
//! Zero external crates: uses only Rust `std`, raw `extern "C"` POSIX/Linux libc
//! and ioctl interfaces, and narrow `vold_sys_shim` C++ seams for C++-only AOSP
//! libraries (`BootControlClient`, `fs_mgr`, `statslog_vold`).
//! No SVE/SVE2 instructions; no panics on recoverable paths.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

pub mod benchmark;
pub mod block_utils;
pub mod checkpoint;
pub mod idle_maint;
pub mod verity_fec;
pub mod write_booster;

use std::collections::BTreeMap;
use std::ffi::CString;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

// ============================================================================
// Unified Error & Result Types
// ============================================================================

/// Unified error type for `vold::maint` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaintError {
    /// Positive POSIX errno (e.g., `EINVAL = 22`, `EIO = 5`).
    Errno(i32),
    /// Service-specific error with errno-like code and diagnostic message
    /// (mirrors `android::binder::Status::fromServiceSpecificError`).
    ServiceSpecific { code: i32, message: String },
    /// Invalid caller argument (e.g., embedded NUL byte or out-of-range retry).
    InvalidInput(String),
    /// Feature unsupported on this device/fstab configuration (`ENOTSUP`).
    Unsupported(String),
    /// General I/O or subsystem failure message.
    Message(String),
}

/// Result alias for `vold::maint` operations.
pub type MaintResult<T> = Result<T, MaintError>;

impl MaintError {
    /// Captures `io::Error::last_os_error()` as `MaintError::Errno`.
    #[inline]
    pub fn last_errno() -> Self {
        let code = io::Error::last_os_error().raw_os_error().unwrap_or(5);
        Self::Errno(if code > 0 { code } else { 5 })
    }

    /// Creates a `ServiceSpecific` error from the current thread's `errno`.
    #[inline]
    pub fn last_errno_msg(msg: impl Into<String>) -> Self {
        let code = io::Error::last_os_error().raw_os_error().unwrap_or(5);
        Self::ServiceSpecific {
            code: if code > 0 { code } else { 5 },
            message: msg.into(),
        }
    }

    /// Creates a `ServiceSpecific` error with an explicit positive errno code.
    #[inline]
    pub fn service(code: i32, msg: impl Into<String>) -> Self {
        Self::ServiceSpecific {
            code: if code < 0 { code.saturating_neg() } else { code },
            message: msg.into(),
        }
    }

    /// Converts the error into Android `status_t` (negative errno).
    #[inline]
    pub fn to_status_t(&self) -> i32 {
        match self {
            Self::Errno(e) => -(*e),
            Self::ServiceSpecific { code, .. } => {
                if *code > 0 {
                    -(*code)
                } else {
                    -5
                }
            }
            Self::InvalidInput(_) => -22, // -EINVAL
            Self::Unsupported(_) => -95,  // -ENOTSUP
            Self::Message(_) => -5,       // -EIO
        }
    }

    /// Returns the positive errno code associated with this error.
    #[inline]
    pub fn raw_errno(&self) -> i32 {
        match self {
            Self::Errno(e) => *e,
            Self::ServiceSpecific { code, .. } => *code,
            Self::InvalidInput(_) => 22,
            Self::Unsupported(_) => 95,
            Self::Message(_) => 5,
        }
    }
}

impl fmt::Display for MaintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Errno(e) => write!(f, "OS error (errno={})", e),
            Self::ServiceSpecific { code, message } => {
                write!(f, "{} (code={})", message, code)
            }
            Self::InvalidInput(msg) => write!(f, "invalid input: {}", msg),
            Self::Unsupported(msg) => write!(f, "unsupported: {}", msg),
            Self::Message(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for MaintError {}

impl From<io::Error> for MaintError {
    fn from(err: io::Error) -> Self {
        match err.raw_os_error() {
            Some(code) if code > 0 => Self::Errno(code),
            _ => Self::Message(err.to_string()),
        }
    }
}

/// Converts a Rust `&str` to a `CString` without panicking on interior NULs.
#[inline]
pub(crate) fn to_cstring(s: &str) -> MaintResult<CString> {
    CString::new(s).map_err(|_| MaintError::InvalidInput(String::from("interior NUL byte in path")))
}

// ============================================================================
// Shared Trait Hooks (Crypto, Task Listeners, Checkpoint Listeners)
// ============================================================================

/// Trait hook decoupling `maint::checkpoint` from Workstream 2 (`crypto`) for
/// deferred key operations run after a userdata checkpoint commits.
///
/// Mirrors `Checkpoint.cpp::DoCheckpointCommittedWork()`:
/// - acquires the crypt lock
/// - calls `DeferredCommitKeystoreKeys()`
/// - calls `fscrypt_deferred_fixate_ce_keys()`
pub trait CheckpointCryptoHook: Send + Sync {
    /// Commits any Keystore key deletions deferred while checkpointing was active.
    fn deferred_commit_keystore_keys(&self);

    /// Fixates CE (Credential Encrypted) keys deferred while checkpointing was active.
    fn deferred_fixate_ce_keys(&self);

    /// Executes `f` while holding the crypt lock. Default implementation invokes `f` directly.
    fn with_crypt_lock(&self, f: &mut dyn FnMut()) {
        f();
    }
}

/// Default no-op `CheckpointCryptoHook` used when no crypto hook has been registered.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopCheckpointCryptoHook;

impl CheckpointCryptoHook for NoopCheckpointCryptoHook {
    fn deferred_commit_keystore_keys(&self) {}
    fn deferred_fixate_ce_keys(&self) {}
}

static CRYPTO_HOOK: OnceLock<RwLock<Option<Arc<dyn CheckpointCryptoHook>>>> = OnceLock::new();

#[inline]
fn crypto_hook_slot() -> &'static RwLock<Option<Arc<dyn CheckpointCryptoHook>>> {
    CRYPTO_HOOK.get_or_init(|| RwLock::new(None))
}

/// Registers the global `CheckpointCryptoHook` invoked after `cp_commit_changes()`.
pub fn register_checkpoint_crypto_hook(hook: Arc<dyn CheckpointCryptoHook>) {
    if let Ok(mut guard) = crypto_hook_slot().write() {
        *guard = Some(hook);
    }
}

/// Retrieves the currently registered `CheckpointCryptoHook`, if any.
pub fn get_checkpoint_crypto_hook() -> Option<Arc<dyn CheckpointCryptoHook>> {
    crypto_hook_slot().read().ok().and_then(|g| g.clone())
}

/// Typed key-value bag mirroring Android's `PersistableBundle` for `IVoldTaskListener`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskExtras {
    pub strings: BTreeMap<String, String>,
    pub longs: BTreeMap<String, i64>,
}

impl TaskExtras {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn put_string(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.strings.insert(key.into(), value.into());
    }

    #[inline]
    pub fn put_long(&mut self, key: impl Into<String>, value: i64) {
        self.longs.insert(key.into(), value);
    }
}

/// Callback interface mirroring `android::os::IVoldTaskListener`.
pub trait TaskListener: Send + Sync {
    /// Intermediate progress/status update (`IVoldTaskListener::onStatus`).
    fn on_status(&self, status: i32, extras: &TaskExtras);

    /// Final completion callback (`IVoldTaskListener::onFinished`).
    fn on_finished(&self, status: i32, extras: &TaskExtras);
}

/// Callback interface mirroring `android::system::vold::IVoldCheckpointListener`.
pub trait CheckpointListener: Send + Sync {
    /// Invoked once checkpointing completes (or is determined not needed).
    /// Returns `Ok(())` on success, `Err(DEAD_OBJECT)` if binder died, or other error code.
    fn on_checkpointing_complete(&self) -> Result<(), i32>;
}

// ============================================================================
// RAII WakeLock Guard (/sys/power/wake_lock & /sys/power/wake_unlock)
// ============================================================================

/// Default kernel sysfs path for acquiring a partial wake lock.
pub const SYS_POWER_WAKE_LOCK: &str = "/sys/power/wake_lock";
/// Default kernel sysfs path for releasing a partial wake lock.
pub const SYS_POWER_WAKE_UNLOCK: &str = "/sys/power/wake_unlock";

/// RAII wake lock guard mirroring `android::wakelock::WakeLock::tryGet()`.
///
/// Writes `name` to `/sys/power/wake_lock` on acquisition and writes `name` to
/// `/sys/power/wake_unlock` automatically on `Drop`. Never panics on drop.
#[derive(Debug)]
pub struct WakeLockGuard {
    name: String,
    unlock_path: String,
    active: bool,
}

impl WakeLockGuard {
    /// Acquires a kernel wake lock named `name` via `/sys/power/wake_lock`.
    pub fn acquire(name: &str) -> MaintResult<Self> {
        Self::acquire_with_paths(name, SYS_POWER_WAKE_LOCK, SYS_POWER_WAKE_UNLOCK)
    }

    /// Attempts to acquire a kernel wake lock, returning `None` on failure
    /// (mirrors `android::wakelock::WakeLock::tryGet`).
    #[inline]
    pub fn try_acquire(name: &str) -> Option<Self> {
        Self::acquire(name).ok()
    }

    /// Acquires a wake lock using explicit lock/unlock paths (useful for unit tests).
    pub fn acquire_with_paths(
        name: &str,
        lock_path: &str,
        unlock_path: &str,
    ) -> MaintResult<Self> {
        if name.is_empty() || name.contains('\n') || name.contains('\0') {
            return Err(MaintError::InvalidInput(String::from("invalid wake lock name")));
        }
        write_sysfs_string(Path::new(lock_path), name)?;
        Ok(Self {
            name: String::from(name),
            unlock_path: String::from(unlock_path),
            active: true,
        })
    }

    /// Returns the name of the held wake lock.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Explicitly releases the wake lock before `Drop`.
    pub fn release(&mut self) {
        if self.active {
            self.active = false;
            let _ = write_sysfs_string(Path::new(&self.unlock_path), &self.name);
        }
    }
}

impl Drop for WakeLockGuard {
    fn drop(&mut self) {
        self.release();
    }
}

// ============================================================================
// Shared Sysfs & /proc/mounts Helpers
// ============================================================================

/// Writes `content` to a sysfs or procfs node without creating a new file if it
/// already exists (falls back to `OpenOptions::create(true)` for regular files).
pub fn write_sysfs_string(path: &Path, content: &str) -> MaintResult<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .truncate(false)
        .open(path)
        .or_else(|_| OpenOptions::new().write(true).create(true).truncate(true).open(path))?;
    file.write_all(content.as_bytes())?;
    Ok(())
}

/// Writes `content` to a regular file atomically (create + truncate).
pub fn write_regular_file(path: &Path, content: &str) -> MaintResult<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.write_all(content.as_bytes())?;
    Ok(())
}

/// Reads a UTF-8 file to `String`, returning `MaintResult<String>`.
pub fn read_file_to_string(path: &Path) -> MaintResult<String> {
    fs::read_to_string(path).map_err(MaintError::from)
}

/// Parsed `/proc/mounts` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountEntry {
    pub blk_device: String,
    pub mount_point: String,
    pub fs_type: String,
    pub fs_options: String,
}

/// Unescapes octal sequences (`\040`, `\011`, `\012`, `\134`) in `/proc/mounts` fields.
fn unescape_mount_field(raw: &str) -> String {
    if !raw.contains('\\') {
        return String::from(raw);
    }
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            let d0 = bytes[i + 1];
            let d1 = bytes[i + 2];
            let d2 = bytes[i + 3];
            if (b'0'..=b'3').contains(&d0)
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

/// Parses the contents of `/proc/mounts` into a list of `MountEntry` records.
pub fn parse_proc_mounts(content: &str) -> Vec<MountEntry> {
    let mut entries = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_ascii_whitespace();
        let (Some(dev), Some(mnt), Some(fstype), Some(opts)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        entries.push(MountEntry {
            blk_device: unescape_mount_field(dev),
            mount_point: unescape_mount_field(mnt),
            fs_type: String::from(fstype),
            fs_options: unescape_mount_field(opts),
        });
    }
    entries
}

/// Reads and parses `/proc/mounts`.
pub fn read_proc_mounts() -> MaintResult<Vec<MountEntry>> {
    let content = fs::read_to_string("/proc/mounts")?;
    Ok(parse_proc_mounts(&content))
}

// ============================================================================
// Android System Property Helpers (delegated to crate::sys::utils)
// ============================================================================

/// Reads an Android system property, returning `default_val` if unset or on error.
pub fn get_property(key: &str, default_val: &str) -> String {
    #[cfg(test)]
    {
        let _ = key;
        String::from(default_val)
    }
    #[cfg(not(test))]
    {
        crate::sys::utils::get_property(key, default_val)
    }
}

/// Reads a boolean Android system property (`"1"` / `"true"` / `"y"` / `"yes"` / `"on"`).
pub fn get_bool_property(key: &str, default_val: bool) -> bool {
    let raw = get_property(key, "");
    match raw.trim() {
        "1" | "y" | "yes" | "on" | "true" => true,
        "0" | "n" | "no" | "off" | "false" => false,
        _ => default_val,
    }
}

/// Reads an unsigned 64-bit Android system property clamped to `max_val`.
pub fn get_u64_property(key: &str, default_val: u64, max_val: u64) -> u64 {
    let raw = get_property(key, "");
    match raw.trim().parse::<u64>() {
        Ok(v) if v <= max_val => v,
        _ => default_val,
    }
}

/// Sets an Android system property. Returns `true` on success.
pub fn set_property(key: &str, value: &str) -> bool {
    #[cfg(test)]
    {
        let _ = (key, value);
        true
    }
    #[cfg(not(test))]
    {
        crate::sys::utils::set_property(key, value).is_ok()
    }
}

// ============================================================================
// Re-exports
// ============================================================================

pub use benchmark::{benchmark_storage, BenchmarkResult};
pub use block_utils::{
    block_device_for_path, get_nvme_smart_health, get_nvme_storage_lifetime, path_fiemap,
    FiemapExtent, NvmeSmartHealthInfo,
};
pub use checkpoint::{
    cp_abort_changes, cp_cancel_checkpoint, cp_commit_changes, cp_is_checkpointing,
    cp_mark_boot_attempt, cp_needs_checkpoint, cp_needs_rollback, cp_prepare_checkpoint,
    cp_register_checkpoint_listener, cp_reset_checkpoint, cp_restore_checkpoint,
    cp_restore_checkpoint_part, cp_start_checkpoint, cp_supports_block_checkpoint,
    cp_supports_checkpoint, cp_supports_file_checkpoint,
};
pub use idle_maint::{
    abort_idle_maint, get_storage_life_time, get_storage_remaining_lifetime, get_write_amount,
    refresh_latest_write, run_idle_maint, set_gc_urgent_pace, set_max_lock_elapsed_time, trim,
};
pub use verity_fec::{
    do_report_verity_fec_stats, parse_verity_status_string, report_verity_fec_stats,
    PartitionName, VerityFecReport, VerityFecStatusInfo, VerityStatus,
};
pub use write_booster::{
    get_ufs_host_controller_sysfs_path, get_write_booster_buffer_available_percent,
    get_write_booster_buffer_size, get_write_booster_life_time_estimate,
    get_write_booster_life_time_percent, set_write_booster_buffer_enabled,
    set_write_booster_buffer_flush_enabled, write_booster_buffer_on,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static WL_TEST_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn test_wakelock_guard_raii() {
        let id = WL_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vold_maint_wl_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let lock_p = dir.join("wake_lock");
        let unlock_p = dir.join("wake_unlock");

        {
            let guard = WakeLockGuard::acquire_with_paths(
                "IdleMaint",
                lock_p.to_str().unwrap(),
                unlock_p.to_str().unwrap(),
            )
            .unwrap();
            assert_eq!(guard.name(), "IdleMaint");
            assert_eq!(fs::read_to_string(&lock_p).unwrap(), "IdleMaint");
            assert!(!unlock_p.exists());
        }
        assert_eq!(fs::read_to_string(&unlock_p).unwrap(), "IdleMaint");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_proc_mounts() {
        let sample = "/dev/block/dm-5 /data f2fs rw,lazytime,noatime 0 0\n\
                      tmpfs /mnt/my\\040dir tmpfs rw 0 0\n";
        let entries = parse_proc_mounts(sample);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].blk_device, "/dev/block/dm-5");
        assert_eq!(entries[0].mount_point, "/data");
        assert_eq!(entries[0].fs_type, "f2fs");
        assert_eq!(entries[1].mount_point, "/mnt/my dir");
    }
}
