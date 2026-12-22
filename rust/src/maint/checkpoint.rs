// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust Userdata Checkpoint (`Checkpoint`) state machine for Android 17 `vold`.
//!
//! Mirrors `system/vold/Checkpoint.cpp`:
//! - Manages `/metadata/vold/checkpoint` retry counter & A/B slot suffix state.
//! - Implements `cp_supports_checkpoint`, `cp_supports_block_checkpoint`,
//!   `cp_supports_file_checkpoint`, `cp_start_checkpoint`, `cp_commit_changes`,
//!   `cp_prepare_checkpoint`, `cp_restore_checkpoint`, `cp_restore_checkpoint_part`,
//!   `cp_mark_boot_attempt`, `cp_needs_rollback`, `cp_needs_checkpoint`,
//!   `cp_is_checkpointing`, `cp_abort_changes`, `cp_reset_checkpoint`,
//!   `cp_cancel_checkpoint`, and `cp_register_checkpoint_listener`.
//! - Exposes Linux F2FS atomic/checkpoint ioctls (`F2FS_IOC_START_ATOMIC_WRITE`,
//!   `F2FS_IOC_COMMIT_ATOMIC_WRITE`, `F2FS_IOC_ABORT_ATOMIC_WRITE`, `F2FS_IOC_SHUTDOWN`).
//! - Implements full two-pass `dm-bow` validate-then-restore with relocation table,
//!   used-sector collision detection, `WOB\0` partial-restore persistence, and
//!   roll-forward on validation failure.
//! - Calls `vold_sys_shim` for `BootControlClient`, `fs_mgr_find_bow_device`, and
//!   `fstab_default` lookups, and dispatches `CheckpointCryptoHook` after commit.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::checkpoint_core::{
    abort_retry_count, build_f2fs_commit_options, compute_bow_entry_checksum,
    format_start_checkpoint_content, needs_rollback, next_retry_count, parse_retry_count,
    validate_bow_entry_size, validate_bow_sector_struct, BowLogEntry, BowLogSectorHeader,
    BowSysfsState, CheckpointMode, CheckpointStateMachine, CommitDecision, BOW_MAGIC,
    BOW_PARTIAL_RESTORE_MAGIC, BOW_SECTOR_SIZE, BOW_SYSFS_FREE_SUFFIX, BOW_SYSFS_STATE_SUFFIX,
};
use crate::checkpoint_sec::checkpoint_bytes_to_sectors;

use super::idle_maint::{FsTrimRange, FITRIM};
use super::{
    get_bool_property, get_checkpoint_crypto_hook, get_property, get_u64_property,
    read_file_to_string, read_proc_mounts, set_property, to_cstring, write_regular_file,
    write_sysfs_string, CheckpointListener, MaintError, MaintResult,
};

// ============================================================================
// Constants & Linux / Android Syscall FFI
// ============================================================================

/// Persistent checkpoint metadata file (`kMetadataCPFile`).
pub const METADATA_CP_FILE: &str = "/metadata/vold/checkpoint";

const PROP_DONT_COMMIT: &str = "persist.vold.dont_commit_checkpoint";
const PROP_WARM_RESET: &str = "ota.warm_reset";
const PROP_COMMITTED: &str = "vold.checkpoint_committed";
const PROP_ENABLE_CP_LATENCY_MS: &str = "vold.udc.enable_checkpoint.latency.ms";
const PROP_MSLEEPTIME: &str = "ro.sys.cp_msleeptime";
const PROP_MIN_FREE_BYTES: &str = "ro.sys.cp_min_free_bytes";
const PROP_COMMIT_ON_FULL: &str = "ro.sys.cp_commit_on_full";

const DEFAULT_MSLEEPTIME: u64 = 1000; // 1 s
const MAX_MSLEEPTIME: u64 = 3_600_000; // 1 h
const DEFAULT_MIN_FREE_BYTES: u64 = 100 * (1 << 20); // 100 MiB
const DEFAULT_COMMIT_ON_FULL: bool = true;

const EINVAL: i32 = 22;
const ENOTSUP: i32 = 95;
const EAGAIN: i32 = 11;
const EINTR: i32 = 4;

const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0x80000;
const MS_REMOUNT: c_ulong = 0x20;
const ANDROID_RB_RESTART2: c_int = 0xDEAD_0003u32 as c_int;

// Linux F2FS ioctls (`<linux/f2fs.h>`)
/// `F2FS_IOC_START_ATOMIC_WRITE` (`_IO(0xf5, 1)`).
pub const F2FS_IOC_START_ATOMIC_WRITE: c_ulong = 0x0000_F501;
/// `F2FS_IOC_COMMIT_ATOMIC_WRITE` (`_IO(0xf5, 2)`).
pub const F2FS_IOC_COMMIT_ATOMIC_WRITE: c_ulong = 0x0000_F502;
/// `F2FS_IOC_ABORT_ATOMIC_WRITE` (`_IO(0xf5, 5)`).
pub const F2FS_IOC_ABORT_ATOMIC_WRITE: c_ulong = 0x0000_F505;
/// `F2FS_IOC_SHUTDOWN` (`_IOR(0xf5, 11, __u32)`).
pub const F2FS_IOC_SHUTDOWN: c_ulong = 0x8004_F50B;

/// `F2FS_IOC_SHUTDOWN` mode flags.
pub const F2FS_GOING_DOWN_FULLSYNC: u32 = 0x0;
pub const F2FS_GOING_DOWN_METASYNC: u32 = 0x1;
pub const F2FS_GOING_DOWN_NOSYNC: u32 = 0x2;
pub const F2FS_GOING_DOWN_METAFLUSH: u32 = 0x3;
pub const F2FS_GOING_DOWN_NEED_FSCK: u32 = 0x4;

/// POSIX `struct statvfs` layout for 64-bit Linux (AArch64 & x86_64).
#[repr(C)]
#[derive(Default)]
struct StatVfs {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_favail: u64,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
    __f_spare: [c_int; 6],
}

extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn fsync(fd: c_int) -> c_int;
    fn mount(
        source: *const c_char,
        target: *const c_char,
        filesystemtype: *const c_char,
        mountflags: c_ulong,
        data: *const c_void,
    ) -> c_int;
    fn statvfs(path: *const c_char, buf: *mut StatVfs) -> c_int;
}

#[cfg(not(test))]
extern "C" {
    /// Checks `BootControlClient::IsSlotMarkedSuccessful(GetCurrentSlot())`.
    /// Returns `1` if successful, `0` if NOT marked successful, `-1` if HAL unavailable/invalid.
    fn vold_shim_bootctl_is_slot_successful() -> i32;

    /// Fetches `BootControlClient::GetSuffix(GetCurrentSlot())` into `out_buf`.
    /// Returns byte length written (`>= 0`) or `-errno` if unavailable.
    fn vold_shim_bootctl_get_current_slot_suffix(out_buf: *mut u8, out_cap: usize) -> i32;

    /// Calls `BootControlClient::MarkBootSuccessful()`.
    /// Returns `0` on success, `1` if HAL unavailable, or `-1` on HAL failure (writing `err_buf`).
    fn vold_shim_bootctl_mark_boot_successful(err_buf: *mut u8, err_cap: usize) -> i32;

    /// Wraps `fs_mgr_find_bow_device(block_device)`. Returns byte length (`>= 0`) or `-errno`.
    fn vold_shim_fs_mgr_find_bow_device(
        blk_device: *const c_char,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> i32;

    /// Returns `true` if any `fstab_default` entry has `checkpoint_blk`.
    fn vold_shim_fstab_has_checkpoint_blk() -> bool;

    /// Returns `true` if any `fstab_default` entry has `checkpoint_fs`.
    fn vold_shim_fstab_has_checkpoint_fs() -> bool;

    /// Looks up `GetEntryForMountPoint(&fstab_default, mount_point, fs_type_or_null)`.
    /// Writes `out_flags` (`entry.flags`) and `out_mode` (`CHECKPOINT_MODE_*`).
    fn vold_shim_fstab_get_checkpoint_entry(
        mount_point: *const c_char,
        fs_type: *const c_char,
        out_flags: *mut u64,
        out_mode: *mut i32,
    ) -> bool;

    /// Calls `android_reboot(cmd, flags, arg)`.
    fn vold_shim_android_reboot(cmd: c_int, flags: c_int, arg: *const c_char) -> c_int;
}

// ============================================================================
// F2FS Checkpoint / Atomic Write Ioctl Wrappers
// ============================================================================

/// Issues `F2FS_IOC_START_ATOMIC_WRITE` on an open F2FS file descriptor.
pub fn f2fs_start_atomic_write(fd: c_int) -> MaintResult<()> {
    let rc = unsafe { ioctl(fd, F2FS_IOC_START_ATOMIC_WRITE) };
    if rc != 0 {
        return Err(MaintError::last_errno_msg("F2FS_IOC_START_ATOMIC_WRITE failed"));
    }
    Ok(())
}

/// Issues `F2FS_IOC_COMMIT_ATOMIC_WRITE` on an open F2FS file descriptor.
pub fn f2fs_commit_atomic_write(fd: c_int) -> MaintResult<()> {
    let rc = unsafe { ioctl(fd, F2FS_IOC_COMMIT_ATOMIC_WRITE) };
    if rc != 0 {
        return Err(MaintError::last_errno_msg("F2FS_IOC_COMMIT_ATOMIC_WRITE failed"));
    }
    Ok(())
}

/// Issues `F2FS_IOC_ABORT_ATOMIC_WRITE` on an open F2FS file descriptor.
pub fn f2fs_abort_atomic_write(fd: c_int) -> MaintResult<()> {
    let rc = unsafe { ioctl(fd, F2FS_IOC_ABORT_ATOMIC_WRITE) };
    if rc != 0 {
        return Err(MaintError::last_errno_msg("F2FS_IOC_ABORT_ATOMIC_WRITE failed"));
    }
    Ok(())
}

/// Issues `F2FS_IOC_SHUTDOWN` with `mode` (`F2FS_GOING_DOWN_*`) on an open F2FS fd.
pub fn f2fs_shutdown(fd: c_int, mode: u32) -> MaintResult<()> {
    let mut flag = mode;
    let rc = unsafe { ioctl(fd, F2FS_IOC_SHUTDOWN, &mut flag as *mut u32) };
    if rc != 0 {
        return Err(MaintError::last_errno_msg("F2FS_IOC_SHUTDOWN failed"));
    }
    Ok(())
}

// ============================================================================
// Shim Wrappers (with clean test stubs)
// ============================================================================

fn bootctl_is_slot_successful() -> Option<bool> {
    #[cfg(test)]
    {
        None
    }
    #[cfg(not(test))]
    {
        match unsafe { vold_shim_bootctl_is_slot_successful() } {
            1 => Some(true),
            0 => Some(false),
            _ => None,
        }
    }
}

fn bootctl_current_slot_suffix() -> Option<String> {
    #[cfg(test)]
    {
        None
    }
    #[cfg(not(test))]
    {
        let mut buf = [0u8; 64];
        let n = unsafe { vold_shim_bootctl_get_current_slot_suffix(buf.as_mut_ptr(), buf.len()) };
        if n <= 0 {
            return None;
        }
        let len = (n as usize).min(buf.len());
        let s = String::from_utf8_lossy(&buf[..len]).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }
}

fn bootctl_mark_boot_successful() -> MaintResult<bool> {
    #[cfg(test)]
    {
        Ok(false)
    }
    #[cfg(not(test))]
    {
        let mut err_buf = [0u8; 256];
        let rc = unsafe {
            vold_shim_bootctl_mark_boot_successful(err_buf.as_mut_ptr(), err_buf.len())
        };
        match rc {
            0 => Ok(true),
            1 => Ok(false), // BootControl HAL unavailable
            _ => {
                let end = err_buf.iter().position(|&b| b == 0).unwrap_or(err_buf.len());
                let msg = String::from_utf8_lossy(&err_buf[..end]).into_owned();
                Err(MaintError::service(
                    EINVAL,
                    format!("Error marking booted successfully: {}", msg),
                ))
            }
        }
    }
}

fn find_bow_device(blk_device: &str) -> Option<String> {
    #[cfg(test)]
    {
        let _ = blk_device;
        None
    }
    #[cfg(not(test))]
    {
        let c_blk = to_cstring(blk_device).ok()?;
        let mut buf = [0u8; 256];
        let n = unsafe {
            vold_shim_fs_mgr_find_bow_device(c_blk.as_ptr(), buf.as_mut_ptr(), buf.len())
        };
        if n <= 0 {
            return None;
        }
        let len = (n as usize).min(buf.len());
        let s = String::from_utf8_lossy(&buf[..len]).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }
}

fn set_bow_state(blk_device: &str, state: BowSysfsState) -> bool {
    let Some(bow_dev) = find_bow_device(blk_device) else {
        return false;
    };
    let state_path = format!("{}{}", bow_dev, BOW_SYSFS_STATE_SUFFIX);
    write_sysfs_string(Path::new(&state_path), state.as_sysfs_str()).is_ok()
}

fn fstab_get_checkpoint_entry(mount_point: &str, fs_type: Option<&str>) -> Option<(u64, CheckpointMode)> {
    #[cfg(test)]
    {
        let _ = (mount_point, fs_type);
        None
    }
    #[cfg(not(test))]
    {
        let c_mnt = to_cstring(mount_point).ok()?;
        let c_fs = match fs_type {
            Some(ft) => Some(to_cstring(ft).ok()?),
            None => None,
        };
        let fs_ptr = c_fs.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        let mut flags = 0u64;
        let mut mode_i32 = 0i32;
        let found = unsafe {
            vold_shim_fstab_get_checkpoint_entry(
                c_mnt.as_ptr(),
                fs_ptr,
                &mut flags,
                &mut mode_i32,
            )
        };
        if !found {
            return None;
        }
        let mode = CheckpointMode::from_i32(mode_i32).unwrap_or(CheckpointMode::None);
        Some((flags, mode))
    }
}

// ============================================================================
// Global Checkpoint State & Listener Registry
// ============================================================================

struct CheckpointGlobals {
    state: Mutex<CheckpointStateMachine>,
    listeners: Mutex<Vec<Arc<dyn CheckpointListener>>>,
}

static CHECKPOINT_GLOBALS: OnceLock<CheckpointGlobals> = OnceLock::new();

#[inline]
fn cp_globals() -> &'static CheckpointGlobals {
    CHECKPOINT_GLOBALS.get_or_init(|| CheckpointGlobals {
        state: Mutex::new(CheckpointStateMachine::new()),
        listeners: Mutex::new(Vec::new()),
    })
}

fn notify_checkpoint_listeners() {
    let taken = {
        let mut guard = cp_globals()
            .listeners
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut *guard)
    };
    for listener in taken {
        let _ = listener.on_checkpointing_complete();
    }
}

fn do_checkpoint_committed_work() {
    if let Some(hook) = get_checkpoint_crypto_hook() {
        hook.with_crypt_lock(&mut || {
            hook.deferred_commit_keystore_keys();
            hook.deferred_fixate_ce_keys();
        });
    }
}

/// Evaluates `NeedsCheckpoint()` while holding `state` lock.
fn eval_needs_checkpoint_locked(sm: &mut CheckpointStateMachine) -> bool {
    if sm.needs_checkpoint_was_called() {
        return sm.is_checkpointing();
    }

    let slot_successful = bootctl_is_slot_successful();
    let metadata_bytes = fs::read(METADATA_CP_FILE).ok();
    let needs = sm.evaluate_needs_checkpoint(slot_successful, metadata_bytes.as_deref());
    if !needs {
        notify_checkpoint_listeners();
    }
    needs
}

// ============================================================================
// Public Checkpoint Lifecycle API (Mirroring Checkpoint.h / Checkpoint.cpp)
// ============================================================================

/// Returns `true` if any `fstab_default` entry supports block or file checkpointing.
pub fn cp_supports_checkpoint() -> MaintResult<bool> {
    #[cfg(test)]
    {
        Ok(false)
    }
    #[cfg(not(test))]
    {
        Ok(unsafe { vold_shim_fstab_has_checkpoint_blk() || vold_shim_fstab_has_checkpoint_fs() })
    }
}

/// Returns `true` if any `fstab_default` entry supports block (`dm-bow`) checkpointing.
pub fn cp_supports_block_checkpoint() -> MaintResult<bool> {
    #[cfg(test)]
    {
        Ok(false)
    }
    #[cfg(not(test))]
    {
        Ok(unsafe { vold_shim_fstab_has_checkpoint_blk() })
    }
}

/// Returns `true` if any `fstab_default` entry supports file (`checkpoint=fs`) checkpointing.
pub fn cp_supports_file_checkpoint() -> MaintResult<bool> {
    #[cfg(test)]
    {
        Ok(false)
    }
    #[cfg(not(test))]
    {
        Ok(unsafe { vold_shim_fstab_has_checkpoint_fs() })
    }
}

/// Starts a userdata checkpoint by writing `/metadata/vold/checkpoint`.
pub fn cp_start_checkpoint(retry: i32) -> MaintResult<()> {
    if !cp_supports_checkpoint()? {
        return Err(MaintError::service(ENOTSUP, "Checkpoints not supported"));
    }
    if retry < -1 {
        return Err(MaintError::service(
            EINVAL,
            "Retry count must be more than -1",
        ));
    }

    let suffix = if retry == -1 {
        bootctl_current_slot_suffix()
    } else {
        None
    };

    let content = format_start_checkpoint_content(retry, suffix.as_deref())
        .ok_or_else(|| MaintError::service(EINVAL, "Invalid checkpoint retry count"))?;

    write_regular_file(Path::new(METADATA_CP_FILE), &content)
        .map_err(|_| MaintError::last_errno_msg("Failed to write checkpoint file"))?;
    Ok(())
}

/// Evaluates whether a checkpoint is active for this boot (idempotent after first call).
pub fn cp_needs_checkpoint() -> bool {
    let mut sm = cp_globals()
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    eval_needs_checkpoint_locked(&mut sm)
}

/// Returns whether checkpointing is currently active (errors if `cp_needs_checkpoint`
/// has not yet been called).
pub fn cp_is_checkpointing() -> MaintResult<bool> {
    let sm = cp_globals()
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !sm.needs_checkpoint_was_called() {
        return Err(MaintError::service(
            EINVAL,
            "needsCheckpoint must be called before isCheckpointing.",
        ));
    }
    Ok(sm.is_checkpointing())
}

/// Evaluates whether the device must roll back on boot (`"0"` or matching `"-1 <slot>"`).
pub fn cp_needs_rollback() -> bool {
    let Ok(bytes) = fs::read(METADATA_CP_FILE) else {
        return false;
    };
    let suffix = bootctl_current_slot_suffix();
    needs_rollback(&bytes, suffix.as_deref())
}

/// Decrements the positive retry counter in `/metadata/vold/checkpoint` on boot attempt.
pub fn cp_mark_boot_attempt() -> MaintResult<()> {
    cp_mark_boot_attempt_at(Path::new(METADATA_CP_FILE))
}

/// Testable helper for `cp_mark_boot_attempt` operating on an explicit metadata file path.
pub fn cp_mark_boot_attempt_at(meta_path: &Path) -> MaintResult<()> {
    if !meta_path.exists() {
        return Ok(());
    }
    let bytes = fs::read(meta_path)
        .map_err(|_| MaintError::last_errno_msg("Failed to read checkpoint file"))?;
    let retry = parse_retry_count(&bytes)
        .ok_or_else(|| MaintError::service(EINVAL, "Could not parse retry count"))?;
    if retry > 0 {
        let next = next_retry_count(retry);
        write_regular_file(meta_path, &next.to_string())
            .map_err(|_| MaintError::last_errno_msg("Could not write checkpoint file"))?;
    }
    Ok(())
}

fn abort_metadata_file_at(meta_path: &Path) {
    if !meta_path.exists() {
        return;
    }
    let Ok(bytes) = fs::read(meta_path) else {
        return;
    };
    let Some(retry) = parse_retry_count(&bytes) else {
        return;
    };
    if retry > 0 {
        let next = abort_retry_count(retry);
        let _ = write_regular_file(meta_path, &next.to_string());
    }
}

/// Aborts checkpoint changes and triggers an immediate Android reboot.
pub fn cp_abort_changes(message: &str, retry: bool) {
    if !cp_needs_checkpoint() {
        return;
    }
    if !retry {
        abort_metadata_file_at(Path::new(METADATA_CP_FILE));
    }
    #[cfg(not(test))]
    {
        if let Ok(c_msg) = to_cstring(message) {
            unsafe {
                let _ = vold_shim_android_reboot(ANDROID_RB_RESTART2, 0, c_msg.as_ptr());
            }
        }
    }
    #[cfg(test)]
    {
        let _ = message;
    }
}

/// Commits active checkpoint changes:
/// 1. Marks A/B boot slot successful via `BootControlClient` and clears `ota.warm_reset`.
/// 2. Remounts F2FS `checkpoint=fs` filesystems with `,discard,checkpoint=enable` and
///    records `vold.udc.enable_checkpoint.latency.ms`.
/// 3. Transitions `dm-bow` `checkpoint=block` devices to state `"2"` (`Committed`).
/// 4. Sets `vold.checkpoint_committed = "1"`, removes `/metadata/vold/checkpoint`,
///    notifies listeners, and spawns `DoCheckpointCommittedWork` on a detached thread.
pub fn cp_commit_changes() -> MaintResult<()> {
    let mut sm = cp_globals()
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let dont_commit = get_property(PROP_DONT_COMMIT, "0") == "1";
    if dont_commit {
        return Ok(());
    }

    if bootctl_mark_boot_successful()? {
        let _ = set_property(PROP_WARM_RESET, "0");
    }

    match sm.begin_commit(false) {
        CommitDecision::SkippedByProperty | CommitDecision::NoOpNotActive => return Ok(()),
        CommitDecision::ErrorNotInitialized => {
            return Err(MaintError::service(
                EINVAL,
                "needsCheckpoint and/or prepareCheckpoint must be called before commitChanges.",
            ));
        }
        CommitDecision::Proceed => {}
    }

    let mounts = read_proc_mounts()
        .map_err(|_| MaintError::service(EINVAL, "Failed to get /proc/mounts"))?;

    for mnt in &mounts {
        let Some((fstab_flags, mode)) =
            fstab_get_checkpoint_entry(&mnt.mount_point, Some(&mnt.fs_type))
        else {
            continue;
        };

        match mode {
            CheckpointMode::File => {
                if mnt.fs_type == "f2fs" {
                    let options = build_f2fs_commit_options(&mnt.fs_options);
                    let c_blk = to_cstring(&mnt.blk_device)?;
                    let c_mnt = to_cstring(&mnt.mount_point)?;
                    let c_none = to_cstring("none")?;
                    let c_opts = to_cstring(&options)?;

                    let start = Instant::now();
                    let rc = unsafe {
                        mount(
                            c_blk.as_ptr(),
                            c_mnt.as_ptr(),
                            c_none.as_ptr(),
                            MS_REMOUNT | (fstab_flags as c_ulong),
                            c_opts.as_ptr() as *const c_void,
                        )
                    };
                    if rc != 0 {
                        return Err(MaintError::service(EINVAL, "Failed to remount"));
                    }
                    let latency_ms = start.elapsed().as_millis().min(i64::MAX as u128) as i64;
                    let _ = set_property(PROP_ENABLE_CP_LATENCY_MS, &latency_ms.to_string());
                }
            }
            CheckpointMode::Block => {
                if sm.is_bow() && !set_bow_state(&mnt.blk_device, BowSysfsState::Committed) {
                    return Err(MaintError::service(EINVAL, "Failed to set bow state"));
                }
            }
            CheckpointMode::None => {}
        }
    }

    let _ = set_property(PROP_COMMITTED, "1");
    sm.finish_commit();

    if Path::new(METADATA_CP_FILE).exists() {
        fs::remove_file(METADATA_CP_FILE)
            .map_err(|e| MaintError::service(e.raw_os_error().unwrap_or(EINVAL), e.to_string()))?;
    }

    notify_checkpoint_listeners();

    let _ = thread::Builder::new()
        .name(String::from("vold-cp-commit"))
        .spawn(do_checkpoint_committed_work);

    Ok(())
}

/// Background checkpoint space monitor mirroring `Checkpoint.cpp::cp_healthDaemon`.
fn cp_health_daemon(mount_point: String, blk_device: String, is_fs_cp: bool) {
    let sleep_ms = get_u64_property(PROP_MSLEEPTIME, DEFAULT_MSLEEPTIME, MAX_MSLEEPTIME);
    let min_free_bytes =
        get_u64_property(PROP_MIN_FREE_BYTES, DEFAULT_MIN_FREE_BYTES, u64::MAX);
    let commit_on_full = get_bool_property(PROP_COMMIT_ON_FULL, DEFAULT_COMMIT_ON_FULL);
    let sleep_dur = Duration::from_millis(sleep_ms.max(1));

    loop {
        {
            let sm = cp_globals()
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !(sm.needs_checkpoint_was_called() && sm.is_checkpointing()) {
                break;
            }
        }

        let mut free_bytes: u64 = 0;
        if is_fs_cp {
            if let Ok(c_mnt) = to_cstring(&mount_point) {
                let mut data = StatVfs::default();
                if unsafe { statvfs(c_mnt.as_ptr(), &mut data as *mut StatVfs) } == 0 {
                    free_bytes = data.f_bavail.saturating_mul(data.f_frsize as u64);
                }
            }
        } else if let Some(bow_dev) = find_bow_device(&blk_device) {
            let free_path = format!("{}{}", bow_dev, BOW_SYSFS_FREE_SUFFIX);
            if let Ok(content) = read_file_to_string(Path::new(&free_path)) {
                free_bytes = content.trim().parse::<u64>().unwrap_or(0);
            }
        }

        if free_bytes < min_free_bytes {
            if commit_on_full {
                let _ = cp_commit_changes();
            } else {
                cp_abort_changes("checkpoint,low_space", false);
            }
            break;
        }

        thread::sleep(sleep_dur);
    }
}

/// Prepares active checkpointing on boot: trims `dm-bow` block devices, sets
/// `bow/state = "1"`, and launches `cp_health_daemon` threads.
pub fn cp_prepare_checkpoint() -> MaintResult<()> {
    let mut sm = cp_globals()
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !eval_needs_checkpoint_locked(&mut sm) {
        return Ok(());
    }

    let mounts = read_proc_mounts()
        .map_err(|_| MaintError::service(EINVAL, "Failed to get /proc/mounts"))?;

    for mnt in mounts {
        let Some((_flags, mode)) = fstab_get_checkpoint_entry(&mnt.mount_point, None) else {
            continue;
        };

        if mode == CheckpointMode::Block {
            let Ok(c_mnt) = to_cstring(&mnt.mount_point) else {
                sm.disable_bow();
                continue;
            };
            let fd = loop {
                let f = unsafe { open(c_mnt.as_ptr(), O_RDONLY | O_CLOEXEC) };
                if f >= 0 {
                    break f;
                }
                if MaintError::last_errno().raw_errno() == EINTR {
                    continue;
                }
                break -1;
            };
            if fd < 0 {
                sm.disable_bow();
                continue;
            }

            let mut range = FsTrimRange {
                start: 0,
                len: u64::MAX,
                minlen: 0,
            };
            let rc = unsafe { ioctl(fd, FITRIM, &mut range as *mut FsTrimRange as *mut c_void) };
            unsafe {
                close(fd);
            }
            if rc != 0 {
                sm.disable_bow();
                continue;
            }

            if !set_bow_state(&mnt.blk_device, BowSysfsState::Checkpointing) {
                sm.disable_bow();
            }
        }

        if mode == CheckpointMode::Block || mode == CheckpointMode::File {
            let mnt_pnt = mnt.mount_point;
            let blk_dev = mnt.blk_device;
            let is_fs_cp = mode == CheckpointMode::File;
            let _ = thread::Builder::new()
                .name(String::from("vold-cp-health"))
                .spawn(move || cp_health_daemon(mnt_pnt, blk_dev, is_fs_cp));
        }
    }

    Ok(())
}

/// Resets checkpoint state for testing (errors if a checkpoint is currently active).
pub fn cp_reset_checkpoint() -> MaintResult<()> {
    let mut sm = cp_globals()
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !sm.reset() {
        return Err(MaintError::service(
            EINVAL,
            "Can't reset checkpoint while a checkpoint is in progress.",
        ));
    }
    Ok(())
}

/// Cancels checkpointing and notifies all registered listeners.
pub fn cp_cancel_checkpoint() {
    let mut sm = cp_globals()
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    sm.cancel();
    drop(sm);
    notify_checkpoint_listeners();
}

/// Registers a listener to be notified once checkpointing completes.
/// Returns `false` immediately if checkpointing already completed or was not needed.
pub fn cp_register_checkpoint_listener(listener: Arc<dyn CheckpointListener>) -> bool {
    let sm = cp_globals()
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if sm.needs_checkpoint_was_called() && !sm.is_checkpointing() {
        return false;
    }
    let mut listeners = cp_globals()
        .listeners
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    listeners.push(listener);
    true
}

// ============================================================================
// `dm-bow` Block-Level Checkpoint Restore Engine
// ============================================================================

/// Relocation map: for any sector `s`, find largest key `k <= s`; logical sector `s`
/// currently resides at physical sector `relocations[k] + (s - k)`.
type Relocations = BTreeMap<u64, u64>;

/// Interval map of sectors already copied from during restore (value `true` = used).
type UsedSectors = BTreeMap<u64, bool>;

fn relocate(relocations: &mut Relocations, dest: u64, source: u64, count: u64) {
    if count == 0 {
        return;
    }
    let Some(source_end) = source.checked_add(count) else {
        return;
    };
    let Some(dest_end_key) = dest.checked_add(count) else {
        return;
    };

    let Some((&s_key, &s_val)) = relocations.range(..=source).next_back() else {
        return;
    };

    let mut slice = BTreeMap::new();
    slice.insert(dest, source - s_key + s_val);

    for (&k, &v) in relocations.range((source + 1)..source_end) {
        slice.insert(dest + (k - source), v);
    }

    if let Some((&de_key, &de_val)) = relocations.range(..=dest_end_key).next_back() {
        relocations.insert(dest_end_key, dest_end_key - de_key + de_val);
    }

    let to_remove: Vec<u64> = relocations.range(dest..dest_end_key).map(|(&k, _)| k).collect();
    for k in to_remove {
        relocations.remove(&k);
    }

    for (k, v) in slice {
        relocations.insert(k, v);
    }
}

fn check_collision(used_sectors: &UsedSectors, start: u64, end: u64) -> bool {
    if let Some((_, &is_used)) = used_sectors.range(..=start).next_back() {
        if is_used {
            return true;
        }
    }
    if let Some((&next_key, _)) = used_sectors.range((start + 1)..).next() {
        if next_key < end {
            return true;
        }
    }
    false
}

fn mark_used(used_sectors: &mut UsedSectors, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let prev_used = used_sectors
        .range(..start)
        .next_back()
        .map(|(_, &v)| v)
        .unwrap_or(false);
    let after_used = used_sectors
        .range(..=end)
        .next_back()
        .map(|(_, &v)| v)
        .unwrap_or(false);

    let keys_inside: Vec<u64> = used_sectors.range(start..=end).map(|(&k, _)| k).collect();
    for k in keys_inside {
        used_sectors.remove(&k);
    }

    if !prev_used {
        used_sectors.insert(start, true);
    }
    if !after_used {
        used_sectors.insert(end, false);
    }
}

fn relocated_read(
    file: &mut fs::File,
    relocations: &Relocations,
    validating: bool,
    mut sector: u64,
    size: u32,
    block_size: u32,
) -> Option<Vec<u8>> {
    let sec_size = BOW_SECTOR_SIZE as u64;
    if !validating {
        let mut buf = vec![0u8; size as usize];
        let offset = sector.checked_mul(sec_size)?;
        file.seek(SeekFrom::Start(offset)).ok()?;
        file.read_exact(&mut buf).ok()?;
        return Some(buf);
    }

    if block_size == 0 || (block_size as u64) % sec_size != 0 {
        return None;
    }
    let bs = block_size as usize;
    let sectors_per_block = (block_size as u64) / sec_size;
    let mut buf = vec![0u8; size as usize];
    let mut i = 0usize;
    while i < size as usize {
        let (&rel_key, &rel_val) = relocations.range(..=sector).next_back()?;
        let phys_sector = sector.checked_sub(rel_key)?.checked_add(rel_val)?;
        let offset = phys_sector.checked_mul(sec_size)?;
        file.seek(SeekFrom::Start(offset)).ok()?;
        let end = (i + bs).min(buf.len());
        file.read_exact(&mut buf[i..end]).ok()?;
        i += bs;
        sector = sector.checked_add(sectors_per_block)?;
    }
    Some(buf)
}

fn restore_sector(
    file: &mut fs::File,
    used_sectors: &mut UsedSectors,
    ls_buffer: &mut [u8],
    ls: &mut BowLogSectorHeader,
    entry_index: u32,
    le: &BowLogEntry,
    buffer: &mut [u8],
) -> MaintResult<()> {
    let sec_size = BOW_SECTOR_SIZE as u64;
    let le_source = { le.source };
    let le_dest = { le.dest };
    let le_size = { le.size };
    let count = checkpoint_bytes_to_sectors(le_size);

    if check_collision(used_sectors, le_source, le_source.saturating_add(count)) {
        unsafe {
            fsync(file.as_raw_fd());
        }
        ls.count = entry_index + 1;
        ls.magic = BOW_PARTIAL_RESTORE_MAGIC;
        unsafe {
            std::ptr::write_unaligned(ls_buffer.as_mut_ptr() as *mut BowLogSectorHeader, *ls);
        }
        file.seek(SeekFrom::Start(0))?;
        let bs = { ls.block_size } as usize;
        file.write_all(&ls_buffer[..bs.min(ls_buffer.len())])?;
        unsafe {
            fsync(file.as_raw_fd());
        }
        used_sectors.clear();
        used_sectors.insert(0, false);
    }

    mark_used(used_sectors, le_dest, le_dest.saturating_add(count));

    if entry_index == 0 && { ls.sequence } != 0 && buffer.len() >= size_of::<BowLogSectorHeader>() {
        let mut next_hdr =
            unsafe { std::ptr::read_unaligned(buffer.as_ptr() as *const BowLogSectorHeader) };
        if { next_hdr.magic } == BOW_MAGIC {
            next_hdr.magic = BOW_PARTIAL_RESTORE_MAGIC;
            unsafe {
                std::ptr::write_unaligned(
                    buffer.as_mut_ptr() as *mut BowLogSectorHeader,
                    next_hdr,
                );
            }
        }
    }

    let offset = le_source
        .checked_mul(sec_size)
        .ok_or_else(|| MaintError::service(EINVAL, "sector offset overflow"))?;
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(&buffer[..(le_size as usize).min(buffer.len())])?;

    if entry_index == 0 {
        unsafe {
            fsync(file.as_raw_fd());
        }
    }
    Ok(())
}

/// Validates and restores a `dm-bow` block checkpoint on `block_device`.
///
/// When `restore_limit > 0`, stops after restoring `restore_limit` entries and
/// returns `Err(EAGAIN)` (used for partial-restore crash-recovery testing).
///
/// Mirrors `Checkpoint.cpp::cp_restoreCheckpoint(blockDevice, restore_limit)`.
pub fn cp_restore_checkpoint(block_device: &str, restore_limit: i32) -> MaintResult<()> {
    let mut validating = true;
    let mut restore_count: i32 = 0;

    loop {
        let mut relocations: Relocations = BTreeMap::new();
        relocations.insert(0, 0);
        let mut status: MaintResult<()> = Ok(());

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(block_device)
            .map_err(|_| MaintError::last_errno_msg(format!("Cannot open {}", block_device)))?;

        let mut orig_hdr_bytes = [0u8; size_of::<BowLogSectorHeader>()];
        file.read_exact(&mut orig_hdr_bytes)
            .map_err(|_| MaintError::service(EINVAL, "Cannot read sector"))?;
        let original_ls = unsafe {
            std::ptr::read_unaligned(orig_hdr_bytes.as_ptr() as *const BowLogSectorHeader)
        };

        let orig_magic = { original_ls.magic };
        let orig_block_size = { original_ls.block_size };
        let orig_sequence = { original_ls.sequence };
        let orig_sector0 = { original_ls.sector0 };

        if orig_magic == BOW_PARTIAL_RESTORE_MAGIC {
            validating = false;
        } else if orig_magic != BOW_MAGIC {
            return Err(MaintError::service(EINVAL, "No magic"));
        }

        if (orig_block_size as usize) < size_of::<BowLogSectorHeader>() {
            return Err(MaintError::service(EINVAL, "Block size is invalid"));
        }

        let mut seq_opt = Some(orig_sequence);
        while let Some(sequence) = seq_opt {
            if status.is_err() {
                break;
            }

            let Some(mut ls_buffer) = relocated_read(
                &mut file,
                &relocations,
                validating,
                0,
                orig_block_size,
                orig_block_size,
            ) else {
                status = Err(MaintError::service(EINVAL, "Failed to read log sector"));
                break;
            };
            if ls_buffer.len() != orig_block_size as usize {
                status = Err(MaintError::service(EINVAL, "Failed to read log sector"));
                break;
            }

            let mut ls = unsafe {
                std::ptr::read_unaligned(ls_buffer.as_ptr() as *const BowLogSectorHeader)
            };

            if !validate_bow_sector_struct(&ls, orig_block_size, sequence, validating) {
                status = Err(MaintError::service(EINVAL, "Invalid log sector header"));
                break;
            }

            let mut used_sectors: UsedSectors = BTreeMap::new();
            used_sectors.insert(0, false);

            let ls_header_size = { ls.header_size } as usize;
            let ls_block_size = { ls.block_size };
            let ls_count = { ls.count };

            for idx in (0..ls_count).rev() {
                let entry_off = ls_header_size + (idx as usize) * size_of::<BowLogEntry>();
                if entry_off + size_of::<BowLogEntry>() > ls_buffer.len() {
                    status = Err(MaintError::service(EINVAL, "Log entry out of bounds"));
                    break;
                }
                let le = unsafe {
                    std::ptr::read_unaligned(
                        ls_buffer.as_ptr().add(entry_off) as *const BowLogEntry
                    )
                };
                let le_size = { le.size };
                let le_dest = { le.dest };
                let le_source = { le.source };
                let le_checksum = { le.checksum };

                if !validate_bow_entry_size(le_size, ls_block_size) {
                    status = Err(MaintError::service(EINVAL, "log entry is invalid"));
                    break;
                }

                let Some(mut buffer) = relocated_read(
                    &mut file,
                    &relocations,
                    validating,
                    le_dest,
                    le_size,
                    ls_block_size,
                ) else {
                    status = Err(MaintError::service(EINVAL, "Failed to read sector"));
                    break;
                };
                if buffer.len() != le_size as usize {
                    status = Err(MaintError::service(EINVAL, "Failed to read sector"));
                    break;
                }

                let computed = compute_bow_entry_checksum(le_source, ls_block_size, &buffer)
                    .ok_or_else(|| MaintError::service(EINVAL, "Checksum calculation failed"));
                match computed {
                    Ok(csum) => {
                        if le_checksum != 0 && csum != le_checksum {
                            status = Err(MaintError::service(EINVAL, "Checksums don't match"));
                            break;
                        }
                    }
                    Err(e) => {
                        status = Err(e);
                        break;
                    }
                }

                if validating {
                    let count = checkpoint_bytes_to_sectors(le_size);
                    relocate(&mut relocations, le_source, le_dest, count);
                } else {
                    if let Err(e) = restore_sector(
                        &mut file,
                        &mut used_sectors,
                        &mut ls_buffer,
                        &mut ls,
                        idx,
                        &le,
                        &mut buffer,
                    ) {
                        status = Err(e);
                        break;
                    }
                    restore_count += 1;
                    if restore_limit > 0 && restore_count >= restore_limit {
                        status = Err(MaintError::service(EAGAIN, "Hit the test limit"));
                        break;
                    }
                }
            }

            seq_opt = sequence.checked_sub(1);
        }

        if let Err(err) = status {
            if !validating {
                return Err(err);
            }
            // Validation failed: attempt to roll forward by copying original_ls.sector0 -> sector 0
            let Some(buffer) = relocated_read(
                &mut file,
                &relocations,
                false,
                orig_sector0,
                orig_block_size,
                orig_block_size,
            ) else {
                return Err(MaintError::service(
                    EINVAL,
                    "Failed to read original sector",
                ));
            };
            file.seek(SeekFrom::Start(0))
                .map_err(|_| MaintError::service(EINVAL, "Failed to seek to sector 0"))?;
            file.write_all(&buffer)
                .map_err(|_| MaintError::service(EINVAL, "Failed to write original sector"))?;
            return Ok(());
        }

        if !validating {
            break;
        }
        validating = false;
    }

    Ok(())
}

/// Restores up to `restore_limit` entries of a `dm-bow` checkpoint (partial restore).
#[inline]
pub fn cp_restore_checkpoint_part(block_device: &str, restore_limit: i32) -> MaintResult<()> {
    cp_restore_checkpoint(block_device, restore_limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_core::BOW_HEADER_VERSION_1_0;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CP_TEST_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn test_mark_boot_attempt_and_abort_metadata() {
        let id = CP_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("vold_maint_cp_{}_{}", std::process::id(), id));
        write_regular_file(&p, "3").unwrap();

        cp_mark_boot_attempt_at(&p).unwrap();
        assert_eq!(fs::read_to_string(&p).unwrap(), "2");

        abort_metadata_file_at(&p);
        assert_eq!(fs::read_to_string(&p).unwrap(), "0");

        let _ = fs::remove_file(&p);
    }

    #[test]
    fn test_bow_relocation_and_collision() {
        let mut rel = Relocations::new();
        rel.insert(0, 0);
        // Copy sectors [10..14) to [2..6)
        relocate(&mut rel, 2, 10, 4);
        let (&k, &v) = rel.range(..=3).next_back().unwrap();
        assert_eq!(3 - k + v, 11);

        let mut used = UsedSectors::new();
        used.insert(0, false);
        assert!(!check_collision(&used, 10, 14));
        mark_used(&mut used, 10, 14);
        assert!(check_collision(&used, 12, 16));
        assert!(!check_collision(&used, 14, 18));
    }

    #[test]
    fn test_dm_bow_full_restore_single_log_sector() {
        let id = CP_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dev_path =
            std::env::temp_dir().join(format!("vold_maint_bow_{}_{}.img", std::process::id(), id));
        let block_size: u32 = 4096;
        let sectors_per_block = (block_size / BOW_SECTOR_SIZE) as u64; // 8

        // Create a 4-block image:
        // block 0 (sector 0): log sector 0
        // block 1 (sector 8): current (dirty) data
        // block 2 (sector 16): backup of original block 1
        // block 3 (sector 24): backup of original sector 0
        let mut img = vec![0u8; (block_size * 4) as usize];

        let orig_block1 = vec![0x5Au8; block_size as usize];
        let orig_block0 = vec![0x3Cu8; block_size as usize];
        img[(block_size * 1) as usize..(block_size * 2) as usize].fill(0xEE); // overwritten
        img[(block_size * 2) as usize..(block_size * 3) as usize].copy_from_slice(&orig_block1);
        img[(block_size * 3) as usize..(block_size * 4) as usize].copy_from_slice(&orig_block0);

        let csum0 = compute_bow_entry_checksum(0, block_size, &orig_block0).unwrap();
        let csum1 =
            compute_bow_entry_checksum(sectors_per_block, block_size, &orig_block1).unwrap();

        let hdr = BowLogSectorHeader {
            magic: BOW_MAGIC,
            header_version: BOW_HEADER_VERSION_1_0,
            header_size: size_of::<BowLogSectorHeader>() as u16,
            block_size,
            count: 2,
            sequence: 0,
            sector0: sectors_per_block * 3,
        };
        let e0 = BowLogEntry {
            source: 0,
            dest: sectors_per_block * 3,
            size: block_size,
            checksum: csum0,
        };
        let e1 = BowLogEntry {
            source: sectors_per_block,
            dest: sectors_per_block * 2,
            size: block_size,
            checksum: csum1,
        };

        unsafe {
            std::ptr::write_unaligned(img.as_mut_ptr() as *mut BowLogSectorHeader, hdr);
            let base = img.as_mut_ptr().add(size_of::<BowLogSectorHeader>());
            std::ptr::write_unaligned(base as *mut BowLogEntry, e0);
            std::ptr::write_unaligned(
                base.add(size_of::<BowLogEntry>()) as *mut BowLogEntry,
                e1,
            );
        }

        fs::write(&dev_path, &img).unwrap();

        cp_restore_checkpoint(dev_path.to_str().unwrap(), 0).unwrap();

        let restored = fs::read(&dev_path).unwrap();
        assert_eq!(&restored[0..block_size as usize], orig_block0.as_slice());
        assert_eq!(
            &restored[block_size as usize..(block_size * 2) as usize],
            orig_block1.as_slice()
        );

        let _ = fs::remove_file(&dev_path);
    }
}
