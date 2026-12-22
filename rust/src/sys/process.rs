// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Full `/proc` process scanner and signal escalation engine for `vold`.
//!
//! Mirrors `system/vold/Process.cpp` and `Utils.cpp` (`KillProcessesUsingPath`,
//! `KillProcessesWithTmpfsMountPrefix`, `IsFuseDaemon`), reusing zero-allocation
//! `/proc/<pid>/maps` scanning and adding `check_symlink`, `check_file_maps`,
//! `check_file_descriptors`, `kill_processes_with_open_files`, and
//! `SIGINT` -> `SIGTERM` -> `SIGKILL` escalation.

use std::collections::HashSet;
use std::ffi::c_int;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use super::selinux;
use super::{VoldError, VoldResult};

pub const SIGINT: i32 = 2;
pub const SIGKILL: i32 = 9;
pub const SIGTERM: i32 = 15;

const ESRCH: i32 = 3;
const EBUSY: i32 = 16;

const MEDIA_PROVIDER_CTX: &str = "u:r:mediaprovider:";
const MEDIA_PROVIDER_APP_CTX: &str = "u:r:mediaprovider_app:";

/// Mirrors `android::vold::sSleepOnUnmount` (default `true`; can be disabled in tests).
static SLEEP_ON_UNMOUNT: AtomicBool = AtomicBool::new(true);

extern "C" {
    fn kill(pid: c_int, sig: c_int) -> c_int;
}

/// Controls whether unmount/kill escalation sleeps 5 seconds between signals.
#[inline]
pub fn set_sleep_on_unmount(enabled: bool) {
    SLEEP_ON_UNMOUNT.store(enabled, Ordering::Relaxed);
}

/// Returns the current `sSleepOnUnmount` flag.
#[inline]
pub fn sleep_on_unmount_enabled() -> bool {
    SLEEP_ON_UNMOUNT.load(Ordering::Relaxed)
}

#[inline]
fn maybe_sleep_unmount() {
    if sleep_on_unmount_enabled() {
        thread::sleep(Duration::from_secs(5));
    }
}

/// Checks whether `pid` is a MediaProvider FUSE daemon via `lgetfilecon("/proc/<pid>/mounts")`.
pub fn is_fuse_daemon(pid: i32) -> bool {
    let path = format!("/proc/{}/mounts", pid);
    match selinux::lget_file_con(&path) {
        Ok(ctx) => ctx.starts_with(MEDIA_PROVIDER_APP_CTX) || ctx.starts_with(MEDIA_PROVIDER_CTX),
        Err(_) => false,
    }
}

/// Checks if symlink at `path` resolves to a target starting with any prefix in `prefixes`.
pub fn check_symlink(path: &Path, prefixes: &[String]) -> bool {
    if prefixes.is_empty() {
        return false;
    }
    let Ok(target) = fs::read_link(path) else {
        return false;
    };
    let target_str = target.to_string_lossy();
    prefixes.iter().any(|p| !p.is_empty() && target_str.starts_with(p.as_str()))
}

/// Checks `/proc/<pid>/maps` for any memory-mapped file path starting with any prefix in `prefixes`.
pub fn check_file_maps(maps_path: &Path, prefixes: &[String]) -> bool {
    if prefixes.is_empty() {
        return false;
    }
    let Ok(file) = fs::File::open(maps_path) else {
        return false;
    };
    let reader = BufReader::with_capacity(8192, file);
    for line_res in reader.lines() {
        let Ok(line) = line_res else {
            break;
        };
        if let Some(slash_idx) = line.find('/') {
            let mapped = &line[slash_idx..];
            if prefixes
                .iter()
                .any(|p| !p.is_empty() && mapped.starts_with(p.as_str()))
            {
                return true;
            }
        }
    }
    false
}

/// Checks all symlinks inside `/proc/<pid>/fd` against `prefixes`.
pub fn check_file_descriptors(fd_dir: &Path, prefixes: &[String]) -> bool {
    if prefixes.is_empty() {
        return false;
    }
    let Ok(entries) = fs::read_dir(fd_dir) else {
        return false;
    };
    let mut found = false;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_symlink() {
            continue;
        }
        if check_symlink(&entry.path(), prefixes) {
            found = true;
        }
    }
    found
}

/// Sends `signal` to each PID in `pids`, returning the count of surviving/signaled PIDs
/// (decrementing when `kill` returns `ESRCH`, matching `Process.cpp`).
fn send_signal_to_pids(pids: &HashSet<i32>, signal: i32) -> i32 {
    let mut total = pids.len() as i32;
    if signal == 0 {
        return total;
    }
    for &pid in pids {
        let rc = unsafe { kill(pid as c_int, signal as c_int) };
        if rc < 0 {
            let err = VoldError::last_errno();
            if err.raw_errno() == Some(ESRCH) {
                total = total.saturating_sub(1);
            }
        }
    }
    total
}

/// Scans `/proc` for processes with open files, mapped files, `cwd`, `root`, or `exe`
/// referencing any prefix in `prefixes`, and sends `signal` (if `signal != 0`).
///
/// Mirrors `android::vold::KillProcessesWithOpenFiles`.
pub fn kill_processes_with_open_files(
    prefixes: &[String],
    signal: i32,
    kill_fuse_daemon: bool,
) -> VoldResult<i32> {
    let proc_entries = fs::read_dir("/proc").map_err(VoldError::from)?;
    let mut pids: HashSet<i32> = HashSet::new();

    for entry_res in proc_entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Ok(pid) = name_str.parse::<i32>() else {
            continue;
        };

        let proc_dir = entry.path();
        let mut found = false;
        found |= check_file_maps(&proc_dir.join("maps"), prefixes);
        found |= check_symlink(&proc_dir.join("cwd"), prefixes);
        found |= check_symlink(&proc_dir.join("root"), prefixes);
        found |= check_symlink(&proc_dir.join("exe"), prefixes);
        found |= check_file_descriptors(&proc_dir.join("fd"), prefixes);

        if found && (kill_fuse_daemon || !is_fuse_daemon(pid)) {
            pids.insert(pid);
        }
    }

    Ok(send_signal_to_pids(&pids, signal))
}

/// Scans `/proc/<pid>/mounts` for processes with a `tmpfs` mount whose mountpoint starts
/// with `prefix`, and sends `signal` (if `signal != 0`).
///
/// Mirrors `android::vold::KillProcessesWithTmpfsMounts`.
pub fn kill_processes_with_tmpfs_mounts(prefix: &str, signal: i32) -> VoldResult<i32> {
    let proc_entries = fs::read_dir("/proc").map_err(VoldError::from)?;
    let mut pids: HashSet<i32> = HashSet::new();

    for entry_res in proc_entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Ok(pid) = name_str.parse::<i32>() else {
            continue;
        };

        let mounts_path = entry.path().join("mounts");
        let Ok(file) = fs::File::open(mounts_path) else {
            continue;
        };
        let reader = BufReader::with_capacity(4096, file);
        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
            let mut fields = line.split_whitespace();
            let Some(fsname) = fields.next() else {
                continue;
            };
            let Some(mnt_dir) = fields.next() else {
                continue;
            };
            if fsname.starts_with("tmpfs") && mnt_dir.starts_with(prefix) {
                pids.insert(pid);
                break;
            }
        }
    }

    if signal != 0 {
        for &pid in &pids {
            unsafe {
                let _ = kill(pid as c_int, signal as c_int);
            }
        }
    }
    Ok(pids.len() as i32)
}

/// Escalates `SIGINT` -> `SIGTERM` -> `SIGKILL` (excluding FUSE daemon) -> `SIGKILL`
/// (including FUSE daemon) for all processes holding references to `path`.
///
/// Mirrors `android::vold::KillProcessesUsingPath`.
pub fn kill_processes_using_path(path: &str) -> VoldResult<()> {
    let prefixes = [path.to_string()];

    if kill_processes_with_open_files(&prefixes, SIGINT, false)? == 0 {
        return Ok(());
    }
    maybe_sleep_unmount();

    if kill_processes_with_open_files(&prefixes, SIGTERM, false)? == 0 {
        return Ok(());
    }
    maybe_sleep_unmount();

    if kill_processes_with_open_files(&prefixes, SIGKILL, false)? == 0 {
        return Ok(());
    }
    maybe_sleep_unmount();

    if kill_processes_with_open_files(&prefixes, SIGKILL, true)? == 0 {
        return Ok(());
    }
    Err(VoldError::Errno(EBUSY))
}

/// Escalates `SIGINT` -> `SIGTERM` -> `SIGKILL` -> `SIGKILL` for processes with tmpfs mounts
/// matching `prefix`.
///
/// Mirrors `android::vold::KillProcessesWithTmpfsMountPrefix`.
pub fn kill_processes_with_tmpfs_mount_prefix(prefix: &str) -> VoldResult<()> {
    if kill_processes_with_tmpfs_mounts(prefix, SIGINT)? == 0 {
        return Ok(());
    }
    maybe_sleep_unmount();

    if kill_processes_with_tmpfs_mounts(prefix, SIGTERM)? == 0 {
        return Ok(());
    }
    maybe_sleep_unmount();

    if kill_processes_with_tmpfs_mounts(prefix, SIGKILL)? == 0 {
        return Ok(());
    }
    maybe_sleep_unmount();

    if kill_processes_with_tmpfs_mounts(prefix, SIGKILL)? == 0 {
        return Ok(());
    }
    Err(VoldError::Errno(EBUSY))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_file_maps_matches_prefix() {
        let tmp = std::env::temp_dir().join("vold_test_proc_maps.txt");
        fs::write(
            &tmp,
            "7f00000000-7f00001000 r-xp 00000000 08:01 123 /mnt/media_rw/1234/file.bin\n",
        )
        .unwrap();
        assert!(check_file_maps(&tmp, &["/mnt/media_rw/1234".to_string()]));
        assert!(!check_file_maps(&tmp, &["/data/local".to_string()]));
        let _ = fs::remove_file(&tmp);
    }
}
