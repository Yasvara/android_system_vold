#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

//! Yasvara OS 17 — `vold` / `vdc` Daemon Core Rust Module (`vold_daemon_rs`)
//!
//! Target: Poco F7 (`onyx` / SM8735 / Cortex-A720 ARMv9.2, `+lse`).
//! Zero external crates: pure Rust `std` + raw `extern "C"` libc signatures.
//!
//! Components:
//! 1. Iterative coldboot `uevent` trigger walker (replaces recursive `do_coldboot` in `main.cpp`).
//! 2. `vdc` CLI argument & `--wait` timeout parser (`vdc.cpp`).
//! 3. `VerityFecReporter` lock-free LSE atomic error counter, rate threshold checker, and
//!    partition classifier (`VerityFecReporter.cpp`).
//! 4. `VoldUtil` UFS host controller sysfs path validator & resolver helper (`VoldUtil.cpp`).

use core::ffi::{c_char, c_int, c_void};
use std::ffi::{CStr, CString, OsStr};
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

// ============================================================================
// Raw libc FFI declarations (exact standard POSIX signatures)
// ============================================================================

const O_WRONLY: c_int = 1;
const O_CLOEXEC: c_int = 0o2000000;

const EINTR: i32 = 4;
const EIO: i32 = 5;
const EINVAL: i32 = 22;

extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn close(fd: c_int) -> c_int;
}

// ============================================================================
// 1. Iterative Coldboot Uevent Trigger Walker (main.cpp)
// ============================================================================

/// Maximum directory traversal depth for sysfs coldboot to guarantee bounded memory.
pub const MAX_COLDBOOT_DEPTH: usize = 64;

const UEVENT_ADD_PAYLOAD: &[u8] = b"add\n";

/// Writes `"add\n"` to `<dir>/uevent` using raw `open(..., O_WRONLY | O_CLOEXEC)` + `write` + `close`,
/// matching AOSP `main.cpp::do_coldboot` without creating missing files.
fn write_uevent_add(dir: &Path) -> bool {
    let uevent_path = dir.join("uevent");
    let c_path = match CString::new(uevent_path.as_os_str().as_bytes()) {
        Ok(p) => p,
        Err(_) => return false,
    };

    let fd = unsafe { open(c_path.as_ptr(), O_WRONLY | O_CLOEXEC) };
    if fd < 0 {
        return false;
    }

    let mut written_total: usize = 0;
    while written_total < UEVENT_ADD_PAYLOAD.len() {
        let ptr = unsafe { UEVENT_ADD_PAYLOAD.as_ptr().add(written_total) as *const c_void };
        let remaining = UEVENT_ADD_PAYLOAD.len() - written_total;
        let n = unsafe { write(fd, ptr, remaining) };
        if n > 0 {
            written_total += n as usize;
        } else if n < 0 {
            let err = io::Error::last_os_error().raw_os_error().unwrap_or(EIO);
            if err == EINTR {
                continue;
            }
            break;
        } else {
            break;
        }
    }

    unsafe {
        let _ = close(fd);
    }
    written_total == UEVENT_ADD_PAYLOAD.len()
}

/// Iteratively walks `root` (e.g. `/sys/block`) and writes `"add\n"` to every `uevent` file.
///
/// Mirrors AOSP `do_coldboot` semantics without C call-stack recursion:
/// - Skips hidden entries starting with `'.'`.
/// - At `level == 0`, follows both directories and symlinks to directories (e.g. `/sys/block/sda`).
/// - At `level > 0`, descends strictly into real directories (`file_type.is_dir()`), never
///   following nested symlinks.
///
/// Returns `Ok(triggered_count)` or `Err(errno)` if `root` itself cannot be opened.
pub fn coldboot_trigger_iterative(root: &Path) -> Result<i32, i32> {
    let root_entries = fs::read_dir(root).map_err(|e| e.raw_os_error().unwrap_or(EIO))?;

    let mut triggered: i32 = 0;
    if write_uevent_add(root) {
        triggered = triggered.saturating_add(1);
    }

    let mut stack: Vec<(PathBuf, usize)> = Vec::with_capacity(64);
    for entry_res in root_entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(_) => continue,
        };
        if entry.file_name().as_bytes().first() == Some(&b'.') {
            continue;
        }
        let ft = match entry.file_type() {
            Ok(ft) => ft,
            Err(_) => continue,
        };
        if ft.is_dir() || ft.is_symlink() {
            stack.push((entry.path(), 1));
        }
    }

    while let Some((dir_path, level)) = stack.pop() {
        let entries = match fs::read_dir(&dir_path) {
            Ok(rd) => rd,
            Err(_) => continue,
        };

        if write_uevent_add(&dir_path) {
            triggered = triggered.saturating_add(1);
        }

        if level >= MAX_COLDBOOT_DEPTH {
            continue;
        }

        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(_) => continue,
            };
            if entry.file_name().as_bytes().first() == Some(&b'.') {
                continue;
            }
            let ft = match entry.file_type() {
                Ok(ft) => ft,
                Err(_) => continue,
            };
            // For level > 0, strictly require a real directory (no symlink traversal).
            if ft.is_dir() {
                stack.push((entry.path(), level + 1));
            }
        }
    }

    Ok(triggered)
}

// ============================================================================
// 2. vdc CLI Argument & --wait Timeout Parser (vdc.cpp)
// ============================================================================

/// Default wait timeout matching `vdc.cpp::getServiceAggressive()` (5000 * 10ms = 50s).
pub const VDC_DEFAULT_WAIT_TIMEOUT_MS: u64 = 50_000;

/// Upper bound on parsed `--wait=<timeout>` values (10 minutes).
pub const VDC_MAX_WAIT_TIMEOUT_MS: u64 = 600_000;

/// Polling interval used when waiting for `vold` Binder service.
pub const VDC_POLL_INTERVAL_MS: u64 = 10;

/// Maximum byte length accepted for a single CLI flag over FFI.
const MAX_VDC_FLAG_LEN: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VdcWaitConfig {
    pub enabled: bool,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdcSubsystem {
    Cryptfs,
    Volume,
    Checkpoint,
    Keymaster,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VdcParsedCli<'a> {
    pub wait: VdcWaitConfig,
    pub subsystem: VdcSubsystem,
    pub subcommand: &'a str,
    pub args: &'a [&'a str],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdcParseError {
    TooFewArgs,
    InvalidWaitFlag,
    UnknownSubsystem,
    UnknownSubcommand,
    InvalidArity,
}

/// Parses `--wait` or `--wait=<N>[ms|s]` into a timeout in milliseconds.
/// Returns `None` if `arg` is not a valid wait flag.
pub fn parse_wait_flag_bytes(arg: &[u8]) -> Option<u64> {
    if arg == b"--wait" {
        return Some(VDC_DEFAULT_WAIT_TIMEOUT_MS);
    }

    let rest = arg.strip_prefix(b"--wait=")?;
    if rest.is_empty() {
        return None;
    }

    let (digits, multiplier): (&[u8], u64) = if let Some(d) = rest.strip_suffix(b"ms") {
        (d, 1)
    } else if let Some(d) = rest.strip_suffix(b"s") {
        (d, 1_000)
    } else {
        (rest, 1)
    };

    if digits.is_empty() || !digits.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }

    let mut value: u64 = 0;
    for &b in digits {
        value = value.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }

    let timeout_ms = value.checked_mul(multiplier)?;
    if timeout_ms > VDC_MAX_WAIT_TIMEOUT_MS {
        return None;
    }
    Some(timeout_ms)
}

/// Returns `true` if `arg` is a valid `--wait` or `--wait=<timeout>` flag.
#[inline]
pub fn is_valid_wait_flag(arg: &[u8]) -> bool {
    parse_wait_flag_bytes(arg).is_some()
}

/// Parses `vdc` CLI arguments (excluding `argv[0]`), handling optional `--wait` and validating
/// subsystem/subcommand arity per `vdc.cpp`.
pub fn parse_vdc_cli<'a>(raw_args: &'a [&'a str]) -> Result<VdcParsedCli<'a>, VdcParseError> {
    let mut wait = VdcWaitConfig {
        enabled: false,
        timeout_ms: VDC_DEFAULT_WAIT_TIMEOUT_MS,
    };

    let mut idx = 0;
    if let Some(&first) = raw_args.first() {
        if first == "--wait" || first.starts_with("--wait=") {
            match parse_wait_flag_bytes(first.as_bytes()) {
                Some(ms) => {
                    wait.enabled = true;
                    wait.timeout_ms = ms;
                    idx = 1;
                }
                None => return Err(VdcParseError::InvalidWaitFlag),
            }
        }
    }

    let rem = &raw_args[idx..];
    if rem.len() < 2 {
        return Err(VdcParseError::TooFewArgs);
    }

    let subsystem = match rem[0] {
        "cryptfs" => VdcSubsystem::Cryptfs,
        "volume" => VdcSubsystem::Volume,
        "checkpoint" => VdcSubsystem::Checkpoint,
        "keymaster" => VdcSubsystem::Keymaster,
        _ => return Err(VdcParseError::UnknownSubsystem),
    };

    let subcommand = rem[1];
    let total = rem.len();

    let arity_ok = match (subsystem, subcommand) {
        (VdcSubsystem::Cryptfs, "enablefilecrypto" | "init_user0" | "bindkeys") => total >= 2,
        (VdcSubsystem::Cryptfs, "mountFstab") => total == 6,
        (VdcSubsystem::Cryptfs, "encryptFstab") => total == 10,

        (VdcSubsystem::Volume, "abort_fuse" | "shutdown" | "reset" | "getStorageSize") => {
            total >= 2
        }
        (VdcSubsystem::Volume, "controlAliasingSpace") => total == 4,
        (VdcSubsystem::Volume, "getAliasingState") => total == 3,

        (
            VdcSubsystem::Checkpoint,
            "supportsCheckpoint"
            | "supportsBlockCheckpoint"
            | "supportsFileCheckpoint"
            | "needsCheckpoint"
            | "needsRollback"
            | "commitChanges"
            | "prepareCheckpoint"
            | "markBootAttempt",
        ) => total == 2,
        (VdcSubsystem::Checkpoint, "startCheckpoint" | "restoreCheckpoint") => total == 3,
        (VdcSubsystem::Checkpoint, "restoreCheckpointPart" | "abortChanges") => total == 4,
        (VdcSubsystem::Checkpoint, "resetCheckpoint") => total >= 2,

        (VdcSubsystem::Keymaster, "earlyBootEnded") => total >= 2,

        _ => return Err(VdcParseError::UnknownSubcommand),
    };

    if !arity_ok {
        return Err(VdcParseError::InvalidArity);
    }

    Ok(VdcParsedCli {
        wait,
        subsystem,
        subcommand,
        args: &rem[2..],
    })
}

// ============================================================================
// 3. VerityFecReporter Atomic LSE Error Counter & Rate Threshold Checker
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum VerityPartition {
    Other = 0,
    System = 1,
    Vendor = 2,
    Product = 3,
    SystemExt = 4,
    SystemDlkm = 5,
    VendorDlkm = 6,
}

/// Maps a dm-verity device or partition name (stripping `-verity` and `_a`/`_b` slot suffixes)
/// to its `VerityPartition` enum, mirroring `VerityFecReporter.cpp::getPartitionEnum`.
pub fn classify_verity_partition(raw_name: &str) -> VerityPartition {
    let base = raw_name.strip_suffix("-verity").unwrap_or(raw_name);
    let base = base
        .strip_suffix("_a")
        .or_else(|| base.strip_suffix("_b"))
        .unwrap_or(base);

    match base {
        "system" => VerityPartition::System,
        "vendor" => VerityPartition::Vendor,
        "product" => VerityPartition::Product,
        "system_ext" => VerityPartition::SystemExt,
        "system_dlkm" => VerityPartition::SystemDlkm,
        "vendor_dlkm" => VerityPartition::VendorDlkm,
        _ => VerityPartition::Other,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FecHealthStatus {
    Healthy,
    ElevatedCorrections,
    CriticalUncorrected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FecThresholdConfig {
    /// Maximum tolerated FEC-corrected blocks per second before warning.
    pub max_corrected_per_sec: u64,
    /// Maximum tolerated uncorrected blocks before critical status.
    pub max_uncorrected_total: u64,
    /// Maximum tolerated uncorrected ratio in parts-per-million (ppm) of total errors.
    pub max_uncorrected_ratio_ppm: u64,
}

impl Default for FecThresholdConfig {
    fn default() -> Self {
        Self {
            max_corrected_per_sec: 100,
            max_uncorrected_total: 1,
            max_uncorrected_ratio_ppm: 1_000, // 0.1%
        }
    }
}

/// Lock-free atomic dm-verity FEC error counter (uses ARMv8.1+/ARMv9.2 LSE atomics).
pub struct FecErrorCounter {
    corrected: AtomicU64,
    uncorrected: AtomicU64,
}

impl FecErrorCounter {
    pub const fn new() -> Self {
        Self {
            corrected: AtomicU64::new(0),
            uncorrected: AtomicU64::new(0),
        }
    }

    #[inline]
    fn saturating_add_atomic(atom: &AtomicU64, delta: u64) -> u64 {
        if delta == 0 {
            return atom.load(Ordering::Acquire);
        }
        let mut current = atom.load(Ordering::Relaxed);
        loop {
            let next = current.saturating_add(delta);
            match atom.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return next,
                Err(actual) => current = actual,
            }
        }
    }

    /// Atomically adds `corrected` and `uncorrected` counts (saturating) and returns the
    /// updated cumulative `uncorrected` total.
    #[inline]
    pub fn record(&self, corrected: u64, uncorrected: u64) -> u64 {
        let _ = Self::saturating_add_atomic(&self.corrected, corrected);
        Self::saturating_add_atomic(&self.uncorrected, uncorrected)
    }

    /// Returns `(total_corrected, total_uncorrected)`.
    #[inline]
    pub fn totals(&self) -> (u64, u64) {
        (
            self.corrected.load(Ordering::Acquire),
            self.uncorrected.load(Ordering::Acquire),
        )
    }

    /// Resets both counters to zero.
    pub fn reset(&self) {
        self.corrected.store(0, Ordering::Release);
        self.uncorrected.store(0, Ordering::Release);
    }

    /// Evaluates FEC error health against rate and uncorrected thresholds over `elapsed_secs`.
    pub fn check_threshold(&self, elapsed_secs: u64, cfg: &FecThresholdConfig) -> FecHealthStatus {
        let (corrected, uncorrected) = self.totals();

        if uncorrected >= cfg.max_uncorrected_total && cfg.max_uncorrected_total > 0 {
            return FecHealthStatus::CriticalUncorrected;
        }

        let total = corrected.saturating_add(uncorrected);
        if total > 0 && uncorrected > 0 {
            let ratio_ppm = ((uncorrected as u128).saturating_mul(1_000_000) / (total as u128)) as u64;
            if ratio_ppm >= cfg.max_uncorrected_ratio_ppm {
                return FecHealthStatus::CriticalUncorrected;
            }
        }

        let window = elapsed_secs.max(1);
        let corrected_per_sec = corrected / window;
        if corrected_per_sec > cfg.max_corrected_per_sec {
            return FecHealthStatus::ElevatedCorrections;
        }

        FecHealthStatus::Healthy
    }
}

static GLOBAL_FEC_COUNTER: FecErrorCounter = FecErrorCounter::new();

// ============================================================================
// 4. VoldUtil UFS Sysfs Controller Path Validator & Resolver Helper
// ============================================================================

const MAX_SYSFS_PATH_LEN: usize = 4096;

/// Validates a UFS host controller sysfs path string.
///
/// Enforces:
/// - Non-empty, `<= 4096` bytes, valid UTF-8, no NUL or ASCII control characters.
/// - Safe sysfs character set (`[A-Za-z0-9._:/@-]`).
/// - No `..` path traversal components.
/// - Anchored under a valid Linux sysfs root (`/sys/devices/`, `/sys/bus/platform/devices/`,
///   `/sys/class/ufs/`, or `/sys/class/block/`).
/// - Contains a recognized UFS controller/sysfs marker (`ufs`, `ufshc`, `ufshcd`, `uic_link_state`).
pub fn validate_ufs_sysfs_path_bytes(path: &[u8]) -> bool {
    if path.is_empty() || path.len() > MAX_SYSFS_PATH_LEN {
        return false;
    }

    for &b in path {
        let allowed = b.is_ascii_alphanumeric()
            || matches!(b, b'/' | b'.' | b'_' | b'-' | b':' | b'@');
        if !allowed {
            return false;
        }
    }

    let path_str = match core::str::from_utf8(path) {
        Ok(s) => s,
        Err(_) => return false,
    };

    const ALLOWED_PREFIXES: [&str; 4] = [
        "/sys/devices/",
        "/sys/bus/platform/devices/",
        "/sys/class/ufs/",
        "/sys/class/block/",
    ];

    let remainder = match ALLOWED_PREFIXES
        .iter()
        .find_map(|prefix| path_str.strip_prefix(prefix))
    {
        Some(r) if !r.is_empty() => r,
        _ => return false,
    };

    // Reject path traversal ("..") and empty segments if the remainder has no real component.
    let mut has_component = false;
    let mut has_ufs_marker = false;
    for seg in remainder.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg == ".." || seg == "." {
            return false;
        }
        has_component = true;
        if contains_ascii_case_insensitive(seg.as_bytes(), b"ufs")
            || seg == "uic_link_state"
        {
            has_ufs_marker = true;
        }
    }

    has_component && has_ufs_marker
}

#[inline]
fn contains_ascii_case_insensitive(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return false;
    }
    haystack
        .windows(needle_lower.len())
        .any(|w| w.iter().zip(needle_lower).all(|(a, b)| a.to_ascii_lowercase() == *b))
}

/// Resolves the UFS host controller sysfs directory from a block device basename (e.g. `"sda34"`
/// or `"sda"`) under `sys_root` (typically `/sys`), mirroring `VoldUtil.cpp::GetUfsHostControllerSysfsPathOnce`.
///
/// Walks `<sys_root>/class/block/<dev>/../device/../../..` (partition) or
/// `<sys_root>/class/block/<dev>/device/../../..` (whole disk), canonicalizes the result,
/// and verifies that `uic_link_state` exists.
pub fn resolve_ufs_controller_sysfs_path(
    block_dev_basename: &str,
    sys_root: &Path,
) -> Option<PathBuf> {
    if block_dev_basename.is_empty()
        || block_dev_basename == "."
        || block_dev_basename == ".."
        || block_dev_basename.contains('/')
        || block_dev_basename.contains('\0')
    {
        return None;
    }

    let base = sys_root.join("class").join("block").join(block_dev_basename);
    let candidate = if base.join("..").join("device").exists() {
        base.join("..").join("device").join("..").join("..").join("..")
    } else if base.join("device").exists() {
        base.join("device").join("..").join("..").join("..")
    } else {
        return None;
    };

    let canonical = fs::canonicalize(&candidate).ok()?;
    if !canonical.join("uic_link_state").exists() {
        return None;
    }

    Some(canonical)
}

// ============================================================================
// C FFI Exports (Panic-safe across FFI boundary)
// ============================================================================

/// Iteratively triggers coldboot `uevent` writes (`"add\n"`) under `root_cstr`.
///
/// Returns count of triggered `uevent` files (`>= 0`) on success, or `-errno` on failure.
#[no_mangle]
pub extern "C" fn yasvara_vold_coldboot_trigger(root_cstr: *const u8) -> i32 {
    if root_cstr.is_null() {
        return -EINVAL;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let cstr = unsafe { CStr::from_ptr(root_cstr as *const c_char) };
        let bytes = cstr.to_bytes();
        if bytes.is_empty() {
            return -EINVAL;
        }
        let path = Path::new(OsStr::from_bytes(bytes));
        match coldboot_trigger_iterative(path) {
            Ok(count) => count,
            Err(errno) => -errno.abs().max(1),
        }
    })) {
        Ok(res) => res,
        Err(_) => -EINVAL,
    }
}

/// Validates whether `arg[..len]` is a recognized `vdc` `--wait` / `--wait=<timeout>` flag.
#[no_mangle]
pub extern "C" fn yasvara_vold_vdc_parse_wait_flag(arg: *const u8, len: usize) -> bool {
    if arg.is_null() || len == 0 || len > MAX_VDC_FLAG_LEN {
        return false;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let bytes = unsafe { slice::from_raw_parts(arg, len) };
        is_valid_wait_flag(bytes)
    })) {
        Ok(res) => res,
        Err(_) => false,
    }
}

/// Atomically records dm-verity FEC `corrected` and `uncorrected` block counts.
///
/// Returns the updated cumulative `uncorrected` count.
#[no_mangle]
pub extern "C" fn yasvara_vold_fec_record_errors(corrected: u64, uncorrected: u64) -> u64 {
    match catch_unwind(AssertUnwindSafe(|| {
        GLOBAL_FEC_COUNTER.record(corrected, uncorrected)
    })) {
        Ok(res) => res,
        Err(_) => 0,
    }
}

/// Writes cumulative dm-verity FEC error totals into non-null output pointers.
#[no_mangle]
pub extern "C" fn yasvara_vold_fec_get_totals(out_corrected: *mut u64, out_uncorrected: *mut u64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let (corrected, uncorrected) = GLOBAL_FEC_COUNTER.totals();
        if !out_corrected.is_null() {
            unsafe {
                *out_corrected = corrected;
            }
        }
        if !out_uncorrected.is_null() {
            unsafe {
                *out_uncorrected = uncorrected;
            }
        }
    }));
}

/// Validates whether `path[..len]` is a safe, well-formed UFS host controller sysfs path.
#[no_mangle]
pub extern "C" fn yasvara_vold_validate_ufs_sysfs_path(path: *const u8, len: usize) -> bool {
    if path.is_null() || len == 0 || len > MAX_SYSFS_PATH_LEN {
        return false;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let bytes = unsafe { slice::from_raw_parts(path, len) };
        validate_ufs_sysfs_path_bytes(bytes)
    })) {
        Ok(res) => res,
        Err(_) => false,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::AtomicU64;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "yasvara_vold_test_{}_{}_{}_{}",
            prefix,
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_coldboot_synthetic_tree_nested_and_symlinks() {
        let base = make_temp_dir("coldboot");
        let sys_block = base.join("sys_block");
        let dev_target = base.join("devices_sda");
        let nested_part = dev_target.join("sda34");
        let deep_sub = nested_part.join("queue").join("iosched");
        let hidden_dir = sys_block.join(".hidden");
        let escaped_dir = base.join("escaped_dir");

        fs::create_dir_all(&sys_block).unwrap();
        fs::create_dir_all(&deep_sub).unwrap();
        fs::create_dir_all(&hidden_dir).unwrap();
        fs::create_dir_all(&escaped_dir).unwrap();

        // Create empty uevent files that should be triggered:
        // 1. root uevent
        // 2. top-level symlink target (devices_sda/uevent)
        // 3. nested partition (devices_sda/sda34/uevent)
        // 4. deep subdir (devices_sda/sda34/queue/iosched/uevent)
        let uevent_root = sys_block.join("uevent");
        let uevent_sda = dev_target.join("uevent");
        let uevent_part = nested_part.join("uevent");
        let uevent_deep = deep_sub.join("uevent");
        // Files that must NOT be triggered:
        let uevent_hidden = hidden_dir.join("uevent");
        let uevent_escaped = escaped_dir.join("uevent");

        for f in [
            &uevent_root,
            &uevent_sda,
            &uevent_part,
            &uevent_deep,
            &uevent_hidden,
            &uevent_escaped,
        ] {
            fs::write(f, b"").unwrap();
        }

        // Level-0 symlink (must be followed, like /sys/block/sda -> ../devices/.../sda)
        symlink(&dev_target, sys_block.join("sda")).unwrap();
        // Level > 0 symlink (must NOT be followed, preventing loops & escapes)
        symlink(&escaped_dir, nested_part.join("device_link")).unwrap();

        let root_cstr = CString::new(sys_block.as_os_str().as_bytes()).unwrap();
        let count = yasvara_vold_coldboot_trigger(root_cstr.as_ptr() as *const u8);
        assert_eq!(count, 4, "expected 4 triggered uevent files");

        for f in [&uevent_root, &uevent_sda, &uevent_part, &uevent_deep] {
            let content = fs::read(f).unwrap();
            assert_eq!(content, b"add\n", "missing add\\n in {:?}", f);
        }
        assert_eq!(fs::read(&uevent_hidden).unwrap(), b"");
        assert_eq!(fs::read(&uevent_escaped).unwrap(), b"");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_coldboot_error_handling() {
        assert_eq!(yasvara_vold_coldboot_trigger(core::ptr::null()), -EINVAL);

        let empty = b"\0";
        assert_eq!(yasvara_vold_coldboot_trigger(empty.as_ptr()), -EINVAL);

        let missing = CString::new("/tmp/yasvara_nonexistent_coldboot_dir_999999").unwrap();
        let rc = yasvara_vold_coldboot_trigger(missing.as_ptr() as *const u8);
        assert!(rc < 0, "expected negative errno for missing dir, got {}", rc);
    }

    #[test]
    fn test_vdc_wait_flag_ffi_and_parser() {
        let valid_cases: &[(&[u8], u64)] = &[
            (b"--wait", VDC_DEFAULT_WAIT_TIMEOUT_MS),
            (b"--wait=0", 0),
            (b"--wait=5000", 5_000),
            (b"--wait=250ms", 250),
            (b"--wait=30s", 30_000),
            (b"--wait=600s", 600_000),
        ];
        for &(flag, expected_ms) in valid_cases {
            assert!(
                yasvara_vold_vdc_parse_wait_flag(flag.as_ptr(), flag.len()),
                "expected valid: {:?}",
                core::str::from_utf8(flag)
            );
            assert_eq!(parse_wait_flag_bytes(flag), Some(expected_ms));
        }

        let invalid_cases: &[&[u8]] = &[
            b"--waiting",
            b"--wait=",
            b"--wait=abc",
            b"--wait=-5",
            b"--wait=ms",
            b"--wait=601s",
            b"--wait=999999999",
            b"-wait",
            b"cryptfs",
        ];
        for &flag in invalid_cases {
            assert!(
                !yasvara_vold_vdc_parse_wait_flag(flag.as_ptr(), flag.len()),
                "expected invalid: {:?}",
                core::str::from_utf8(flag)
            );
        }

        assert!(!yasvara_vold_vdc_parse_wait_flag(core::ptr::null(), 6));
        assert!(!yasvara_vold_vdc_parse_wait_flag(b"--wait".as_ptr(), 0));
    }

    #[test]
    fn test_vdc_cli_command_parsing() {
        let parsed = parse_vdc_cli(&["--wait=15s", "cryptfs", "enablefilecrypto"]).unwrap();
        assert!(parsed.wait.enabled);
        assert_eq!(parsed.wait.timeout_ms, 15_000);
        assert_eq!(parsed.subsystem, VdcSubsystem::Cryptfs);
        assert_eq!(parsed.subcommand, "enablefilecrypto");
        assert!(parsed.args.is_empty());

        let cp = parse_vdc_cli(&["checkpoint", "startCheckpoint", "3"]).unwrap();
        assert!(!cp.wait.enabled);
        assert_eq!(cp.subsystem, VdcSubsystem::Checkpoint);
        assert_eq!(cp.args, &["3"]);

        assert_eq!(parse_vdc_cli(&["--wait"]), Err(VdcParseError::TooFewArgs));
        assert_eq!(
            parse_vdc_cli(&["--wait=bad", "volume", "reset"]),
            Err(VdcParseError::InvalidWaitFlag)
        );
        assert_eq!(
            parse_vdc_cli(&["unknown", "cmd"]),
            Err(VdcParseError::UnknownSubsystem)
        );
        assert_eq!(
            parse_vdc_cli(&["checkpoint", "startCheckpoint"]),
            Err(VdcParseError::InvalidArity)
        );
    }

    #[test]
    fn test_fec_atomic_counter_and_thresholds() {
        let local = FecErrorCounter::new();
        assert_eq!(local.totals(), (0, 0));
        assert_eq!(local.record(40, 0), 0);
        assert_eq!(local.totals(), (40, 0));

        let cfg = FecThresholdConfig {
            max_corrected_per_sec: 10,
            max_uncorrected_total: 2,
            max_uncorrected_ratio_ppm: 5_000,
        };
        assert_eq!(local.check_threshold(10, &cfg), FecHealthStatus::Healthy);
        // 40 / 1s = 40 > 10 -> ElevatedCorrections
        assert_eq!(
            local.check_threshold(1, &cfg),
            FecHealthStatus::ElevatedCorrections
        );
        // Add 2 uncorrected -> CriticalUncorrected
        assert_eq!(local.record(0, 2), 2);
        assert_eq!(
            local.check_threshold(10, &cfg),
            FecHealthStatus::CriticalUncorrected
        );

        // Saturating arithmetic safety
        local.reset();
        let _ = local.record(u64::MAX - 5, u64::MAX - 1);
        assert_eq!(local.record(100, 100), u64::MAX);
        assert_eq!(local.totals(), (u64::MAX, u64::MAX));
    }

    #[test]
    fn test_fec_ffi_multithreaded_and_null_safety() {
        GLOBAL_FEC_COUNTER.reset();

        let handles: Vec<_> = (0..4)
            .map(|_| {
                thread::spawn(|| {
                    for _ in 0..250 {
                        let _ = yasvara_vold_fec_record_errors(3, 1);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        let mut c: u64 = 0;
        let mut u: u64 = 0;
        yasvara_vold_fec_get_totals(&mut c as *mut u64, &mut u as *mut u64);
        assert_eq!(c, 3_000);
        assert_eq!(u, 1_000);

        // Null pointer safety
        yasvara_vold_fec_get_totals(core::ptr::null_mut(), core::ptr::null_mut());
        yasvara_vold_fec_get_totals(&mut c as *mut u64, core::ptr::null_mut());
        assert_eq!(c, 3_000);
    }

    #[test]
    fn test_verity_partition_classification() {
        assert_eq!(classify_verity_partition("system_a-verity"), VerityPartition::System);
        assert_eq!(classify_verity_partition("vendor_b"), VerityPartition::Vendor);
        assert_eq!(classify_verity_partition("product-verity"), VerityPartition::Product);
        assert_eq!(classify_verity_partition("system_ext_a"), VerityPartition::SystemExt);
        assert_eq!(classify_verity_partition("system_dlkm_b"), VerityPartition::SystemDlkm);
        assert_eq!(classify_verity_partition("vendor_dlkm"), VerityPartition::VendorDlkm);
        assert_eq!(classify_verity_partition("odm_a"), VerityPartition::Other);
    }

    #[test]
    fn test_ufs_sysfs_path_validator_and_resolver() {
        let valid_paths: &[&[u8]] = &[
            b"/sys/devices/platform/soc/1d84000.ufshc",
            b"/sys/devices/platform/00000000.ufs",
            b"/sys/devices/platform/soc/1d84000.ufshc/uic_link_state",
            b"/sys/bus/platform/devices/1d84000.ufshc",
            b"/sys/class/ufs/ufshc0",
        ];
        for &p in valid_paths {
            assert!(
                yasvara_vold_validate_ufs_sysfs_path(p.as_ptr(), p.len()),
                "expected valid UFS sysfs path: {:?}",
                core::str::from_utf8(p)
            );
        }

        let invalid_paths: &[&[u8]] = &[
            b"",
            b"/dev/block/sda",
            b"/etc/passwd",
            b"/sys/devices/platform/soc/1d84000.ufshc/../../etc/passwd",
            b"/sys/devices/platform/soc/1d84000.ufshc/../other",
            b"/sys/devices/platform/soc/1d84000.mmc",
            b"/sys/devices/platform/soc/1d84000.ufshc\0evil",
            b"/sys/devices/platform/soc/1d84000.ufshc\n",
            b"/sys/devices/",
        ];
        for &p in invalid_paths {
            assert!(
                !yasvara_vold_validate_ufs_sysfs_path(p.as_ptr(), p.len()),
                "expected invalid UFS sysfs path: {:?}",
                core::str::from_utf8(p)
            );
        }
        assert!(!yasvara_vold_validate_ufs_sysfs_path(core::ptr::null(), 10));

        // Synthetic sysfs tree resolution test (mirrors VoldUtil.cpp walk)
        let base = make_temp_dir("ufshc");
        let sys_root = base.join("sys");
        let controller = sys_root.join("devices/platform/soc/1d84000.ufshc");
        let scsi_dev = controller.join("host0/target0:0:0/0:0:0:0");
        let block_sda = scsi_dev.join("block/sda");
        let block_sda34 = block_sda.join("sda34");
        let class_block = sys_root.join("class/block");

        fs::create_dir_all(&block_sda34).unwrap();
        fs::create_dir_all(&class_block).unwrap();
        fs::write(controller.join("uic_link_state"), b"1\n").unwrap();
        // Device symlink inside sda pointing to scsi_dev (3 levels below controller)
        symlink(&scsi_dev, block_sda.join("device")).unwrap();
        // /sys/class/block/sda -> .../block/sda and sda34 -> .../block/sda/sda34
        symlink(&block_sda, class_block.join("sda")).unwrap();
        symlink(&block_sda34, class_block.join("sda34")).unwrap();

        let expected = fs::canonicalize(&controller).unwrap();
        assert_eq!(
            resolve_ufs_controller_sysfs_path("sda", &sys_root),
            Some(expected.clone())
        );
        assert_eq!(
            resolve_ufs_controller_sysfs_path("sda34", &sys_root),
            Some(expected)
        );
        assert_eq!(resolve_ufs_controller_sysfs_path("../etc", &sys_root), None);
        assert_eq!(resolve_ufs_controller_sysfs_path("nonexistent", &sys_root), None);

        let _ = fs::remove_dir_all(&base);
    }
}
