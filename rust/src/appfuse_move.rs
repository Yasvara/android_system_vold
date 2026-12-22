#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

//! Yasvara OS 17 `vold` AppFuse & MoveStorage utilities.
//!
//! Pure-`std` Rust implementations of:
//! - AppFuse mount point validation, path construction (`/mnt/appfuse/<uid>_<name>`),
//!   and FUSE mount option formatting (`AppFuseUtil.cpp`).
//! - MoveStorage overflow-safe `u128` progress calculation (matching AOSP `MoveStorage.cpp`
//!   10..82% copy range) and overflow-safe free-space preflight checking.
//!
//! All exported `extern "C"` entry points are guaranteed never to unwind across FFI.

use std::fmt;
use std::io::{Cursor, Write};
use std::slice;

/// Root mount directory for AppFuse mounts (`AppFuseUtil.cpp`).
pub const APPFUSE_MOUNT_ROOT: &str = "/mnt/appfuse";

/// Maximum permitted length of an AppFuse mount point name (`kAppFuseMaxMountPointName`).
pub const APPFUSE_MAX_MOUNT_POINT_NAME: usize = 32;

/// Default FUSE rootmode octal value (`S_IFDIR`, `040000`) used by AOSP AppFuse.
pub const APPFUSE_ROOTMODE: &str = "40000";

/// Default SELinux `context` mount option for AppFuse files.
pub const APPFUSE_SELINUX_CONTEXT: &str = "u:object_r:app_fuse_file:s0";

/// Default SELinux `fscontext` mount option for the AppFuse filesystem.
pub const APPFUSE_SELINUX_FSCONTEXT: &str = "u:object_r:app_fusefs:s0";

/// AOSP `MoveStorage.cpp` status codes (kept in sync with `PackageManager`).
pub const MOVE_SUCCEEDED: i32 = -100;
pub const MOVE_FAILED_INTERNAL_ERROR: i32 = -6;

/// AOSP `MoveStorage.cpp` progress milestones (10..82% pre-online move window).
pub const MOVE_PROGRESS_RM_TARGET_START: i32 = 10;
pub const MOVE_PROGRESS_RM_TARGET_END: i32 = 20;
pub const MOVE_PROGRESS_COPY_START: i32 = 20;
pub const MOVE_PROGRESS_COPY_END: i32 = 80;
/// Magic progress value watched by `MountService` / `StorageManagerService` to confirm copy completion.
pub const MOVE_PROGRESS_COPY_DONE: i32 = 82;
pub const MOVE_PROGRESS_CLEANUP_START: i32 = 85;
pub const MOVE_PROGRESS_CLEANUP_END: i32 = 100;

/// Errors returned by Rust-side AppFuse helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppFuseError {
    /// Mount point name is empty, exceeds [`APPFUSE_MAX_MOUNT_POINT_NAME`], or contains unsafe bytes.
    InvalidName,
    /// FUSE device file descriptor is negative.
    InvalidFd,
    /// Provided output buffer is null or too small to hold the NUL-terminated string.
    BufferTooSmall,
}

impl fmt::Display for AppFuseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppFuseError::InvalidName => f.write_str("invalid AppFuse mount point name"),
            AppFuseError::InvalidFd => f.write_str("invalid AppFuse device file descriptor"),
            AppFuseError::BufferTooSmall => f.write_str("output buffer too small"),
        }
    }
}

/// Validates raw bytes of an AppFuse mount point name.
///
/// Rules:
/// - Non-empty and at most [`APPFUSE_MAX_MOUNT_POINT_NAME`] (32) bytes.
/// - Strictly ASCII-safe: only ASCII alphanumeric (`A-Z`, `a-z`, `0-9`), `_`, `-`, or `.`.
///   This rejects `/`, `\`, NUL, control characters, whitespace, and non-ASCII bytes.
/// - Must not equal `.` and must not contain `..` (prevents path traversal).
#[inline]
pub fn validate_appfuse_name_bytes(name: &[u8]) -> bool {
    if name.is_empty() || name.len() > APPFUSE_MAX_MOUNT_POINT_NAME {
        return false;
    }
    if name == b"." {
        return false;
    }

    let mut prev_dot = false;
    for &b in name {
        let allowed = b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.';
        if !allowed {
            return false;
        }
        if b == b'.' {
            if prev_dot {
                return false;
            }
            prev_dot = true;
        } else {
            prev_dot = false;
        }
    }
    true
}

/// Validates a UTF-8 string as an AppFuse mount point name.
#[inline]
pub fn validate_appfuse_name(name: &str) -> bool {
    validate_appfuse_name_bytes(name.as_bytes())
}

/// Builds the canonical AppFuse mount path: `/mnt/appfuse/<uid>_<name>`.
pub fn build_appfuse_mount_path(uid: u32, name: &str) -> Result<String, AppFuseError> {
    if !validate_appfuse_name(name) {
        return Err(AppFuseError::InvalidName);
    }
    let mut path = String::with_capacity(APPFUSE_MOUNT_ROOT.len() + 1 + 10 + 1 + name.len());
    let _ = fmt::Write::write_fmt(&mut path, format_args!("{}/{}_{}", APPFUSE_MOUNT_ROOT, uid, name));
    Ok(path)
}

/// Builds the AppFuse mount path for an integer `mount_id` (matching `AppFuseUtil.cpp`).
pub fn build_appfuse_mount_path_for_id(uid: u32, mount_id: i32) -> Result<String, AppFuseError> {
    if mount_id < 0 {
        return Err(AppFuseError::InvalidName);
    }
    let mut buf = [0u8; 16];
    let mut cursor = Cursor::new(&mut buf[..]);
    if write!(cursor, "{}", mount_id).is_err() {
        return Err(AppFuseError::InvalidName);
    }
    let len = cursor.position() as usize;
    let name = match std::str::from_utf8(&buf[..len]) {
        Ok(s) => s,
        Err(_) => return Err(AppFuseError::InvalidName),
    };
    build_appfuse_mount_path(uid, name)
}

/// Builds the full path to a file inside an AppFuse mount: `/mnt/appfuse/<uid>_<name>/<file_id>`.
pub fn build_appfuse_file_path(
    uid: u32,
    name: &str,
    file_id: i32,
) -> Result<String, AppFuseError> {
    let mut mount_path = build_appfuse_mount_path(uid, name)?;
    let _ = fmt::Write::write_fmt(&mut mount_path, format_args!("/{}", file_id));
    Ok(mount_path)
}

/// Structured builder for AppFuse `mount(2)` data options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppFuseMountOptions {
    pub dev_fd: i32,
    pub uid: u32,
    pub gid: u32,
    pub allow_other: bool,
    pub default_permissions: bool,
    pub include_selinux: bool,
}

impl AppFuseMountOptions {
    /// Creates standard AOSP AppFuse mount options for the given FUSE device fd and owner IDs.
    #[inline]
    pub const fn new(dev_fd: i32, uid: u32, gid: u32) -> Self {
        Self {
            dev_fd,
            uid,
            gid,
            allow_other: true,
            default_permissions: true,
            include_selinux: true,
        }
    }

    /// Formats the mount options into a newly allocated `String`.
    pub fn build(&self) -> Result<String, AppFuseError> {
        let mut stack_buf = [0u8; 256];
        let len = self.write_into(&mut stack_buf)?;
        match std::str::from_utf8(&stack_buf[..len]) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) => Err(AppFuseError::BufferTooSmall),
        }
    }

    /// Zero-allocation formatter that writes the mount options into `dst` (without trailing NUL)
    /// and returns the number of bytes written.
    pub fn write_into(&self, dst: &mut [u8]) -> Result<usize, AppFuseError> {
        if self.dev_fd < 0 {
            return Err(AppFuseError::InvalidFd);
        }
        let mut cursor = Cursor::new(dst);
        write!(cursor, "fd={},rootmode={}", self.dev_fd, APPFUSE_ROOTMODE)
            .map_err(|_| AppFuseError::BufferTooSmall)?;
        if self.default_permissions {
            cursor
                .write_all(b",default_permissions")
                .map_err(|_| AppFuseError::BufferTooSmall)?;
        }
        if self.allow_other {
            cursor
                .write_all(b",allow_other")
                .map_err(|_| AppFuseError::BufferTooSmall)?;
        }
        write!(cursor, ",user_id={},group_id={}", self.uid, self.gid)
            .map_err(|_| AppFuseError::BufferTooSmall)?;
        if self.include_selinux {
            write!(
                cursor,
                ",context=\"{}\",fscontext={}",
                APPFUSE_SELINUX_CONTEXT, APPFUSE_SELINUX_FSCONTEXT
            )
            .map_err(|_| AppFuseError::BufferTooSmall)?;
        }
        Ok(cursor.position() as usize)
    }
}

/// Overflow-safe `u128` progress calculator for `MoveStorage`.
///
/// Maps `copied_bytes / total_bytes` linearly into `[min_pct, max_pct]` (e.g., AOSP's
/// `10..82%` overall move range, `10..20%` target cleanup, `20..80%` copy, or `85..100%`
/// source cleanup).
///
/// Guarantees:
/// - Never overflows even when `copied_bytes == u64::MAX`, `total_bytes == u64::MAX`,
///   and `min_pct..=max_pct` spans the full `i32` range.
/// - Never divides by zero (`total_bytes == 0` safely returns `min_pct`).
/// - Always clamps the returned value to `[min_pct, max_pct]` (or `min_pct` if `min_pct >= max_pct`).
#[inline]
pub const fn move_calc_progress(
    copied_bytes: u64,
    total_bytes: u64,
    min_pct: i32,
    max_pct: i32,
) -> i32 {
    if min_pct >= max_pct || total_bytes == 0 {
        return min_pct;
    }

    let clamped_copied: u128 = if copied_bytes >= total_bytes {
        total_bytes as u128
    } else {
        copied_bytes as u128
    };
    let span: u128 = ((max_pct as i64) - (min_pct as i64)) as u128;
    let delta: u128 = (clamped_copied * span) / (total_bytes as u128);

    let min64 = min_pct as i64;
    let max64 = max_pct as i64;
    let raw = min64 + (delta as i64);
    if raw < min64 {
        min_pct
    } else if raw > max64 {
        max_pct
    } else {
        raw as i32
    }
}

/// Computes the saturating byte delta between an initial free-space reading and a current
/// free-space reading during `execCp` (`start_free - current_free`), preventing unsigned
/// underflow if unrelated files are deleted concurrently on the target volume.
#[inline]
pub const fn move_copy_delta_bytes(start_free_bytes: u64, current_free_bytes: u64) -> u64 {
    start_free_bytes.saturating_sub(current_free_bytes)
}

/// Computes the saturating byte delta during `execRm` (`current_free - start_free`),
/// preventing unsigned underflow if concurrent writes consume space on the volume.
#[inline]
pub const fn move_rm_delta_bytes(start_free_bytes: u64, current_free_bytes: u64) -> u64 {
    current_free_bytes.saturating_sub(start_free_bytes)
}

/// Overflow-safe free-space preflight check for `MoveStorage`.
///
/// Returns `true` iff `free_bytes >= required_bytes + headroom_bytes` in exact integer
/// arithmetic (no `u64` wraparound).
#[inline]
pub const fn move_has_enough_space(
    required_bytes: u64,
    free_bytes: u64,
    headroom_bytes: u64,
) -> bool {
    match required_bytes.checked_add(headroom_bytes) {
        Some(total_needed) => free_bytes >= total_needed,
        None => false,
    }
}

/// Returns how many additional bytes are needed (in `u128` to avoid overflow), or `0` if
/// `free_bytes` satisfies `required_bytes + headroom_bytes`.
#[inline]
pub const fn move_space_deficit(
    required_bytes: u64,
    free_bytes: u64,
    headroom_bytes: u64,
) -> u128 {
    let needed = (required_bytes as u128) + (headroom_bytes as u128);
    let free = free_bytes as u128;
    needed.saturating_sub(free)
}

// ============================================================================
// C FFI Exports (panic-free, ABI-stable)
// ============================================================================

/// Builds NUL-terminated AppFuse FUSE mount options into `out[..cap]`.
///
/// Format:
/// `fd=<dev_fd>,rootmode=40000,default_permissions,allow_other,user_id=<uid>,group_id=<gid>,context="u:object_r:app_fuse_file:s0",fscontext=u:object_r:app_fusefs:s0`
///
/// Returns:
/// - Number of bytes written excluding the trailing NUL terminator (`>= 0`) on success.
/// - `-1` if `dev_fd < 0`, `out` is null, `cap == 0`, or `cap` is too small for the string + NUL.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_appfuse_build_opts(
    dev_fd: i32,
    uid: u32,
    gid: u32,
    out: *mut u8,
    cap: usize,
) -> isize {
    if dev_fd < 0 || out.is_null() || cap == 0 {
        return -1;
    }

    let mut stack_buf = [0u8; 256];
    let opts = AppFuseMountOptions::new(dev_fd, uid, gid);
    let len = match opts.write_into(&mut stack_buf) {
        Ok(n) => n,
        Err(_) => return -1,
    };

    // Need space for `len` bytes plus trailing NUL byte.
    let needed = match len.checked_add(1) {
        Some(n) => n,
        None => return -1,
    };
    if needed > cap || len > (isize::MAX as usize) {
        return -1;
    }

    let out_slice = slice::from_raw_parts_mut(out, needed);
    out_slice[..len].copy_from_slice(&stack_buf[..len]);
    out_slice[len] = 0;

    len as isize
}

/// Validates an AppFuse mount point name buffer `(name, len)`.
///
/// Returns `true` iff `name` is non-null, `1 <= len <= 32`, contains only ASCII-safe
/// characters (`[A-Za-z0-9_.-]`, no `/`, `\`, NUL, whitespace, or non-ASCII), is not `.`,
/// and contains no `..`.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_appfuse_validate_name(name: *const u8, len: usize) -> bool {
    if name.is_null() || len == 0 || len > APPFUSE_MAX_MOUNT_POINT_NAME {
        return false;
    }
    let bytes = slice::from_raw_parts(name, len);
    validate_appfuse_name_bytes(bytes)
}

/// Overflow-safe `u128` MoveStorage progress calculator.
///
/// Maps `copied_bytes / total_bytes` into `[min_pct, max_pct]` (e.g., `10..=82`).
/// Never overflows or divides by zero.
#[no_mangle]
pub extern "C" fn yasvara_vold_move_calc_progress(
    copied_bytes: u64,
    total_bytes: u64,
    min_pct: i32,
    max_pct: i32,
) -> i32 {
    move_calc_progress(copied_bytes, total_bytes, min_pct, max_pct)
}

/// Overflow-safe MoveStorage free-space preflight checker.
///
/// Returns `true` iff `free_bytes >= required_bytes + headroom_bytes` without `u64` overflow.
#[no_mangle]
pub extern "C" fn yasvara_vold_move_has_enough_space(
    required_bytes: u64,
    free_bytes: u64,
    headroom_bytes: u64,
) -> bool {
    move_has_enough_space(required_bytes, free_bytes, headroom_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn test_appfuse_validate_name_valid_cases() {
        assert!(validate_appfuse_name("0"));
        assert!(validate_appfuse_name("12345"));
        assert!(validate_appfuse_name("app_mount-1.dat"));
        let max_len = "a".repeat(APPFUSE_MAX_MOUNT_POINT_NAME);
        assert!(validate_appfuse_name(&max_len));

        unsafe {
            let s = b"mount_42";
            assert!(yasvara_vold_appfuse_validate_name(s.as_ptr(), s.len()));
        }
    }

    #[test]
    fn test_appfuse_validate_name_rejections() {
        // Empty and over-length
        assert!(!validate_appfuse_name(""));
        let too_long = "a".repeat(APPFUSE_MAX_MOUNT_POINT_NAME + 1);
        assert!(!validate_appfuse_name(&too_long));

        // Path traversal and separators
        assert!(!validate_appfuse_name("."));
        assert!(!validate_appfuse_name(".."));
        assert!(!validate_appfuse_name("a..b"));
        assert!(!validate_appfuse_name("..hidden"));
        assert!(!validate_appfuse_name("a/b"));
        assert!(!validate_appfuse_name("/root"));
        assert!(!validate_appfuse_name("a\\b"));

        // Non-ASCII, whitespace, control chars, shell metachars
        assert!(!validate_appfuse_name("a b"));
        assert!(!validate_appfuse_name("a\nb"));
        assert!(!validate_appfuse_name("a\0b"));
        assert!(!validate_appfuse_name("café"));
        assert!(!validate_appfuse_name("foo;bar"));
        assert!(!validate_appfuse_name("foo$bar"));

        // FFI null pointer and zero len
        unsafe {
            assert!(!yasvara_vold_appfuse_validate_name(std::ptr::null(), 5));
            assert!(!yasvara_vold_appfuse_validate_name(b"abc".as_ptr(), 0));
            assert!(!yasvara_vold_appfuse_validate_name(b"a/b".as_ptr(), 3));
            assert!(!yasvara_vold_appfuse_validate_name(b"a..b".as_ptr(), 4));
            assert!(!yasvara_vold_appfuse_validate_name(
                too_long.as_ptr(),
                too_long.len()
            ));
        }
    }

    #[test]
    fn test_appfuse_path_builders() {
        assert_eq!(
            build_appfuse_mount_path(10123, "42").unwrap(),
            "/mnt/appfuse/10123_42"
        );
        assert_eq!(
            build_appfuse_mount_path_for_id(10123, 7).unwrap(),
            "/mnt/appfuse/10123_7"
        );
        assert_eq!(
            build_appfuse_file_path(10123, "7", 99).unwrap(),
            "/mnt/appfuse/10123_7/99"
        );
        assert_eq!(
            build_appfuse_mount_path(10123, "../escape"),
            Err(AppFuseError::InvalidName)
        );
        assert_eq!(
            build_appfuse_mount_path_for_id(10123, -1),
            Err(AppFuseError::InvalidName)
        );
    }

    #[test]
    fn test_appfuse_build_opts_aosp_exact_match() {
        let mut buf = [0xAAu8; 256];
        let written = unsafe { yasvara_vold_appfuse_build_opts(17, 0, 0, buf.as_mut_ptr(), buf.len()) };
        assert!(written > 0);
        let expected = "fd=17,rootmode=40000,default_permissions,allow_other,user_id=0,group_id=0,context=\"u:object_r:app_fuse_file:s0\",fscontext=u:object_r:app_fusefs:s0";
        assert_eq!(written as usize, expected.len());
        assert_eq!(buf[written as usize], 0);
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr() as *const std::os::raw::c_char) };
        assert_eq!(cstr.to_str().unwrap(), expected);

        // Rust builder matches FFI output
        assert_eq!(AppFuseMountOptions::new(17, 0, 0).build().unwrap(), expected);
    }

    #[test]
    fn test_appfuse_build_opts_custom_uid_gid_and_errors() {
        let mut buf = [0u8; 256];
        let written =
            unsafe { yasvara_vold_appfuse_build_opts(42, 1023, 1023, buf.as_mut_ptr(), buf.len()) };
        assert!(written > 0);
        let s = std::str::from_utf8(&buf[..written as usize]).unwrap();
        assert!(s.contains("fd=42,"));
        assert!(s.contains("rootmode=40000,"));
        assert!(s.contains("default_permissions,"));
        assert!(s.contains("allow_other,"));
        assert!(s.contains("user_id=1023,group_id=1023,"));

        // Exact-fit capacity succeeds (len + 1 for NUL)
        let exact_cap = (written as usize) + 1;
        let mut exact_buf = vec![0xFFu8; exact_cap];
        let w2 = unsafe {
            yasvara_vold_appfuse_build_opts(42, 1023, 1023, exact_buf.as_mut_ptr(), exact_cap)
        };
        assert_eq!(w2, written);
        assert_eq!(exact_buf[written as usize], 0);

        // Off-by-one capacity fails
        let w3 = unsafe {
            yasvara_vold_appfuse_build_opts(
                42,
                1023,
                1023,
                exact_buf.as_mut_ptr(),
                written as usize,
            )
        };
        assert_eq!(w3, -1);

        // Invalid fd, null pointer, zero cap
        assert_eq!(
            unsafe { yasvara_vold_appfuse_build_opts(-1, 0, 0, buf.as_mut_ptr(), buf.len()) },
            -1
        );
        assert_eq!(
            unsafe { yasvara_vold_appfuse_build_opts(5, 0, 0, std::ptr::null_mut(), 256) },
            -1
        );
        assert_eq!(
            unsafe { yasvara_vold_appfuse_build_opts(5, 0, 0, buf.as_mut_ptr(), 0) },
            -1
        );
    }

    #[test]
    fn test_move_calc_progress_aosp_range() {
        // Overall AOSP MoveStorage 10..82% copy range
        assert_eq!(yasvara_vold_move_calc_progress(0, 1000, 10, 82), 10);
        assert_eq!(yasvara_vold_move_calc_progress(500, 1000, 10, 82), 46);
        assert_eq!(yasvara_vold_move_calc_progress(1000, 1000, 10, 82), 82);

        // Over-copy clamping (copied > total)
        assert_eq!(yasvara_vold_move_calc_progress(2500, 1000, 10, 82), 82);

        // Individual AOSP MoveStorage stages: rm(10..20), cp(20..80), cleanup(85..100)
        assert_eq!(
            yasvara_vold_move_calc_progress(
                50,
                100,
                MOVE_PROGRESS_RM_TARGET_START,
                MOVE_PROGRESS_RM_TARGET_END
            ),
            15
        );
        assert_eq!(
            yasvara_vold_move_calc_progress(
                50,
                100,
                MOVE_PROGRESS_COPY_START,
                MOVE_PROGRESS_COPY_END
            ),
            50
        );
        assert_eq!(
            yasvara_vold_move_calc_progress(
                100,
                100,
                MOVE_PROGRESS_CLEANUP_START,
                MOVE_PROGRESS_CLEANUP_END
            ),
            100
        );
    }

    #[test]
    fn test_move_calc_progress_overflow_and_edge_cases() {
        // u64::MAX without overflow (would overflow u64 in C++ deltaFreeBytes * stepProgress)
        assert_eq!(
            yasvara_vold_move_calc_progress(u64::MAX, u64::MAX, 10, 82),
            82
        );
        assert_eq!(
            yasvara_vold_move_calc_progress(u64::MAX / 2, u64::MAX, 10, 82),
            45
        );
        assert_eq!(
            yasvara_vold_move_calc_progress(u64::MAX - 1, u64::MAX, 10, 82),
            81
        );

        // Division-by-zero guard
        assert_eq!(yasvara_vold_move_calc_progress(0, 0, 10, 82), 10);
        assert_eq!(yasvara_vold_move_calc_progress(500, 0, 10, 82), 10);

        // Degenerate or inverted bounds
        assert_eq!(yasvara_vold_move_calc_progress(50, 100, 50, 50), 50);
        assert_eq!(yasvara_vold_move_calc_progress(50, 100, 82, 10), 82);

        // Full i32 span without signed overflow
        assert_eq!(
            yasvara_vold_move_calc_progress(0, u64::MAX, i32::MIN, i32::MAX),
            i32::MIN
        );
        assert_eq!(
            yasvara_vold_move_calc_progress(u64::MAX, u64::MAX, i32::MIN, i32::MAX),
            i32::MAX
        );
        assert_eq!(
            yasvara_vold_move_calc_progress(1, 2, i32::MIN, i32::MAX),
            -1
        );

        // Saturating delta helpers prevent unsigned underflow
        assert_eq!(move_copy_delta_bytes(100, 150), 0);
        assert_eq!(move_copy_delta_bytes(150, 100), 50);
        assert_eq!(move_rm_delta_bytes(150, 100), 0);
        assert_eq!(move_rm_delta_bytes(100, 150), 50);
    }

    #[test]
    fn test_move_has_enough_space_and_overflow() {
        // Exact boundary & normal cases
        assert!(yasvara_vold_move_has_enough_space(1000, 1500, 500));
        assert!(yasvara_vold_move_has_enough_space(1000, 2000, 500));
        assert!(!yasvara_vold_move_has_enough_space(1000, 1499, 500));
        assert!(yasvara_vold_move_has_enough_space(0, 0, 0));
        assert!(!yasvara_vold_move_has_enough_space(0, 0, 1));

        // u64::MAX overflow protection (required + headroom wraps in naive u64 addition)
        assert!(!yasvara_vold_move_has_enough_space(u64::MAX, u64::MAX, 1));
        assert!(!yasvara_vold_move_has_enough_space(
            u64::MAX - 10,
            u64::MAX,
            11
        ));
        assert!(yasvara_vold_move_has_enough_space(
            u64::MAX - 10,
            u64::MAX,
            10
        ));
        assert!(!yasvara_vold_move_has_enough_space(u64::MAX, 100, u64::MAX));

        // Deficit calculation
        assert_eq!(move_space_deficit(1000, 1500, 500), 0);
        assert_eq!(move_space_deficit(1000, 1200, 500), 300);
        assert_eq!(move_space_deficit(u64::MAX, u64::MAX, 1), 1);
    }
}
