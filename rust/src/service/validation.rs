// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Input validation & Binder caller authorization for Android 17 `vold`.
//!
//! Full parity with `VoldNativeServiceValidation.cpp` / `.h`:
//! - Caller UID / PID authorization via `AIBinder_getCallingUid` / `AIBinder_getCallingPid`
//! - Runtime Android permission verification via `android.os.IPermissionController`
//! - Strict ID, path, hex, and IncrementalFS path validation backed by AArch64 NEON SIMD
//!   validators in `crate::neon_validate` (zero heap allocations, NUL-byte & traversal safe)
//! - Additional strict validators for volume labels, filesystem types, user IDs, and flags.

use std::ffi::CString;
use std::ptr;

use super::{
    VoldBinderStatus, AID_ROOT, AID_SYSTEM, EX_ILLEGAL_ARGUMENT, EX_SECURITY, FIRST_CALL_TRANSACTION,
    STATUS_OK,
};

#[cfg(target_os = "android")]
use super::{
    parcel, AIBinder_decStrong, AIBinder_getCallingPid, AIBinder_getCallingUid,
    AIBinder_prepareTransaction, AIBinder_transact, AParcel, AParcel_delete,
    AServiceManager_checkService,
};

/// Matches `android::vold::IncrementalPathKind` in `VoldNativeServiceValidation.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncrementalPathKind {
    MountSource = 0,
    MountTarget = 1,
    Bind = 2,
    Any = 3,
}

#[inline]
pub fn ok() -> VoldBinderStatus {
    VoldBinderStatus::ok()
}

#[inline]
pub fn exception(code: i32, msg: impl Into<String>) -> VoldBinderStatus {
    VoldBinderStatus::exception(code, msg)
}

/// Returns the calling Binder UID (`AIBinder_getCallingUid` on Android, `0` on host).
#[inline]
pub fn calling_uid() -> u32 {
    #[cfg(target_os = "android")]
    unsafe {
        AIBinder_getCallingUid()
    }
    #[cfg(not(target_os = "android"))]
    {
        AID_ROOT
    }
}

/// Returns the calling Binder PID (`AIBinder_getCallingPid` on Android, current PID on host).
#[inline]
pub fn calling_pid() -> i32 {
    #[cfg(target_os = "android")]
    unsafe {
        AIBinder_getCallingPid()
    }
    #[cfg(not(target_os = "android"))]
    {
        std::process::id() as i32
    }
}

/// Mirrors `android::vold::CheckUidOrRoot(uid_t expectedUid)`.
pub fn check_uid_or_root(expected_uid: u32) -> VoldBinderStatus {
    let uid = calling_uid();
    if uid == expected_uid || uid == AID_ROOT {
        ok()
    } else {
        exception(
            EX_SECURITY,
            format!("UID {} is not expected UID {}", uid, expected_uid),
        )
    }
}

/// Mirrors `ENFORCE_SYSTEM_OR_ROOT` (`CheckUidOrRoot(AID_SYSTEM)`).
#[inline]
pub fn enforce_system_or_root() -> VoldBinderStatus {
    check_uid_or_root(AID_SYSTEM)
}

/// Mirrors `android::vold::CheckPermission(const char* permission)`.
///
/// Queries the platform `"permission"` service (`android.os.IPermissionController::checkPermission`)
/// for `(permission, calling_pid, calling_uid)`. Root (`AID_ROOT`) is always granted.
pub fn check_permission(permission: &str) -> VoldBinderStatus {
    let uid = calling_uid();
    let pid = calling_pid();
    if uid == AID_ROOT {
        return ok();
    }

    #[cfg(target_os = "android")]
    {
        if check_permission_ipc(permission, pid, uid as i32) {
            return ok();
        }
        exception(
            EX_SECURITY,
            format!("UID {} / PID {} lacks permission {}", uid, pid, permission),
        )
    }

    #[cfg(not(target_os = "android"))]
    {
        let _ = (permission, pid);
        ok()
    }
}

#[cfg(target_os = "android")]
fn check_permission_ipc(permission: &str, pid: i32, uid: i32) -> bool {
    const PERMISSION_SERVICE: &[u8] = b"permission\0";
    // IPermissionController.aidl: transaction 1 = boolean checkPermission(String permission, int pid, int uid)
    const TX_CHECK_PERMISSION: u32 = FIRST_CALL_TRANSACTION;

    unsafe {
        let binder = AServiceManager_checkService(PERMISSION_SERVICE.as_ptr() as *const _);
        if binder.is_null() {
            return false;
        }
        super::associate_proxy_class(binder, b"android.os.IPermissionController\0");
        let mut in_p: *mut AParcel = ptr::null_mut();
        let mut out_p: *mut AParcel = ptr::null_mut();
        let mut granted = false;

        if AIBinder_prepareTransaction(binder, &mut in_p) == STATUS_OK && !in_p.is_null() {
            let write_ok = parcel::write_string(in_p, permission).is_ok()
                && parcel::write_i32(in_p, pid).is_ok()
                && parcel::write_i32(in_p, uid).is_ok();
            if write_ok
                && AIBinder_transact(binder, TX_CHECK_PERMISSION, &mut in_p, &mut out_p, 0)
                    == STATUS_OK
                && !out_p.is_null()
            {
                if let Ok(st) = VoldBinderStatus::read_from_parcel(out_p) {
                    if st.is_ok() {
                        granted = parcel::read_bool(out_p).unwrap_or(false);
                    }
                }
            }
        }
        if !in_p.is_null() {
            AParcel_delete(in_p);
        }
        if !out_p.is_null() {
            AParcel_delete(out_p);
        }
        AIBinder_decStrong(binder);
        granted
    }
}

/// Mirrors `android::vold::CheckArgumentId(const std::string& id)`.
///
/// Rejects empty strings, NUL bytes, and any character outside `[A-Za-z0-9:,;]`.
pub fn check_argument_id(id: &str) -> VoldBinderStatus {
    let rc = unsafe { crate::neon_validate::yasvara_vold_check_argument_id(id.as_ptr(), id.len()) };
    match rc {
        0 => ok(),
        1 => exception(EX_ILLEGAL_ARGUMENT, "Missing ID"),
        _ => exception(EX_ILLEGAL_ARGUMENT, format!("ID {} is malformed", id)),
    }
}

/// Mirrors `android::vold::CheckArgumentPath(const std::string& path)`.
///
/// Rejects empty paths, relative paths (not starting with `'/'`), shady traversal
/// (`"/../"` or trailing `"/.."`), NUL bytes, and control characters.
pub fn check_argument_path(path: &str) -> VoldBinderStatus {
    let rc =
        unsafe { crate::neon_validate::yasvara_vold_check_argument_path(path.as_ptr(), path.len()) };
    match rc {
        0 => ok(),
        1 => exception(EX_ILLEGAL_ARGUMENT, "Missing path"),
        2 => exception(EX_ILLEGAL_ARGUMENT, format!("Path {} is relative", path)),
        3 => exception(EX_ILLEGAL_ARGUMENT, format!("Path {} is shady", path)),
        _ => exception(EX_ILLEGAL_ARGUMENT, format!("Path {} is malformed", path)),
    }
}

/// Mirrors `android::vold::CheckArgumentHex(const std::string& hex)`.
///
/// Allows empty strings (for optional UUIDs); rejects any byte outside `[0-9a-fA-F:-]`.
pub fn check_argument_hex(hex: &str) -> VoldBinderStatus {
    let rc =
        unsafe { crate::neon_validate::yasvara_vold_check_argument_hex(hex.as_ptr(), hex.len()) };
    if rc == 0 {
        ok()
    } else {
        exception(EX_ILLEGAL_ARGUMENT, format!("Hex {} is malformed", hex))
    }
}

/// Mirrors `android::vold::CheckIncrementalPath(IncrementalPathKind kind, const std::string& path)`.
pub fn check_incremental_path(kind: IncrementalPathKind, path: &str) -> VoldBinderStatus {
    let rc = unsafe {
        crate::neon_validate::yasvara_vold_check_incremental_path(
            kind as i32,
            path.as_ptr(),
            path.len(),
        )
    };
    if rc == 0 {
        return ok();
    }
    if (1..=4).contains(&rc) {
        return check_argument_path(path);
    }
    exception(
        EX_ILLEGAL_ARGUMENT,
        format!("Path '{}' is not allowed", path),
    )
}

/// Validates a filesystem type string (`auto`, `ext4`, `f2fs`, `vfat`, `exfat`, `ntfs`, `iso9660`, `udf`, etc.).
/// Rejects empty strings, NUL bytes, path separators, or non-alphanumeric characters.
pub fn check_argument_fs_type(fs_type: &str) -> VoldBinderStatus {
    if fs_type.is_empty() || fs_type.len() > 32 {
        return exception(
            EX_ILLEGAL_ARGUMENT,
            format!("Filesystem type '{}' is malformed", fs_type),
        );
    }
    if fs_type
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
    {
        ok()
    } else {
        exception(
            EX_ILLEGAL_ARGUMENT,
            format!("Filesystem type '{}' is malformed", fs_type),
        )
    }
}

/// Validates a volume label string: rejects embedded NUL bytes and control characters.
pub fn check_argument_label(label: &str) -> VoldBinderStatus {
    if label.len() > 255 || label.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return exception(EX_ILLEGAL_ARGUMENT, "Label is malformed");
    }
    ok()
}

/// Validates a non-negative Android user ID (or `-1` where sentinel `USER_ALL` is permitted).
pub fn check_argument_user_id(user_id: i32, allow_negative: bool) -> VoldBinderStatus {
    if !allow_negative && user_id < 0 {
        return exception(
            EX_ILLEGAL_ARGUMENT,
            format!("Invalid userId {}", user_id),
        );
    }
    ok()
}

/// Validates a C-string-safe string (no interior NUL bytes).
#[inline]
pub fn check_no_nul(value: &str, name: &str) -> VoldBinderStatus {
    if value.as_bytes().contains(&0) || CString::new(value).is_err() {
        return exception(
            EX_ILLEGAL_ARGUMENT,
            format!("{} contains NUL byte", name),
        );
    }
    ok()
}

#[allow(unused_imports)]
const _: () = {
    let _ = ptr::null::<u8>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_ids() {
        assert!(check_argument_id("public:179,65").is_ok());
        assert!(check_argument_id("emulated;0").is_ok());
        assert!(!check_argument_id("").is_ok());
        assert!(!check_argument_id("bad/id").is_ok());
        assert!(!check_argument_id("bad\0id").is_ok());
    }

    #[test]
    fn validates_paths() {
        assert!(check_argument_path("/data/media/0").is_ok());
        assert!(!check_argument_path("").is_ok());
        assert!(!check_argument_path("relative/path").is_ok());
        assert!(!check_argument_path("/data/../etc").is_ok());
        assert!(!check_argument_path("/data/..").is_ok());
        assert!(!check_argument_path("/data/\0bad").is_ok());
    }

    #[test]
    fn validates_hex() {
        assert!(check_argument_hex("").is_ok());
        assert!(check_argument_hex("1234-ABCD:ef09").is_ok());
        assert!(!check_argument_hex("zzzz").is_ok());
        assert!(!check_argument_hex("1234/5678").is_ok());
    }

    #[test]
    fn validates_incremental_paths() {
        assert!(check_incremental_path(
            IncrementalPathKind::MountSource,
            "/data/incremental/MT_1/backing_store"
        )
        .is_ok());
        assert!(check_incremental_path(
            IncrementalPathKind::MountTarget,
            "/data/incremental/MT_1/mount"
        )
        .is_ok());
        assert!(check_incremental_path(
            IncrementalPathKind::Bind,
            "/data/app/~~abc==/com.example"
        )
        .is_ok());
        assert!(!check_incremental_path(
            IncrementalPathKind::MountTarget,
            "/data/system/evil"
        )
        .is_ok());
    }

    #[test]
    fn validates_fs_type_and_label() {
        assert!(check_argument_fs_type("f2fs").is_ok());
        assert!(check_argument_fs_type("auto").is_ok());
        assert!(!check_argument_fs_type("").is_ok());
        assert!(!check_argument_fs_type("ext4;rm").is_ok());
        assert!(check_argument_label("My SD Card").is_ok());
        assert!(!check_argument_label("bad\0label").is_ok());
    }
}
