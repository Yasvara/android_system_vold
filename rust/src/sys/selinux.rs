// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Direct `libselinux.so` FFI and process-wide SELinux context management for `vold`.
//!
//! Mirrors `sehandle.h`, `Utils.cpp` (`kSecurityLock`, `sBlkidContext`, `sFsckContext`),
//! and `main.cpp` (`selinux_android_file_context_handle`, `selinux_android_set_sehandle`).

use std::ffi::{c_char, c_int, c_uint, CStr, CString};
use std::ptr;
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock};

use super::{VoldError, VoldResult};

/// Opaque `struct selabel_handle` from `<selinux/label.h>`.
#[repr(C)]
pub struct SelabelHandle {
    _private: [u8; 0],
}

/// Flags for `selinux_android_restorecon` (`<selinux/android.h>`).
pub const SELINUX_ANDROID_RESTORECON_NOCHANGE: c_uint = 1;
pub const SELINUX_ANDROID_RESTORECON_VERBOSE: c_uint = 2;
pub const SELINUX_ANDROID_RESTORECON_RECURSE: c_uint = 4;
pub const SELINUX_ANDROID_RESTORECON_FORCE: c_uint = 8;
pub const SELINUX_ANDROID_RESTORECON_DATADATA: c_uint = 16;
pub const SELINUX_ANDROID_RESTORECON_SKIPCE: c_uint = 32;
pub const SELINUX_ANDROID_RESTORECON_CROSS_FILESYSTEMS: c_uint = 64;
pub const SELINUX_ANDROID_RESTORECON_SKIP_SEHASH: c_uint = 128;

const ENOENT: i32 = 2;

#[cfg(target_os = "android")]
#[link(name = "selinux")]
extern "C" {
    fn selinux_android_file_context_handle() -> *mut SelabelHandle;
    fn selinux_android_set_sehandle(hndl: *mut SelabelHandle);
    fn selabel_lookup(
        hndl: *mut SelabelHandle,
        con: *mut *mut c_char,
        key: *const c_char,
        type_mode: c_int,
    ) -> c_int;
    fn setfscreatecon(con: *const c_char) -> c_int;
    fn setexeccon(con: *const c_char) -> c_int;
    fn lgetfilecon(path: *const c_char, con: *mut *mut c_char) -> c_int;
    fn freecon(con: *mut c_char);
    fn selinux_android_restorecon(file: *const c_char, flags: c_uint) -> c_int;
}

/// Thread-safe wrapper for the global `selabel_handle*` pointer.
struct GlobalSehandle(*mut SelabelHandle);
// SAFETY: Android's `selabel_handle` is read-only after initialization in `main()`
// and `selabel_lookup` is thread-safe in libselinux.
unsafe impl Send for GlobalSehandle {}
unsafe impl Sync for GlobalSehandle {}

static SEHANDLE: OnceLock<GlobalSehandle> = OnceLock::new();

/// Process-level mutex mirroring `kSecurityLock` in `Utils.cpp` to prevent concurrent
/// `setfscreatecon()` calls from racing across threads.
static SECURITY_LOCK: Mutex<()> = Mutex::new(());

/// CLI-configured SELinux execution contexts (`--blkid_context`, `--fsck_context`, etc.).
#[derive(Default, Clone, Debug)]
pub struct ExecContexts {
    pub blkid: Option<String>,
    pub blkid_untrusted: Option<String>,
    pub fsck: Option<String>,
    pub fsck_untrusted: Option<String>,
}

static EXEC_CONTEXTS: RwLock<ExecContexts> = RwLock::new(ExecContexts {
    blkid: None,
    blkid_untrusted: None,
    fsck: None,
    fsck_untrusted: None,
});

/// Acquires the global SELinux security mutex (mirrors `kSecurityLock`).
#[inline]
pub fn lock_security() -> MutexGuard<'static, ()> {
    SECURITY_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Stores the four SELinux execution contexts parsed from `vold` CLI arguments.
pub fn set_exec_contexts(
    blkid: Option<String>,
    blkid_untrusted: Option<String>,
    fsck: Option<String>,
    fsck_untrusted: Option<String>,
) {
    let mut guard = EXEC_CONTEXTS
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.blkid = blkid;
    guard.blkid_untrusted = blkid_untrusted;
    guard.fsck = fsck;
    guard.fsck_untrusted = fsck_untrusted;
}

/// Returns the configured `--blkid_context`, if set.
pub fn blkid_context() -> Option<String> {
    EXEC_CONTEXTS
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .blkid
        .clone()
}

/// Returns the configured `--blkid_untrusted_context`, if set.
pub fn blkid_untrusted_context() -> Option<String> {
    EXEC_CONTEXTS
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .blkid_untrusted
        .clone()
}

/// Returns the configured `--fsck_context`, if set.
pub fn fsck_context() -> Option<String> {
    EXEC_CONTEXTS
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .fsck
        .clone()
}

/// Returns the configured `--fsck_untrusted_context`, if set.
pub fn fsck_untrusted_context() -> Option<String> {
    EXEC_CONTEXTS
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .fsck_untrusted
        .clone()
}

/// Initializes the global Android SELinux file-contexts handle via
/// `selinux_android_file_context_handle()` and registers it with
/// `selinux_android_set_sehandle()`.
pub fn init_file_contexts() -> VoldResult<()> {
    #[cfg(target_os = "android")]
    {
        if SEHANDLE.get().is_some() {
            return Ok(());
        }
        // SAFETY: libselinux C API call returning a heap-allocated `selabel_handle*`.
        let hndl = unsafe { selinux_android_file_context_handle() };
        if hndl.is_null() {
            return Err(VoldError::Selinux(
                "selinux_android_file_context_handle returned null".to_string(),
            ));
        }
        unsafe {
            selinux_android_set_sehandle(hndl);
        }
        let _ = SEHANDLE.set(GlobalSehandle(hndl));
        Ok(())
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = SEHANDLE.set(GlobalSehandle(ptr::null_mut()));
        Ok(())
    }
}

/// Returns the raw global `selabel_handle*` (may be null on host or before init).
#[inline]
pub fn raw_sehandle() -> *mut SelabelHandle {
    SEHANDLE.get().map_or(ptr::null_mut(), |h| h.0)
}

/// Looks up the SELinux file context for `path` with POSIX `mode` (e.g. `S_IFDIR`, `S_IFBLK`).
///
/// Returns `Ok(None)` when `selabel_lookup` fails with `ENOENT` (no label defined),
/// matching `Utils.cpp::CreateDeviceNode` and `Utils.cpp::PrepareDir`.
pub fn lookup_file_context(path: &str, mode: u32) -> VoldResult<Option<String>> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;

    #[cfg(target_os = "android")]
    {
        let hndl = raw_sehandle();
        if hndl.is_null() {
            return Ok(None);
        }
        let mut raw_con: *mut c_char = ptr::null_mut();
        // SAFETY: `hndl` is valid and `c_path` is NUL-terminated.
        let rc = unsafe { selabel_lookup(hndl, &mut raw_con, c_path.as_ptr(), mode as c_int) };
        if rc == 0 {
            if raw_con.is_null() {
                return Ok(None);
            }
            let s = unsafe { CStr::from_ptr(raw_con) }
                .to_string_lossy()
                .into_owned();
            unsafe {
                freecon(raw_con);
            }
            Ok(Some(s))
        } else {
            let err = VoldError::last_errno();
            if err.raw_errno() == Some(ENOENT) {
                Ok(None)
            } else {
                Err(err)
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (c_path, mode);
        Ok(None)
    }
}

/// Calls `setfscreatecon(context)` (or `setfscreatecon(NULL)` when `context` is `None`).
pub fn set_fs_create_con(context: Option<&str>) -> VoldResult<()> {
    #[cfg(target_os = "android")]
    {
        let rc = match context {
            Some(ctx) => {
                let c_ctx = CString::new(ctx)
                    .map_err(|_| VoldError::InvalidInput("NUL in SELinux context".to_string()))?;
                unsafe { setfscreatecon(c_ctx.as_ptr()) }
            }
            None => unsafe { setfscreatecon(ptr::null()) },
        };
        if rc != 0 {
            return Err(VoldError::last_errno());
        }
        Ok(())
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = context;
        Ok(())
    }
}

/// Calls `setexeccon(context)` (or `setexeccon(NULL)` when `context` is `None`).
///
/// Safe to call in a `fork()` child before `execvp()`.
pub fn set_exec_con(context: Option<&CStr>) -> VoldResult<()> {
    #[cfg(target_os = "android")]
    {
        let ptr = match context {
            Some(c) => c.as_ptr(),
            None => ptr::null(),
        };
        // SAFETY: `ptr` is either null or a valid NUL-terminated C string.
        let rc = unsafe { setexeccon(ptr) };
        if rc != 0 {
            return Err(VoldError::last_errno());
        }
        Ok(())
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = context;
        Ok(())
    }
}

/// Reads the SELinux context of `path` without following symlinks via `lgetfilecon`.
pub fn lget_file_con(path: &str) -> VoldResult<String> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;

    #[cfg(target_os = "android")]
    {
        let mut raw_con: *mut c_char = ptr::null_mut();
        // SAFETY: `c_path` is NUL-terminated; libselinux allocates `raw_con`.
        let rc = unsafe { lgetfilecon(c_path.as_ptr(), &mut raw_con) };
        if rc < 0 || raw_con.is_null() {
            return Err(VoldError::last_errno());
        }
        let s = unsafe { CStr::from_ptr(raw_con) }
            .to_string_lossy()
            .into_owned();
        unsafe {
            freecon(raw_con);
        }
        Ok(s)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = c_path;
        Err(VoldError::Errno(95 /* EOPNOTSUPP */))
    }
}

/// Calls `selinux_android_restorecon(path, flags)`.
pub fn restorecon(path: &str, flags: u32) -> VoldResult<()> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;

    #[cfg(target_os = "android")]
    {
        // SAFETY: `c_path` is NUL-terminated.
        let rc = unsafe { selinux_android_restorecon(c_path.as_ptr(), flags as c_uint) };
        if rc != 0 {
            return Err(VoldError::last_errno());
        }
        Ok(())
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (c_path, flags);
        Ok(())
    }
}

/// RAII guard holding `SECURITY_LOCK`, applying `setfscreatecon` for a path/mode, and
/// unconditionally clearing `setfscreatecon(NULL)` on drop.
pub struct FsCreateConGuard {
    _lock: MutexGuard<'static, ()>,
}

impl FsCreateConGuard {
    /// Locks `SECURITY_LOCK`, looks up the SELinux label for `(path, mode)`, and applies
    /// `setfscreatecon` if a label is defined.
    pub fn enter(path: &str, mode: u32) -> VoldResult<Self> {
        let lock = lock_security();
        if let Some(ctx) = lookup_file_context(path, mode)? {
            set_fs_create_con(Some(&ctx))?;
        }
        Ok(Self { _lock: lock })
    }
}

impl Drop for FsCreateConGuard {
    fn drop(&mut self) {
        let _ = set_fs_create_con(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exec_contexts_roundtrip() {
        set_exec_contexts(
            Some("u:r:blkid:s0".to_string()),
            Some("u:r:blkid_untrusted:s0".to_string()),
            Some("u:r:fsck:s0".to_string()),
            Some("u:r:fsck_untrusted:s0".to_string()),
        );
        assert_eq!(blkid_context().as_deref(), Some("u:r:blkid:s0"));
        assert_eq!(
            blkid_untrusted_context().as_deref(),
            Some("u:r:blkid_untrusted:s0")
        );
        assert_eq!(fsck_context().as_deref(), Some("u:r:fsck:s0"));
        assert_eq!(
            fsck_untrusted_context().as_deref(),
            Some("u:r:fsck_untrusted:s0")
        );
    }

    #[test]
    fn fscreatecon_guard_works_on_host() {
        assert!(init_file_contexts().is_ok());
        let guard = FsCreateConGuard::enter("/tmp/test_node", 0o040000);
        assert!(guard.is_ok());
    }
}
