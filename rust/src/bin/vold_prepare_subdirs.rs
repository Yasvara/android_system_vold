// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `vold_prepare_subdirs` binary (`bin/vold_prepare_subdirs.rs`).
//!
//! Full parity with `src/system/vold/vold_prepare_subdirs.cpp`:
//! - CLI: `vold_prepare_subdirs [ prepare | destroy ] <volume_uuid> <user_id> <flags>`
//! - Strict `valid_uuid` (`len < 40`, `[0-9a-fA-F-_]`) and `small_int` (`1..6` digits) validation
//! - Direct `libselinux.so` FFI (`selinux_android_file_context_handle`, `selabel_lookup`,
//!   `selinux_android_context_with_level`, `setfscreatecon`, `lgetfilecon`, `lsetfilecon`, `freecon`)
//! - Exact per-user DE (`STORAGE_FLAG_DE`) and CE (`STORAGE_FLAG_CE`) directory hierarchies,
//!   ownership (UID/GID), permissions (including `02770` setgid for `profcollectd`),
//!   APEX subdirs (including `com.android.wifi/mainline_supplicant/wpa`), and `checkin`
//!   delete-and-recreate fallback.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::env;
use std::ffi::{c_char, c_int, c_uint, CStr, CString};
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::ptr;

use vold_rs::service::{
    AID_CACHE, AID_PROFCOLLECTD, AID_ROOT, AID_SYSTEM, AID_WIFI, STORAGE_FLAG_CE, STORAGE_FLAG_DE,
};
use vold_rs::sys::exec::fork_execvp;

// ============================================================================
// Constants & Raw POSIX / libselinux FFI
// ============================================================================

const S_IFDIR: c_int = 0o040000;
const ENOENT: i32 = 2;
const EEXIST: i32 = 17;
const NO_USER_ID: u32 = u32::MAX; // (uid_t)-1

#[repr(C)]
struct SelabelHandle {
    _private: [u8; 0],
}

extern "C" {
    fn mkdir(pathname: *const c_char, mode: c_uint) -> c_int;
    fn chmod(pathname: *const c_char, mode: c_uint) -> c_int;
    fn chown(pathname: *const c_char, owner: c_uint, group: c_uint) -> c_int;

    #[cfg(target_os = "android")]
    fn selinux_android_file_context_handle() -> *mut SelabelHandle;
    #[cfg(target_os = "android")]
    fn selabel_lookup(
        hndl: *mut SelabelHandle,
        con: *mut *mut c_char,
        key: *const c_char,
        type_mode: c_int,
    ) -> c_int;
    #[cfg(target_os = "android")]
    fn selinux_android_context_with_level(
        con: *const c_char,
        newcon: *mut *mut c_char,
        user_id: u32,
        app_id: u32,
    ) -> c_int;
    #[cfg(target_os = "android")]
    fn setfscreatecon(con: *const c_char) -> c_int;
    #[cfg(target_os = "android")]
    fn lgetfilecon(path: *const c_char, con: *mut *mut c_char) -> c_int;
    #[cfg(target_os = "android")]
    fn lsetfilecon(path: *const c_char, con: *const c_char) -> c_int;
    #[cfg(target_os = "android")]
    fn freecon(con: *mut c_char);
}

#[inline]
fn last_errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(5)
}

/// RAII guard ensuring `setfscreatecon(NULL)` is always restored on scope exit.
struct ClearFsCreateConGuard;

impl Drop for ClearFsCreateConGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "android")]
        unsafe {
            let _ = setfscreatecon(ptr::null());
        }
    }
}

// ============================================================================
// Validation & Path Builders (exact parity with vold_prepare_subdirs.cpp + Utils.cpp)
// ============================================================================

fn usage(progname: &str) {
    let _ = writeln!(
        io::stderr(),
        "Usage: {} [ prepare | destroy ] <volume_uuid> <user_id> <flags>",
        progname
    );
}

fn small_int(s: &str) -> bool {
    !s.is_empty() && s.len() < 7 && s.bytes().all(|b| b.is_ascii_digit())
}

fn valid_uuid(s: &str) -> bool {
    s.len() < 40
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b'-' || b == b'_')
}

fn build_data_path(volume_uuid: &str) -> String {
    if volume_uuid.is_empty() {
        "/data".to_string()
    } else {
        format!("/mnt/expand/{}", volume_uuid)
    }
}

fn build_data_user_de_path(volume_uuid: &str, user_id: i32) -> String {
    format!("{}/user_de/{}", build_data_path(volume_uuid), user_id)
}

fn build_data_user_ce_path(volume_uuid: &str, user_id: i32) -> String {
    if volume_uuid.is_empty() && user_id == 0 {
        "/data/data".to_string()
    } else {
        format!("{}/user/{}", build_data_path(volume_uuid), user_id)
    }
}

fn build_data_misc_de_path(volume_uuid: &str, user_id: i32) -> String {
    format!("{}/misc_de/{}", build_data_path(volume_uuid), user_id)
}

fn build_data_misc_ce_path(volume_uuid: &str, user_id: i32) -> String {
    format!("{}/misc_ce/{}", build_data_path(volume_uuid), user_id)
}

fn build_data_profiles_de_path(user_id: i32) -> String {
    format!("/data/misc/profiles/cur/{}", user_id)
}

fn build_data_system_ce_path(user_id: i32) -> String {
    format!("/data/system_ce/{}", user_id)
}

fn build_data_vendor_de_path(user_id: i32) -> String {
    format!("/data/vendor_de/{}", user_id)
}

fn build_data_vendor_ce_path(user_id: i32) -> String {
    format!("/data/vendor_ce/{}", user_id)
}

// ============================================================================
// Directory Creation + SELinux Relabeling
// ============================================================================

/// Pure Rust parity with `libcutils` `fs_prepare_dir(path, mode, uid, gid)`.
fn fs_prepare_dir(path: &str, mode: u32, uid: u32, gid: u32) -> bool {
    let Ok(c_path) = CString::new(path) else {
        return false;
    };
    if unsafe { mkdir(c_path.as_ptr(), mode as c_uint) } != 0 {
        let err = last_errno();
        if err != EEXIST {
            let _ = writeln!(
                io::stderr(),
                "vold_prepare_subdirs: mkdir({}) failed (errno={})",
                path,
                err
            );
            return false;
        }
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_dir() => {}
            _ => {
                let _ = writeln!(
                    io::stderr(),
                    "vold_prepare_subdirs: {} exists but is not a directory",
                    path
                );
                return false;
            }
        }
    }
    if unsafe { chmod(c_path.as_ptr(), mode as c_uint) } != 0 {
        let _ = writeln!(
            io::stderr(),
            "vold_prepare_subdirs: chmod({}) failed (errno={})",
            path,
            last_errno()
        );
        return false;
    }
    if unsafe { chown(c_path.as_ptr(), uid as c_uint, gid as c_uint) } != 0 {
        let _ = writeln!(
            io::stderr(),
            "vold_prepare_subdirs: chown({}) failed (errno={})",
            path,
            last_errno()
        );
        return false;
    }
    true
}

fn prepare_dir_for_user(
    sehandle: *mut SelabelHandle,
    mode: u32,
    uid: u32,
    gid: u32,
    path: &str,
    user_id: u32,
) -> bool {
    let _guard = ClearFsCreateConGuard;
    let Ok(c_path) = CString::new(path) else {
        return false;
    };

    #[cfg(target_os = "android")]
    let expected_ctx: Option<CString> = unsafe {
        let mut raw_con: *mut c_char = ptr::null_mut();
        if selabel_lookup(sehandle, &mut raw_con, c_path.as_ptr(), S_IFDIR) == 0 {
            if user_id != NO_USER_ID {
                let mut level_con: *mut c_char = ptr::null_mut();
                if selinux_android_context_with_level(raw_con, &mut level_con, user_id, NO_USER_ID)
                    != 0
                {
                    freecon(raw_con);
                    let _ = writeln!(
                        io::stderr(),
                        "vold_prepare_subdirs: Unable to create context with level for: {}",
                        path
                    );
                    return false;
                }
                freecon(raw_con);
                raw_con = level_con;
            }
            if setfscreatecon(raw_con) != 0 {
                freecon(raw_con);
                let _ = writeln!(
                    io::stderr(),
                    "vold_prepare_subdirs: Failed to setfscreatecon for directory {}",
                    path
                );
                return false;
            }
            let owned = CStr::from_ptr(raw_con).to_owned();
            freecon(raw_con);
            Some(owned)
        } else if last_errno() == ENOENT {
            None
        } else {
            let _ = writeln!(
                io::stderr(),
                "vold_prepare_subdirs: Failed to look up selabel for directory {}",
                path
            );
            return false;
        }
    };

    #[cfg(not(target_os = "android"))]
    let expected_ctx: Option<CString> = {
        let _ = (sehandle, user_id, S_IFDIR, ENOENT);
        None
    };

    if !fs_prepare_dir(path, mode, uid, gid) {
        return false;
    }

    #[cfg(target_os = "android")]
    if let Some(ref want) = expected_ctx {
        unsafe {
            let mut raw_old: *mut c_char = ptr::null_mut();
            if lgetfilecon(c_path.as_ptr(), &mut raw_old) < 0 {
                let _ = writeln!(
                    io::stderr(),
                    "vold_prepare_subdirs: Unable to read secontext for: {}",
                    path
                );
                return false;
            }
            let old = CStr::from_ptr(raw_old);
            let needs_relabel = old != want.as_c_str();
            freecon(raw_old);
            if needs_relabel && lsetfilecon(c_path.as_ptr(), want.as_ptr()) != 0 {
                let _ = writeln!(
                    io::stderr(),
                    "vold_prepare_subdirs: Relabelling failed for: {}",
                    path
                );
                return false;
            }
        }
    }

    #[cfg(not(target_os = "android"))]
    {
        let _ = expected_ctx;
    }

    true
}

#[inline]
fn prepare_dir(sehandle: *mut SelabelHandle, mode: u32, uid: u32, gid: u32, path: &str) -> bool {
    prepare_dir_for_user(sehandle, mode, uid, gid, path, NO_USER_ID)
}

fn rmrf_contents(path: &str) -> bool {
    let entries = match fs::read_dir(path) {
        Ok(rd) => rd,
        Err(e) if e.raw_os_error() == Some(ENOENT) => return true,
        Err(e) => {
            let _ = writeln!(
                io::stderr(),
                "vold_prepare_subdirs: Unable to open directory {}: {}",
                path,
                e
            );
            return false;
        }
    };
    let mut res = true;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            res = false;
            continue;
        };
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        let subdir = format!("{}/{}", path, name_str);
        let cmd = vec![
            "/system/bin/rm".to_string(),
            "-rf".to_string(),
            subdir.clone(),
        ];
        match fork_execvp(&cmd, None, None) {
            Ok(0) => {}
            _ => {
                // Fallback to std::fs if /system/bin/rm is unavailable (e.g. host tests)
                let p = Path::new(&subdir);
                let removed = if p.is_dir() {
                    fs::remove_dir_all(p).is_ok()
                } else {
                    fs::remove_file(p).is_ok()
                };
                if !removed {
                    let _ = writeln!(io::stderr(), "vold_prepare_subdirs: rm -rf failed on {}", subdir);
                    res = false;
                }
            }
        }
    }
    res
}

fn prepare_apex_subdirs(sehandle: *mut SelabelHandle, path: &str) -> bool {
    let apexdata_root = format!("{}/apexdata", path);
    if !prepare_dir(sehandle, 0o711, AID_ROOT, AID_ROOT, &apexdata_root) {
        return false;
    }
    let Ok(entries) = fs::read_dir("/data/misc/apexdata") else {
        let _ = writeln!(
            io::stderr(),
            "vold_prepare_subdirs: Unable to open /data/misc/apexdata"
        );
        return false;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else { continue };
        let Ok(ft) = entry.file_type() else { continue };
        if !ft.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        let apexdata_path = format!("{}/apexdata/{}", path, name_str);
        if !prepare_dir(sehandle, 0o771, AID_ROOT, AID_SYSTEM, &apexdata_path) {
            return false;
        }
        if name_str == "com.android.wifi" {
            let wifi_supplicant = format!("{}/mainline_supplicant", apexdata_path);
            let wifi_wpa = format!("{}/wpa", wifi_supplicant);
            if !prepare_dir(sehandle, 0o700, AID_WIFI, AID_WIFI, &wifi_supplicant) {
                return false;
            }
            if !prepare_dir(sehandle, 0o700, AID_WIFI, AID_WIFI, &wifi_wpa) {
                return false;
            }
        }
    }
    true
}

fn prepare_subdirs(volume_uuid: &str, user_id: i32, flags: i32) -> bool {
    #[cfg(target_os = "android")]
    let sehandle: *mut SelabelHandle = unsafe { selinux_android_file_context_handle() };
    #[cfg(target_os = "android")]
    if sehandle.is_null() {
        let _ = writeln!(
            io::stderr(),
            "vold_prepare_subdirs: Failed to get SELinux file contexts handle"
        );
        return false;
    }

    #[cfg(not(target_os = "android"))]
    let sehandle: *mut SelabelHandle = ptr::null_mut();

    let uid_val = user_id as u32;

    if (flags & STORAGE_FLAG_DE) != 0 {
        let user_de_path = build_data_user_de_path(volume_uuid, user_id);
        if !prepare_dir_for_user(sehandle, 0o771, AID_SYSTEM, AID_SYSTEM, &user_de_path, uid_val) {
            return false;
        }

        let misc_de_path = build_data_misc_de_path(volume_uuid, user_id);
        if !prepare_dir_for_user(
            sehandle,
            0o771,
            AID_SYSTEM,
            AID_SYSTEM,
            &format!("{}/sdksandbox", misc_de_path),
            uid_val,
        ) {
            return false;
        }

        if volume_uuid.is_empty() {
            if !prepare_dir(sehandle, 0o700, AID_ROOT, AID_ROOT, &format!("{}/vold", misc_de_path))
            {
                return false;
            }
            if !prepare_dir(
                sehandle,
                0o700,
                AID_ROOT,
                AID_ROOT,
                &format!("{}/storaged", misc_de_path),
            ) {
                return false;
            }
            if !prepare_dir(
                sehandle,
                0o700,
                AID_ROOT,
                AID_ROOT,
                &format!("{}/rollback", misc_de_path),
            ) {
                return false;
            }
            let _ = prepare_dir(
                sehandle,
                0o700,
                AID_ROOT,
                AID_ROOT,
                &format!("{}/apexrollback", misc_de_path),
            );
            let _ = prepare_apex_subdirs(sehandle, &misc_de_path);

            let profiles_de_path = build_data_profiles_de_path(user_id);
            if !prepare_dir_for_user(
                sehandle,
                0o771,
                AID_SYSTEM,
                AID_SYSTEM,
                &profiles_de_path,
                uid_val,
            ) {
                return false;
            }

            let vendor_de_path = build_data_vendor_de_path(user_id);
            if !prepare_dir(
                sehandle,
                0o700,
                AID_SYSTEM,
                AID_SYSTEM,
                &format!("{}/fpdata", vendor_de_path),
            ) {
                return false;
            }
            if !prepare_dir(
                sehandle,
                0o700,
                AID_SYSTEM,
                AID_SYSTEM,
                &format!("{}/facedata", vendor_de_path),
            ) {
                return false;
            }
        }
    }

    if (flags & STORAGE_FLAG_CE) != 0 {
        let user_ce_path = build_data_user_ce_path(volume_uuid, user_id);
        if !prepare_dir_for_user(sehandle, 0o771, AID_SYSTEM, AID_SYSTEM, &user_ce_path, uid_val) {
            return false;
        }

        let misc_ce_path = build_data_misc_ce_path(volume_uuid, user_id);
        if !prepare_dir_for_user(
            sehandle,
            0o771,
            AID_SYSTEM,
            AID_SYSTEM,
            &format!("{}/sdksandbox", misc_ce_path),
            uid_val,
        ) {
            return false;
        }

        if volume_uuid.is_empty() {
            if !prepare_dir(sehandle, 0o700, AID_ROOT, AID_ROOT, &format!("{}/vold", misc_ce_path))
            {
                return false;
            }
            if !prepare_dir(
                sehandle,
                0o700,
                AID_ROOT,
                AID_ROOT,
                &format!("{}/storaged", misc_ce_path),
            ) {
                return false;
            }
            if !prepare_dir(
                sehandle,
                0o700,
                AID_ROOT,
                AID_ROOT,
                &format!("{}/rollback", misc_ce_path),
            ) {
                return false;
            }
            let _ = prepare_dir(
                sehandle,
                0o700,
                AID_ROOT,
                AID_ROOT,
                &format!("{}/apexrollback", misc_ce_path),
            );
            let _ = prepare_apex_subdirs(sehandle, &misc_ce_path);

            if !prepare_dir(
                sehandle,
                0o700,
                AID_SYSTEM,
                AID_SYSTEM,
                &format!("{}/auditlogs", misc_ce_path),
            ) {
                return false;
            }

            let checkin_path = format!("{}/checkin", misc_ce_path);
            if !prepare_dir_for_user(sehandle, 0o770, AID_SYSTEM, AID_CACHE, &checkin_path, uid_val)
            {
                let _ = fs::remove_dir_all(&checkin_path);
                if !prepare_dir_for_user(
                    sehandle,
                    0o770,
                    AID_SYSTEM,
                    AID_CACHE,
                    &checkin_path,
                    uid_val,
                ) {
                    return false;
                }
            }

            let system_ce_path = build_data_system_ce_path(user_id);
            for sub in ["backup", "backup_stage", "appsearch", "hid"] {
                if !prepare_dir(
                    sehandle,
                    0o700,
                    AID_SYSTEM,
                    AID_SYSTEM,
                    &format!("{}/{}", system_ce_path, sub),
                ) {
                    return false;
                }
            }

            let vendor_ce_path = build_data_vendor_ce_path(user_id);
            if !prepare_dir(
                sehandle,
                0o700,
                AID_SYSTEM,
                AID_SYSTEM,
                &format!("{}/facedata", vendor_ce_path),
            ) {
                return false;
            }
            if !prepare_dir(
                sehandle,
                0o700,
                AID_WIFI,
                AID_WIFI,
                &format!("{}/wifi", vendor_ce_path),
            ) {
                return false;
            }
            if !prepare_dir(
                sehandle,
                0o700,
                AID_WIFI,
                AID_WIFI,
                &format!("{}/wifi/wpa", vendor_ce_path),
            ) {
                return false;
            }

            let profcollectd_ce_path = format!("{}/profcollectd", misc_ce_path);
            if !prepare_dir_for_user(
                sehandle,
                0o2770,
                AID_PROFCOLLECTD,
                AID_SYSTEM,
                &profcollectd_ce_path,
                uid_val,
            ) {
                return false;
            }
        }
    }

    true
}

fn destroy_subdirs(volume_uuid: &str, user_id: i32, flags: i32) -> bool {
    let mut res = true;
    if (flags & STORAGE_FLAG_CE) != 0 {
        res &= rmrf_contents(&build_data_misc_ce_path(volume_uuid, user_id));
        if volume_uuid.is_empty() {
            res &= rmrf_contents(&build_data_vendor_ce_path(user_id));
        }
    }
    if (flags & STORAGE_FLAG_DE) != 0 {
        res &= rmrf_contents(&build_data_misc_de_path(volume_uuid, user_id));
        if volume_uuid.is_empty() {
            res &= rmrf_contents(&build_data_vendor_de_path(user_id));
        }
    }
    res
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().collect();
    let progname = raw_args.first().map(|s| s.as_str()).unwrap_or("vold_prepare_subdirs");
    let args = &raw_args[1..];

    if args.len() != 4 || !valid_uuid(&args[1]) || !small_int(&args[2]) || !small_int(&args[3]) {
        usage(progname);
        return ExitCode::from(255);
    }

    let volume_uuid = &args[1];
    let Ok(user_id) = args[2].parse::<i32>() else {
        usage(progname);
        return ExitCode::from(255);
    };
    let Ok(flags) = args[3].parse::<i32>() else {
        usage(progname);
        return ExitCode::from(255);
    };

    let ok = match args[0].as_str() {
        "prepare" => prepare_subdirs(volume_uuid, user_id, flags),
        "destroy" => destroy_subdirs(volume_uuid, user_id, flags),
        _ => {
            usage(progname);
            return ExitCode::from(255);
        }
    };

    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(255)
    }
}

#[allow(unused_imports)]
const _: () = {
    let _ = ptr::null::<c_char>();
    let _ = CStr::from_bytes_with_nul;
};
