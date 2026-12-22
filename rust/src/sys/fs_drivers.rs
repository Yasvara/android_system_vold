// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust filesystem drivers (`ext4`, `f2fs`, `exfat`, `vfat`, `iso9660`, `ntfs`) for `vold`.
//!
//! Mirrors `src/system/vold/fs/{Ext4,F2fs,Exfat,Vfat,Iso9660,Ntfs}.cpp` using
//! `sys::exec::{fork_execvp, fork_execvp_timeout, fork_timeout}` and raw Linux `mount(2)`.

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};
use std::path::Path;
use std::thread;
use std::time::Duration;

use super::exec::{fork_execvp, fork_execvp_timeout, fork_timeout};
use super::selinux::{fsck_context, fsck_untrusted_context};
use super::utils::{get_bool_property, is_filesystem_supported};
use super::{VoldError, VoldResult};

const MS_RDONLY: c_ulong = 1 << 0;
const MS_NOSUID: c_ulong = 1 << 1;
const MS_NODEV: c_ulong = 1 << 2;
const MS_NOEXEC: c_ulong = 1 << 3;
const MS_REMOUNT: c_ulong = 1 << 5;
const MS_DIRSYNC: c_ulong = 1 << 7;
const MS_NOATIME: c_ulong = 1 << 10;

const X_OK: c_int = 1;
const F_OK: c_int = 0;

const EIO: i32 = 5;
const ENOENT: i32 = 2;
const EROFS: i32 = 30;
const ENOTTY: i32 = 25;
const ENODATA: i32 = 61;
const EOPNOTSUPP: i32 = 95;
const ETIMEDOUT: i32 = 110;

const AID_MEDIA_RW: u32 = 1023;
const UNTRUSTED_FSCK_TIMEOUT: Duration = Duration::from_secs(45);
const UNTRUSTED_MOUNT_TIMEOUT: Duration = Duration::from_secs(20);

const _SC_PAGESIZE: c_int = 30;

extern "C" {
    fn access(pathname: *const c_char, mode: c_int) -> c_int;
    fn mount(
        source: *const c_char,
        target: *const c_char,
        filesystemtype: *const c_char,
        mountflags: c_ulong,
        data: *const c_void,
    ) -> c_int;
    fn umount(target: *const c_char) -> c_int;
    fn chown(pathname: *const c_char, owner: c_uint, group: c_uint) -> c_int;
    fn chmod(pathname: *const c_char, mode: c_uint) -> c_int;
    fn mkdir(pathname: *const c_char, mode: c_uint) -> c_int;
    fn unlink(pathname: *const c_char) -> c_int;
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    fn time(tloc: *mut i64) -> i64;
    fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
}

/// POSIX `struct tm` (glibc and Android Bionic 64-bit Linux ABI).
#[repr(C)]
#[derive(Default)]
struct Tm {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
    tm_gmtoff: c_long,
    tm_zone: *const c_char,
}

#[inline]
fn is_executable(path: &str) -> bool {
    let Ok(c_path) = CString::new(path) else {
        return false;
    };
    unsafe { access(c_path.as_ptr(), X_OK) == 0 }
}

#[inline]
fn raw_mount(
    source: &str,
    target: &str,
    fstype: &str,
    flags: c_ulong,
    data: &str,
) -> Result<(), i32> {
    let c_src = CString::new(source).map_err(|_| 22)?;
    let c_tgt = CString::new(target).map_err(|_| 22)?;
    let c_fs = CString::new(fstype).map_err(|_| 22)?;
    let c_data = CString::new(data).map_err(|_| 22)?;
    let rc = unsafe {
        mount(
            c_src.as_ptr(),
            c_tgt.as_ptr(),
            c_fs.as_ptr(),
            flags,
            c_data.as_ptr() as *const c_void,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(VoldError::last_errno().raw_errno().unwrap_or(EIO))
    }
}

#[inline]
fn kernel_page_size() -> usize {
    let ps = unsafe { sysconf(_SC_PAGESIZE) };
    if ps > 0 {
        ps as usize
    } else {
        4096
    }
}

// =============================================================================
// ext4
// =============================================================================

pub mod ext4 {
    use super::*;

    const RESIZEFS_PATH: &str = "/system/bin/resize2fs";
    const MKFS_PATH: &str = "/system/bin/mke2fs";
    const FSCK_PATH: &str = "/system/bin/e2fsck";

    pub fn is_supported() -> bool {
        is_executable(MKFS_PATH) && is_executable(FSCK_PATH) && is_filesystem_supported("ext4")
    }

    pub fn check(source: &str, target: &str, trusted: bool) -> VoldResult<()> {
        let tmpmnt_flags = MS_NOATIME | MS_NOEXEC | MS_NOSUID;
        if raw_mount(source, target, "ext4", tmpmnt_flags, "errors=remount-ro").is_ok() {
            if let Ok(c_target) = CString::new(target) {
                for _ in 0..5 {
                    if unsafe { umount(c_target.as_ptr()) } == 0 {
                        break;
                    }
                    thread::sleep(Duration::from_secs(1));
                }
            }
        }

        if !is_executable(FSCK_PATH) {
            return Ok(());
        }

        let cmd = vec![FSCK_PATH.to_string(), "-y".to_string(), source.to_string()];
        let ctx = if trusted {
            fsck_context()
        } else {
            fsck_untrusted_context()
        };
        let rc = fork_execvp(&cmd, None, ctx.as_deref())?;
        if rc == 0 || rc == 1 {
            Ok(())
        } else {
            Err(VoldError::ExitStatus(rc))
        }
    }

    pub fn mount(
        source: &str,
        target: &str,
        ro: bool,
        remount: bool,
        executable: bool,
        opts: &str,
        trusted: bool,
        portable: bool,
    ) -> VoldResult<()> {
        let mut data = opts.to_string();
        if portable {
            if !data.is_empty() {
                data.push(',');
            }
            data.push_str("context=u:object_r:sdcard_posix:s0");
        }

        let mut flags = MS_NOATIME | MS_NODEV | MS_NOSUID;
        if !trusted {
            flags |= MS_DIRSYNC;
        }
        if !executable {
            flags |= MS_NOEXEC;
        }
        if ro {
            flags |= MS_RDONLY;
        }
        if remount {
            flags |= MS_REMOUNT;
        }

        let mut res = raw_mount(source, target, "ext4", flags, &data);
        if portable && res.is_ok() {
            if let Ok(c_tgt) = CString::new(target) {
                unsafe {
                    let _ = chown(c_tgt.as_ptr(), AID_MEDIA_RW, AID_MEDIA_RW);
                    let _ = chmod(c_tgt.as_ptr(), 0o775);
                }
            }
        }
        if res == Err(EROFS) {
            res = raw_mount(source, target, "ext4", flags | MS_RDONLY, &data);
        }
        res.map_err(VoldError::Errno)
    }

    pub fn resize(source: &str, num_sectors: u64) -> VoldResult<()> {
        let cmd = vec![
            RESIZEFS_PATH.to_string(),
            "-f".to_string(),
            source.to_string(),
            num_sectors.to_string(),
        ];
        let rc = fork_execvp(&cmd, None, None)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::ExitStatus(rc))
        }
    }

    pub fn format(
        source: &str,
        num_sectors: u64,
        target: &str,
        fbe_enabled: bool,
    ) -> VoldResult<()> {
        let mut cmd = vec![
            MKFS_PATH.to_string(),
            "-b".to_string(),
            "4096".to_string(),
            "-t".to_string(),
            "ext4".to_string(),
            "-M".to_string(),
            target.to_string(),
        ];

        let needs_casefold = get_bool_property("external_storage.casefold.enabled", false);
        let needs_projid = true;

        if needs_projid {
            cmd.push("-I".to_string());
            cmd.push("512".to_string());
        }

        let mut options = String::from("has_journal");
        if get_bool_property("vold.has_quota", false) {
            options.push_str(",quota");
        }
        if fbe_enabled {
            options.push_str(",encrypt");
        }
        if needs_casefold {
            options.push_str(",casefold");
        }
        cmd.push("-O".to_string());
        cmd.push(options);

        if needs_casefold || needs_projid {
            cmd.push("-E".to_string());
            let mut extopts = String::new();
            if needs_casefold {
                extopts.push_str("encoding=utf8,");
            }
            if needs_projid {
                extopts.push_str("quotatype=usrquota:grpquota:prjquota,");
            }
            cmd.push(extopts);
        }

        cmd.push(source.to_string());
        if num_sectors > 0 {
            cmd.push((num_sectors * (4096 / 512)).to_string());
        }

        let rc = fork_execvp(&cmd, None, None)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::ExitStatus(rc))
        }
    }
}

// =============================================================================
// f2fs
// =============================================================================

pub mod f2fs {
    use super::*;

    const MKFS_PATH: &str = "/system/bin/make_f2fs";
    const FSCK_PATH: &str = "/system/bin/fsck.f2fs";
    const SECTOR_SIZE: i64 = 4096;

    const O_RDONLY: c_int = 0;
    const O_RDWR: c_int = 2;
    const O_CLOEXEC: c_int = 0o2000000;

    /// Linux `<linux/f2fs.h>` device aliasing ioctls.
    const F2FS_IOC_RESERVE_DEV_ALIAS: c_ulong = 0x0000_f51c;
    const F2FS_IOC_RELEASE_DEV_ALIAS: c_ulong = 0x0000_f51d;
    const F2FS_IOC_GET_DEV_ALIAS_STATUS: c_ulong = 0x8004_f51e;

    pub const F2FS_DEV_ALIAS_STATUS_RELEASED: i32 = 0;
    pub const F2FS_DEV_ALIAS_STATUS_RESERVED: i32 = 1;

    pub fn is_supported() -> bool {
        is_executable(MKFS_PATH) && is_executable(FSCK_PATH) && is_filesystem_supported("f2fs")
    }

    pub fn check(source: &str, trusted: bool) -> VoldResult<()> {
        let cmd = vec![FSCK_PATH.to_string(), "-a".to_string(), source.to_string()];
        let ctx = if trusted {
            fsck_context()
        } else {
            fsck_untrusted_context()
        };
        let rc = fork_execvp(&cmd, None, ctx.as_deref())?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::ExitStatus(rc))
        }
    }

    pub fn mount(
        source: &str,
        target: &str,
        opts: &str,
        trusted: bool,
        portable: bool,
    ) -> VoldResult<()> {
        let mut data = opts.to_string();
        if portable {
            if !data.is_empty() {
                data.push(',');
            }
            data.push_str("context=u:object_r:sdcard_posix:s0");
        }

        let mut flags = MS_NOATIME | MS_NODEV | MS_NOSUID;
        if !trusted {
            flags |= MS_DIRSYNC;
        }

        let mut res = raw_mount(source, target, "f2fs", flags, &data);
        if portable && res.is_ok() {
            if let Ok(c_tgt) = CString::new(target) {
                unsafe {
                    let _ = chown(c_tgt.as_ptr(), AID_MEDIA_RW, AID_MEDIA_RW);
                    let _ = chmod(c_tgt.as_ptr(), 0o775);
                }
            }
        }
        if res == Err(EROFS) {
            res = raw_mount(source, target, "f2fs", flags | MS_RDONLY, &data);
        }
        res.map_err(VoldError::Errno)
    }

    pub fn format(
        source: &str,
        is_zoned: bool,
        user_devices: &[String],
        device_aliased: &[bool],
        length: i64,
    ) -> VoldResult<()> {
        let mut cmd = vec![
            MKFS_PATH.to_string(),
            "-f".to_string(),
            "-d1".to_string(),
            "-g".to_string(),
            "android".to_string(),
        ];

        if get_bool_property("vold.has_compress", false) {
            cmd.push("-O".to_string());
            cmd.push("compression".to_string());
            cmd.push("-O".to_string());
            cmd.push("extra_attr".to_string());
        }

        if get_bool_property("external_storage.packedssa.enabled", false) {
            cmd.push("-O".to_string());
            cmd.push("packed_ssa".to_string());
        }

        if get_bool_property("external_storage.casefold.enabled", false) {
            cmd.push("-O".to_string());
            cmd.push("casefold".to_string());
            cmd.push("-C".to_string());
            cmd.push("utf8".to_string());
        }

        if is_zoned {
            cmd.push("-m".to_string());
        }

        for (i, dev) in user_devices.iter().enumerate() {
            cmd.push("-c".to_string());
            let aliased = device_aliased.get(i).copied().unwrap_or(false);
            if aliased {
                let fname = Path::new(dev)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                cmd.push(format!("{}@{}", dev, fname));
            } else {
                cmd.push(dev.clone());
            }
        }

        cmd.push("-b".to_string());
        cmd.push(kernel_page_size().to_string());
        cmd.push(source.to_string());

        if length != 0 {
            cmd.push((length / SECTOR_SIZE).to_string());
        }

        let rc = fork_execvp(&cmd, None, None)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::ExitStatus(rc))
        }
    }

    /// Reserves or releases F2FS device aliasing space on `alias_file_path` (e.g. `/data/<dev>`).
    pub fn control_aliasing_space(alias_file_path: &str, allocate: bool) -> VoldResult<()> {
        let c_path = CString::new(alias_file_path)
            .map_err(|_| VoldError::InvalidInput("NUL byte in alias path".to_string()))?;
        let fd = unsafe { open(c_path.as_ptr(), O_RDWR | O_CLOEXEC) };
        if fd < 0 {
            return Err(VoldError::last_errno());
        }

        if allocate {
            let rc = unsafe { ioctl(fd, F2FS_IOC_RESERVE_DEV_ALIAS) };
            let err = if rc < 0 {
                Some(VoldError::last_errno())
            } else {
                None
            };
            unsafe {
                let _ = close(fd);
            }
            if let Some(e) = err {
                if matches!(e.raw_errno(), Some(ENOTTY) | Some(EOPNOTSUPP)) {
                    return Err(VoldError::Errno(EOPNOTSUPP));
                }
                return Err(e);
            }
            Ok(())
        } else {
            let rc = unsafe { ioctl(fd, F2FS_IOC_RELEASE_DEV_ALIAS) };
            if rc == 0 {
                unsafe {
                    let _ = close(fd);
                }
                return Ok(());
            }
            let err = VoldError::last_errno();
            unsafe {
                let _ = close(fd);
            }
            if matches!(err.raw_errno(), Some(ENOTTY) | Some(EOPNOTSUPP)) {
                if unsafe { unlink(c_path.as_ptr()) } != 0 {
                    return Err(VoldError::last_errno());
                }
                return Ok(());
            }
            Err(err)
        }
    }

    /// Queries the F2FS device aliasing state on `alias_file_path`.
    pub fn get_aliasing_state(alias_file_path: &str) -> VoldResult<i32> {
        let c_path = CString::new(alias_file_path)
            .map_err(|_| VoldError::InvalidInput("NUL byte in alias path".to_string()))?;
        let fd = unsafe { open(c_path.as_ptr(), O_RDONLY | O_CLOEXEC) };
        if fd < 0 {
            let err = VoldError::last_errno();
            if err.raw_errno() == Some(ENOENT) {
                return Ok(F2FS_DEV_ALIAS_STATUS_RELEASED);
            }
            return Err(err);
        }

        let mut state: u32 = 0;
        let rc = unsafe { ioctl(fd, F2FS_IOC_GET_DEV_ALIAS_STATUS, &mut state as *mut u32) };
        let err = if rc < 0 {
            Some(VoldError::last_errno())
        } else {
            None
        };
        unsafe {
            let _ = close(fd);
        }

        if let Some(e) = err {
            if matches!(e.raw_errno(), Some(ENOTTY) | Some(EOPNOTSUPP)) {
                return Ok(F2FS_DEV_ALIAS_STATUS_RESERVED);
            }
            return Err(e);
        }
        Ok(state as i32)
    }
}

// =============================================================================
// exfat
// =============================================================================

pub mod exfat {
    use super::*;

    const MKFS_PATH: &str = "/system/bin/mkfs.exfat";
    const FSCK_PATH: &str = "/system/bin/fsck.exfat";

    pub fn is_supported() -> bool {
        is_executable(MKFS_PATH) && is_executable(FSCK_PATH) && is_filesystem_supported("exfat")
    }

    pub fn check(source: &str) -> VoldResult<()> {
        let cmd = vec![FSCK_PATH.to_string(), "-y".to_string(), source.to_string()];
        let ctx = fsck_untrusted_context();
        let rc = fork_execvp_timeout(&cmd, UNTRUSTED_FSCK_TIMEOUT, ctx.as_deref())?;
        if rc == 0 || rc == 1 {
            Ok(())
        } else if rc == ETIMEDOUT {
            Err(VoldError::Timeout)
        } else {
            Err(VoldError::Errno(EIO))
        }
    }

    pub fn mount(
        source: &str,
        target: &str,
        owner_uid: i32,
        owner_gid: i32,
        perm_mask: i32,
    ) -> VoldResult<()> {
        // Prepare all CStrings before fork() so the child does zero heap allocation.
        let c_src = CString::new(source).map_err(|_| VoldError::Errno(22))?;
        let c_tgt = CString::new(target).map_err(|_| VoldError::Errno(22))?;
        let c_fs = CString::new("exfat").map_err(|_| VoldError::Errno(22))?;
        let data = format!(
            "uid={},gid={},fmask={:o},dmask={:o}",
            owner_uid, owner_gid, perm_mask, perm_mask
        );
        let c_data = CString::new(data).map_err(|_| VoldError::Errno(22))?;
        let base_flags = MS_NODEV | MS_NOSUID | MS_DIRSYNC | MS_NOATIME | MS_NOEXEC;

        let rc = fork_timeout(UNTRUSTED_MOUNT_TIMEOUT, || {
            let r1 = unsafe {
                super::mount(
                    c_src.as_ptr(),
                    c_tgt.as_ptr(),
                    c_fs.as_ptr(),
                    base_flags,
                    c_data.as_ptr() as *const c_void,
                )
            };
            if r1 == 0 {
                return 0;
            }
            let r2 = unsafe {
                super::mount(
                    c_src.as_ptr(),
                    c_tgt.as_ptr(),
                    c_fs.as_ptr(),
                    base_flags | MS_RDONLY,
                    c_data.as_ptr() as *const c_void,
                )
            };
            if r2 == 0 {
                return 0;
            }
            let err = VoldError::last_errno().raw_errno().unwrap_or(EIO);
            err.clamp(1, 125)
        })?;
        if rc == 0 {
            Ok(())
        } else if rc == ETIMEDOUT {
            Err(VoldError::Timeout)
        } else {
            Err(VoldError::Errno(rc))
        }
    }

    pub fn format(source: &str) -> VoldResult<()> {
        let cmd = vec![
            MKFS_PATH.to_string(),
            "-n".to_string(),
            "External".to_string(),
            source.to_string(),
        ];
        let rc = fork_execvp(&cmd, None, None)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::Errno(EIO))
        }
    }
}

// =============================================================================
// vfat
// =============================================================================

pub mod vfat {
    use super::*;

    const MKFS_PATH: &str = "/system/bin/newfs_msdos";
    const FSCK_PATH: &str = "/system/bin/fsck_msdos";

    pub fn is_supported() -> bool {
        is_executable(MKFS_PATH) && is_executable(FSCK_PATH) && is_filesystem_supported("vfat")
    }

    pub fn check(source: &str) -> VoldResult<()> {
        let mut pass = 1u32;
        let ctx = fsck_untrusted_context();
        loop {
            let cmd = vec![
                FSCK_PATH.to_string(),
                "-p".to_string(),
                "-f".to_string(),
                "-y".to_string(),
                source.to_string(),
            ];
            let rc = match fork_execvp_timeout(&cmd, UNTRUSTED_FSCK_TIMEOUT, ctx.as_deref()) {
                Ok(code) => code,
                Err(_) => return Err(VoldError::Errno(EIO)),
            };

            match rc {
                0 => return Ok(()),
                1 => return Err(VoldError::Errno(EIO)),
                2 | 8 => return Err(VoldError::Errno(ENODATA)),
                4 => {
                    if pass <= 3 {
                        pass += 1;
                        continue;
                    }
                    return Err(VoldError::Errno(EIO));
                }
                code if code == ETIMEDOUT => return Err(VoldError::Timeout),
                _ => return Err(VoldError::Errno(EIO)),
            }
        }
    }

    fn current_utc_offset_minutes() -> i16 {
        let mut now: i64 = 0;
        let mut tm = Tm::default();
        unsafe {
            now = time(&mut now);
            let _ = localtime_r(&now, &mut tm);
        }
        (tm.tm_gmtoff / 60) as i16
    }

    #[allow(clippy::too_many_arguments)]
    fn do_mount(
        source: &str,
        target: &str,
        ro: bool,
        remount: bool,
        executable: bool,
        owner_uid: i32,
        owner_gid: i32,
        perm_mask: i32,
        create_lost: bool,
    ) -> i32 {
        let mut flags = MS_NODEV | MS_NOSUID | MS_DIRSYNC | MS_NOATIME;
        if !executable {
            flags |= MS_NOEXEC;
        }
        if ro {
            flags |= MS_RDONLY;
        }
        if remount {
            flags |= MS_REMOUNT;
        }

        let offset_min = current_utc_offset_minutes();
        let data = format!(
            "utf8,uid={},gid={},fmask={:o},dmask={:o},shortname=mixed,time_offset={}",
            owner_uid, owner_gid, perm_mask, perm_mask, offset_min
        );

        let mut res = raw_mount(source, target, "vfat", flags, &data);
        if res == Err(EROFS) {
            res = raw_mount(source, target, "vfat", flags | MS_RDONLY, &data);
        }

        if res.is_ok() && create_lost {
            let lost_path = format!("{}/LOST.DIR", target);
            if let Ok(c_lost) = CString::new(lost_path) {
                unsafe {
                    if access(c_lost.as_ptr(), F_OK) != 0 {
                        let _ = mkdir(c_lost.as_ptr(), 0o755);
                    }
                }
            }
        }

        if res.is_ok() {
            0
        } else {
            1
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mount(
        source: &str,
        target: &str,
        ro: bool,
        remount: bool,
        executable: bool,
        owner_uid: i32,
        owner_gid: i32,
        perm_mask: i32,
        create_lost: bool,
    ) -> VoldResult<()> {
        let rc = fork_timeout(UNTRUSTED_MOUNT_TIMEOUT, || {
            do_mount(
                source, target, ro, remount, executable, owner_uid, owner_gid, perm_mask,
                create_lost,
            )
        })?;
        if rc == 0 {
            Ok(())
        } else if rc == ETIMEDOUT {
            Err(VoldError::Timeout)
        } else {
            Err(VoldError::ExitStatus(rc))
        }
    }

    pub fn format(source: &str, num_sectors: u64) -> VoldResult<()> {
        let mut cmd = vec![
            MKFS_PATH.to_string(),
            "-O".to_string(),
            "android".to_string(),
            "-A".to_string(),
        ];
        if num_sectors > 0 {
            cmd.push("-s".to_string());
            cmd.push(num_sectors.to_string());
        }
        cmd.push(source.to_string());

        let ctx = fsck_untrusted_context();
        let rc = fork_execvp(&cmd, None, ctx.as_deref())?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::Errno(EIO))
        }
    }
}

// =============================================================================
// iso9660 / udf
// =============================================================================

pub mod iso9660 {
    use super::*;

    pub fn is_iso9660_supported() -> bool {
        is_filesystem_supported("iso9660")
    }

    pub fn is_udf_supported() -> bool {
        is_filesystem_supported("udf")
    }

    pub fn mount(source: &str, target: &str, owner_uid: i32, owner_gid: i32) -> VoldResult<()> {
        let flags = MS_NODEV | MS_NOEXEC | MS_NOSUID | MS_RDONLY;
        let data = format!("uid={},gid={}", owner_uid, owner_gid);
        if raw_mount(source, target, "iso9660", flags, &data).is_ok() {
            return Ok(());
        }
        raw_mount(source, target, "udf", flags, &data).map_err(VoldError::Errno)
    }
}

// =============================================================================
// ntfs
// =============================================================================

pub mod ntfs {
    use super::*;

    const MKFS_PATH: &str = "/system/bin/mkfs.ntfs";
    const FSCK_PATH: &str = "/system/bin/fsck.ntfs";
    const MOUNT_PATH: &str = "/system/bin/mount.ntfs";

    pub fn is_supported() -> bool {
        is_executable(MKFS_PATH)
            && is_executable(FSCK_PATH)
            && is_executable(MOUNT_PATH)
            && is_filesystem_supported("ntfs")
    }

    pub fn check(source: &str) -> VoldResult<()> {
        let cmd = vec![FSCK_PATH.to_string(), "-n".to_string(), source.to_string()];
        let ctx = fsck_untrusted_context();
        let rc = fork_execvp(&cmd, None, ctx.as_deref())?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::Errno(EIO))
        }
    }

    pub fn mount(
        source: &str,
        target: &str,
        owner_uid: i32,
        owner_gid: i32,
        perm_mask: i32,
    ) -> VoldResult<()> {
        let mount_data = format!(
            "utf8,uid={},gid={},fmask={:o},dmask={:o},shortname=mixed,nodev,nosuid,dirsync,noatime,noexec",
            owner_uid, owner_gid, perm_mask, perm_mask
        );
        let cmd = vec![
            MOUNT_PATH.to_string(),
            "-o".to_string(),
            mount_data,
            source.to_string(),
            target.to_string(),
        ];
        let rc = fork_execvp(&cmd, None, None)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::Errno(EIO))
        }
    }

    pub fn format(source: &str) -> VoldResult<()> {
        let cmd = vec![MKFS_PATH.to_string(), source.to_string()];
        let rc = fork_execvp(&cmd, None, None)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(VoldError::Errno(EIO))
        }
    }
}
