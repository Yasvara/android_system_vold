// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Core OS, filesystem, block device, random, and property utilities for Pure Rust `vold`.
//!
//! Mirrors `system/vold/Utils.cpp` and `system/vold/RandUtils.cpp` with zero external crates.

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};
use std::fs;
use std::io::Read;
use std::mem::MaybeUninit;
use std::path::Path;
use std::ptr;
use std::thread;
use std::time::{Duration, Instant};

use super::exec::fork_execvp;
use super::process::{kill_processes_with_open_files, sleep_on_unmount_enabled, SIGINT, SIGKILL, SIGTERM};
use super::selinux::{blkid_context, blkid_untrusted_context, FsCreateConGuard};
use super::{VoldError, VoldResult};

const BLKID_PATH: &str = "/system/bin/blkid";

const O_RDONLY: c_int = 0;
const O_WRONLY: c_int = 1;
const O_RDWR: c_int = 2;
const O_CREAT: c_int = 0o100;
const O_TRUNC: c_int = 0o1000;
const O_NONBLOCK: c_int = 0o4000;
const O_CLOEXEC: c_int = 0o2000000;

#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_DIRECTORY: c_int = 0o40000;
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECTORY: c_int = 0o200000;

const S_IFMT: u32 = 0o170000;
const S_IFDIR: u32 = 0o040000;
const S_IFBLK: u32 = 0o060000;
const S_IFLNK: u32 = 0o120000;

const MS_BIND: c_ulong = 4096;
const MNT_DETACH: c_int = 2;
const UMOUNT_NOFOLLOW: c_int = 8;

const BLKGETSIZE64: c_ulong = 0x8008_1272;
const BLKDISCARD: c_ulong = 0x0000_1277;
const FS_IOC_GETFLAGS: c_ulong = 0x8008_6601;
const FS_IOC_SETFLAGS: c_ulong = 0x4008_6602;

const F_OK: c_int = 0;

const ENOENT: i32 = 2;
const EINTR: i32 = 4;
const EIO: i32 = 5;
const EEXIST: i32 = 17;
const EINVAL: i32 = 22;
const EROFS: i32 = 30;
const ENOSYS: i32 = 38;

#[cfg(target_arch = "aarch64")]
const SYS_GETRANDOM: c_long = 278;
#[cfg(target_arch = "x86_64")]
const SYS_GETRANDOM: c_long = 318;
#[cfg(target_arch = "arm")]
const SYS_GETRANDOM: c_long = 384;
#[cfg(target_arch = "riscv64")]
const SYS_GETRANDOM: c_long = 278;

#[repr(C)]
struct Statvfs {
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
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn fsync(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn mknod(pathname: *const c_char, mode: c_uint, dev: u64) -> c_int;
    fn unlink(pathname: *const c_char) -> c_int;
    fn symlink(target: *const c_char, linkpath: *const c_char) -> c_int;
    fn mkdir(pathname: *const c_char, mode: c_uint) -> c_int;
    fn chmod(pathname: *const c_char, mode: c_uint) -> c_int;
    fn chown(pathname: *const c_char, owner: c_uint, group: c_uint) -> c_int;
    fn access(pathname: *const c_char, mode: c_int) -> c_int;
    fn mount(
        source: *const c_char,
        target: *const c_char,
        filesystemtype: *const c_char,
        mountflags: c_ulong,
        data: *const c_void,
    ) -> c_int;
    fn umount2(target: *const c_char, flags: c_int) -> c_int;
    fn statvfs(path: *const c_char, buf: *mut Statvfs) -> c_int;
    fn syscall(number: c_long, ...) -> c_long;

    #[cfg(target_os = "android")]
    fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
    #[cfg(target_os = "android")]
    fn __system_property_set(key: *const c_char, value: *const c_char) -> c_int;
}

#[inline]
fn retry_eintr<F: FnMut() -> c_int>(mut f: F) -> c_int {
    loop {
        let rc = f();
        if rc < 0 && VoldError::last_errno().raw_errno() == Some(EINTR) {
            continue;
        }
        return rc;
    }
}

/// Filesystem metadata parsed from `/system/bin/blkid` output.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FsMetadata {
    pub fs_type: String,
    pub fs_uuid: String,
    pub fs_label: String,
}

/// Extracts `KEY="VALUE"` from a single `blkid` output line. Mirrors `FindValue`.
pub fn find_value(raw: &str, key: &str) -> Option<String> {
    if key.is_empty() {
        return None;
    }
    let needle = format!("{}=\"", key);
    let mut search_from = 0usize;
    while let Some(rel) = raw[search_from..].find(&needle) {
        let pos = search_from + rel;
        // Ensure key starts at beginning of line or after whitespace.
        let boundary_ok = pos == 0 || raw.as_bytes()[pos - 1].is_ascii_whitespace();
        let val_start = pos + needle.len();
        if boundary_ok {
            if let Some(end_rel) = raw[val_start..].find('"') {
                return Some(raw[val_start..val_start + end_rel].to_string());
            }
            return None;
        }
        search_from = val_start;
    }
    None
}

fn read_metadata_inner(path: &str, untrusted: bool) -> VoldResult<FsMetadata> {
    let cmd = vec![
        BLKID_PATH.to_string(),
        "-c".to_string(),
        "/dev/null".to_string(),
        "-s".to_string(),
        "TYPE".to_string(),
        "-s".to_string(),
        "UUID".to_string(),
        "-s".to_string(),
        "LABEL".to_string(),
        path.to_string(),
    ];

    let ctx = if untrusted {
        blkid_untrusted_context()
    } else {
        blkid_context()
    };

    let mut output = Vec::new();
    let rc = fork_execvp(&cmd, Some(&mut output), ctx.as_deref())?;
    if rc != 0 {
        return Err(VoldError::ExitStatus(rc));
    }

    let mut meta = FsMetadata::default();
    for line in &output {
        if let Some(v) = find_value(line, "TYPE") {
            meta.fs_type = v;
        }
        if let Some(v) = find_value(line, "UUID") {
            meta.fs_uuid = v;
        }
        if let Some(v) = find_value(line, "LABEL") {
            meta.fs_label = v;
        }
    }
    Ok(meta)
}

/// Reads filesystem `TYPE`, `UUID`, and `LABEL` from a trusted block device using `blkid`.
pub fn read_metadata(path: &str) -> VoldResult<FsMetadata> {
    read_metadata_inner(path, false)
}

/// Reads filesystem `TYPE`, `UUID`, and `LABEL` from an untrusted block device using `blkid`.
pub fn read_metadata_untrusted(path: &str) -> VoldResult<FsMetadata> {
    read_metadata_inner(path, true)
}

/// Sets ext4/f2fs inode attribute flags via `FS_IOC_GETFLAGS` / `FS_IOC_SETFLAGS`.
pub fn set_attrs(path: &str, attrs: u32) -> VoldResult<()> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    let fd = retry_eintr(|| unsafe { open(c_path.as_ptr(), O_RDONLY | O_NONBLOCK | O_CLOEXEC) });
    if fd < 0 {
        return Err(VoldError::last_errno());
    }

    let mut flags: c_ulong = 0;
    let res = unsafe {
        if ioctl(fd, FS_IOC_GETFLAGS, &mut flags as *mut c_ulong) != 0 {
            Err(VoldError::last_errno())
        } else if (flags & (attrs as c_ulong)) == (attrs as c_ulong) {
            Ok(())
        } else {
            flags |= attrs as c_ulong;
            if ioctl(fd, FS_IOC_SETFLAGS, &flags as *const c_ulong) != 0 {
                Err(VoldError::last_errno())
            } else {
                Ok(())
            }
        }
    };
    unsafe {
        let _ = close(fd);
    }
    res
}

/// Creates/prepares a directory with SELinux `setfscreatecon`, mode, uid, gid, and optional
/// inode attrs (`FS_IOC_SETFLAGS`). Mirrors `android::vold::PrepareDir`.
pub fn prepare_dir(path: &str, mode: u32, uid: u32, gid: u32, attrs: u32) -> VoldResult<()> {
    let _guard = FsCreateConGuard::enter(path, S_IFDIR)?;
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;

    if unsafe { mkdir(c_path.as_ptr(), mode as c_uint) } != 0 {
        let err = VoldError::last_errno();
        if err.raw_errno() != Some(EEXIST) {
            return Err(err);
        }
    }
    if unsafe { chmod(c_path.as_ptr(), mode as c_uint) } != 0 {
        return Err(VoldError::last_errno());
    }
    if unsafe { chown(c_path.as_ptr(), uid as c_uint, gid as c_uint) } != 0 {
        return Err(VoldError::last_errno());
    }
    if attrs != 0 {
        set_attrs(path, attrs)?;
    }
    Ok(())
}

/// Creates a block device node at `path` with mode `0660 | S_IFBLK` under the looked-up
/// SELinux `setfscreatecon`. Mirrors `android::vold::CreateDeviceNode`.
pub fn create_device_node(path: &str, dev: u64) -> VoldResult<()> {
    let _guard = FsCreateConGuard::enter(path, S_IFBLK)?;
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;

    if unsafe { mknod(c_path.as_ptr(), (0o660 | S_IFBLK) as c_uint, dev) } < 0 {
        let err = VoldError::last_errno();
        if err.raw_errno() != Some(EEXIST) {
            return Err(err);
        }
    }
    Ok(())
}

/// Removes a device node via `unlink(2)`. Mirrors `android::vold::DestroyDeviceNode`.
pub fn destroy_device_node(path: &str) -> VoldResult<()> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    if retry_eintr(|| unsafe { unlink(c_path.as_ptr()) }) != 0 {
        return Err(VoldError::last_errno());
    }
    Ok(())
}

fn try_umount_nofollow(c_path: &CString) -> Result<(), VoldError> {
    if unsafe { umount2(c_path.as_ptr(), UMOUNT_NOFOLLOW) } == 0 {
        return Ok(());
    }
    let err = VoldError::last_errno();
    if matches!(err.raw_errno(), Some(EINVAL) | Some(ENOENT)) {
        Ok(())
    } else {
        Err(err)
    }
}

/// Unmounts `path`, escalating `SIGINT` -> `SIGTERM` -> `SIGKILL` against processes holding
/// open files on `path`. Mirrors `android::vold::ForceUnmount`.
pub fn force_unmount(path: &str) -> VoldResult<()> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    if try_umount_nofollow(&c_path).is_ok() {
        return Ok(());
    }

    let sleep_unmount = sleep_on_unmount_enabled();
    if sleep_unmount {
        thread::sleep(Duration::from_secs(5));
    }

    let prefixes = [path.to_string()];
    for sig in [SIGINT, SIGTERM, SIGKILL] {
        let _ = kill_processes_with_open_files(&prefixes, sig, true);
        if sleep_unmount {
            thread::sleep(Duration::from_secs(5));
        }
        if try_umount_nofollow(&c_path).is_ok() {
            return Ok(());
        }
    }

    try_umount_nofollow(&c_path)
}

/// Detaches a mount tree via `umount2(mount_point, MNT_DETACH)`. Mirrors `UnmountTree`.
pub fn unmount_tree(mount_point: &str) -> VoldResult<()> {
    let c_path = CString::new(mount_point)
        .map_err(|_| VoldError::InvalidInput("NUL byte in mount_point".to_string()))?;
    if retry_eintr(|| unsafe { umount2(c_path.as_ptr(), MNT_DETACH) }) < 0 {
        let err = VoldError::last_errno();
        if !matches!(err.raw_errno(), Some(EINVAL) | Some(ENOENT)) {
            return Err(err);
        }
    }
    Ok(())
}

/// Detaches any existing mount on `target` and bind-mounts `source` onto `target`.
/// Mirrors `android::vold::BindMount`.
pub fn bind_mount(source: &str, target: &str) -> VoldResult<()> {
    unmount_tree(target)?;
    let c_src =
        CString::new(source).map_err(|_| VoldError::InvalidInput("NUL byte in source".to_string()))?;
    let c_tgt =
        CString::new(target).map_err(|_| VoldError::InvalidInput("NUL byte in target".to_string()))?;
    if retry_eintr(|| unsafe {
        mount(
            c_src.as_ptr(),
            c_tgt.as_ptr(),
            ptr::null(),
            MS_BIND,
            ptr::null(),
        )
    }) < 0
    {
        return Err(VoldError::last_errno());
    }
    Ok(())
}

/// Removes `linkpath` if it exists (ignoring `EINVAL`/`ENOENT`). Mirrors `android::vold::Unlink`.
pub fn unlink_path(linkpath: &str) -> VoldResult<()> {
    let c_path = CString::new(linkpath)
        .map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    if retry_eintr(|| unsafe { unlink(c_path.as_ptr()) }) < 0 {
        let err = VoldError::last_errno();
        if !matches!(err.raw_errno(), Some(EINVAL) | Some(ENOENT)) {
            return Err(err);
        }
    }
    Ok(())
}

/// Replaces `linkpath` with a symbolic link to `target`. Mirrors `android::vold::Symlink`.
pub fn symlink_path(target: &str, linkpath: &str) -> VoldResult<()> {
    unlink_path(linkpath)?;
    let c_tgt =
        CString::new(target).map_err(|_| VoldError::InvalidInput("NUL byte in target".to_string()))?;
    let c_lnk = CString::new(linkpath)
        .map_err(|_| VoldError::InvalidInput("NUL byte in linkpath".to_string()))?;
    if retry_eintr(|| unsafe { symlink(c_tgt.as_ptr(), c_lnk.as_ptr()) }) < 0 {
        return Err(VoldError::last_errno());
    }
    Ok(())
}

/// Creates directory `dir` with `mode`, unlinking any non-directory colliding at `dir`.
/// Mirrors `android::vold::CreateDir`.
pub fn create_dir(dir: &str, mode: u32) -> VoldResult<()> {
    if let Ok(meta) = fs::metadata(dir) {
        if meta.is_dir() {
            return Ok(());
        }
        unlink_path(dir)?;
    }
    let c_dir =
        CString::new(dir).map_err(|_| VoldError::InvalidInput("NUL byte in dir".to_string()))?;
    if retry_eintr(|| unsafe { mkdir(c_dir.as_ptr(), mode as c_uint) }) == -1 {
        let err = VoldError::last_errno();
        if err.raw_errno() != Some(EEXIST) {
            return Err(err);
        }
    }
    Ok(())
}

/// Fills `buf` with cryptographically strong random bytes via `getrandom(2)` with
/// `/dev/urandom` fallback. Mirrors `RandUtils::ReadRandomBytes`.
pub fn read_random_bytes(buf: &mut [u8]) -> VoldResult<()> {
    if buf.is_empty() {
        return Ok(());
    }

    let mut offset = 0usize;
    let mut use_urandom = false;

    while offset < buf.len() && !use_urandom {
        let n = unsafe {
            syscall(
                SYS_GETRANDOM,
                buf.as_mut_ptr().add(offset) as *mut c_void,
                buf.len() - offset,
                0 as c_uint,
            )
        };
        if n > 0 {
            offset += n as usize;
        } else if n < 0 {
            let err = VoldError::last_errno();
            match err.raw_errno() {
                Some(EINTR) => continue,
                Some(ENOSYS) => use_urandom = true,
                _ => return Err(err),
            }
        } else {
            return Err(VoldError::Errno(EIO));
        }
    }

    if use_urandom {
        let mut f = fs::File::open("/dev/urandom").map_err(VoldError::from)?;
        f.read_exact(&mut buf[offset..]).map_err(VoldError::from)?;
    }
    Ok(())
}

/// Generates a random RFC 4122 version-4 UUID (16 raw bytes). Mirrors `GenerateRandomUuid`.
pub fn generate_random_uuid() -> VoldResult<[u8; 16]> {
    let mut uuid = [0u8; 16];
    read_random_bytes(&mut uuid)?;
    uuid[6] = (uuid[6] & 0x0f) | 0x40;
    uuid[8] = (uuid[8] & 0x3f) | 0x80;
    Ok(uuid)
}

/// Checks `/proc/filesystems` for `fs_type` (with `"ntfs"` always returning `true` for FUSE).
/// Mirrors `android::vold::IsFilesystemSupported`.
pub fn is_filesystem_supported(fs_type: &str) -> bool {
    if fs_type == "ntfs" {
        return true;
    }
    if fs_type.is_empty() || fs_type.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    let Ok(contents) = fs::read_to_string("/proc/filesystems") else {
        return false;
    };
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let token = match trimmed.rsplit_once('\t') {
            Some((_, rhs)) => rhs.trim(),
            None => match trimmed.rsplit_once(' ') {
                Some((_, rhs)) => rhs.trim(),
                None => {
                    if trimmed == "nodev" {
                        continue;
                    }
                    trimmed
                }
            },
        };
        if token == fs_type {
            return true;
        }
    }
    false
}

/// Queries the size of an open block device fd in bytes via `BLKGETSIZE64`.
pub fn get_block_dev_size_fd(fd: c_int) -> VoldResult<u64> {
    let mut size: u64 = 0;
    if unsafe { ioctl(fd, BLKGETSIZE64, &mut size as *mut u64) } != 0 {
        return Err(VoldError::last_errno());
    }
    Ok(size)
}

/// Queries the size of block device `path` in bytes via `BLKGETSIZE64`.
pub fn get_block_dev_size(path: &str) -> VoldResult<u64> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    let fd = retry_eintr(|| unsafe { open(c_path.as_ptr(), O_RDONLY | O_CLOEXEC) });
    if fd < 0 {
        return Err(VoldError::last_errno());
    }
    let res = get_block_dev_size_fd(fd);
    unsafe {
        let _ = close(fd);
    }
    res
}

/// Queries block device size in 512-byte sectors. Mirrors `GetBlockDev512Sectors`.
pub fn get_block_dev_512_sectors(path: &str) -> VoldResult<u64> {
    Ok(get_block_dev_size(path)? / 512)
}

/// Issues `BLKDISCARD` across the entire block device at `path`.
/// Mirrors `android::vold::WipeBlockDevice`.
pub fn wipe_block_device(path: &str) -> VoldResult<()> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    let fd = retry_eintr(|| unsafe { open(c_path.as_ptr(), O_RDWR | O_CLOEXEC) });
    if fd < 0 {
        return Err(VoldError::last_errno());
    }

    let size_res = get_block_dev_size_fd(fd);
    let res = match size_res {
        Ok(size) => {
            let range: [u64; 2] = [0, size];
            if unsafe { ioctl(fd, BLKDISCARD, range.as_ptr()) } == 0 {
                Ok(())
            } else {
                Err(VoldError::last_errno())
            }
        }
        Err(e) => Err(e),
    };
    unsafe {
        let _ = close(fd);
    }
    res
}

/// Returns available free bytes on the filesystem containing `path` via `statvfs(2)`.
pub fn get_free_bytes(path: &str) -> VoldResult<u64> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    let mut sv = MaybeUninit::<Statvfs>::zeroed();
    if unsafe { statvfs(c_path.as_ptr(), sv.as_mut_ptr()) } != 0 {
        return Err(VoldError::last_errno());
    }
    let sv = unsafe { sv.assume_init() };
    Ok(sv.f_bavail.saturating_mul(sv.f_frsize as u64))
}

/// Polls until `path` exists or `timeout` elapses (10ms interval). Mirrors `WaitForFile`.
pub fn wait_for_file(path: &str, timeout: Duration) -> VoldResult<()> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if path_exists(path) {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(10));
    }
    Err(VoldError::Timeout)
}

/// Returns `true` if `path` exists (`access(path, F_OK) == 0`).
#[inline]
pub fn path_exists(path: &str) -> bool {
    let Ok(c_path) = CString::new(path) else {
        return false;
    };
    unsafe { access(c_path.as_ptr(), F_OK) == 0 }
}

/// Returns `true` if `path` exists and is a symlink (`lstat`).
pub fn is_symlink(path: &str) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

/// Returns `true` if `path1` and `path2` refer to the same inode on the same device.
pub fn is_same_file(path1: &str, path2: &str) -> bool {
    use std::os::unix::fs::MetadataExt;
    let (Ok(m1), Ok(m2)) = (fs::metadata(path1), fs::metadata(path2)) else {
        return false;
    };
    m1.ino() == m2.ino() && m1.dev() == m2.dev()
}

/// Calls `fsync(2)` on directory `dirname` (ignoring `EROFS`/`EINVAL`).
pub fn fsync_directory(dirname: &str) -> VoldResult<()> {
    let c_dir = CString::new(dirname)
        .map_err(|_| VoldError::InvalidInput("NUL byte in dirname".to_string()))?;
    let fd = retry_eintr(|| unsafe { open(c_dir.as_ptr(), O_RDONLY | O_CLOEXEC) });
    if fd < 0 {
        return Err(VoldError::last_errno());
    }
    let rc = unsafe { fsync(fd) };
    let err = if rc == -1 {
        Some(VoldError::last_errno())
    } else {
        None
    };
    unsafe {
        let _ = close(fd);
    }
    if let Some(e) = err {
        if matches!(e.raw_errno(), Some(EROFS) | Some(EINVAL)) {
            return Ok(());
        }
        return Err(e);
    }
    Ok(())
}

/// Calls `fsync_directory` on the parent directory of `path`.
pub fn fsync_parent_directory(path: &str) -> VoldResult<()> {
    let parent = Path::new(path)
        .parent()
        .and_then(|p| p.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("/");
    fsync_directory(parent)
}

/// Creates `path` and any missing parent directories, calling `fsync` on each parent.
pub fn mkdirs_sync(path: &str, mode: u32) -> VoldResult<()> {
    let p = Path::new(path);
    if p.exists() {
        return Ok(());
    }
    fs::create_dir_all(p).map_err(VoldError::from)?;
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    let _ = unsafe { chmod(c_path.as_ptr(), mode as c_uint) };
    fsync_parent_directory(path)
}

/// Writes `payload` to `filename` with `O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC` and `fsync`.
pub fn write_string_to_file(payload: &str, filename: &str) -> VoldResult<()> {
    let c_path = CString::new(filename)
        .map_err(|_| VoldError::InvalidInput("NUL byte in filename".to_string()))?;
    let fd = retry_eintr(|| unsafe {
        open(
            c_path.as_ptr(),
            O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
            0o600 as c_uint,
        )
    });
    if fd < 0 {
        return Err(VoldError::last_errno());
    }
    let bytes = payload.as_bytes();
    let mut written = 0usize;
    while written < bytes.len() {
        let n = unsafe {
            write(
                fd,
                bytes.as_ptr().add(written) as *const c_void,
                bytes.len() - written,
            )
        };
        if n > 0 {
            written += n as usize;
        } else if n < 0 {
            let err = VoldError::last_errno();
            if err.raw_errno() == Some(EINTR) {
                continue;
            }
            unsafe {
                let _ = close(fd);
            }
            return Err(err);
        } else {
            unsafe {
                let _ = close(fd);
            }
            return Err(VoldError::Errno(EIO));
        }
    }
    let _ = unsafe { fsync(fd) };
    unsafe {
        let _ = close(fd);
    }
    Ok(())
}

/// Opens a directory FD (`O_RDONLY | O_DIRECTORY | O_CLOEXEC`) and returns `(fd, "/proc/self/fd/<fd>")`
/// for TOCTOU-free path references. Mirrors `OpenDirInProcfs`.
pub fn open_dir_in_procfs(path: &str) -> VoldResult<(c_int, String)> {
    let c_path =
        CString::new(path).map_err(|_| VoldError::InvalidInput("NUL byte in path".to_string()))?;
    let fd = retry_eintr(|| unsafe { open(c_path.as_ptr(), O_RDONLY | O_DIRECTORY | O_CLOEXEC) });
    if fd < 0 {
        return Err(VoldError::last_errno());
    }
    Ok((fd, format!("/proc/self/fd/{}", fd)))
}

/// Reads an Android system property (`__system_property_get` on Android; returns `default` on host).
pub fn get_property(key: &str, default: &str) -> String {
    #[cfg(target_os = "android")]
    {
        let Ok(c_key) = CString::new(key) else {
            return default.to_string();
        };
        let mut buf = [0u8; 92]; // PROP_VALUE_MAX
        let len = unsafe { __system_property_get(c_key.as_ptr(), buf.as_mut_ptr() as *mut c_char) };
        if len > 0 {
            return String::from_utf8_lossy(&buf[..len as usize]).into_owned();
        }
        default.to_string()
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = key;
        default.to_string()
    }
}

/// Reads a boolean Android system property (`"1"`/`"true"`/`"y"`/`"yes"`/`"on"`).
pub fn get_bool_property(key: &str, default: bool) -> bool {
    let val = get_property(key, "");
    match val.as_str() {
        "1" | "y" | "yes" | "on" | "true" => true,
        "0" | "n" | "no" | "off" | "false" => false,
        _ => default,
    }
}

/// Sets an Android system property (`__system_property_set` on Android; no-op on host).
pub fn set_property(key: &str, value: &str) -> VoldResult<()> {
    #[cfg(target_os = "android")]
    {
        let c_key = CString::new(key)
            .map_err(|_| VoldError::InvalidInput("NUL byte in property key".to_string()))?;
        let c_val = CString::new(value)
            .map_err(|_| VoldError::InvalidInput("NUL byte in property value".to_string()))?;
        if unsafe { __system_property_set(c_key.as_ptr(), c_val.as_ptr()) } != 0 {
            return Err(VoldError::last_errno());
        }
        Ok(())
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (key, value);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_value_parses_blkid_line() {
        let line = "/dev/block/sda1: LABEL=\"SDCARD\" UUID=\"1234-ABCD\" TYPE=\"vfat\"\n";
        assert_eq!(find_value(line, "TYPE").as_deref(), Some("vfat"));
        assert_eq!(find_value(line, "UUID").as_deref(), Some("1234-ABCD"));
        assert_eq!(find_value(line, "LABEL").as_deref(), Some("SDCARD"));
        assert_eq!(find_value(line, "PARTUUID"), None);
    }

    #[test]
    fn random_bytes_and_uuid_v4() {
        let mut buf = [0u8; 32];
        read_random_bytes(&mut buf).expect("read_random_bytes");
        assert!(buf.iter().any(|&b| b != 0));

        let uuid = generate_random_uuid().expect("generate_random_uuid");
        assert_eq!(uuid[6] & 0xf0, 0x40);
        assert_eq!(uuid[8] & 0xc0, 0x80);
    }

    #[test]
    fn filesystem_support_detects_ntfs() {
        assert!(is_filesystem_supported("ntfs"));
        assert!(!is_filesystem_supported(""));
        assert!(!is_filesystem_supported("bad fs"));
    }
}
