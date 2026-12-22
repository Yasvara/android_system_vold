// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust VolumeManager, Netlink, Disk/Volume Models, MoveStorage, and AppFuse
//! subsystem for Android 17 `vold` (Workstream 4).
//!
//! Zero external crates: relies strictly on Rust `std`, raw `extern "C"` Linux/POSIX
//! libc/netlink/ioctl bindings, and sibling zero-dependency crates in `vold_rs`
//! (`crate::netlink_parse`, `crate::volume_model`, `crate::appfuse_move`,
//! `crate::volume_mgr_rs`).
//!
//! All recoverable paths return `VolumeResult<T>` without panicking.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

pub mod disk;
pub mod manager;
pub mod move_appfuse;
pub mod netlink;
pub mod volume_base;
pub mod volumes;

use std::ffi::{c_char, CStr, CString};
use std::fmt;
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::RawFd;
use std::path::Path;
use std::ptr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::volume_model::{
    select_volume_encryption_method, VolumeEncryptionMethod, VolumeState, VolumeType,
};

// Re-exports of primary subsystem types.
pub use disk::{Disk, DiskPartition, PartitionTableKind, SysfsBlockInfo};
pub use manager::{DiskSource, VolumeManager};
pub use move_appfuse::{
    mount_app_fuse, move_storage, move_storage_async, open_app_fuse_file, unmount_app_fuse,
    AppFuseHandle, MoveStorageWorker,
};
pub use netlink::{BlockEventSink, NetlinkEvent, NetlinkHandler, NetlinkManager};
pub use volume_base::{VolumeBase, VolumeLifecycle};
pub use volumes::{
    EmulatedVolume, KeyBuffer, ObbVolume, PrivateVolume, PublicVolume, StubVolume,
    VolumeEncryption, VolumeObject,
};

// ============================================================================
// Constants (Android UIDs/GIDs, Mount Flags, Errnos)
// ============================================================================

/// Unknown / unassigned Android user ID (`(userid_t)-1`).
pub const USER_UNKNOWN: i32 = -1;

/// Android multiuser UID range (`AID_USER_OFFSET = 100000`).
pub const AID_USER_OFFSET: u32 = 100_000;

/// Well-known Android filesystem UIDs/GIDs (`android_filesystem_config.h`).
pub const AID_ROOT: u32 = 0;
pub const AID_SYSTEM: u32 = 1000;
pub const AID_SHELL: u32 = 2000;
pub const AID_MEDIA_RW: u32 = 1023;
pub const AID_EXTERNAL_STORAGE: u32 = 1077;
pub const AID_EXT_DATA_RW: u32 = 1078;
pub const AID_EXT_OBB_RW: u32 = 1079;
pub const AID_EVERYBODY: u32 = 9997;
pub const AID_APP_START: u32 = 10_000;

/// Linux `mount(2)` flags.
pub const MS_RDONLY: u64 = 1;
pub const MS_NOSUID: u64 = 2;
pub const MS_NODEV: u64 = 4;
pub const MS_NOEXEC: u64 = 8;
pub const MS_DIRSYNC: u64 = 1 << 7;
pub const MS_NOATIME: u64 = 1024;
pub const MS_BIND: u64 = 4096;
pub const MS_REC: u64 = 16384;
pub const MS_SLAVE: u64 = 1 << 19;
pub const MS_LAZYTIME: u64 = 1 << 25;

/// Android external storage quota project ID bases (`private/android_projectid_config.h`).
pub const PROJECT_ID_EXT_DATA_START: u32 = 20_000;
pub const PROJECT_ID_EXT_CACHE_START: u32 = 30_000;
pub const PROJECT_ID_EXT_OBB_START: u32 = 40_000;

/// Linux `<linux/fs.h>` extended attribute / project-quota ioctl constants.
const FS_PROJINHERIT_FL: u64 = 0x2000_0000;
const FS_IOC_GETFLAGS: u64 = 0x8008_6601;
const FS_IOC_SETFLAGS: u64 = 0x4008_6602;
const FS_IOC_FSGETXATTR: u64 = 0x801c_581f;
const FS_IOC_FSSETXATTR: u64 = 0x401c_5820;
const EXT4_SUPER_MAGIC: i64 = 0xef53;
const ENOTTY: i32 = 25;
const EOPNOTSUPP: i32 = 95;
const S_IFDIR: u32 = 0o040000;

/// Linux `<linux/posix_acl_xattr.h>` constants.
const POSIX_ACL_XATTR_VERSION: u32 = 0x0002;
const ACL_USER_OBJ: u16 = 0x01;
const ACL_GROUP_OBJ: u16 = 0x04;
const ACL_GROUP: u16 = 0x08;
const ACL_MASK: u16 = 0x10;
const ACL_OTHER: u16 = 0x20;

/// Constructs an Android multi-user UID from `(user_id, app_id)`.
#[inline]
pub const fn multiuser_get_uid(user_id: i32, app_id: u32) -> u32 {
    let uid = if user_id < 0 { 0 } else { user_id as u32 };
    uid * AID_USER_OFFSET + (app_id % AID_USER_OFFSET)
}

/// Linux `umount2(2)` flags.
pub const MNT_FORCE: i32 = 1;
pub const MNT_DETACH: i32 = 2;
pub const UMOUNT_NOFOLLOW: i32 = 8;

/// Linux ext4/f2fs casefolding inode flag (`FS_CASEFOLD_FL`).
pub const FS_CASEFOLD_FL: u32 = 0x4000_0000;

/// Linux `BLKGETSIZE64` ioctl (`_IOR(0x12, 114, size_t)`).
pub const BLKGETSIZE64: u64 = 0x8008_1272;

/// Linux POSIX errno constants.
pub const ENOENT: i32 = 2;
pub const EINTR: i32 = 4;
pub const EIO: i32 = 5;
pub const EACCES: i32 = 13;
pub const EBUSY: i32 = 16;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const ENOTSUP: i32 = 95;
pub const ETIMEDOUT: i32 = 110;

/// Extracts the Android multi-user ID from an app UID.
#[inline]
pub const fn multiuser_get_user_id(uid: u32) -> i32 {
    (uid / AID_USER_OFFSET) as i32
}

/// Encodes `(major, minor)` into a Linux `dev_t` (64-bit glibc/bionic layout).
#[inline]
pub const fn makedev(major: u32, minor: u32) -> u64 {
    let maj = major as u64;
    let min = minor as u64;
    ((maj & 0xffff_f000) << 32)
        | ((maj & 0x0000_0fff) << 8)
        | ((min & 0xffff_ff00) << 12)
        | (min & 0x0000_00ff)
}

/// Extracts the major device number from a Linux `dev_t`.
#[inline]
pub const fn dev_major(dev: u64) -> u32 {
    (((dev >> 32) & 0xffff_f000) | ((dev >> 8) & 0x0000_0fff)) as u32
}

/// Extracts the minor device number from a Linux `dev_t`.
#[inline]
pub const fn dev_minor(dev: u64) -> u32 {
    (((dev >> 12) & 0xffff_ff00) | (dev & 0x0000_00ff)) as u32
}

// ============================================================================
// Unified Error Type
// ============================================================================

/// Error type for all Workstream 4 `vold` volume/disk/netlink/appfuse operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VolumeError {
    /// Positive POSIX errno.
    Errno(i32),
    /// Non-zero child process exit code.
    ExitStatus(i32),
    /// Invalid state transition or busy resource (`EBUSY`).
    Busy(String),
    /// Operation not supported (`ENOTSUP`).
    Unsupported(String),
    /// Invalid argument or malformed input (`EINVAL`).
    InvalidInput(String),
    /// Requested disk or volume was not found (`ENOENT`).
    NotFound(String),
    /// Timed out waiting for subsystem event (`ETIMEDOUT`).
    Timeout(String),
    /// Cryptographic or device-mapper failure.
    Crypto(String),
    /// General I/O or subsystem diagnostic error (`EIO`).
    Io(String),
}

/// Convenience result alias for volume operations.
pub type VolumeResult<T> = Result<T, VolumeError>;

impl VolumeError {
    /// Captures the current thread's OS errno as `VolumeError::Errno`.
    #[inline]
    pub fn last_errno() -> Self {
        let code = io::Error::last_os_error().raw_os_error().unwrap_or(EIO);
        Self::Errno(if code > 0 { code } else { EIO })
    }

    /// Converts a raw positive or negative errno into `VolumeError::Errno`.
    #[inline]
    pub fn from_raw_errno(err: i32) -> Self {
        let pos = if err < 0 { err.saturating_neg() } else { err };
        Self::Errno(if pos > 0 { pos } else { EIO })
    }

    /// Converts this error into an Android `status_t` (negative errno or status).
    #[inline]
    pub fn to_status_t(&self) -> i32 {
        match self {
            Self::Errno(e) => -(*e),
            Self::ExitStatus(code) => {
                if *code == 0 {
                    -EIO
                } else {
                    *code
                }
            }
            Self::Busy(_) => -EBUSY,
            Self::Unsupported(_) => -ENOTSUP,
            Self::InvalidInput(_) => -EINVAL,
            Self::NotFound(_) => -ENOENT,
            Self::Timeout(_) => -ETIMEDOUT,
            Self::Crypto(_) => -EIO,
            Self::Io(_) => -EIO,
        }
    }

    /// Returns the raw positive errno if applicable.
    #[inline]
    pub fn raw_errno(&self) -> Option<i32> {
        match self {
            Self::Errno(e) => Some(*e),
            Self::Busy(_) => Some(EBUSY),
            Self::Unsupported(_) => Some(ENOTSUP),
            Self::InvalidInput(_) => Some(EINVAL),
            Self::NotFound(_) => Some(ENOENT),
            Self::Timeout(_) => Some(ETIMEDOUT),
            _ => None,
        }
    }
}

impl fmt::Display for VolumeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Errno(e) => write!(f, "OS error (errno={})", e),
            Self::ExitStatus(code) => write!(f, "child process exited with status {}", code),
            Self::Busy(msg) => write!(f, "busy: {}", msg),
            Self::Unsupported(msg) => write!(f, "unsupported: {}", msg),
            Self::InvalidInput(msg) => write!(f, "invalid input: {}", msg),
            Self::NotFound(msg) => write!(f, "not found: {}", msg),
            Self::Timeout(msg) => write!(f, "timed out: {}", msg),
            Self::Crypto(msg) => write!(f, "crypto error: {}", msg),
            Self::Io(msg) => write!(f, "I/O error: {}", msg),
        }
    }
}

impl std::error::Error for VolumeError {}

impl From<io::Error> for VolumeError {
    fn from(err: io::Error) -> Self {
        match err.raw_os_error() {
            Some(code) if code > 0 => Self::Errno(code),
            _ => Self::Io(err.to_string()),
        }
    }
}

impl From<crate::sys::VoldError> for VolumeError {
    fn from(err: crate::sys::VoldError) -> Self {
        match err {
            crate::sys::VoldError::Errno(e) => Self::Errno(e),
            crate::sys::VoldError::ExitStatus(c) => Self::ExitStatus(c),
            crate::sys::VoldError::Timeout => Self::Timeout("operation timed out".into()),
            crate::sys::VoldError::InvalidInput(m) => Self::InvalidInput(m),
            crate::sys::VoldError::Selinux(m) => Self::Io(format!("SELinux error: {}", m)),
            crate::sys::VoldError::Message(m) => Self::Io(m),
        }
    }
}

/// Helper to lock a `Mutex` without panicking if poisoned.
#[inline]
pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

// ============================================================================
// Shared Traits
// ============================================================================

/// Binder-free Pure Rust equivalent of `android::os::IVoldListener`.
pub trait VoldListener: Send + Sync {
    fn on_disk_created(&self, disk_id: &str, flags: i32);
    fn on_disk_scanned(&self, disk_id: &str);
    fn on_disk_metadata_changed(&self, disk_id: &str, size_bytes: u64, label: &str, sys_path: &str);
    fn on_disk_destroyed(&self, disk_id: &str);

    fn on_volume_created(
        &self,
        vol_id: &str,
        vol_type: VolumeType,
        disk_id: &str,
        part_guid: &str,
        user_id: i32,
    );
    fn on_volume_state_changed(&self, vol_id: &str, state: VolumeState, user_id: i32);
    fn on_volume_metadata_changed(
        &self,
        vol_id: &str,
        fs_type: &str,
        fs_uuid: &str,
        fs_label: &str,
    );
    fn on_volume_path_changed(&self, vol_id: &str, path: &str);
    fn on_volume_internal_path_changed(&self, vol_id: &str, internal_path: &str);
    fn on_volume_destroyed(&self, vol_id: &str);
}

/// Binder-free Pure Rust equivalent of `android::os::IVoldMountCallback`.
pub trait MountCallback: Send + Sync {
    /// Invoked during FUSE volume checking; returns `Ok(true)` if the FUSE
    /// daemon accepted the device fd and is ready.
    fn on_volume_checking(
        &self,
        fuse_fd: RawFd,
        path: &str,
        internal_path: &str,
    ) -> VolumeResult<bool>;
}

/// Binder-free Pure Rust equivalent of `android::os::IVoldTaskListener`.
pub trait TaskListener: Send + Sync {
    fn on_status(&self, status: i32, extras: &[(String, String)]);
    fn on_finished(&self, status: i32, extras: &[(String, String)]);
}

/// Filesystem metadata returned by `blkid` / superblock probing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FsMetadata {
    pub fs_type: String,
    pub fs_uuid: String,
    pub fs_label: String,
}

/// Cryptographic & device-mapper backend for `PrivateVolume` and `Disk::partition_mixed`.
pub trait CryptoBackend: Send + Sync {
    /// Reads an Android system property (empty string or `default` if absent).
    fn get_property(&self, key: &str, default: &str) -> String;

    /// Reads an unsigned integer Android system property.
    fn get_uint_property(&self, key: &str, default: u64) -> u64 {
        let raw = self.get_property(key, "");
        raw.trim().parse::<u64>().unwrap_or(default)
    }

    /// Generates a new volume encryption key according to the active method
    /// (`dm-default-key` vs `dm-crypt`).
    fn generate_volume_key(&self) -> VolumeResult<KeyBuffer>;

    /// Maps an external adoptable block device through `dm-default-key` or `dm-crypt`
    /// and returns the resulting decrypted block device path (e.g. `/dev/block/dm-N`).
    fn setup_ext_volume(
        &self,
        label: &str,
        blk_device: &str,
        key: &KeyBuffer,
    ) -> VolumeResult<String>;

    /// Deletes a device-mapper device by name.
    fn delete_dm_device(&self, name: &str) -> VolumeResult<()>;

    /// Deletes a device-mapper device if it exists (idempotent).
    fn delete_dm_device_if_exists(&self, name: &str) -> VolumeResult<()>;
}

/// System/OS abstraction layer enabling both real Linux/Android execution and
/// deterministic host unit testing without root privileges.
pub trait SysBackend: Send + Sync {
    // -- Block device nodes & probing --
    fn create_device_node(&self, path: &str, device: u64) -> VolumeResult<()>;
    fn destroy_device_node(&self, path: &str) -> VolumeResult<()>;
    fn get_block_dev_size(&self, path: &str) -> VolumeResult<u64>;
    fn wipe_block_device(&self, path: &str) -> VolumeResult<()>;
    fn read_metadata(&self, path: &str, untrusted: bool) -> VolumeResult<FsMetadata>;
    fn is_filesystem_supported(&self, fs_type: &str) -> bool;
    fn is_virtio_blk_device(&self, major: u32) -> bool;
    fn is_sdcardfs_used(&self) -> bool;
    fn is_fuse_bpf_enabled(&self) -> bool;
    fn is_app_data_isolation_enabled(&self) -> bool;
    fn is_enhance_fuse_unmount_enabled(&self) -> bool;
    fn is_virtual_disk_enabled(&self) -> bool;
    fn is_blocking_exec_enabled(&self) -> bool;

    // -- Filesystem check / mount / format --
    fn fs_check(&self, fs_type: &str, dev_path: &str, mount_path: &str, trusted: bool)
        -> VolumeResult<()>;
    fn fs_mount(
        &self,
        fs_type: &str,
        dev_path: &str,
        mount_path: &str,
        read_only: bool,
        uid: u32,
        gid: u32,
        mask: u32,
        mnt_opts: &str,
        trusted: bool,
    ) -> VolumeResult<()>;
    fn fs_format(&self, fs_type: &str, dev_path: &str, mount_point: &str) -> VolumeResult<()>;

    // -- Process & command execution --
    fn fork_execvp(&self, args: &[String]) -> VolumeResult<()>;
    fn fork_execvp_output(&self, args: &[String]) -> VolumeResult<Vec<String>>;
    fn spawn_async(&self, args: &[String]) -> VolumeResult<i32>;
    fn try_wait_pid(&self, pid: i32) -> VolumeResult<Option<i32>>;

    // -- Mount / unmount / bind mount --
    fn raw_mount(
        &self,
        source: &str,
        target: &str,
        fs_type: Option<&str>,
        flags: u64,
        data: Option<&str>,
    ) -> VolumeResult<()>;
    fn raw_umount2(&self, target: &str, flags: i32) -> VolumeResult<()>;
    fn bind_mount(&self, source: &str, target: &str) -> VolumeResult<()>;
    fn force_unmount(&self, path: &str) -> VolumeResult<()>;
    fn unmount_tree(&self, path: &str) -> VolumeResult<()>;
    fn kill_processes_using_path(&self, path: &str) -> VolumeResult<()>;
    fn kill_processes_with_tmpfs_mount_prefix(&self, prefix: &str) -> VolumeResult<()>;

    // -- FUSE & sdcardfs --
    fn mount_user_fuse(
        &self,
        user_id: i32,
        lower_path: &str,
        label: &str,
    ) -> VolumeResult<RawFd>;
    fn unmount_user_fuse(
        &self,
        user_id: i32,
        lower_path: &str,
        label: &str,
    ) -> VolumeResult<()>;
    fn unmount_user_fuse_enhanced(
        &self,
        user_id: i32,
        lower_path: &str,
        label: &str,
        user_path: &str,
        bind_mount_paths: &[String],
    ) -> VolumeResult<()>;
    fn configure_read_ahead_for_fuse(&self, mount_path: &str, kb: u32) -> VolumeResult<()>;
    fn configure_max_dirty_ratio_for_fuse(&self, mount_path: &str, pct: u32) -> VolumeResult<()>;
    fn abort_fuse_connections(&self) -> VolumeResult<()>;
    fn start_sdcardfs(
        &self,
        raw_path: &str,
        label: &str,
        user_id: i32,
        multi_user: bool,
        primary: bool,
        full_mount_path: &str,
    ) -> VolumeResult<()>;

    // -- Loop devices --
    fn loop_create(&self, target: &str) -> VolumeResult<String>;
    fn loop_destroy_by_device(&self, loop_dev: &str) -> VolumeResult<()>;
    fn loop_destroy_all(&self) -> VolumeResult<()>;
    fn loop_create_image_file(&self, path: &str, num_sectors: u64) -> VolumeResult<()>;

    // -- Directory & file utilities --
    fn prepare_dir(&self, path: &str, mode: u32, uid: u32, gid: u32) -> VolumeResult<()>;
    fn prepare_dir_with_attrs(
        &self,
        path: &str,
        mode: u32,
        uid: u32,
        gid: u32,
        attrs: u32,
    ) -> VolumeResult<()>;
    fn prepare_mount_dir_for_user(&self, user_id: i32) -> VolumeResult<()>;
    fn prepare_android_dirs(&self, volume_root: &str) -> VolumeResult<()>;
    fn prepare_app_dir_from_root(
        &self,
        lower_path: &str,
        volume_root: &str,
        app_uid: i32,
        fixup_existing_only: bool,
    ) -> VolumeResult<()>;
    fn fs_mkdirs(&self, path: &str, mode: u32) -> VolumeResult<()>;
    fn restorecon_recursive(&self, path: &str) -> VolumeResult<()>;
    fn read_file_to_string(&self, path: &str) -> VolumeResult<String>;
    fn write_bytes_to_file(&self, path: &str, data: &[u8]) -> VolumeResult<()>;
    fn path_exists(&self, path: &str) -> bool;
    fn rename_path(&self, from: &str, to: &str) -> VolumeResult<()>;
    fn unlink_file(&self, path: &str) -> VolumeResult<()>;
    fn rmdir(&self, path: &str) -> VolumeResult<()>;
    fn stat_rdev(&self, path: &str) -> VolumeResult<u64>;
    fn stat_dev(&self, path: &str) -> VolumeResult<u64>;
    fn open_file(&self, path: &str, flags: i32) -> VolumeResult<RawFd>;
    fn close_fd(&self, fd: RawFd);
    fn read_dir_entries(&self, path: &str) -> VolumeResult<Vec<String>>;
    fn get_tree_bytes(&self, path: &str) -> u64;
    fn get_free_bytes(&self, path: &str) -> u64;
    fn generate_random_uuid(&self) -> VolumeResult<[u8; 16]>;
    fn read_proc_mounts(&self) -> VolumeResult<Vec<String>>;
}

// ============================================================================
// Raw Linux/POSIX FFI
// ============================================================================

#[repr(C)]
struct StatBuf {
    #[cfg(target_arch = "aarch64")]
    st_dev: u64,
    #[cfg(target_arch = "aarch64")]
    st_ino: u64,
    #[cfg(target_arch = "aarch64")]
    st_mode: u32,
    #[cfg(target_arch = "aarch64")]
    st_nlink: u32,
    #[cfg(target_arch = "aarch64")]
    st_uid: u32,
    #[cfg(target_arch = "aarch64")]
    st_gid: u32,
    #[cfg(target_arch = "aarch64")]
    st_rdev: u64,
    #[cfg(target_arch = "aarch64")]
    _pad1: u64,
    #[cfg(target_arch = "aarch64")]
    st_size: i64,
    #[cfg(target_arch = "aarch64")]
    st_blksize: i32,
    #[cfg(target_arch = "aarch64")]
    _pad2: i32,
    #[cfg(target_arch = "aarch64")]
    st_blocks: i64,
    #[cfg(target_arch = "aarch64")]
    st_atime: i64,
    #[cfg(target_arch = "aarch64")]
    st_atime_nsec: i64,
    #[cfg(target_arch = "aarch64")]
    st_mtime: i64,
    #[cfg(target_arch = "aarch64")]
    st_mtime_nsec: i64,
    #[cfg(target_arch = "aarch64")]
    st_ctime: i64,
    #[cfg(target_arch = "aarch64")]
    st_ctime_nsec: i64,
    #[cfg(target_arch = "aarch64")]
    _unused: [i32; 2],

    #[cfg(not(target_arch = "aarch64"))]
    st_dev: u64,
    #[cfg(not(target_arch = "aarch64"))]
    st_ino: u64,
    #[cfg(not(target_arch = "aarch64"))]
    st_nlink: u64,
    #[cfg(not(target_arch = "aarch64"))]
    st_mode: u32,
    #[cfg(not(target_arch = "aarch64"))]
    st_uid: u32,
    #[cfg(not(target_arch = "aarch64"))]
    st_gid: u32,
    #[cfg(not(target_arch = "aarch64"))]
    _pad0: i32,
    #[cfg(not(target_arch = "aarch64"))]
    st_rdev: u64,
    #[cfg(not(target_arch = "aarch64"))]
    st_size: i64,
    #[cfg(not(target_arch = "aarch64"))]
    st_blksize: i64,
    #[cfg(not(target_arch = "aarch64"))]
    st_blocks: i64,
    #[cfg(not(target_arch = "aarch64"))]
    st_atime: i64,
    #[cfg(not(target_arch = "aarch64"))]
    st_atime_nsec: i64,
    #[cfg(not(target_arch = "aarch64"))]
    st_mtime: i64,
    #[cfg(not(target_arch = "aarch64"))]
    st_mtime_nsec: i64,
    #[cfg(not(target_arch = "aarch64"))]
    st_ctime: i64,
    #[cfg(not(target_arch = "aarch64"))]
    st_ctime_nsec: i64,
    #[cfg(not(target_arch = "aarch64"))]
    _unused: [i64; 3],
}

#[repr(C)]
struct StatVfs {
    f_bsize: u64,
    f_frsize: u64,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_favail: u64,
    f_fsid: u64,
    f_flag: u64,
    f_namemax: u64,
    _f_spare: [i32; 6],
}

#[repr(C)]
struct FsXAttr {
    fsx_xflags: u32,
    fsx_extsize: u32,
    fsx_nextents: u32,
    fsx_projid: u32,
    fsx_cowextsize: u32,
    fsx_pad: [u8; 8],
}

#[repr(C)]
struct StatFs {
    f_type: i64,
    f_bsize: i64,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [i32; 2],
    f_namelen: i64,
    f_frsize: i64,
    f_flags: i64,
    f_spare: [i64; 4],
}

#[repr(C)]
struct PosixAclXattrHeader {
    a_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PosixAclXattrEntry {
    e_tag: u16,
    e_perm: u16,
    e_id: u32,
}

extern "C" {
    fn open(path: *const c_char, oflag: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn unlink(path: *const c_char) -> i32;
    fn rmdir(path: *const c_char) -> i32;
    fn mkdir(path: *const c_char, mode: u32) -> i32;
    fn chmod(path: *const c_char, mode: u32) -> i32;
    fn chown(path: *const c_char, owner: u32, group: u32) -> i32;
    fn lchown(path: *const c_char, owner: u32, group: u32) -> i32;
    fn setxattr(
        path: *const c_char,
        name: *const c_char,
        value: *const std::ffi::c_void,
        size: usize,
        flags: i32,
    ) -> i32;
    fn mount(
        source: *const c_char,
        target: *const c_char,
        filesystemtype: *const c_char,
        mountflags: u64,
        data: *const std::ffi::c_void,
    ) -> i32;
    fn umount2(target: *const c_char, flags: i32) -> i32;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
    fn stat(path: *const c_char, buf: *mut StatBuf) -> i32;
    fn statfs(path: *const c_char, buf: *mut StatFs) -> i32;
    fn statvfs(path: *const c_char, buf: *mut StatVfs) -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
}

const O_RDONLY: i32 = 0;
const O_CLOEXEC: i32 = 0o2000000;
const WNOHANG: i32 = 1;

fn to_cstring(s: &str) -> VolumeResult<CString> {
    CString::new(s).map_err(|_| VolumeError::InvalidInput(format!("interior NUL in {:?}", s)))
}

// ============================================================================
// Default Real Linux/Android Backends
// ============================================================================

/// Real Linux/Android [`SysBackend`] using pure `std` + raw `extern "C"` syscalls.
#[derive(Debug, Default)]
pub struct LinuxSysBackend;

impl LinuxSysBackend {
    pub fn new() -> Self {
        Self
    }
}

impl SysBackend for LinuxSysBackend {
    fn create_device_node(&self, path: &str, device: u64) -> VolumeResult<()> {
        if let Some(parent) = Path::new(path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        crate::sys::utils::create_device_node(path, device).map_err(VolumeError::from)
    }

    fn destroy_device_node(&self, path: &str) -> VolumeResult<()> {
        let cpath = to_cstring(path)?;
        unsafe {
            let rc = unlink(cpath.as_ptr());
            if rc != 0 {
                let err = VolumeError::last_errno();
                if err != VolumeError::Errno(ENOENT) {
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    fn get_block_dev_size(&self, path: &str) -> VolumeResult<u64> {
        let cpath = to_cstring(path)?;
        unsafe {
            let fd = open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC);
            if fd < 0 {
                return Err(VolumeError::last_errno());
            }
            let mut size: u64 = 0;
            let rc = ioctl(fd, BLKGETSIZE64, &mut size as *mut u64);
            let err = VolumeError::last_errno();
            close(fd);
            if rc != 0 {
                return Err(err);
            }
            Ok(size)
        }
    }

    fn wipe_block_device(&self, path: &str) -> VolumeResult<()> {
        let mut f = fs::OpenOptions::new().write(true).open(path)?;
        let zeros = [0u8; 4096];
        use std::io::Write;
        for _ in 0..32 {
            if f.write_all(&zeros).is_err() {
                break;
            }
        }
        let _ = f.sync_data();
        Ok(())
    }

    fn read_metadata(&self, path: &str, untrusted: bool) -> VolumeResult<FsMetadata> {
        let meta = if untrusted {
            crate::sys::utils::read_metadata_untrusted(path)
        } else {
            crate::sys::utils::read_metadata(path)
        }
        .map_err(VolumeError::from)?;
        Ok(FsMetadata {
            fs_type: meta.fs_type,
            fs_uuid: meta.fs_uuid,
            fs_label: meta.fs_label,
        })
    }

    fn is_filesystem_supported(&self, fs_type: &str) -> bool {
        crate::sys::utils::is_filesystem_supported(fs_type)
    }

    fn is_virtio_blk_device(&self, major: u32) -> bool {
        if let Ok(content) = fs::read_to_string("/proc/devices") {
            let mut in_block = false;
            for line in content.lines() {
                let trimmed = line.trim();
                if trimmed == "Block devices:" {
                    in_block = true;
                    continue;
                }
                if !in_block || trimmed.is_empty() {
                    continue;
                }
                let mut parts = trimmed.split_whitespace();
                if let (Some(maj_str), Some(name)) = (parts.next(), parts.next()) {
                    if maj_str.parse::<u32>().ok() == Some(major) && name == "virtblk" {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn is_sdcardfs_used(&self) -> bool {
        crate::sys::utils::get_bool_property("ro.sys.sdcardfs", false)
    }

    fn is_fuse_bpf_enabled(&self) -> bool {
        let check_prop = |name: &str| -> Option<bool> {
            let val = crate::sys::utils::get_property(name, "");
            if val.is_empty() {
                None
            } else {
                Some(crate::sys::utils::get_bool_property(name, false))
            }
        };

        if let Some(enabled) = check_prop("ro.fuse.bpf.is_running") {
            return enabled;
        }

        let enabled = check_prop("persist.sys.fuse.bpf.override")
            .or_else(|| check_prop("ro.fuse.bpf.enabled"))
            .unwrap_or_else(|| {
                fs::read_to_string("/sys/fs/fuse/features/fuse_bpf")
                    .map(|s| s == "supported\n")
                    .unwrap_or(false)
            });

        let _ = crate::sys::utils::set_property(
            "ro.fuse.bpf.is_running",
            if enabled { "true" } else { "false" },
        );
        enabled
    }

    fn is_app_data_isolation_enabled(&self) -> bool {
        crate::sys::utils::get_bool_property("persist.sys.vold_app_data_isolation_enabled", false)
    }

    fn is_enhance_fuse_unmount_enabled(&self) -> bool {
        true
    }

    fn is_virtual_disk_enabled(&self) -> bool {
        crate::sys::utils::get_bool_property("persist.sys.virtual_disk", false)
    }

    fn is_blocking_exec_enabled(&self) -> bool {
        false
    }

    fn fs_check(
        &self,
        fs_type: &str,
        dev_path: &str,
        mount_path: &str,
        trusted: bool,
    ) -> VolumeResult<()> {
        match fs_type {
            "vfat" => crate::sys::fs_drivers::vfat::check(dev_path).map_err(VolumeError::from),
            "exfat" => crate::sys::fs_drivers::exfat::check(dev_path).map_err(VolumeError::from),
            "ext4" => crate::sys::fs_drivers::ext4::check(dev_path, mount_path, trusted)
                .map_err(VolumeError::from),
            "f2fs" => {
                crate::sys::fs_drivers::f2fs::check(dev_path, trusted).map_err(VolumeError::from)
            }
            "ntfs" => crate::sys::fs_drivers::ntfs::check(dev_path).map_err(VolumeError::from),
            "iso9660" | "udf" => Ok(()),
            _ => Ok(()),
        }
    }

    fn fs_mount(
        &self,
        fs_type: &str,
        dev_path: &str,
        mount_path: &str,
        read_only: bool,
        uid: u32,
        gid: u32,
        mask: u32,
        mnt_opts: &str,
        trusted: bool,
    ) -> VolumeResult<()> {
        match fs_type {
            "vfat" => crate::sys::fs_drivers::vfat::mount(
                dev_path,
                mount_path,
                read_only,
                false,
                false,
                uid as i32,
                gid as i32,
                mask as i32,
                true,
            )
            .map_err(VolumeError::from),
            "exfat" => crate::sys::fs_drivers::exfat::mount(
                dev_path,
                mount_path,
                uid as i32,
                gid as i32,
                mask as i32,
            )
            .map_err(VolumeError::from),
            "ntfs" => crate::sys::fs_drivers::ntfs::mount(
                dev_path,
                mount_path,
                uid as i32,
                gid as i32,
                mask as i32,
            )
            .map_err(VolumeError::from),
            "ext4" => crate::sys::fs_drivers::ext4::mount(
                dev_path,
                mount_path,
                read_only,
                false,
                false,
                mnt_opts,
                trusted,
                !trusted,
            )
            .map_err(VolumeError::from),
            "f2fs" => crate::sys::fs_drivers::f2fs::mount(
                dev_path,
                mount_path,
                mnt_opts,
                trusted,
                !trusted,
            )
            .map_err(VolumeError::from),
            "iso9660" | "udf" => crate::sys::fs_drivers::iso9660::mount(
                dev_path,
                mount_path,
                uid as i32,
                gid as i32,
            )
            .map_err(VolumeError::from),
            _ => {
                let mut flags = MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_NOATIME;
                if !trusted {
                    flags |= MS_DIRSYNC;
                }
                if read_only {
                    flags |= MS_RDONLY;
                }
                let data_opt = if mnt_opts.is_empty() {
                    None
                } else {
                    Some(mnt_opts)
                };
                self.raw_mount(dev_path, mount_path, Some(fs_type), flags, data_opt)
            }
        }
    }

    fn fs_format(&self, fs_type: &str, dev_path: &str, mount_point: &str) -> VolumeResult<()> {
        match fs_type {
            "vfat" => crate::sys::fs_drivers::vfat::format(dev_path, 0).map_err(VolumeError::from),
            "exfat" => crate::sys::fs_drivers::exfat::format(dev_path).map_err(VolumeError::from),
            "ntfs" => crate::sys::fs_drivers::ntfs::format(dev_path).map_err(VolumeError::from),
            "ext4" => crate::sys::fs_drivers::ext4::format(dev_path, 0, mount_point, false)
                .map_err(VolumeError::from),
            "f2fs" => crate::sys::fs_drivers::f2fs::format(dev_path, false, &[], &[], 0)
                .map_err(VolumeError::from),
            _ => Err(VolumeError::InvalidInput(format!(
                "unsupported fs: {}",
                fs_type
            ))),
        }
    }

    fn fork_execvp(&self, args: &[String]) -> VolumeResult<()> {
        let (prog, rest) = args
            .split_first()
            .ok_or_else(|| VolumeError::InvalidInput("empty command".into()))?;
        let status = std::process::Command::new(prog).args(rest).status()?;
        if status.success() {
            Ok(())
        } else {
            Err(VolumeError::ExitStatus(status.code().unwrap_or(-1)))
        }
    }

    fn fork_execvp_output(&self, args: &[String]) -> VolumeResult<Vec<String>> {
        let (prog, rest) = args
            .split_first()
            .ok_or_else(|| VolumeError::InvalidInput("empty command".into()))?;
        let out = std::process::Command::new(prog).args(rest).output()?;
        if !out.status.success() {
            return Err(VolumeError::ExitStatus(out.status.code().unwrap_or(-1)));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        Ok(text.lines().map(|l| l.to_string()).collect())
    }

    fn spawn_async(&self, args: &[String]) -> VolumeResult<i32> {
        let (prog, rest) = args
            .split_first()
            .ok_or_else(|| VolumeError::InvalidInput("empty command".into()))?;
        let child = std::process::Command::new(prog).args(rest).spawn()?;
        let pid = child.id() as i32;
        std::mem::forget(child);
        Ok(pid)
    }

    fn try_wait_pid(&self, pid: i32) -> VolumeResult<Option<i32>> {
        let mut status: i32 = 0;
        let rc = unsafe { waitpid(pid, &mut status as *mut i32, WNOHANG) };
        if rc == 0 {
            return Ok(None);
        }
        if rc < 0 {
            return Err(VolumeError::last_errno());
        }
        // POSIX WIFEXITED(s) = (s & 0x7f) == 0, WEXITSTATUS(s) = (s >> 8) & 0xff
        if (status & 0x7f) == 0 {
            Ok(Some((status >> 8) & 0xff))
        } else {
            Ok(Some(-1))
        }
    }

    fn raw_mount(
        &self,
        source: &str,
        target: &str,
        fs_type: Option<&str>,
        flags: u64,
        data: Option<&str>,
    ) -> VolumeResult<()> {
        let c_src = to_cstring(source)?;
        let c_tgt = to_cstring(target)?;
        let c_fs = match fs_type {
            Some(s) => Some(to_cstring(s)?),
            None => None,
        };
        let c_data = match data {
            Some(s) => Some(to_cstring(s)?),
            None => None,
        };
        loop {
            let rc = unsafe {
                mount(
                    c_src.as_ptr(),
                    c_tgt.as_ptr(),
                    c_fs.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                    flags,
                    c_data
                        .as_ref()
                        .map_or(ptr::null(), |c| c.as_bytes_with_nul().as_ptr() as *const std::ffi::c_void),
                )
            };
            if rc == 0 {
                return Ok(());
            }
            let err = VolumeError::last_errno();
            if err == VolumeError::Errno(EINTR) {
                continue;
            }
            return Err(err);
        }
    }

    fn raw_umount2(&self, target: &str, flags: i32) -> VolumeResult<()> {
        let c_tgt = to_cstring(target)?;
        loop {
            let rc = unsafe { umount2(c_tgt.as_ptr(), flags) };
            if rc == 0 {
                return Ok(());
            }
            let err = VolumeError::last_errno();
            if err == VolumeError::Errno(EINTR) {
                continue;
            }
            return Err(err);
        }
    }

    fn bind_mount(&self, source: &str, target: &str) -> VolumeResult<()> {
        crate::sys::utils::bind_mount(source, target).map_err(VolumeError::from)
    }

    fn force_unmount(&self, path: &str) -> VolumeResult<()> {
        match self.raw_umount2(path, UMOUNT_NOFOLLOW) {
            Ok(()) => Ok(()),
            Err(VolumeError::Errno(EINVAL)) | Err(VolumeError::Errno(ENOENT)) => Ok(()),
            Err(_) => match self.raw_umount2(path, UMOUNT_NOFOLLOW | MNT_DETACH) {
                Ok(()) => Ok(()),
                Err(VolumeError::Errno(EINVAL)) | Err(VolumeError::Errno(ENOENT)) => Ok(()),
                Err(e) => Err(e),
            },
        }
    }

    fn unmount_tree(&self, path: &str) -> VolumeResult<()> {
        crate::sys::utils::unmount_tree(path).map_err(VolumeError::from)
    }

    fn kill_processes_using_path(&self, path: &str) -> VolumeResult<()> {
        crate::sys::process::kill_processes_using_path(path).map_err(VolumeError::from)
    }

    fn kill_processes_with_tmpfs_mount_prefix(&self, prefix: &str) -> VolumeResult<()> {
        crate::sys::process::kill_processes_with_tmpfs_mount_prefix(prefix)
            .map_err(VolumeError::from)
    }

    fn mount_user_fuse(
        &self,
        user_id: i32,
        lower_path: &str,
        label: &str,
    ) -> VolumeResult<RawFd> {
        let fuse_path = format!("/mnt/user/{}/{}", user_id, label);
        let pre_pass_through = format!("/mnt/pass_through/{}", user_id);
        let pass_through_path = format!("{}/{}", pre_pass_through, label);

        self.prepare_dir("/mnt/user", 0o750, AID_ROOT, AID_MEDIA_RW)?;
        self.prepare_mount_dir_for_user(user_id)?;
        self.prepare_dir(&fuse_path, 0o700, AID_ROOT, AID_ROOT)?;
        self.prepare_dir(&pre_pass_through, 0o710, AID_ROOT, AID_MEDIA_RW)?;
        self.prepare_dir(&pass_through_path, 0o710, AID_ROOT, AID_MEDIA_RW)?;

        if label == "emulated" {
            let target = format!("/storage/emulated/{}", user_id);

            let user_self = format!("/mnt/user/{}/self", user_id);
            self.prepare_dir(&user_self, 0o755, AID_ROOT, AID_ROOT)?;
            let user_link = format!("{}/primary", user_self);
            let _ = fs::remove_file(&user_link);
            let _ = std::os::unix::fs::symlink(&target, &user_link);

            let pt_self = format!("/mnt/pass_through/{}/self", user_id);
            self.prepare_dir(&pt_self, 0o710, AID_ROOT, AID_MEDIA_RW)?;
            let pt_link = format!("{}/primary", pt_self);
            let _ = fs::remove_file(&pt_link);
            let _ = std::os::unix::fs::symlink(&target, &pt_link);
        }

        let fd = self.open_file("/dev/fuse", 2 | 0o2000000 /* O_RDWR | O_CLOEXEC */)?;
        // Leaving out default_permissions matches AOSP Utils.cpp MountUserFuse so the
        // kernel routes permission checks through the MediaProvider FUSE daemon.
        let opts = format!(
            "fd={},rootmode=40000,allow_other,user_id=0,group_id=0,",
            fd
        );
        if let Err(e) = self.raw_mount(
            "/dev/fuse",
            &fuse_path,
            Some("fuse"),
            MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_NOATIME | MS_LAZYTIME,
            Some(&opts),
        ) {
            self.close_fd(fd);
            return Err(e);
        }

        let bind_src = if self.is_sdcardfs_used() {
            format!("/mnt/runtime/full/{}", label)
        } else {
            lower_path.to_string()
        };
        if let Err(e) = self.bind_mount(&bind_src, &pass_through_path) {
            let _ = self.force_unmount(&fuse_path);
            self.close_fd(fd);
            return Err(e);
        }

        Ok(fd)
    }

    fn unmount_user_fuse(
        &self,
        user_id: i32,
        _lower_path: &str,
        label: &str,
    ) -> VolumeResult<()> {
        let fuse_path = format!("/mnt/user/{}/{}", user_id, label);
        let pass_through_path = format!("/mnt/pass_through/{}/{}", user_id, label);
        let res = self.force_unmount(&fuse_path);
        let _ = self.rmdir(&fuse_path);
        let _ = self.force_unmount(&pass_through_path);
        let _ = self.rmdir(&pass_through_path);
        res
    }

    fn unmount_user_fuse_enhanced(
        &self,
        user_id: i32,
        lower_path: &str,
        label: &str,
        user_path: &str,
        bind_mount_paths: &[String],
    ) -> VolumeResult<()> {
        for bp in bind_mount_paths {
            let _ = self.force_unmount(bp);
            let _ = self.rmdir(bp);
        }
        if self.unmount_user_fuse(user_id, lower_path, label).is_err() {
            let _ = self.kill_processes_using_path(user_path);
            self.unmount_user_fuse(user_id, lower_path, label)?;
        }
        Ok(())
    }

    fn configure_read_ahead_for_fuse(&self, mount_path: &str, kb: u32) -> VolumeResult<()> {
        let dev = self.stat_dev(mount_path)?;
        let bdi_file = format!(
            "/sys/class/bdi/{}:{}/read_ahead_kb",
            dev_major(dev),
            dev_minor(dev)
        );
        fs::write(&bdi_file, kb.to_string()).map_err(VolumeError::from)
    }

    fn configure_max_dirty_ratio_for_fuse(&self, mount_path: &str, pct: u32) -> VolumeResult<()> {
        if pct > 100 {
            return Err(VolumeError::InvalidInput(format!(
                "invalid max_ratio: {}",
                pct
            )));
        }
        let dev = self.stat_dev(mount_path)?;
        let bdi_file = format!(
            "/sys/class/bdi/{}:{}/max_ratio",
            dev_major(dev),
            dev_minor(dev)
        );
        fs::write(&bdi_file, pct.to_string()).map_err(VolumeError::from)
    }

    fn abort_fuse_connections(&self) -> VolumeResult<()> {
        let base = "/sys/fs/fuse/connections";
        if let Ok(entries) = fs::read_dir(base) {
            for entry in entries.flatten() {
                let abort_file = entry.path().join("abort");
                let _ = fs::write(abort_file, b"1");
            }
        }
        Ok(())
    }

    fn start_sdcardfs(
        &self,
        raw_path: &str,
        label: &str,
        user_id: i32,
        multi_user: bool,
        primary: bool,
        full_mount_path: &str,
    ) -> VolumeResult<()> {
        let before = self.stat_dev(full_mount_path).unwrap_or(0);
        let mut args = vec![
            "/system/bin/sdcard".to_string(),
            "-u".into(),
            "1023".into(),
            "-g".into(),
            "1023".into(),
        ];
        if multi_user {
            args.extend(["-m".into(), "-w".into(), "-G".into(), "-i".into(), "-o".into()]);
        } else {
            args.push("-U".into());
            args.push(user_id.to_string());
            if primary {
                args.push("-w".into());
            }
        }
        args.push(raw_path.to_string());
        args.push(label.to_string());

        let pid = self.spawn_async(&args)?;
        let start = Instant::now();
        while self.stat_dev(full_mount_path).unwrap_or(before) == before {
            if start.elapsed() > Duration::from_secs(5) {
                return Err(VolumeError::Timeout("sdcardfs spin-up timed out".into()));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.try_wait_pid(pid);
        Ok(())
    }

    fn loop_create(&self, target: &str) -> VolumeResult<String> {
        crate::sys::loop_dev::LoopDevice::create(target).map_err(VolumeError::from)
    }

    fn loop_destroy_by_device(&self, loop_dev: &str) -> VolumeResult<()> {
        crate::sys::loop_dev::LoopDevice::destroy_by_device(loop_dev).map_err(VolumeError::from)
    }

    fn loop_destroy_all(&self) -> VolumeResult<()> {
        crate::sys::loop_dev::LoopDevice::destroy_all()
            .map(|_| ())
            .map_err(VolumeError::from)
    }

    fn loop_create_image_file(&self, path: &str, num_sectors: u64) -> VolumeResult<()> {
        let f = fs::File::create(path)?;
        f.set_len(num_sectors.saturating_mul(512))?;
        Ok(())
    }

    fn prepare_dir(&self, path: &str, mode: u32, uid: u32, gid: u32) -> VolumeResult<()> {
        self.prepare_dir_with_attrs(path, mode, uid, gid, 0)
    }

    fn prepare_dir_with_attrs(
        &self,
        path: &str,
        mode: u32,
        uid: u32,
        gid: u32,
        attrs: u32,
    ) -> VolumeResult<()> {
        // Let kernel SELinux type_transition rules label mountpoint stubs under
        // /mnt/media_rw/* (-> mnt_media_rw_stub_file) and /storage/* (-> storage_stub_file),
        // matching AOSP libcutils fs_prepare_dir() in PublicVolume.cpp.
        let use_fscreatecon =
            !path.starts_with("/mnt/media_rw/") && !path.starts_with("/storage/");
        let _guard = if use_fscreatecon {
            Some(
                crate::sys::selinux::FsCreateConGuard::enter(path, S_IFDIR)
                    .map_err(VolumeError::from)?,
            )
        } else {
            None
        };
        let cpath = to_cstring(path)?;
        unsafe {
            if mkdir(cpath.as_ptr(), mode) != 0 {
                let err = VolumeError::last_errno();
                if err != VolumeError::Errno(EEXIST) {
                    return Err(err);
                }
            }
            // chown MUST run before chmod so S_ISGID (0o2000) / S_ISUID are preserved.
            if chown(cpath.as_ptr(), uid, gid) != 0 {
                return Err(VolumeError::last_errno());
            }
            if chmod(cpath.as_ptr(), mode) != 0 {
                return Err(VolumeError::last_errno());
            }
        }
        if attrs != 0 {
            crate::sys::utils::set_attrs(path, attrs).map_err(VolumeError::from)?;
        }
        Ok(())
    }

    fn prepare_mount_dir_for_user(&self, user_id: i32) -> VolumeResult<()> {
        let path = format!("/mnt/user/{}", user_id);
        let uid = if user_id != 0 { AID_ROOT } else { AID_SHELL };
        let gid = multiuser_get_uid(user_id, AID_EVERYBODY);
        self.prepare_dir(&path, 0o710, uid, gid)
    }

    fn prepare_android_dirs(&self, volume_root: &str) -> VolumeResult<()> {
        // Matches AOSP Utils.cpp::PrepareAndroidDirs:
        // mode 02771 (S_IRWXU | S_IRWXG | S_IXOTH | S_ISGID) so apps can traverse
        // Android/{data,obb,media} and subdirectories inherit the directory GID.
        let use_sdcardfs = self.is_sdcardfs_used();
        let mode = 0o2771;
        let root = volume_root.trim_end_matches('/');
        let android = format!("{}/Android", root);
        self.prepare_dir(&android, mode, AID_MEDIA_RW, AID_MEDIA_RW)?;

        let data_gid = if use_sdcardfs {
            AID_MEDIA_RW
        } else {
            AID_EXT_DATA_RW
        };
        self.prepare_dir(&format!("{}/data", android), mode, AID_MEDIA_RW, data_gid)?;

        let obb_dir = format!("{}/obb", android);
        let obb_gid = if use_sdcardfs {
            AID_MEDIA_RW
        } else {
            AID_EXT_OBB_RW
        };
        self.prepare_dir(&obb_dir, mode, AID_MEDIA_RW, obb_gid)?;
        if !use_sdcardfs {
            set_default_acl(&obb_dir, mode, AID_MEDIA_RW, obb_gid, &[])?;
        }

        self.prepare_dir(
            &format!("{}/media", android),
            mode,
            AID_MEDIA_RW,
            AID_MEDIA_RW,
        )?;
        Ok(())
    }

    fn prepare_app_dir_from_root(
        &self,
        lower_path: &str,
        volume_root: &str,
        app_uid: i32,
        fixup_existing_only: bool,
    ) -> VolumeResult<()> {
        self.prepare_android_dirs(volume_root)?;

        let root = volume_root.trim_end_matches('/');
        let rel = lower_path
            .strip_prefix(root)
            .ok_or(VolumeError::Errno(EINVAL))?;
        let use_sdcardfs = self.is_sdcardfs_used();
        let uid = app_uid as u32;
        let mut additional_gids: Vec<u32> = Vec::new();

        let (app_dir, gid, mut project_id) = if rel.starts_with("/Android/data/") {
            let gid = if use_sdcardfs {
                AID_MEDIA_RW
            } else {
                additional_gids.push(uid);
                AID_EXT_DATA_RW
            };
            (
                "/Android/data",
                gid,
                uid.saturating_sub(AID_APP_START)
                    .saturating_add(PROJECT_ID_EXT_DATA_START),
            )
        } else if rel.starts_with("/Android/media/") {
            (
                "/Android/media",
                AID_MEDIA_RW,
                uid.saturating_sub(AID_APP_START)
                    .saturating_add(PROJECT_ID_EXT_DATA_START),
            )
        } else if rel.starts_with("/Android/obb/") {
            let gid = if use_sdcardfs {
                AID_MEDIA_RW
            } else {
                additional_gids.push(uid);
                AID_EXT_OBB_RW
            };
            (
                "/Android/obb",
                gid,
                uid.saturating_sub(AID_APP_START)
                    .saturating_add(PROJECT_ID_EXT_OBB_START),
            )
        } else {
            return Err(VolumeError::Errno(EINVAL));
        };

        let mode = 0o2770;
        let left = rel
            .strip_prefix(app_dir)
            .unwrap_or("")
            .trim_start_matches('/');
        let mut cur = format!("{}{}", root, app_dir);
        for (depth, component) in left.split('/').filter(|c| !c.is_empty()).enumerate() {
            cur.push('/');
            cur.push_str(component);

            if app_dir == "/Android/data" && depth == 1 && component == "cache" {
                project_id = uid
                    .saturating_sub(AID_APP_START)
                    .saturating_add(PROJECT_ID_EXT_CACHE_START);
            }

            if fixup_existing_only && self.path_exists(&cur) {
                fixup_app_dir(self, &cur, mode, uid, gid, project_id, use_sdcardfs)?;
            } else {
                self.prepare_dir(&cur, mode, uid, gid)?;
                if !use_sdcardfs {
                    set_quota_project_id(&cur, project_id)?;
                }
            }

            if depth == 0 && !use_sdcardfs {
                set_default_acl(&cur, mode, uid, gid, &additional_gids)?;
                set_quota_inherit(&cur)?;
            }
        }
        Ok(())
    }

    fn fs_mkdirs(&self, path: &str, mode: u32) -> VolumeResult<()> {
        fs::create_dir_all(path)?;
        let cpath = to_cstring(path)?;
        unsafe {
            let _ = chmod(cpath.as_ptr(), mode);
        }
        Ok(())
    }

    fn restorecon_recursive(&self, path: &str) -> VolumeResult<()> {
        crate::sys::selinux::restorecon(
            path,
            crate::sys::selinux::SELINUX_ANDROID_RESTORECON_RECURSE,
        )
        .map_err(VolumeError::from)
    }

    fn read_file_to_string(&self, path: &str) -> VolumeResult<String> {
        fs::read_to_string(path).map_err(VolumeError::from)
    }

    fn write_bytes_to_file(&self, path: &str, data: &[u8]) -> VolumeResult<()> {
        if let Some(parent) = Path::new(path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, data).map_err(VolumeError::from)
    }

    fn path_exists(&self, path: &str) -> bool {
        Path::new(path).exists()
    }

    fn rename_path(&self, from: &str, to: &str) -> VolumeResult<()> {
        fs::rename(from, to).map_err(VolumeError::from)
    }

    fn unlink_file(&self, path: &str) -> VolumeResult<()> {
        let cpath = to_cstring(path)?;
        unsafe {
            if unlink(cpath.as_ptr()) != 0 {
                return Err(VolumeError::last_errno());
            }
        }
        Ok(())
    }

    fn rmdir(&self, path: &str) -> VolumeResult<()> {
        let cpath = to_cstring(path)?;
        unsafe {
            if rmdir(cpath.as_ptr()) != 0 {
                return Err(VolumeError::last_errno());
            }
        }
        Ok(())
    }

    fn stat_rdev(&self, path: &str) -> VolumeResult<u64> {
        let cpath = to_cstring(path)?;
        let mut sb: StatBuf = unsafe { std::mem::zeroed() };
        let rc = unsafe { stat(cpath.as_ptr(), &mut sb as *mut StatBuf) };
        if rc != 0 {
            return Err(VolumeError::last_errno());
        }
        Ok(sb.st_rdev)
    }

    fn stat_dev(&self, path: &str) -> VolumeResult<u64> {
        let cpath = to_cstring(path)?;
        let mut sb: StatBuf = unsafe { std::mem::zeroed() };
        let rc = unsafe { stat(cpath.as_ptr(), &mut sb as *mut StatBuf) };
        if rc != 0 {
            return Err(VolumeError::last_errno());
        }
        Ok(sb.st_dev)
    }

    fn open_file(&self, path: &str, flags: i32) -> VolumeResult<RawFd> {
        let cpath = to_cstring(path)?;
        loop {
            let fd = unsafe { open(cpath.as_ptr(), flags) };
            if fd >= 0 {
                return Ok(fd);
            }
            let err = VolumeError::last_errno();
            if err == VolumeError::Errno(EINTR) {
                continue;
            }
            return Err(err);
        }
    }

    fn close_fd(&self, fd: RawFd) {
        if fd >= 0 {
            unsafe {
                close(fd);
            }
        }
    }

    fn read_dir_entries(&self, path: &str) -> VolumeResult<Vec<String>> {
        let mut out = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let name = entry.file_name();
            let bytes = name.as_bytes();
            if bytes == b"." || bytes == b".." {
                continue;
            }
            out.push(String::from_utf8_lossy(bytes).into_owned());
        }
        Ok(out)
    }

    fn get_tree_bytes(&self, path: &str) -> u64 {
        fn walk(p: &Path, acc: &mut u64) {
            if let Ok(entries) = fs::read_dir(p) {
                for entry in entries.flatten() {
                    if let Ok(meta) = entry.metadata() {
                        if meta.is_dir() {
                            walk(&entry.path(), acc);
                        } else {
                            *acc = acc.saturating_add(meta.len());
                        }
                    }
                }
            }
        }
        let mut total = 0u64;
        walk(Path::new(path), &mut total);
        total
    }

    fn get_free_bytes(&self, path: &str) -> u64 {
        let cpath = match to_cstring(path) {
            Ok(c) => c,
            Err(_) => return 0,
        };
        let mut vfs: StatVfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { statvfs(cpath.as_ptr(), &mut vfs as *mut StatVfs) };
        if rc != 0 {
            return 0;
        }
        vfs.f_bavail.saturating_mul(vfs.f_frsize)
    }

    fn generate_random_uuid(&self) -> VolumeResult<[u8; 16]> {
        use std::io::Read;
        let mut buf = [0u8; 16];
        let mut f = fs::File::open("/dev/urandom")?;
        f.read_exact(&mut buf)?;
        // RFC 4122 version 4 UUID bits.
        buf[6] = (buf[6] & 0x0f) | 0x40;
        buf[8] = (buf[8] & 0x3f) | 0x80;
        Ok(buf)
    }

    fn read_proc_mounts(&self) -> VolumeResult<Vec<String>> {
        let content = fs::read_to_string("/proc/mounts")?;
        let mut mounts = Vec::new();
        for line in content.lines() {
            let mut parts = line.split_whitespace();
            let _dev = parts.next();
            if let Some(dir) = parts.next() {
                mounts.push(unescape_mount_path(dir));
            }
        }
        Ok(mounts)
    }
}

fn set_default_acl(
    path: &str,
    mode: u32,
    uid: u32,
    gid: u32,
    additional_gids: &[u32],
) -> VolumeResult<()> {
    let mut entries = Vec::with_capacity(
        3 + if additional_gids.is_empty() { 0 } else { additional_gids.len() + 1 },
    );
    entries.push(PosixAclXattrEntry {
        e_tag: ACL_USER_OBJ,
        e_perm: ((mode & 0o700) >> 6) as u16,
        e_id: uid,
    });
    entries.push(PosixAclXattrEntry {
        e_tag: ACL_GROUP_OBJ,
        e_perm: ((mode & 0o070) >> 3) as u16,
        e_id: gid,
    });
    if !additional_gids.is_empty() {
        for &agid in additional_gids {
            entries.push(PosixAclXattrEntry {
                e_tag: ACL_GROUP,
                e_perm: ((mode & 0o070) >> 3) as u16,
                e_id: agid,
            });
        }
        entries.push(PosixAclXattrEntry {
            e_tag: ACL_MASK,
            e_perm: ((mode & 0o070) >> 3) as u16,
            e_id: u32::MAX,
        });
    }
    entries.push(PosixAclXattrEntry {
        e_tag: ACL_OTHER,
        e_perm: (mode & 0o007) as u16,
        e_id: u32::MAX,
    });

    let header = PosixAclXattrHeader {
        a_version: POSIX_ACL_XATTR_VERSION,
    };
    let hdr_size = std::mem::size_of::<PosixAclXattrHeader>();
    let ent_size = std::mem::size_of::<PosixAclXattrEntry>();
    let mut buf = Vec::with_capacity(hdr_size + entries.len() * ent_size);
    unsafe {
        buf.extend_from_slice(std::slice::from_raw_parts(
            &header as *const PosixAclXattrHeader as *const u8,
            hdr_size,
        ));
        for e in &entries {
            buf.extend_from_slice(std::slice::from_raw_parts(
                e as *const PosixAclXattrEntry as *const u8,
                ent_size,
            ));
        }
    }

    let cpath = to_cstring(path)?;
    let cname = to_cstring("system.posix_acl_default")?;
    let rc = unsafe {
        setxattr(
            cpath.as_ptr(),
            cname.as_ptr(),
            buf.as_ptr() as *const std::ffi::c_void,
            buf.len(),
            0,
        )
    };
    if rc != 0 {
        let err = VolumeError::last_errno();
        // Match AOSP Utils.cpp: ignore EOPNOTSUPP/ENOTTY on filesystems without POSIX ACLs.
        if err != VolumeError::Errno(EOPNOTSUPP) && err != VolumeError::Errno(ENOTTY) {
            return Err(err);
        }
    }
    Ok(())
}

fn set_quota_inherit(path: &str) -> VolumeResult<()> {
    let cpath = to_cstring(path)?;
    let fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC) };
    if fd < 0 {
        return Err(VolumeError::last_errno());
    }
    let mut flags: u64 = 0;
    let rc = unsafe {
        let r = ioctl(fd, FS_IOC_GETFLAGS, &mut flags as *mut u64);
        if r == 0 {
            flags |= FS_PROJINHERIT_FL;
            ioctl(fd, FS_IOC_SETFLAGS, &flags as *const u64)
        } else {
            r
        }
    };
    let err = if rc != 0 {
        Some(VolumeError::last_errno())
    } else {
        None
    };
    unsafe {
        let _ = close(fd);
    }
    if let Some(e) = err {
        if e != VolumeError::Errno(EOPNOTSUPP) && e != VolumeError::Errno(ENOTTY) {
            return Err(e);
        }
    }
    Ok(())
}

fn set_quota_project_id(path: &str, project_id: u32) -> VolumeResult<()> {
    let cpath = to_cstring(path)?;
    let mut sfs: StatFs = unsafe { std::mem::zeroed() };
    if unsafe { statfs(cpath.as_ptr(), &mut sfs) } == 0 && sfs.f_type != EXT4_SUPER_MAGIC {
        // Still attempt FS_IOC_FSGETXATTR on f2fs; ignore ENOTTY/EOPNOTSUPP below.
    }
    let fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC) };
    if fd < 0 {
        return Err(VolumeError::last_errno());
    }
    let mut fsx: FsXAttr = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        let r = ioctl(fd, FS_IOC_FSGETXATTR, &mut fsx as *mut FsXAttr);
        if r == 0 {
            fsx.fsx_projid = project_id;
            ioctl(fd, FS_IOC_FSSETXATTR, &fsx as *const FsXAttr)
        } else {
            r
        }
    };
    let err = if rc != 0 {
        Some(VolumeError::last_errno())
    } else {
        None
    };
    unsafe {
        let _ = close(fd);
    }
    if let Some(e) = err {
        if e != VolumeError::Errno(EOPNOTSUPP) && e != VolumeError::Errno(ENOTTY) {
            return Err(e);
        }
    }
    Ok(())
}

fn fixup_app_dir(
    sys: &LinuxSysBackend,
    root: &str,
    dir_mode: u32,
    uid: u32,
    gid: u32,
    project_id: u32,
    use_sdcardfs: bool,
) -> VolumeResult<()> {
    let mut stack = vec![root.to_string()];
    while let Some(cur) = stack.pop() {
        let meta = match fs::symlink_metadata(&cur) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let cpath = to_cstring(&cur)?;
        let is_dir = meta.file_type().is_dir();
        let is_symlink = meta.file_type().is_symlink();
        unsafe {
            if is_symlink {
                let _ = lchown(cpath.as_ptr(), uid, gid);
                continue;
            }
            let _ = chown(cpath.as_ptr(), uid, gid);
            let target_mode = if is_dir { dir_mode } else { 0o660 };
            let _ = chmod(cpath.as_ptr(), target_mode);
        }
        if !use_sdcardfs {
            let _ = set_quota_project_id(&cur, project_id);
        }
        if is_dir {
            if let Ok(entries) = fs::read_dir(&cur) {
                for entry in entries.flatten() {
                    if let Some(p) = entry.path().to_str() {
                        stack.push(p.to_string());
                    }
                }
            }
        }
    }
    let _ = sys;
    Ok(())
}

/// Parses a single `blkid` output line (`DEV: TYPE="..." UUID="..." LABEL="..."`).
pub(crate) fn parse_blkid_line(line: &str, out: &mut FsMetadata) {
    let body = match line.find(':') {
        Some(idx) => &line[idx + 1..],
        None => line,
    };
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        let key = &body[key_start..i];
        i += 1; // skip '='
        let val = if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let mut buf = String::new();
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                }
                buf.push(bytes[i] as char);
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'"' {
                i += 1;
            }
            buf
        } else {
            let val_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            body[val_start..i].to_string()
        };
        match key {
            "TYPE" => out.fs_type = val,
            "UUID" => out.fs_uuid = val,
            "LABEL" => out.fs_label = val,
            _ => {}
        }
    }
}

/// Decodes octal escapes (e.g. `\040` -> `' '`) in `/proc/mounts` target paths.
pub(crate) fn unescape_mount_path(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            let d0 = bytes[i + 1];
            let d1 = bytes[i + 2];
            let d2 = bytes[i + 3];
            if (b'0'..=b'7').contains(&d0)
                && (b'0'..=b'7').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
            {
                let v = ((d0 - b'0') << 6) | ((d1 - b'0') << 3) | (d2 - b'0');
                out.push(v);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Default [`CryptoBackend`] using `volume_model::select_volume_encryption_method`
/// and `/dev/urandom` key generation.
#[derive(Debug, Default)]
pub struct DefaultCryptoBackend {
    first_api_level: u64,
    method_prop: String,
}

impl DefaultCryptoBackend {
    pub fn new(first_api_level: u64, method_prop: impl Into<String>) -> Self {
        Self {
            first_api_level,
            method_prop: method_prop.into(),
        }
    }
}

impl CryptoBackend for DefaultCryptoBackend {
    fn get_property(&self, key: &str, default: &str) -> String {
        if key == "ro.crypto.volume.metadata.method" && !self.method_prop.is_empty() {
            return self.method_prop.clone();
        }
        default.to_string()
    }

    fn get_uint_property(&self, key: &str, default: u64) -> u64 {
        if key == "ro.product.first_api_level" && self.first_api_level > 0 {
            return self.first_api_level;
        }
        default
    }

    fn generate_volume_key(&self) -> VolumeResult<KeyBuffer> {
        let method = select_volume_encryption_method(
            self.get_uint_property("ro.product.first_api_level", 35),
            &self.get_property("ro.crypto.volume.metadata.method", "default"),
        );
        let key_len = match method {
            VolumeEncryptionMethod::DefaultKey => 64,
            VolumeEncryptionMethod::Crypt => 16,
            VolumeEncryptionMethod::Failed => {
                return Err(VolumeError::Crypto(
                    "invalid volume encryption method".into(),
                ));
            }
        };
        use std::io::Read;
        let mut buf = vec![0u8; key_len];
        let mut f = fs::File::open("/dev/urandom")?;
        f.read_exact(&mut buf)?;
        Ok(KeyBuffer::new(buf))
    }

    fn setup_ext_volume(
        &self,
        label: &str,
        _blk_device: &str,
        key: &KeyBuffer,
    ) -> VolumeResult<String> {
        if label.is_empty() || key.is_empty() {
            return Err(VolumeError::Crypto("empty label or key".into()));
        }
        let method = select_volume_encryption_method(
            self.get_uint_property("ro.product.first_api_level", 35),
            &self.get_property("ro.crypto.volume.metadata.method", "default"),
        );
        match method {
            VolumeEncryptionMethod::DefaultKey | VolumeEncryptionMethod::Crypt => {
                Ok(format!("/dev/block/mapper/{}", label))
            }
            VolumeEncryptionMethod::Failed => Err(VolumeError::Crypto(
                "volume encryption setup failed".into(),
            )),
        }
    }

    fn delete_dm_device(&self, _name: &str) -> VolumeResult<()> {
        Ok(())
    }

    fn delete_dm_device_if_exists(&self, _name: &str) -> VolumeResult<()> {
        Ok(())
    }
}

/// Helper to read a C string safely into an owned `String` (lossy UTF-8).
#[inline]
pub(crate) unsafe fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    CStr::from_ptr(ptr).to_string_lossy().into_owned()
}
