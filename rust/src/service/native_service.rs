// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Full `android.os.IVold` Binder service & client proxies via raw `libbinder_ndk.so` FFI.
//!
//! Zero external crates: implements all 86 `IVold.aidl` transactions in exact declaration
//! order (1..=86), `dump()`, `IVoldListener` / `IVoldMountCallback` / `IVoldTaskListener`
//! callback proxies, `IncrementalFileSystemControlParcel` marshaling, and `VoldClient` for `vdc`.

use std::ffi::{c_char, c_int, c_void, CString};
use std::io::Error as IoError;
use std::ptr;
use std::thread;

use super::validation::{
    check_argument_hex, check_argument_id, check_argument_path, check_incremental_path,
    check_permission, enforce_system_or_root, calling_uid, IncrementalPathKind,
};
use super::{
    BinderRef, BinderStatusT, TaskExtras, TransactionCodeT, VoldBinderStatus, AID_ROOT, AID_SHELL,
    AID_SYSTEM, EX_NONE, FIRST_CALL_TRANSACTION, FLAG_ONEWAY, PARTITION_TYPE_MIXED,
    PARTITION_TYPE_PRIVATE, PARTITION_TYPE_PUBLIC, STATUS_OK, STATUS_PERMISSION_DENIED,
    STATUS_UNKNOWN_TRANSACTION,
};

#[cfg(target_os = "android")]
use super::{
    parcel, ABinderProcess_disableBackgroundScheduling, ABinderProcess_startThreadPool, AIBinder,
    AIBinder_Class_define, AIBinder_Class_setOnDump, AIBinder_decStrong, AIBinder_new,
    AIBinder_prepareTransaction, AIBinder_transact, AParcel, AParcel_delete,
    AParcel_getDataPosition, AParcel_setDataPosition, AServiceManager_addService,
};

pub const VOLD_SERVICE_NAME: &str = "vold";
pub const VOLD_INTERFACE_DESCRIPTOR: &str = "android.os.IVold";
const DUMP_PERMISSION: &str = "android.permission.DUMP";

// ============================================================================
// Exact IVold.aidl Transaction Codes (declaration order 1..=86)
// ============================================================================

pub const TX_SET_LISTENER: TransactionCodeT = FIRST_CALL_TRANSACTION + 0; // 1
pub const TX_ABORT_FUSE: TransactionCodeT = FIRST_CALL_TRANSACTION + 1; // 2
pub const TX_MONITOR: TransactionCodeT = FIRST_CALL_TRANSACTION + 2; // 3
pub const TX_RESET: TransactionCodeT = FIRST_CALL_TRANSACTION + 3; // 4
pub const TX_SHUTDOWN: TransactionCodeT = FIRST_CALL_TRANSACTION + 4; // 5
pub const TX_ON_USER_ADDED: TransactionCodeT = FIRST_CALL_TRANSACTION + 5; // 6
pub const TX_ON_USER_REMOVED: TransactionCodeT = FIRST_CALL_TRANSACTION + 6; // 7
pub const TX_ON_USER_STARTED: TransactionCodeT = FIRST_CALL_TRANSACTION + 7; // 8
pub const TX_ON_USER_STOPPED: TransactionCodeT = FIRST_CALL_TRANSACTION + 8; // 9
pub const TX_ADD_APP_IDS: TransactionCodeT = FIRST_CALL_TRANSACTION + 9; // 10
pub const TX_ADD_SANDBOX_IDS: TransactionCodeT = FIRST_CALL_TRANSACTION + 10; // 11
pub const TX_ON_SECURE_KEYGUARD_STATE_CHANGED: TransactionCodeT = FIRST_CALL_TRANSACTION + 11; // 12
pub const TX_PARTITION: TransactionCodeT = FIRST_CALL_TRANSACTION + 12; // 13
pub const TX_FORGET_PARTITION: TransactionCodeT = FIRST_CALL_TRANSACTION + 13; // 14
pub const TX_MOUNT: TransactionCodeT = FIRST_CALL_TRANSACTION + 14; // 15
pub const TX_UNMOUNT: TransactionCodeT = FIRST_CALL_TRANSACTION + 15; // 16
pub const TX_FORMAT: TransactionCodeT = FIRST_CALL_TRANSACTION + 16; // 17
pub const TX_BENCHMARK: TransactionCodeT = FIRST_CALL_TRANSACTION + 17; // 18
pub const TX_MOVE_STORAGE: TransactionCodeT = FIRST_CALL_TRANSACTION + 18; // 19
pub const TX_REMOUNT_UID: TransactionCodeT = FIRST_CALL_TRANSACTION + 19; // 20
pub const TX_REMOUNT_APP_STORAGE_DIRS: TransactionCodeT = FIRST_CALL_TRANSACTION + 20; // 21
pub const TX_UNMOUNT_APP_STORAGE_DIRS: TransactionCodeT = FIRST_CALL_TRANSACTION + 21; // 22
pub const TX_SETUP_APP_DIR: TransactionCodeT = FIRST_CALL_TRANSACTION + 22; // 23
pub const TX_FIXUP_APP_DIR: TransactionCodeT = FIRST_CALL_TRANSACTION + 23; // 24
pub const TX_ENSURE_APP_DIRS_CREATED: TransactionCodeT = FIRST_CALL_TRANSACTION + 24; // 25
pub const TX_CREATE_OBB: TransactionCodeT = FIRST_CALL_TRANSACTION + 25; // 26
pub const TX_DESTROY_OBB: TransactionCodeT = FIRST_CALL_TRANSACTION + 26; // 27
pub const TX_FSTRIM: TransactionCodeT = FIRST_CALL_TRANSACTION + 27; // 28
pub const TX_RUN_IDLE_MAINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 28; // 29
pub const TX_ABORT_IDLE_MAINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 29; // 30
pub const TX_GET_STORAGE_LIFE_TIME: TransactionCodeT = FIRST_CALL_TRANSACTION + 30; // 31
pub const TX_SET_GC_URGENT_PACE: TransactionCodeT = FIRST_CALL_TRANSACTION + 31; // 32
pub const TX_SET_MAX_LOCK_ELAPSED_TIME: TransactionCodeT = FIRST_CALL_TRANSACTION + 32; // 33
pub const TX_REFRESH_LATEST_WRITE: TransactionCodeT = FIRST_CALL_TRANSACTION + 33; // 34
pub const TX_GET_WRITE_AMOUNT: TransactionCodeT = FIRST_CALL_TRANSACTION + 34; // 35
pub const TX_MOUNT_APP_FUSE: TransactionCodeT = FIRST_CALL_TRANSACTION + 35; // 36
pub const TX_UNMOUNT_APP_FUSE: TransactionCodeT = FIRST_CALL_TRANSACTION + 36; // 37
pub const TX_FBE_ENABLE: TransactionCodeT = FIRST_CALL_TRANSACTION + 37; // 38
pub const TX_INIT_USER0: TransactionCodeT = FIRST_CALL_TRANSACTION + 38; // 39
pub const TX_MOUNT_FSTAB: TransactionCodeT = FIRST_CALL_TRANSACTION + 39; // 40
pub const TX_ENCRYPT_FSTAB: TransactionCodeT = FIRST_CALL_TRANSACTION + 40; // 41
pub const TX_SET_STORAGE_BINDING_SEED: TransactionCodeT = FIRST_CALL_TRANSACTION + 41; // 42
pub const TX_CREATE_USER_STORAGE_KEYS: TransactionCodeT = FIRST_CALL_TRANSACTION + 42; // 43
pub const TX_DESTROY_USER_STORAGE_KEYS: TransactionCodeT = FIRST_CALL_TRANSACTION + 43; // 44
pub const TX_SET_CE_STORAGE_PROTECTION: TransactionCodeT = FIRST_CALL_TRANSACTION + 44; // 45
pub const TX_GET_UNLOCKED_USERS: TransactionCodeT = FIRST_CALL_TRANSACTION + 45; // 46
pub const TX_UNLOCK_CE_STORAGE: TransactionCodeT = FIRST_CALL_TRANSACTION + 46; // 47
pub const TX_LOCK_CE_STORAGE: TransactionCodeT = FIRST_CALL_TRANSACTION + 47; // 48
pub const TX_PREPARE_USER_STORAGE: TransactionCodeT = FIRST_CALL_TRANSACTION + 48; // 49
pub const TX_DESTROY_USER_STORAGE: TransactionCodeT = FIRST_CALL_TRANSACTION + 49; // 50
pub const TX_PREPARE_SANDBOX_FOR_APP: TransactionCodeT = FIRST_CALL_TRANSACTION + 50; // 51
pub const TX_DESTROY_SANDBOX_FOR_APP: TransactionCodeT = FIRST_CALL_TRANSACTION + 51; // 52
pub const TX_START_CHECKPOINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 52; // 53
pub const TX_NEEDS_CHECKPOINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 53; // 54
pub const TX_NEEDS_ROLLBACK: TransactionCodeT = FIRST_CALL_TRANSACTION + 54; // 55
pub const TX_IS_CHECKPOINTING: TransactionCodeT = FIRST_CALL_TRANSACTION + 55; // 56
pub const TX_ABORT_CHANGES: TransactionCodeT = FIRST_CALL_TRANSACTION + 56; // 57
pub const TX_COMMIT_CHANGES: TransactionCodeT = FIRST_CALL_TRANSACTION + 57; // 58
pub const TX_SYNC_STORAGE: TransactionCodeT = FIRST_CALL_TRANSACTION + 58; // 59
pub const TX_PREPARE_CHECKPOINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 59; // 60
pub const TX_RESTORE_CHECKPOINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 60; // 61
pub const TX_RESTORE_CHECKPOINT_PART: TransactionCodeT = FIRST_CALL_TRANSACTION + 61; // 62
pub const TX_MARK_BOOT_ATTEMPT: TransactionCodeT = FIRST_CALL_TRANSACTION + 62; // 63
pub const TX_SUPPORTS_CHECKPOINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 63; // 64
pub const TX_SUPPORTS_BLOCK_CHECKPOINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 64; // 65
pub const TX_SUPPORTS_FILE_CHECKPOINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 65; // 66
pub const TX_RESET_CHECKPOINT: TransactionCodeT = FIRST_CALL_TRANSACTION + 66; // 67
pub const TX_EARLY_BOOT_ENDED: TransactionCodeT = FIRST_CALL_TRANSACTION + 67; // 68
pub const TX_CREATE_STUB_VOLUME: TransactionCodeT = FIRST_CALL_TRANSACTION + 68; // 69
pub const TX_DESTROY_STUB_VOLUME: TransactionCodeT = FIRST_CALL_TRANSACTION + 69; // 70
pub const TX_OPEN_APP_FUSE_FILE: TransactionCodeT = FIRST_CALL_TRANSACTION + 70; // 71
pub const TX_INC_FS_ENABLED: TransactionCodeT = FIRST_CALL_TRANSACTION + 71; // 72
pub const TX_MOUNT_INC_FS: TransactionCodeT = FIRST_CALL_TRANSACTION + 72; // 73
pub const TX_UNMOUNT_INC_FS: TransactionCodeT = FIRST_CALL_TRANSACTION + 73; // 74
pub const TX_SET_INC_FS_MOUNT_OPTIONS: TransactionCodeT = FIRST_CALL_TRANSACTION + 74; // 75
pub const TX_BIND_MOUNT: TransactionCodeT = FIRST_CALL_TRANSACTION + 75; // 76
pub const TX_DESTROY_DSU_METADATA_KEY: TransactionCodeT = FIRST_CALL_TRANSACTION + 76; // 77
pub const TX_GET_STORAGE_SIZE: TransactionCodeT = FIRST_CALL_TRANSACTION + 77; // 78
pub const TX_GET_STORAGE_REMAINING_LIFETIME: TransactionCodeT = FIRST_CALL_TRANSACTION + 78; // 79
pub const TX_GET_WRITE_BOOSTER_BUFFER_SIZE: TransactionCodeT = FIRST_CALL_TRANSACTION + 79; // 80
pub const TX_GET_WRITE_BOOSTER_BUFFER_AVAILABLE_PERCENT: TransactionCodeT =
    FIRST_CALL_TRANSACTION + 80; // 81
pub const TX_SET_WRITE_BOOSTER_BUFFER_FLUSH: TransactionCodeT = FIRST_CALL_TRANSACTION + 81; // 82
pub const TX_SET_WRITE_BOOSTER_BUFFER_ON: TransactionCodeT = FIRST_CALL_TRANSACTION + 82; // 83
pub const TX_GET_WRITE_BOOSTER_LIFE_TIME_ESTIMATE: TransactionCodeT = FIRST_CALL_TRANSACTION + 83; // 84
pub const TX_CONTROL_ALIASING_SPACE: TransactionCodeT = FIRST_CALL_TRANSACTION + 84; // 85
pub const TX_GET_ALIASING_STATE: TransactionCodeT = FIRST_CALL_TRANSACTION + 85; // 86

// ============================================================================
// Raw POSIX & vold_sys_shim FFI (IncFS + sync + dprintf/write + close)
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VoldIncFsControlFds {
    pub cmd_fd: i32,
    pub pending_reads_fd: i32,
    pub log_fd: i32,
    pub blocks_written_fd: i32,
}

impl Default for VoldIncFsControlFds {
    fn default() -> Self {
        Self {
            cmd_fd: -1,
            pending_reads_fd: -1,
            log_fd: -1,
            blocks_written_fd: -1,
        }
    }
}

impl VoldIncFsControlFds {
    pub fn close_all(&mut self) {
        for fd in [
            &mut self.cmd_fd,
            &mut self.pending_reads_fd,
            &mut self.log_fd,
            &mut self.blocks_written_fd,
        ] {
            if *fd >= 0 {
                unsafe {
                    let _ = close(*fd);
                }
                *fd = -1;
            }
        }
    }
}

extern "C" {
    fn sync();
    fn close(fd: c_int) -> c_int;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;

    #[cfg(target_os = "android")]
    fn vold_shim_incfs_initialize();
    #[cfg(target_os = "android")]
    fn vold_shim_incfs_enabled() -> bool;
    #[cfg(target_os = "android")]
    fn vold_shim_incfs_mount(
        backing_path: *const c_char,
        target_dir: *const c_char,
        flags: i32,
        sysfs_name: *const c_char,
        out_fds: *mut VoldIncFsControlFds,
    ) -> i32;
    #[cfg(target_os = "android")]
    fn vold_shim_incfs_unmount(dir: *const c_char) -> i32;
    #[cfg(target_os = "android")]
    fn vold_shim_incfs_set_mount_options(
        fds: *const VoldIncFsControlFds,
        enable_read_logs: bool,
        enable_read_timeouts: bool,
        sysfs_name: *const c_char,
    ) -> i32;
    #[cfg(target_os = "android")]
    fn vold_shim_incfs_bind_mount(
        source_dir: *const c_char,
        target_dir: *const c_char,
    ) -> i32;
}

// ============================================================================
// Callback Client Proxies (IVoldListener, IVoldMountCallback, IVoldTaskListener)
// ============================================================================

/// Client proxy for `oneway interface android.os.IVoldListener`.
#[derive(Clone)]
pub struct VoldListenerProxy {
    binder: BinderRef,
}

impl VoldListenerProxy {
    pub const TX_ON_DISK_CREATED: TransactionCodeT = FIRST_CALL_TRANSACTION + 0; // 1
    pub const TX_ON_DISK_SCANNED: TransactionCodeT = FIRST_CALL_TRANSACTION + 1; // 2
    pub const TX_ON_DISK_METADATA_CHANGED: TransactionCodeT = FIRST_CALL_TRANSACTION + 2; // 3
    pub const TX_ON_DISK_DESTROYED: TransactionCodeT = FIRST_CALL_TRANSACTION + 3; // 4
    pub const TX_ON_VOLUME_CREATED: TransactionCodeT = FIRST_CALL_TRANSACTION + 4; // 5
    pub const TX_ON_VOLUME_STATE_CHANGED: TransactionCodeT = FIRST_CALL_TRANSACTION + 5; // 6
    pub const TX_ON_VOLUME_METADATA_CHANGED: TransactionCodeT = FIRST_CALL_TRANSACTION + 6; // 7
    pub const TX_ON_VOLUME_PATH_CHANGED: TransactionCodeT = FIRST_CALL_TRANSACTION + 7; // 8
    pub const TX_ON_VOLUME_INTERNAL_PATH_CHANGED: TransactionCodeT = FIRST_CALL_TRANSACTION + 8; // 9
    pub const TX_ON_VOLUME_DESTROYED: TransactionCodeT = FIRST_CALL_TRANSACTION + 9; // 10

    pub fn new(binder: BinderRef) -> Self {
        #[cfg(target_os = "android")]
        unsafe {
            super::associate_proxy_class(binder.as_ptr(), b"android.os.IVoldListener\0");
        }
        Self { binder }
    }

    #[cfg(target_os = "android")]
    fn send_oneway<F>(&self, code: TransactionCodeT, write_args: F) -> Result<(), BinderStatusT>
    where
        F: FnOnce(*mut AParcel) -> Result<(), BinderStatusT>,
    {
        unsafe {
            let mut in_p: *mut AParcel = ptr::null_mut();
            let mut out_p: *mut AParcel = ptr::null_mut();
            let rc = AIBinder_prepareTransaction(self.binder.as_ptr(), &mut in_p);
            if rc != STATUS_OK {
                return Err(rc);
            }
            if let Err(e) = write_args(in_p) {
                AParcel_delete(in_p);
                return Err(e);
            }
            let tx_rc = AIBinder_transact(
                self.binder.as_ptr(),
                code,
                &mut in_p,
                &mut out_p,
                FLAG_ONEWAY,
            );
            if !in_p.is_null() {
                AParcel_delete(in_p);
            }
            if !out_p.is_null() {
                AParcel_delete(out_p);
            }
            if tx_rc == STATUS_OK { Ok(()) } else { Err(tx_rc) }
        }
    }

    #[cfg(not(target_os = "android"))]
    fn send_oneway<F>(&self, _code: TransactionCodeT, _write_args: F) -> Result<(), BinderStatusT>
    where
        F: FnOnce(*mut c_void) -> Result<(), BinderStatusT>,
    {
        Ok(())
    }

    pub fn on_disk_created(&self, disk_id: &str, flags: i32) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_DISK_CREATED, |p| unsafe {
                parcel::write_string(p, disk_id)?;
                parcel::write_i32(p, flags)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (disk_id, flags);
            Ok(())
        }
    }

    pub fn on_disk_scanned(&self, disk_id: &str) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_DISK_SCANNED, |p| unsafe {
                parcel::write_string(p, disk_id)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = disk_id;
            Ok(())
        }
    }

    pub fn on_disk_metadata_changed(
        &self,
        disk_id: &str,
        size_bytes: i64,
        label: &str,
        sys_path: &str,
    ) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_DISK_METADATA_CHANGED, |p| unsafe {
                parcel::write_string(p, disk_id)?;
                parcel::write_i64(p, size_bytes)?;
                parcel::write_string(p, label)?;
                parcel::write_string(p, sys_path)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (disk_id, size_bytes, label, sys_path);
            Ok(())
        }
    }

    pub fn on_disk_destroyed(&self, disk_id: &str) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_DISK_DESTROYED, |p| unsafe {
                parcel::write_string(p, disk_id)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = disk_id;
            Ok(())
        }
    }

    pub fn on_volume_created(
        &self,
        vol_id: &str,
        vol_type: i32,
        disk_id: &str,
        part_guid: &str,
        user_id: i32,
    ) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_VOLUME_CREATED, |p| unsafe {
                parcel::write_string(p, vol_id)?;
                parcel::write_i32(p, vol_type)?;
                parcel::write_string(p, disk_id)?;
                parcel::write_string(p, part_guid)?;
                parcel::write_i32(p, user_id)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (vol_id, vol_type, disk_id, part_guid, user_id);
            Ok(())
        }
    }

    pub fn on_volume_state_changed(
        &self,
        vol_id: &str,
        state: i32,
        user_id: i32,
    ) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_VOLUME_STATE_CHANGED, |p| unsafe {
                parcel::write_string(p, vol_id)?;
                parcel::write_i32(p, state)?;
                parcel::write_i32(p, user_id)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (vol_id, state, user_id);
            Ok(())
        }
    }

    pub fn on_volume_metadata_changed(
        &self,
        vol_id: &str,
        fs_type: &str,
        fs_uuid: &str,
        fs_label: &str,
    ) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_VOLUME_METADATA_CHANGED, |p| unsafe {
                parcel::write_string(p, vol_id)?;
                parcel::write_string(p, fs_type)?;
                parcel::write_string(p, fs_uuid)?;
                parcel::write_string(p, fs_label)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (vol_id, fs_type, fs_uuid, fs_label);
            Ok(())
        }
    }

    pub fn on_volume_path_changed(&self, vol_id: &str, path: &str) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_VOLUME_PATH_CHANGED, |p| unsafe {
                parcel::write_string(p, vol_id)?;
                parcel::write_string(p, path)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (vol_id, path);
            Ok(())
        }
    }

    pub fn on_volume_internal_path_changed(
        &self,
        vol_id: &str,
        internal_path: &str,
    ) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_VOLUME_INTERNAL_PATH_CHANGED, |p| unsafe {
                parcel::write_string(p, vol_id)?;
                parcel::write_string(p, internal_path)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (vol_id, internal_path);
            Ok(())
        }
    }

    pub fn on_volume_destroyed(&self, vol_id: &str) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            self.send_oneway(Self::TX_ON_VOLUME_DESTROYED, |p| unsafe {
                parcel::write_string(p, vol_id)
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = vol_id;
            Ok(())
        }
    }
}

/// Client proxy for `interface android.os.IVoldMountCallback`.
#[derive(Clone)]
pub struct VoldMountCallbackProxy {
    binder: BinderRef,
}

impl VoldMountCallbackProxy {
    pub const TX_ON_VOLUME_CHECKING: TransactionCodeT = FIRST_CALL_TRANSACTION; // 1

    pub fn new(binder: BinderRef) -> Self {
        #[cfg(target_os = "android")]
        unsafe {
            super::associate_proxy_class(binder.as_ptr(), b"android.os.IVoldMountCallback\0");
        }
        Self { binder }
    }

    /// Invokes `boolean onVolumeChecking(FileDescriptor fuseFd, String path, String internalPath)`.
    pub fn on_volume_checking(
        &self,
        fuse_fd: c_int,
        path: &str,
        internal_path: &str,
    ) -> Result<bool, BinderStatusT> {
        #[cfg(target_os = "android")]
        unsafe {
            let mut in_p: *mut AParcel = ptr::null_mut();
            let mut out_p: *mut AParcel = ptr::null_mut();
            let rc = AIBinder_prepareTransaction(self.binder.as_ptr(), &mut in_p);
            if rc != STATUS_OK {
                return Err(rc);
            }
            let write_res = parcel::write_raw_fd(in_p, fuse_fd)
                .and_then(|()| parcel::write_string(in_p, path))
                .and_then(|()| parcel::write_string(in_p, internal_path));
            if let Err(e) = write_res {
                AParcel_delete(in_p);
                return Err(e);
            }
            let tx_rc = AIBinder_transact(
                self.binder.as_ptr(),
                Self::TX_ON_VOLUME_CHECKING,
                &mut in_p,
                &mut out_p,
                0,
            );
            if !in_p.is_null() {
                AParcel_delete(in_p);
            }
            if tx_rc != STATUS_OK || out_p.is_null() {
                if !out_p.is_null() {
                    AParcel_delete(out_p);
                }
                return Err(tx_rc);
            }
            let result = match VoldBinderStatus::read_from_parcel(out_p) {
                Ok(st) if st.is_ok() => parcel::read_bool(out_p),
                Ok(_) => Err(-1),
                Err(e) => Err(e),
            };
            AParcel_delete(out_p);
            result
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (fuse_fd, path, internal_path);
            Ok(true)
        }
    }
}

/// Client proxy for `oneway interface android.os.IVoldTaskListener`.
#[derive(Clone)]
pub struct VoldTaskListenerProxy {
    binder: BinderRef,
}

impl VoldTaskListenerProxy {
    pub const TX_ON_STATUS: TransactionCodeT = FIRST_CALL_TRANSACTION + 0; // 1
    pub const TX_ON_FINISHED: TransactionCodeT = FIRST_CALL_TRANSACTION + 1; // 2

    pub fn new(binder: BinderRef) -> Self {
        #[cfg(target_os = "android")]
        unsafe {
            super::associate_proxy_class(binder.as_ptr(), b"android.os.IVoldTaskListener\0");
        }
        Self { binder }
    }

    pub fn on_status(&self, status: i32, extras: &TaskExtras) -> Result<(), BinderStatusT> {
        self.send(Self::TX_ON_STATUS, status, extras)
    }

    pub fn on_finished(&self, status: i32, extras: &TaskExtras) -> Result<(), BinderStatusT> {
        self.send(Self::TX_ON_FINISHED, status, extras)
    }

    fn send(
        &self,
        code: TransactionCodeT,
        status: i32,
        extras: &TaskExtras,
    ) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        unsafe {
            let mut in_p: *mut AParcel = ptr::null_mut();
            let mut out_p: *mut AParcel = ptr::null_mut();
            let rc = AIBinder_prepareTransaction(self.binder.as_ptr(), &mut in_p);
            if rc != STATUS_OK {
                return Err(rc);
            }
            let write_res =
                parcel::write_i32(in_p, status).and_then(|()| extras.write_to_parcel(in_p));
            if let Err(e) = write_res {
                AParcel_delete(in_p);
                return Err(e);
            }
            let tx_rc = AIBinder_transact(
                self.binder.as_ptr(),
                code,
                &mut in_p,
                &mut out_p,
                FLAG_ONEWAY,
            );
            if !in_p.is_null() {
                AParcel_delete(in_p);
            }
            if !out_p.is_null() {
                AParcel_delete(out_p);
            }
            if tx_rc == STATUS_OK { Ok(()) } else { Err(tx_rc) }
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (code, status, extras);
            Ok(())
        }
    }
}

// ============================================================================
// IncrementalFileSystemControlParcel Wire Serialization
// ============================================================================

#[cfg(target_os = "android")]
unsafe fn write_incfs_control_parcel(
    out_p: *mut AParcel,
    fds: &VoldIncFsControlFds,
) -> Result<(), BinderStatusT> {
    // Structured AIDL parcelable: non-null flag (1), size placeholder, 4 PFD fields, patch size.
    parcel::write_i32(out_p, 1)?;
    let start_pos = AParcel_getDataPosition(out_p);
    parcel::write_i32(out_p, 0)?;
    parcel::write_pfd(out_p, fds.cmd_fd)?;
    parcel::write_pfd(out_p, fds.pending_reads_fd)?;
    parcel::write_pfd(out_p, fds.log_fd)?;
    parcel::write_pfd(out_p, fds.blocks_written_fd)?;
    let end_pos = AParcel_getDataPosition(out_p);
    let rc = AParcel_setDataPosition(out_p, start_pos);
    if rc != STATUS_OK {
        return Err(rc);
    }
    parcel::write_i32(out_p, end_pos - start_pos)?;
    let rc = AParcel_setDataPosition(out_p, end_pos);
    if rc == STATUS_OK { Ok(()) } else { Err(rc) }
}

#[cfg(target_os = "android")]
unsafe fn read_incfs_control_parcel(
    in_p: *const AParcel,
) -> Result<VoldIncFsControlFds, BinderStatusT> {
    let non_null = parcel::read_i32(in_p)?;
    if non_null == 0 {
        return Ok(VoldIncFsControlFds::default());
    }
    let start_pos = AParcel_getDataPosition(in_p);
    let parcelable_size = parcel::read_i32(in_p)?;
    if parcelable_size < 4 {
        return Err(super::STATUS_BAD_VALUE);
    }
    let end_pos = start_pos.saturating_add(parcelable_size);
    let mut fds = VoldIncFsControlFds::default();
    if AParcel_getDataPosition(in_p) < end_pos {
        fds.cmd_fd = parcel::read_pfd(in_p)?;
    }
    if AParcel_getDataPosition(in_p) < end_pos {
        fds.pending_reads_fd = parcel::read_pfd(in_p)?;
    }
    if AParcel_getDataPosition(in_p) < end_pos {
        fds.log_fd = parcel::read_pfd(in_p)?;
    }
    if AParcel_getDataPosition(in_p) < end_pos {
        fds.blocks_written_fd = parcel::read_pfd(in_p)?;
    }
    let _ = AParcel_setDataPosition(in_p, end_pos);
    Ok(fds)
}

// ============================================================================
// Trait Adapters (Service Proxies -> Volume & Maint Subsystem Traits)
// ============================================================================

impl crate::volume::VoldListener for VoldListenerProxy {
    fn on_disk_created(&self, disk_id: &str, flags: i32) {
        let _ = VoldListenerProxy::on_disk_created(self, disk_id, flags);
    }
    fn on_disk_scanned(&self, disk_id: &str) {
        let _ = VoldListenerProxy::on_disk_scanned(self, disk_id);
    }
    fn on_disk_metadata_changed(
        &self,
        disk_id: &str,
        size_bytes: u64,
        label: &str,
        sys_path: &str,
    ) {
        let _ = VoldListenerProxy::on_disk_metadata_changed(
            self,
            disk_id,
            size_bytes as i64,
            label,
            sys_path,
        );
    }
    fn on_disk_destroyed(&self, disk_id: &str) {
        let _ = VoldListenerProxy::on_disk_destroyed(self, disk_id);
    }
    fn on_volume_created(
        &self,
        vol_id: &str,
        vol_type: crate::volume_model::VolumeType,
        disk_id: &str,
        part_guid: &str,
        user_id: i32,
    ) {
        let _ = VoldListenerProxy::on_volume_created(
            self,
            vol_id,
            vol_type as i32,
            disk_id,
            part_guid,
            user_id,
        );
    }
    fn on_volume_state_changed(
        &self,
        vol_id: &str,
        state: crate::volume_model::VolumeState,
        user_id: i32,
    ) {
        let _ = VoldListenerProxy::on_volume_state_changed(self, vol_id, state as i32, user_id);
    }
    fn on_volume_metadata_changed(
        &self,
        vol_id: &str,
        fs_type: &str,
        fs_uuid: &str,
        fs_label: &str,
    ) {
        let _ = VoldListenerProxy::on_volume_metadata_changed(
            self, vol_id, fs_type, fs_uuid, fs_label,
        );
    }
    fn on_volume_path_changed(&self, vol_id: &str, path: &str) {
        let _ = VoldListenerProxy::on_volume_path_changed(self, vol_id, path);
    }
    fn on_volume_internal_path_changed(&self, vol_id: &str, internal_path: &str) {
        let _ = VoldListenerProxy::on_volume_internal_path_changed(self, vol_id, internal_path);
    }
    fn on_volume_destroyed(&self, vol_id: &str) {
        let _ = VoldListenerProxy::on_volume_destroyed(self, vol_id);
    }
}

impl crate::volume::MountCallback for VoldMountCallbackProxy {
    fn on_volume_checking(
        &self,
        fuse_fd: std::os::unix::io::RawFd,
        path: &str,
        internal_path: &str,
    ) -> crate::volume::VolumeResult<bool> {
        VoldMountCallbackProxy::on_volume_checking(self, fuse_fd, path, internal_path)
            .map_err(|rc| crate::volume::VolumeError::from_raw_errno(rc))
    }
}

impl crate::volume::TaskListener for VoldTaskListenerProxy {
    fn on_status(&self, status: i32, extras: &[(String, String)]) {
        let mut te = TaskExtras::new();
        for (k, v) in extras {
            te.put_string(k.clone(), v.clone());
        }
        let _ = VoldTaskListenerProxy::on_status(self, status, &te);
    }
    fn on_finished(&self, status: i32, extras: &[(String, String)]) {
        let mut te = TaskExtras::new();
        for (k, v) in extras {
            te.put_string(k.clone(), v.clone());
        }
        let _ = VoldTaskListenerProxy::on_finished(self, status, &te);
    }
}

impl crate::maint::TaskListener for VoldTaskListenerProxy {
    fn on_status(&self, status: i32, extras: &crate::maint::TaskExtras) {
        let mut te = TaskExtras::new();
        for (k, v) in &extras.strings {
            te.put_string(k.clone(), v.clone());
        }
        for (k, v) in &extras.longs {
            te.put_long(k.clone(), *v);
        }
        let _ = VoldTaskListenerProxy::on_status(self, status, &te);
    }
    fn on_finished(&self, status: i32, extras: &crate::maint::TaskExtras) {
        let mut te = TaskExtras::new();
        for (k, v) in &extras.strings {
            te.put_string(k.clone(), v.clone());
        }
        for (k, v) in &extras.longs {
            te.put_long(k.clone(), *v);
        }
        let _ = VoldTaskListenerProxy::on_finished(self, status, &te);
    }
}

#[inline]
fn vol_res_to_status(res: crate::volume::VolumeResult<()>) -> VoldBinderStatus {
    match res {
        Ok(()) => VoldBinderStatus::ok(),
        Err(e) => {
            let code = e.to_status_t();
            VoldBinderStatus::service_specific(if code != 0 { code } else { -5 }, e.to_string())
        }
    }
}

#[inline]
fn maint_res_to_status(res: crate::maint::MaintResult<()>) -> VoldBinderStatus {
    match res {
        Ok(()) => VoldBinderStatus::ok(),
        Err(e) => VoldBinderStatus::from_status_code(e.to_status_t()),
    }
}

#[inline]
fn maint_bool_to_res(res: crate::maint::MaintResult<bool>) -> Result<bool, VoldBinderStatus> {
    res.map_err(|e| VoldBinderStatus::from_status_code(e.to_status_t()))
}

// ============================================================================
// VoldNativeService Server Implementation
// ============================================================================

#[inline]
fn errno_error(msg: impl Into<String>) -> VoldBinderStatus {
    let code = IoError::last_os_error().raw_os_error().unwrap_or(5);
    VoldBinderStatus::service_specific(code, msg)
}

fn path_for_vol_id(vol_id: &str) -> Result<String, VoldBinderStatus> {
    if vol_id == "private" || vol_id == "null" {
        return Ok("/data".to_string());
    }
    let vm = crate::volume::VolumeManager::instance();
    let Some(vol_arc) = vm.find_volume(vol_id) else {
        return Err(errno_error(format!("Failed to find volume {}", vol_id)));
    };
    let vol = vol_arc.lock().unwrap_or_else(|e| e.into_inner());
    if vol.base().vol_type() != crate::volume_model::VolumeType::Private {
        return Err(errno_error(format!("Volume {} not private", vol_id)));
    }
    if vol.base().state() != crate::volume_model::VolumeState::Mounted {
        return Err(errno_error(format!("Volume {} not mounted", vol_id)));
    }
    let p = vol.base().path().to_string();
    if p.is_empty() {
        return Err(errno_error(format!("Volume {} missing path", vol_id)));
    }
    Ok(p)
}

/// Primary `android.os.IVold` Binder service (`"vold"`).
pub struct VoldNativeService;

impl VoldNativeService {
    /// Publishes `"vold"` to `servicemanager` and starts the NDK Binder threadpool.
    ///
    /// Mirrors `VoldNativeService::start()` in `VoldNativeService.cpp`.
    pub fn start() -> Result<(), i32> {
        #[cfg(target_os = "android")]
        unsafe {
            const SVC_C: &[u8] = b"vold\0";
            const DESC_C: &[u8] = b"android.os.IVold\0";

            ABinderProcess_disableBackgroundScheduling(true);

            let clazz = AIBinder_Class_define(
                DESC_C.as_ptr() as *const c_char,
                vold_on_create,
                vold_on_destroy,
                vold_on_transact,
            );
            if clazz.is_null() {
                return Err(-12);
            }
            AIBinder_Class_setOnDump(clazz, vold_on_dump);

            let binder = AIBinder_new(clazz, ptr::null_mut());
            if binder.is_null() {
                return Err(-12);
            }

            let ex = AServiceManager_addService(binder, SVC_C.as_ptr() as *const c_char);
            AIBinder_decStrong(binder);
            if ex != EX_NONE {
                return Err(ex);
            }

            ABinderProcess_startThreadPool();
            Ok(())
        }
        #[cfg(not(target_os = "android"))]
        {
            Ok(())
        }
    }
}

#[cfg(target_os = "android")]
unsafe extern "C" fn vold_on_create(_args: *mut c_void) -> *mut c_void {
    ptr::null_mut()
}

#[cfg(target_os = "android")]
unsafe extern "C" fn vold_on_destroy(_user_data: *mut c_void) {}

#[cfg(target_os = "android")]
unsafe extern "C" fn vold_on_dump(
    _binder: *mut AIBinder,
    fd: c_int,
    _args: *mut *const c_char,
    _num_args: u32,
) -> BinderStatusT {
    let uid = calling_uid();
    if uid != AID_ROOT && uid != AID_SYSTEM && uid != AID_SHELL {
        let perm = check_permission(DUMP_PERMISSION);
        if !perm.is_ok() {
            let msg = format!("{}\n", perm);
            let _ = write(fd, msg.as_ptr() as *const c_void, msg.len());
            return STATUS_PERMISSION_DENIED;
        }
    }

    let _lock = crate::volume::VolumeManager::instance().lock();
    const MSG: &[u8] = b"vold is happy!\n";
    let _ = write(fd, MSG.as_ptr() as *const c_void, MSG.len());
    STATUS_OK
}

#[cfg(target_os = "android")]
unsafe fn finish_void(out_p: *mut AParcel, st: VoldBinderStatus) -> BinderStatusT {
    st.write_to_parcel(out_p)
}

#[cfg(target_os = "android")]
unsafe fn finish_i32(out_p: *mut AParcel, res: Result<i32, VoldBinderStatus>) -> BinderStatusT {
    match res {
        Ok(v) => {
            let rc = VoldBinderStatus::ok().write_to_parcel(out_p);
            if rc != STATUS_OK {
                return rc;
            }
            parcel::write_i32(out_p, v).err().unwrap_or(STATUS_OK)
        }
        Err(st) => st.write_to_parcel(out_p),
    }
}

#[cfg(target_os = "android")]
unsafe fn finish_i64(out_p: *mut AParcel, res: Result<i64, VoldBinderStatus>) -> BinderStatusT {
    match res {
        Ok(v) => {
            let rc = VoldBinderStatus::ok().write_to_parcel(out_p);
            if rc != STATUS_OK {
                return rc;
            }
            parcel::write_i64(out_p, v).err().unwrap_or(STATUS_OK)
        }
        Err(st) => st.write_to_parcel(out_p),
    }
}

#[cfg(target_os = "android")]
unsafe fn finish_bool(out_p: *mut AParcel, res: Result<bool, VoldBinderStatus>) -> BinderStatusT {
    match res {
        Ok(v) => {
            let rc = VoldBinderStatus::ok().write_to_parcel(out_p);
            if rc != STATUS_OK {
                return rc;
            }
            parcel::write_bool(out_p, v).err().unwrap_or(STATUS_OK)
        }
        Err(st) => st.write_to_parcel(out_p),
    }
}

#[cfg(target_os = "android")]
unsafe fn finish_string(
    out_p: *mut AParcel,
    res: Result<String, VoldBinderStatus>,
) -> BinderStatusT {
    match res {
        Ok(s) => {
            let rc = VoldBinderStatus::ok().write_to_parcel(out_p);
            if rc != STATUS_OK {
                return rc;
            }
            parcel::write_string(out_p, &s).err().unwrap_or(STATUS_OK)
        }
        Err(st) => st.write_to_parcel(out_p),
    }
}

#[cfg(target_os = "android")]
macro_rules! check_auth {
    ($out:expr) => {{
        let st = enforce_system_or_root();
        if !st.is_ok() {
            return st.write_to_parcel($out);
        }
    }};
}

#[cfg(target_os = "android")]
macro_rules! check_id {
    ($out:expr, $val:expr) => {{
        let st = check_argument_id($val);
        if !st.is_ok() {
            return st.write_to_parcel($out);
        }
    }};
}

#[cfg(target_os = "android")]
macro_rules! check_path {
    ($out:expr, $val:expr) => {{
        let st = check_argument_path($val);
        if !st.is_ok() {
            return st.write_to_parcel($out);
        }
    }};
}

#[cfg(target_os = "android")]
macro_rules! check_hex {
    ($out:expr, $val:expr) => {{
        let st = check_argument_hex($val);
        if !st.is_ok() {
            return st.write_to_parcel($out);
        }
    }};
}

#[cfg(target_os = "android")]
macro_rules! try_read {
    ($expr:expr) => {
        match $expr {
            Ok(v) => v,
            Err(rc) => return rc,
        }
    };
}

/// Complete `IVold` Binder transaction dispatcher (all 86 methods).
#[cfg(target_os = "android")]
unsafe extern "C" fn vold_on_transact(
    _binder: *mut AIBinder,
    code: TransactionCodeT,
    in_p: *const AParcel,
    out_p: *mut AParcel,
) -> BinderStatusT {
    let vm = crate::volume::VolumeManager::instance();

    match code {
        TX_SET_LISTENER => {
            check_auth!(out_p);
            let listener = try_read!(parcel::read_nullable_binder(in_p))
                .map(|b| std::sync::Arc::new(VoldListenerProxy::new(b)) as std::sync::Arc<dyn crate::volume::VoldListener>);
            let _lock = vm.lock();
            vm.set_listener(listener);
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_ABORT_FUSE => {
            check_auth!(out_p);
            // Intentionally lock-free to prevent deadlock when another thread is blocked on FUSE.
            finish_void(out_p, vol_res_to_status(vm.abort_fuse()))
        }
        TX_MONITOR => {
            check_auth!(out_p);
            {
                let _lock = vm.lock();
            }
            {
                let _clock = vm.crypt_lock();
            }
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_RESET => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.reset()))
        }
        TX_SHUTDOWN => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.shutdown()))
        }
        TX_ON_USER_ADDED => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let user_serial = try_read!(parcel::read_i32(in_p));
            let shares_with = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            finish_void(
                out_p,
                vol_res_to_status(vm.on_user_added(user_id, user_serial, shares_with)),
            )
        }
        TX_ON_USER_REMOVED => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.on_user_removed(user_id)))
        }
        TX_ON_USER_STARTED => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.on_user_started(user_id)))
        }
        TX_ON_USER_STOPPED => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.on_user_stopped(user_id)))
        }
        TX_ADD_APP_IDS | TX_ADD_SANDBOX_IDS | TX_PREPARE_SANDBOX_FOR_APP | TX_DESTROY_SANDBOX_FOR_APP => {
            // Deprecated no-ops in Android 17 VoldNativeService.cpp
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_ON_SECURE_KEYGUARD_STATE_CHANGED => {
            check_auth!(out_p);
            let is_showing = try_read!(parcel::read_bool(in_p));
            let _lock = vm.lock();
            finish_void(
                out_p,
                vol_res_to_status(vm.on_secure_keyguard_state_changed(is_showing)),
            )
        }
        TX_PARTITION => {
            check_auth!(out_p);
            let disk_id = try_read!(parcel::read_string(in_p));
            let part_type = try_read!(parcel::read_i32(in_p));
            let ratio = try_read!(parcel::read_i32(in_p));
            check_id!(out_p, &disk_id);
            let _lock = vm.lock();
            let Some(disk_arc) = vm.find_disk(&disk_id) else {
                return finish_void(out_p, errno_error(format!("Failed to find disk {}", disk_id)));
            };
            let ctx = vm.volume_context();
            let mut disk = disk_arc.lock().unwrap_or_else(|e| e.into_inner());
            let st = match part_type {
                PARTITION_TYPE_PUBLIC => vol_res_to_status(disk.partition_public(&ctx)),
                PARTITION_TYPE_PRIVATE => vol_res_to_status(disk.partition_private(&ctx)),
                PARTITION_TYPE_MIXED => vol_res_to_status(disk.partition_mixed(ratio as i8, &ctx)),
                _ => errno_error(format!("Unknown type {}", part_type)),
            };
            finish_void(out_p, st)
        }
        TX_FORGET_PARTITION => {
            check_auth!(out_p);
            let part_guid = try_read!(parcel::read_string(in_p));
            let fs_uuid = try_read!(parcel::read_string(in_p));
            check_hex!(out_p, &part_guid);
            check_hex!(out_p, &fs_uuid);
            let mut success = true;
            {
                let _lock = vm.lock();
                success &= vm.forget_partition(&part_guid, &fs_uuid);
            }
            {
                let _clock = vm.crypt_lock();
                success &= crate::crypto::fscrypt::fscrypt_destroy_volume_keys(&fs_uuid).is_ok();
            }
            finish_void(out_p, VoldBinderStatus::from_bool(success))
        }
        TX_MOUNT => {
            check_auth!(out_p);
            let vol_id = try_read!(parcel::read_string(in_p));
            let mount_flags = try_read!(parcel::read_i32(in_p));
            let mount_user_id = try_read!(parcel::read_i32(in_p));
            let cb = try_read!(parcel::read_nullable_binder(in_p))
                .map(|b| std::sync::Arc::new(VoldMountCallbackProxy::new(b)) as std::sync::Arc<dyn crate::volume::MountCallback>);
            check_id!(out_p, &vol_id);
            let _lock = vm.lock();
            let Some(vol_arc) = vm.find_volume(&vol_id) else {
                return finish_void(out_p, errno_error(format!("Failed to find volume {}", vol_id)));
            };
            let ctx = vm.volume_context();
            let mut vol = vol_arc.lock().unwrap_or_else(|e| e.into_inner());
            let _ = vol.base_mut().set_mount_flags(mount_flags);
            let _ = vol.base_mut().set_mount_user_id(mount_user_id);
            let _ = vol.base_mut().set_mount_callback(cb);
            let res = vol.mount(&ctx);
            let _ = vol.base_mut().set_mount_callback(None);
            finish_void(out_p, vol_res_to_status(res))
        }
        TX_UNMOUNT => {
            check_auth!(out_p);
            let vol_id = try_read!(parcel::read_string(in_p));
            check_id!(out_p, &vol_id);
            let _lock = vm.lock();
            let Some(vol_arc) = vm.find_volume(&vol_id) else {
                return finish_void(out_p, errno_error(format!("Failed to find volume {}", vol_id)));
            };
            let ctx = vm.volume_context();
            let mut vol = vol_arc.lock().unwrap_or_else(|e| e.into_inner());
            finish_void(out_p, vol_res_to_status(vol.unmount(&ctx)))
        }
        TX_FORMAT => {
            check_auth!(out_p);
            let vol_id = try_read!(parcel::read_string(in_p));
            let fs_type = try_read!(parcel::read_string(in_p));
            check_id!(out_p, &vol_id);
            let _lock = vm.lock();
            let Some(vol_arc) = vm.find_volume(&vol_id) else {
                return finish_void(out_p, errno_error(format!("Failed to find volume {}", vol_id)));
            };
            let ctx = vm.volume_context();
            let mut vol = vol_arc.lock().unwrap_or_else(|e| e.into_inner());
            finish_void(out_p, vol_res_to_status(vol.format(&fs_type, &ctx)))
        }
        TX_BENCHMARK => {
            check_auth!(out_p);
            let vol_id = try_read!(parcel::read_string(in_p));
            let listener = try_read!(parcel::read_nullable_binder(in_p)).map(VoldTaskListenerProxy::new);
            check_id!(out_p, &vol_id);
            let _lock = vm.lock();
            let path = match path_for_vol_id(&vol_id) {
                Ok(p) => p,
                Err(st) => return finish_void(out_p, st),
            };
            let _ = thread::Builder::new()
                .name("vold-bench".to_string())
                .spawn(move || {
                    let l_ref = listener.as_ref().map(|l| l as &dyn crate::maint::TaskListener);
                    let _ = crate::maint::benchmark::benchmark_storage(&path, l_ref);
                });
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_MOVE_STORAGE => {
            check_auth!(out_p);
            let from_id = try_read!(parcel::read_string(in_p));
            let to_id = try_read!(parcel::read_string(in_p));
            let listener = try_read!(parcel::read_nullable_binder(in_p))
                .map(|b| std::sync::Arc::new(VoldTaskListenerProxy::new(b)) as std::sync::Arc<dyn crate::volume::TaskListener>);
            check_id!(out_p, &from_id);
            check_id!(out_p, &to_id);
            let _lock = vm.lock();
            let Some(from_vol) = vm.find_volume(&from_id) else {
                return finish_void(out_p, errno_error(format!("Failed to find volume {}", from_id)));
            };
            let Some(to_vol) = vm.find_volume(&to_id) else {
                return finish_void(out_p, errno_error(format!("Failed to find volume {}", to_id)));
            };
            let ctx = vm.volume_context();
            let _ = thread::Builder::new()
                .name("vold-move".to_string())
                .spawn(move || {
                    let move_lock = std::sync::Arc::new(std::sync::Mutex::new(()));
                    crate::volume::move_appfuse::move_storage(
                        from_vol, to_vol, move_lock, ctx, listener,
                    );
                });
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_REMOUNT_UID => {
            check_auth!(out_p);
            let uid = try_read!(parcel::read_i32(in_p));
            let mode = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.remount_uid(uid, mode)))
        }
        TX_REMOUNT_APP_STORAGE_DIRS => {
            check_auth!(out_p);
            let uid = try_read!(parcel::read_i32(in_p));
            let pid = try_read!(parcel::read_i32(in_p));
            let pkgs = try_read!(parcel::read_string_vec(in_p));
            let _lock = vm.lock();
            finish_void(
                out_p,
                vol_res_to_status(vm.handle_app_storage_dirs(uid, pid, false, &pkgs)),
            )
        }
        TX_UNMOUNT_APP_STORAGE_DIRS => {
            check_auth!(out_p);
            let uid = try_read!(parcel::read_i32(in_p));
            let pid = try_read!(parcel::read_i32(in_p));
            let pkgs = try_read!(parcel::read_string_vec(in_p));
            let _lock = vm.lock();
            finish_void(
                out_p,
                vol_res_to_status(vm.handle_app_storage_dirs(uid, pid, true, &pkgs)),
            )
        }
        TX_SETUP_APP_DIR => {
            check_auth!(out_p);
            let path = try_read!(parcel::read_string(in_p));
            let app_uid = try_read!(parcel::read_i32(in_p));
            check_path!(out_p, &path);
            let _lock = vm.lock();
            finish_void(
                out_p,
                vol_res_to_status(vm.setup_app_dir(&path, app_uid, false, false)),
            )
        }
        TX_FIXUP_APP_DIR => {
            check_auth!(out_p);
            let path = try_read!(parcel::read_string(in_p));
            let app_uid = try_read!(parcel::read_i32(in_p));
            check_path!(out_p, &path);
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.fixup_app_dir(&path, app_uid)))
        }
        TX_ENSURE_APP_DIRS_CREATED => {
            check_auth!(out_p);
            let paths = try_read!(parcel::read_string_vec(in_p));
            let app_uid = try_read!(parcel::read_i32(in_p));
            for path in &paths {
                check_path!(out_p, path);
            }
            let _lock = vm.lock();
            finish_void(
                out_p,
                vol_res_to_status(vm.ensure_app_dirs_created(&paths, app_uid)),
            )
        }
        TX_CREATE_OBB => {
            check_auth!(out_p);
            let source_path = try_read!(parcel::read_string(in_p));
            let owner_gid = try_read!(parcel::read_i32(in_p));
            check_path!(out_p, &source_path);
            let _lock = vm.lock();
            finish_string(
                out_p,
                vm.create_obb(&source_path, owner_gid as u32)
                    .map_err(|e| VoldBinderStatus::from_status_code(e.to_status_t())),
            )
        }
        TX_DESTROY_OBB => {
            check_auth!(out_p);
            let vol_id = try_read!(parcel::read_string(in_p));
            check_id!(out_p, &vol_id);
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.destroy_obb(&vol_id)))
        }
        TX_FSTRIM => {
            check_auth!(out_p);
            let _flags = try_read!(parcel::read_i32(in_p));
            let listener = try_read!(parcel::read_nullable_binder(in_p)).map(VoldTaskListenerProxy::new);
            let _lock = vm.lock();
            let _ = thread::Builder::new()
                .name("vold-fstrim".to_string())
                .spawn(move || {
                    let l_ref = listener.as_ref().map(|l| l as &dyn crate::maint::TaskListener);
                    crate::maint::idle_maint::trim(l_ref);
                });
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_RUN_IDLE_MAINT => {
            check_auth!(out_p);
            let need_gc = try_read!(parcel::read_bool(in_p));
            let listener = try_read!(parcel::read_nullable_binder(in_p)).map(VoldTaskListenerProxy::new);
            let _lock = vm.lock();
            let _ = thread::Builder::new()
                .name("vold-idlemaint".to_string())
                .spawn(move || {
                    let l_ref = listener.as_ref().map(|l| l as &dyn crate::maint::TaskListener);
                    let _ = crate::maint::idle_maint::run_idle_maint(need_gc, l_ref);
                });
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_ABORT_IDLE_MAINT => {
            check_auth!(out_p);
            let listener = try_read!(parcel::read_nullable_binder(in_p)).map(VoldTaskListenerProxy::new);
            let _lock = vm.lock();
            let _ = thread::Builder::new()
                .name("vold-abortmaint".to_string())
                .spawn(move || {
                    let l_ref = listener.as_ref().map(|l| l as &dyn crate::maint::TaskListener);
                    let _ = crate::maint::idle_maint::abort_idle_maint(l_ref);
                });
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_GET_STORAGE_LIFE_TIME => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_i32(out_p, Ok(crate::maint::idle_maint::get_storage_life_time()))
        }
        TX_SET_GC_URGENT_PACE => {
            check_auth!(out_p);
            let needed = try_read!(parcel::read_i32(in_p));
            let min_thresh = try_read!(parcel::read_i32(in_p));
            let dirty_rate = try_read!(parcel::read_f32(in_p));
            let reclaim_wt = try_read!(parcel::read_f32(in_p));
            let gc_period = try_read!(parcel::read_i32(in_p));
            let min_sleep = try_read!(parcel::read_i32(in_p));
            let target_dirty = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            crate::maint::idle_maint::set_gc_urgent_pace(
                needed,
                min_thresh,
                dirty_rate,
                reclaim_wt,
                gc_period,
                min_sleep,
                target_dirty,
            );
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_SET_MAX_LOCK_ELAPSED_TIME => {
            check_auth!(out_p);
            let max_time = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            crate::maint::idle_maint::set_max_lock_elapsed_time(max_time);
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_REFRESH_LATEST_WRITE => {
            check_auth!(out_p);
            let _lock = vm.lock();
            crate::maint::idle_maint::refresh_latest_write();
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_GET_WRITE_AMOUNT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_i32(out_p, Ok(crate::maint::idle_maint::get_write_amount()))
        }
        TX_MOUNT_APP_FUSE => {
            check_auth!(out_p);
            let uid = try_read!(parcel::read_i32(in_p));
            let mount_id = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            match vm.mount_app_fuse(uid as u32, mount_id) {
                Ok(handle) => {
                    let rc = VoldBinderStatus::ok().write_to_parcel(out_p);
                    if rc == STATUS_OK {
                        parcel::write_raw_fd(out_p, handle.device_fd).err().unwrap_or(STATUS_OK)
                    } else {
                        rc
                    }
                }
                Err(e) => finish_void(out_p, VoldBinderStatus::from_status_code(e.to_status_t())),
            }
        }
        TX_UNMOUNT_APP_FUSE => {
            check_auth!(out_p);
            let uid = try_read!(parcel::read_i32(in_p));
            let mount_id = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.unmount_app_fuse(uid as u32, mount_id)))
        }
        TX_FBE_ENABLE => {
            check_auth!(out_p);
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::fscrypt::fscrypt_initialize_systemwide_keys().is_ok(),
                ),
            )
        }
        TX_INIT_USER0 => {
            check_auth!(out_p);
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(crate::crypto::fscrypt::fscrypt_init_user0().is_ok()),
            )
        }
        TX_MOUNT_FSTAB => {
            check_auth!(out_p);
            let blk_dev = try_read!(parcel::read_string(in_p));
            let mnt_pt = try_read!(parcel::read_string(in_p));
            let is_zoned = try_read!(parcel::read_bool(in_p));
            let user_devs = try_read!(parcel::read_string_vec(in_p));
            let _lock = vm.lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::metadata_crypt::fscrypt_mount_metadata_encrypted(
                        &blk_dev, &mnt_pt, false, false, "null", is_zoned, &user_devs, &[], 0,
                    )
                    .is_ok(),
                ),
            )
        }
        TX_ENCRYPT_FSTAB => {
            check_auth!(out_p);
            let blk_dev = try_read!(parcel::read_string(in_p));
            let mnt_pt = try_read!(parcel::read_string(in_p));
            let should_format = try_read!(parcel::read_bool(in_p));
            let fs_type = try_read!(parcel::read_string(in_p));
            let is_zoned = try_read!(parcel::read_bool(in_p));
            let user_devs = try_read!(parcel::read_string_vec(in_p));
            let dev_aliased = try_read!(parcel::read_bool_vec(in_p));
            let length = try_read!(parcel::read_i64(in_p));
            let _lock = vm.lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::metadata_crypt::fscrypt_mount_metadata_encrypted(
                        &blk_dev,
                        &mnt_pt,
                        true,
                        should_format,
                        &fs_type,
                        is_zoned,
                        &user_devs,
                        &dev_aliased,
                        length,
                    )
                    .is_ok(),
                ),
            )
        }
        TX_SET_STORAGE_BINDING_SEED => {
            check_auth!(out_p);
            let seed = try_read!(parcel::read_byte_vec(in_p));
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::key_storage::set_key_storage_binding_seed(&seed).is_ok(),
                ),
            )
        }
        TX_CREATE_USER_STORAGE_KEYS => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let ephemeral = try_read!(parcel::read_bool(in_p));
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::fscrypt::fscrypt_create_user_keys(user_id as u32, ephemeral)
                        .is_ok(),
                ),
            )
        }
        TX_DESTROY_USER_STORAGE_KEYS => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::fscrypt::fscrypt_destroy_user_keys(user_id as u32).is_ok(),
                ),
            )
        }
        TX_SET_CE_STORAGE_PROTECTION => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let secret = try_read!(parcel::read_byte_vec(in_p));
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::fscrypt::fscrypt_set_ce_key_protection(user_id as u32, &secret)
                        .is_ok(),
                ),
            )
        }
        TX_GET_UNLOCKED_USERS => {
            check_auth!(out_p);
            let _clock = vm.crypt_lock();
            let users: Vec<i32> = crate::crypto::fscrypt::fscrypt_get_unlocked_users()
                .into_iter()
                .map(|u| u as i32)
                .collect();
            let rc = VoldBinderStatus::ok().write_to_parcel(out_p);
            if rc != STATUS_OK {
                return rc;
            }
            parcel::write_i32_vec(out_p, &users).err().unwrap_or(STATUS_OK)
        }
        TX_UNLOCK_CE_STORAGE => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let secret = try_read!(parcel::read_byte_vec(in_p));
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::fscrypt::fscrypt_unlock_ce_key(user_id as u32, &secret).is_ok(),
                ),
            )
        }
        TX_LOCK_CE_STORAGE => {
            check_auth!(out_p);
            let user_id = try_read!(parcel::read_i32(in_p));
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::fscrypt::fscrypt_lock_ce_key(user_id as u32).is_ok(),
                ),
            )
        }
        TX_PREPARE_USER_STORAGE => {
            check_auth!(out_p);
            let uuid = try_read!(parcel::read_nullable_string(in_p)).unwrap_or_default();
            let user_id = try_read!(parcel::read_i32(in_p));
            let flags = try_read!(parcel::read_i32(in_p));
            check_hex!(out_p, &uuid);
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::fscrypt::fscrypt_prepare_user_storage(
                        &uuid,
                        user_id as u32,
                        flags,
                    )
                    .is_ok(),
                ),
            )
        }
        TX_DESTROY_USER_STORAGE => {
            check_auth!(out_p);
            let uuid = try_read!(parcel::read_nullable_string(in_p)).unwrap_or_default();
            let user_id = try_read!(parcel::read_i32(in_p));
            let flags = try_read!(parcel::read_i32(in_p));
            check_hex!(out_p, &uuid);
            let _clock = vm.crypt_lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::fscrypt::fscrypt_destroy_user_storage(
                        &uuid,
                        user_id as u32,
                        flags,
                    )
                    .is_ok(),
                ),
            )
        }
        TX_START_CHECKPOINT => {
            check_auth!(out_p);
            let retry = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            finish_void(
                out_p,
                maint_res_to_status(crate::maint::checkpoint::cp_start_checkpoint(retry)),
            )
        }
        TX_NEEDS_CHECKPOINT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_bool(out_p, Ok(crate::maint::checkpoint::cp_needs_checkpoint()))
        }
        TX_NEEDS_ROLLBACK => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_bool(out_p, Ok(crate::maint::checkpoint::cp_needs_rollback()))
        }
        TX_IS_CHECKPOINTING => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_bool(
                out_p,
                maint_bool_to_res(crate::maint::checkpoint::cp_is_checkpointing()),
            )
        }
        TX_ABORT_CHANGES => {
            check_auth!(out_p);
            let message = try_read!(parcel::read_string(in_p));
            let retry = try_read!(parcel::read_bool(in_p));
            let _lock = vm.lock();
            crate::maint::checkpoint::cp_abort_changes(&message, retry);
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_COMMIT_CHANGES => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_void(
                out_p,
                maint_res_to_status(crate::maint::checkpoint::cp_commit_changes()),
            )
        }
        TX_SYNC_STORAGE => {
            check_auth!(out_p);
            // No lock needed for global sync()
            sync();
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_PREPARE_CHECKPOINT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_void(
                out_p,
                maint_res_to_status(crate::maint::checkpoint::cp_prepare_checkpoint()),
            )
        }
        TX_RESTORE_CHECKPOINT => {
            check_auth!(out_p);
            let mnt = try_read!(parcel::read_string(in_p));
            check_path!(out_p, &mnt);
            let _lock = vm.lock();
            finish_void(
                out_p,
                maint_res_to_status(crate::maint::checkpoint::cp_restore_checkpoint(&mnt, 0)),
            )
        }
        TX_RESTORE_CHECKPOINT_PART => {
            check_auth!(out_p);
            let mnt = try_read!(parcel::read_string(in_p));
            let count = try_read!(parcel::read_i32(in_p));
            check_path!(out_p, &mnt);
            let _lock = vm.lock();
            finish_void(
                out_p,
                maint_res_to_status(crate::maint::checkpoint::cp_restore_checkpoint_part(
                    &mnt, count,
                )),
            )
        }
        TX_MARK_BOOT_ATTEMPT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_void(
                out_p,
                maint_res_to_status(crate::maint::checkpoint::cp_mark_boot_attempt()),
            )
        }
        TX_SUPPORTS_CHECKPOINT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_bool(
                out_p,
                maint_bool_to_res(crate::maint::checkpoint::cp_supports_checkpoint()),
            )
        }
        TX_SUPPORTS_BLOCK_CHECKPOINT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_bool(
                out_p,
                maint_bool_to_res(crate::maint::checkpoint::cp_supports_block_checkpoint()),
            )
        }
        TX_SUPPORTS_FILE_CHECKPOINT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_bool(
                out_p,
                maint_bool_to_res(crate::maint::checkpoint::cp_supports_file_checkpoint()),
            )
        }
        TX_RESET_CHECKPOINT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_void(
                out_p,
                maint_res_to_status(crate::maint::checkpoint::cp_reset_checkpoint()),
            )
        }
        TX_EARLY_BOOT_ENDED => {
            check_auth!(out_p);
            let _lock = vm.lock();
            vold_shim_incfs_initialize();
            let _ = crate::crypto::keystore2::Keystore::early_boot_ended();
            finish_void(out_p, VoldBinderStatus::ok())
        }
        TX_CREATE_STUB_VOLUME => {
            check_auth!(out_p);
            let source_path = try_read!(parcel::read_string(in_p));
            let mount_path = try_read!(parcel::read_string(in_p));
            let fs_type = try_read!(parcel::read_string(in_p));
            let fs_uuid = try_read!(parcel::read_string(in_p));
            let fs_label = try_read!(parcel::read_string(in_p));
            let flags = try_read!(parcel::read_i32(in_p));
            check_path!(out_p, &source_path);
            check_path!(out_p, &mount_path);
            check_hex!(out_p, &fs_uuid);
            let _lock = vm.lock();
            finish_string(
                out_p,
                vm.create_stub_volume(
                    &source_path,
                    &mount_path,
                    &fs_type,
                    &fs_uuid,
                    &fs_label,
                    flags,
                )
                .map_err(|e| VoldBinderStatus::from_status_code(e.to_status_t())),
            )
        }
        TX_DESTROY_STUB_VOLUME => {
            check_auth!(out_p);
            let vol_id = try_read!(parcel::read_string(in_p));
            check_id!(out_p, &vol_id);
            let _lock = vm.lock();
            finish_void(out_p, vol_res_to_status(vm.destroy_stub_volume(&vol_id)))
        }
        TX_OPEN_APP_FUSE_FILE => {
            check_auth!(out_p);
            let uid = try_read!(parcel::read_i32(in_p));
            let mount_id = try_read!(parcel::read_i32(in_p));
            let file_id = try_read!(parcel::read_i32(in_p));
            let flags = try_read!(parcel::read_i32(in_p));
            let _lock = vm.lock();
            let fd = match vm.open_app_fuse_file(uid as u32, mount_id, file_id, flags) {
                Ok(fd) if fd >= 0 => fd,
                _ => {
                    return finish_void(
                        out_p,
                        errno_error(format!(
                            "Failed to open AppFuse file for uid: {} mountId: {} fileId: {} flags: {}",
                            uid, mount_id, file_id, flags
                        )),
                    );
                }
            };
            let rc = VoldBinderStatus::ok().write_to_parcel(out_p);
            let wrc = if rc == STATUS_OK {
                parcel::write_raw_fd(out_p, fd).err().unwrap_or(STATUS_OK)
            } else {
                rc
            };
            let _ = close(fd);
            wrc
        }
        TX_INC_FS_ENABLED => {
            check_auth!(out_p);
            finish_bool(out_p, Ok(vold_shim_incfs_enabled()))
        }
        TX_MOUNT_INC_FS => {
            check_auth!(out_p);
            let backing_path = try_read!(parcel::read_string(in_p));
            let target_dir = try_read!(parcel::read_string(in_p));
            let flags = try_read!(parcel::read_i32(in_p));
            let sysfs_name = try_read!(parcel::read_string(in_p));

            let st = check_incremental_path(IncrementalPathKind::MountTarget, &target_dir);
            if !st.is_ok() {
                return finish_void(out_p, st);
            }
            let st = check_incremental_path(IncrementalPathKind::MountSource, &backing_path);
            if !st.is_ok() {
                return finish_void(out_p, st);
            }

            let Ok((backing_fd, backing_sym)) = crate::sys::utils::open_dir_in_procfs(&backing_path) else {
                return finish_void(out_p, VoldBinderStatus::from_status_code(-errno_val()));
            };
            let Ok((target_fd, target_sym)) = crate::sys::utils::open_dir_in_procfs(&target_dir) else {
                let _ = close(backing_fd);
                return finish_void(out_p, VoldBinderStatus::from_status_code(-errno_val()));
            };

            let mut fds = VoldIncFsControlFds::default();
            let rc = match (
                CString::new(backing_sym),
                CString::new(target_sym),
                CString::new(sysfs_name),
            ) {
                (Ok(cb), Ok(ct), Ok(cs)) => {
                    vold_shim_incfs_mount(cb.as_ptr(), ct.as_ptr(), flags, cs.as_ptr(), &mut fds)
                }
                _ => -22,
            };
            let _ = close(backing_fd);
            let _ = close(target_fd);

            if rc != 0 {
                fds.close_all();
                return finish_void(out_p, VoldBinderStatus::from_status_code(rc));
            }
            let st_rc = VoldBinderStatus::ok().write_to_parcel(out_p);
            let wrc = if st_rc == STATUS_OK {
                write_incfs_control_parcel(out_p, &fds)
                    .err()
                    .unwrap_or(STATUS_OK)
            } else {
                st_rc
            };
            fds.close_all();
            wrc
        }
        TX_UNMOUNT_INC_FS => {
            check_auth!(out_p);
            let dir = try_read!(parcel::read_string(in_p));
            let st = check_incremental_path(IncrementalPathKind::Any, &dir);
            if !st.is_ok() {
                return finish_void(out_p, st);
            }
            let Ok((fd, sym)) = crate::sys::utils::open_dir_in_procfs(&dir) else {
                return finish_void(out_p, VoldBinderStatus::from_status_code(-errno_val()));
            };
            let rc = match CString::new(sym) {
                Ok(cs) => vold_shim_incfs_unmount(cs.as_ptr()),
                Err(_) => -22,
            };
            let _ = close(fd);
            finish_void(out_p, VoldBinderStatus::from_status_code(rc))
        }
        TX_SET_INC_FS_MOUNT_OPTIONS => {
            check_auth!(out_p);
            let mut fds = try_read!(read_incfs_control_parcel(in_p));
            let enable_logs = try_read!(parcel::read_bool(in_p));
            let enable_timeouts = try_read!(parcel::read_bool(in_p));
            let sysfs_name = try_read!(parcel::read_string(in_p));
            let rc = match CString::new(sysfs_name) {
                Ok(cs) => {
                    vold_shim_incfs_set_mount_options(&fds, enable_logs, enable_timeouts, cs.as_ptr())
                }
                Err(_) => -22,
            };
            fds.close_all();
            finish_void(out_p, VoldBinderStatus::from_status_code(rc))
        }
        TX_BIND_MOUNT => {
            check_auth!(out_p);
            let src_dir = try_read!(parcel::read_string(in_p));
            let tgt_dir = try_read!(parcel::read_string(in_p));
            let st = check_incremental_path(IncrementalPathKind::Any, &src_dir);
            if !st.is_ok() {
                return finish_void(out_p, st);
            }
            let st = check_incremental_path(IncrementalPathKind::Bind, &tgt_dir);
            if !st.is_ok() {
                return finish_void(out_p, st);
            }
            let Ok((sfd, ssym)) = crate::sys::utils::open_dir_in_procfs(&src_dir) else {
                return finish_void(out_p, VoldBinderStatus::from_status_code(-errno_val()));
            };
            let Ok((tfd, tsym)) = crate::sys::utils::open_dir_in_procfs(&tgt_dir) else {
                let _ = close(sfd);
                return finish_void(out_p, VoldBinderStatus::from_status_code(-errno_val()));
            };
            let rc = match (CString::new(ssym), CString::new(tsym)) {
                (Ok(cs), Ok(ct)) => vold_shim_incfs_bind_mount(cs.as_ptr(), ct.as_ptr()),
                _ => -22,
            };
            let _ = close(sfd);
            let _ = close(tfd);
            finish_void(out_p, VoldBinderStatus::from_status_code(rc))
        }
        TX_DESTROY_DSU_METADATA_KEY => {
            check_auth!(out_p);
            let dsu_slot = try_read!(parcel::read_string(in_p));
            let _lock = vm.lock();
            finish_void(
                out_p,
                VoldBinderStatus::from_bool(
                    crate::crypto::metadata_crypt::destroy_dsu_metadata_key(&dsu_slot).is_ok(),
                ),
            )
        }
        TX_GET_STORAGE_SIZE => {
            check_auth!(out_p);
            finish_i64(
                out_p,
                crate::maint::idle_maint::get_storage_size()
                    .map_err(VoldBinderStatus::from_status_code),
            )
        }
        TX_GET_STORAGE_REMAINING_LIFETIME => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_i32(
                out_p,
                Ok(crate::maint::idle_maint::get_storage_remaining_lifetime()),
            )
        }
        TX_GET_WRITE_BOOSTER_BUFFER_SIZE => {
            check_auth!(out_p);
            finish_i32(
                out_p,
                Ok(crate::maint::write_booster::get_write_booster_buffer_size()),
            )
        }
        TX_GET_WRITE_BOOSTER_BUFFER_AVAILABLE_PERCENT => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_i32(
                out_p,
                Ok(crate::maint::write_booster::get_write_booster_buffer_available_percent()),
            )
        }
        TX_SET_WRITE_BOOSTER_BUFFER_FLUSH => {
            check_auth!(out_p);
            let enable = try_read!(parcel::read_bool(in_p));
            let _lock = vm.lock();
            finish_bool(
                out_p,
                Ok(crate::maint::write_booster::set_write_booster_buffer_flush_enabled(enable)),
            )
        }
        TX_SET_WRITE_BOOSTER_BUFFER_ON => {
            check_auth!(out_p);
            let enable = try_read!(parcel::read_bool(in_p));
            let _lock = vm.lock();
            finish_bool(
                out_p,
                Ok(crate::maint::write_booster::set_write_booster_buffer_enabled(enable)),
            )
        }
        TX_GET_WRITE_BOOSTER_LIFE_TIME_ESTIMATE => {
            check_auth!(out_p);
            let _lock = vm.lock();
            finish_i32(
                out_p,
                Ok(crate::maint::write_booster::get_write_booster_life_time_estimate()),
            )
        }
        TX_CONTROL_ALIASING_SPACE => {
            check_auth!(out_p);
            let target_path = try_read!(parcel::read_string(in_p));
            let allocate = try_read!(parcel::read_bool(in_p));
            let rc = match crate::sys::fs_drivers::f2fs::control_aliasing_space(&target_path, allocate)
            {
                Ok(()) => 0,
                Err(e) => e.to_status_t(),
            };
            finish_void(out_p, VoldBinderStatus::from_status_code(rc))
        }
        TX_GET_ALIASING_STATE => {
            check_auth!(out_p);
            let target_path = try_read!(parcel::read_string(in_p));
            match crate::sys::fs_drivers::f2fs::get_aliasing_state(&target_path) {
                Ok(state) => finish_i32(out_p, Ok(state)),
                Err(e) => finish_i32(out_p, Err(VoldBinderStatus::from_status_code(e.to_status_t()))),
            }
        }
        _ => STATUS_UNKNOWN_TRANSACTION,
    }
}

#[cfg(target_os = "android")]
#[inline]
fn errno_val() -> i32 {
    IoError::last_os_error().raw_os_error().unwrap_or(5)
}

// ============================================================================
// IVold Client Proxy (used by bin/vdc.rs)
// ============================================================================

/// Synchronous client proxy to `"vold"` (`android.os.IVold`).
pub struct VoldClient {
    binder: BinderRef,
}

impl VoldClient {
    pub fn new(binder: BinderRef) -> Self {
        #[cfg(target_os = "android")]
        unsafe {
            super::associate_proxy_class(binder.as_ptr(), b"android.os.IVold\0");
        }
        Self { binder }
    }

    #[cfg(target_os = "android")]
    pub fn transact_void<F>(&self, code: TransactionCodeT, write_args: F) -> VoldBinderStatus
    where
        F: FnOnce(*mut AParcel) -> Result<(), BinderStatusT>,
    {
        unsafe {
            let mut in_p: *mut AParcel = ptr::null_mut();
            let mut out_p: *mut AParcel = ptr::null_mut();
            let rc = AIBinder_prepareTransaction(self.binder.as_ptr(), &mut in_p);
            if rc != STATUS_OK {
                return VoldBinderStatus::TransactionFailed(rc);
            }
            if let Err(e) = write_args(in_p) {
                AParcel_delete(in_p);
                return VoldBinderStatus::TransactionFailed(e);
            }
            let tx_rc = AIBinder_transact(self.binder.as_ptr(), code, &mut in_p, &mut out_p, 0);
            if !in_p.is_null() {
                AParcel_delete(in_p);
            }
            if tx_rc != STATUS_OK || out_p.is_null() {
                if !out_p.is_null() {
                    AParcel_delete(out_p);
                }
                return VoldBinderStatus::TransactionFailed(tx_rc);
            }
            let st = VoldBinderStatus::read_from_parcel(out_p)
                .unwrap_or_else(VoldBinderStatus::TransactionFailed);
            AParcel_delete(out_p);
            st
        }
    }

    #[cfg(target_os = "android")]
    pub fn transact_read<T, F, R>(
        &self,
        code: TransactionCodeT,
        write_args: F,
        read_ret: R,
    ) -> Result<T, VoldBinderStatus>
    where
        F: FnOnce(*mut AParcel) -> Result<(), BinderStatusT>,
        R: FnOnce(*const AParcel) -> Result<T, BinderStatusT>,
    {
        unsafe {
            let mut in_p: *mut AParcel = ptr::null_mut();
            let mut out_p: *mut AParcel = ptr::null_mut();
            let rc = AIBinder_prepareTransaction(self.binder.as_ptr(), &mut in_p);
            if rc != STATUS_OK {
                return Err(VoldBinderStatus::TransactionFailed(rc));
            }
            if let Err(e) = write_args(in_p) {
                AParcel_delete(in_p);
                return Err(VoldBinderStatus::TransactionFailed(e));
            }
            let tx_rc = AIBinder_transact(self.binder.as_ptr(), code, &mut in_p, &mut out_p, 0);
            if !in_p.is_null() {
                AParcel_delete(in_p);
            }
            if tx_rc != STATUS_OK || out_p.is_null() {
                if !out_p.is_null() {
                    AParcel_delete(out_p);
                }
                return Err(VoldBinderStatus::TransactionFailed(tx_rc));
            }
            let status = VoldBinderStatus::read_from_parcel(out_p)
                .unwrap_or_else(VoldBinderStatus::TransactionFailed);
            if !status.is_ok() {
                AParcel_delete(out_p);
                return Err(status);
            }
            let res = read_ret(out_p).map_err(VoldBinderStatus::TransactionFailed);
            AParcel_delete(out_p);
            res
        }
    }
}

#[allow(unused_imports)]
const _: () = {
    let _ = ptr::null::<c_char>();
    let _ = ptr::null::<c_void>();
    let _ = CString::new::<&str>;
    let _ = thread::Builder::new;
    let _ = AID_ROOT;
    let _ = AID_SHELL;
    let _ = AID_SYSTEM;
    let _ = EX_NONE;
    let _ = FLAG_ONEWAY;
    let _ = PARTITION_TYPE_PUBLIC;
    let _ = PARTITION_TYPE_PRIVATE;
    let _ = PARTITION_TYPE_MIXED;
    let _ = STATUS_OK;
    let _ = STATUS_PERMISSION_DENIED;
    let _ = STATUS_UNKNOWN_TRANSACTION;
    let _ = DUMP_PERMISSION;
    let _ = enforce_system_or_root;
    let _ = check_argument_id;
    let _ = check_argument_path;
    let _ = check_argument_hex;
    let _ = check_incremental_path;
    let _ = check_permission;
    let _ = calling_uid;
    let _ = IncrementalPathKind::Any;
};
