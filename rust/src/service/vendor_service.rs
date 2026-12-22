// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Vendor-available VINTF Binder service (`android.system.vold.IVold/default`).
//!
//! Full parity with `VendorVoldNativeService.cpp` / `.h`:
//! - Interface descriptor: `android.system.vold.IVold` (`@VintfStability`, V1)
//! - Frozen AIDL v1 hash: `354cd0fab35bc265a0ecc951ca7737604b164a0d`
//! - Service instance: `android.system.vold.IVold/default`
//! - Transaction 1: `CheckpointingState registerCheckpointListener(IVoldCheckpointListener listener)`
//! - Client proxy: `VoldCheckpointListenerProxy` (`android.system.vold.IVoldCheckpointListener`)

use std::ffi::{c_char, c_void};
use std::ptr;

use super::validation::enforce_system_or_root;
use super::{
    BinderRef, BinderStatusT, TransactionCodeT, VoldBinderStatus, EX_NONE, FIRST_CALL_TRANSACTION,
    FLAG_ONEWAY, INTERFACE_HASH_TRANSACTION, INTERFACE_VERSION_TRANSACTION, STATUS_OK,
    STATUS_UNKNOWN_TRANSACTION,
};

#[cfg(target_os = "android")]
use super::{
    parcel, AIBinder, AIBinder_Class_define, AIBinder_decStrong, AIBinder_markVintfStability,
    AIBinder_new, AIBinder_prepareTransaction, AIBinder_transact, AParcel, AParcel_delete,
    AServiceManager_addService, AServiceManager_isDeclared,
};

/// Service name registered in `servicemanager` (declared in `android.system.vold-service.xml`).
pub const VENDOR_VOLD_SERVICE_NAME: &str = "android.system.vold.IVold/default";
pub const VENDOR_VOLD_DESCRIPTOR: &str = "android.system.vold.IVold";
pub const VENDOR_VOLD_VERSION: i32 = 1;
pub const VENDOR_VOLD_HASH: &str = "354cd0fab35bc265a0ecc951ca7737604b164a0d";

pub const TX_REGISTER_CHECKPOINT_LISTENER: TransactionCodeT = FIRST_CALL_TRANSACTION; // 1
pub const TX_ON_CHECKPOINTING_COMPLETE: TransactionCodeT = FIRST_CALL_TRANSACTION; // 1

/// Matches `android.system.vold.CheckpointingState`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointingState {
    /// Service has not yet determined whether checkpointing is needed, or a checkpoint is active.
    PossibleCheckpointing = 0,
    /// No checkpoint is active and there will not be any more checkpoints before reboot.
    CheckpointingComplete = 1,
}

/// Client proxy for `android.system.vold.IVoldCheckpointListener` (`@VintfStability`, `oneway`).
#[derive(Clone)]
pub struct VoldCheckpointListenerProxy {
    binder: BinderRef,
}

impl VoldCheckpointListenerProxy {
    #[inline]
    pub fn new(binder: BinderRef) -> Self {
        #[cfg(target_os = "android")]
        unsafe {
            super::associate_proxy_class(
                binder.as_ptr(),
                b"android.system.vold.IVoldCheckpointListener\0",
            );
        }
        Self { binder }
    }

    /// Invokes `oneway void onCheckpointingComplete()`.
    pub fn on_checkpointing_complete(&self) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        unsafe {
            let mut in_p: *mut AParcel = ptr::null_mut();
            let mut out_p: *mut AParcel = ptr::null_mut();
            let rc = AIBinder_prepareTransaction(self.binder.as_ptr(), &mut in_p);
            if rc != STATUS_OK {
                return Err(rc);
            }
            let tx_rc = AIBinder_transact(
                self.binder.as_ptr(),
                TX_ON_CHECKPOINTING_COMPLETE,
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
            if tx_rc == STATUS_OK {
                Ok(())
            } else {
                Err(tx_rc)
            }
        }
        #[cfg(not(target_os = "android"))]
        {
            Ok(())
        }
    }
}

/// `android.system.vold.IVold` VINTF Binder service.
pub struct VendorVoldNativeService;

impl VendorVoldNativeService {
    /// Starts the vendor vold service if declared in the VINTF manifest.
    ///
    /// Mirrors `VendorVoldNativeService::try_start()`: if `AServiceManager_isDeclared`
    /// returns `false`, logs and returns `Ok(())` without failing `vold` startup.
    pub fn try_start() -> Result<(), i32> {
        #[cfg(target_os = "android")]
        unsafe {
            const SVC_C: &[u8] = b"android.system.vold.IVold/default\0";
            const DESC_C: &[u8] = b"android.system.vold.IVold\0";

            if !AServiceManager_isDeclared(SVC_C.as_ptr() as *const c_char) {
                return Ok(());
            }

            let clazz = AIBinder_Class_define(
                DESC_C.as_ptr() as *const c_char,
                vendor_on_create,
                vendor_on_destroy,
                vendor_on_transact,
            );
            if clazz.is_null() {
                return Err(-12); // -ENOMEM
            }

            let binder = AIBinder_new(clazz, ptr::null_mut());
            if binder.is_null() {
                return Err(-12);
            }

            // Required for @VintfStability interfaces.
            AIBinder_markVintfStability(binder);

            let ex = AServiceManager_addService(binder, SVC_C.as_ptr() as *const c_char);
            AIBinder_decStrong(binder);
            if ex != EX_NONE {
                return Err(ex);
            }
            Ok(())
        }
        #[cfg(not(target_os = "android"))]
        {
            Ok(())
        }
    }
}

impl crate::maint::CheckpointListener for VoldCheckpointListenerProxy {
    fn on_checkpointing_complete(&self) -> Result<(), i32> {
        VoldCheckpointListenerProxy::on_checkpointing_complete(self)
    }
}

/// Core implementation of `registerCheckpointListener`.
impl VendorVoldNativeService {
    /// Core implementation of `registerCheckpointListener`.
    pub fn register_checkpoint_listener(
        listener: Option<VoldCheckpointListenerProxy>,
    ) -> Result<CheckpointingState, VoldBinderStatus> {
        let auth = enforce_system_or_root();
        if !auth.is_ok() {
            return Err(auth);
        }
        let possible = match listener {
            Some(l) => crate::maint::checkpoint::cp_register_checkpoint_listener(std::sync::Arc::new(l)),
            None => crate::maint::checkpoint::cp_needs_checkpoint(),
        };
        Ok(if possible {
            CheckpointingState::PossibleCheckpointing
        } else {
            CheckpointingState::CheckpointingComplete
        })
    }
}

#[cfg(target_os = "android")]
unsafe extern "C" fn vendor_on_create(_args: *mut c_void) -> *mut c_void {
    ptr::null_mut()
}

#[cfg(target_os = "android")]
unsafe extern "C" fn vendor_on_destroy(_user_data: *mut c_void) {}

#[cfg(target_os = "android")]
unsafe extern "C" fn vendor_on_transact(
    _binder: *mut AIBinder,
    code: TransactionCodeT,
    in_parcel: *const AParcel,
    out_parcel: *mut AParcel,
) -> BinderStatusT {
    match code {
        TX_REGISTER_CHECKPOINT_LISTENER => {
            let listener_ref = match parcel::read_nullable_binder(in_parcel) {
                Ok(b) => b.map(VoldCheckpointListenerProxy::new),
                Err(rc) => return rc,
            };
            match VendorVoldNativeService::register_checkpoint_listener(listener_ref) {
                Ok(state) => {
                    let st_rc = VoldBinderStatus::ok().write_to_parcel(out_parcel);
                    if st_rc != STATUS_OK {
                        return st_rc;
                    }
                    match parcel::write_i32(out_parcel, state as i32) {
                        Ok(()) => STATUS_OK,
                        Err(rc) => rc,
                    }
                }
                Err(status) => status.write_to_parcel(out_parcel),
            }
        }
        INTERFACE_VERSION_TRANSACTION => {
            let st_rc = VoldBinderStatus::ok().write_to_parcel(out_parcel);
            if st_rc != STATUS_OK {
                return st_rc;
            }
            match parcel::write_i32(out_parcel, VENDOR_VOLD_VERSION) {
                Ok(()) => STATUS_OK,
                Err(rc) => rc,
            }
        }
        INTERFACE_HASH_TRANSACTION => {
            let st_rc = VoldBinderStatus::ok().write_to_parcel(out_parcel);
            if st_rc != STATUS_OK {
                return st_rc;
            }
            match parcel::write_string(out_parcel, VENDOR_VOLD_HASH) {
                Ok(()) => STATUS_OK,
                Err(rc) => rc,
            }
        }
        _ => STATUS_UNKNOWN_TRANSACTION,
    }
}

#[allow(unused_imports)]
const _: () = {
    let _ = ptr::null::<c_char>();
    let _ = ptr::null::<c_void>();
    let _ = FLAG_ONEWAY;
    let _ = EX_NONE;
    let _ = STATUS_OK;
    let _ = STATUS_UNKNOWN_TRANSACTION;
    let _ = INTERFACE_VERSION_TRANSACTION;
    let _ = INTERFACE_HASH_TRANSACTION;
};
