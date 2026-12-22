// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Binder service layer (`service`) for Pure Rust Android 17 `vold`.
//!
//! Zero external crates: uses only Rust `std` and raw `extern "C"` FFI to
//! `libbinder_ndk.so` (`AIBinder_*`, `AParcel_*`, `AStatus_*`, `AServiceManager_*`,
//! `ABinderProcess_*`, `APersistableBundle_*`) with host-compilation stubs so
//! unit tests run cleanly on non-Android hosts.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

pub mod native_service;
pub mod validation;
pub mod vendor_service;

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fmt;
use std::ptr;
use std::slice;

// ============================================================================
// Android UID/GID Constants (android_filesystem_config.h)
// ============================================================================

pub const AID_ROOT: u32 = 0;
pub const AID_SYSTEM: u32 = 1000;
pub const AID_WIFI: u32 = 1010;
pub const AID_PROFCOLLECTD: u32 = 1104;
pub const AID_SHELL: u32 = 2000;
pub const AID_CACHE: u32 = 2001;

// ============================================================================
// IVold.aidl Constants (exact parity with binder/android/os/IVold.aidl)
// ============================================================================

pub const FSTRIM_FLAG_DEEP_TRIM: i32 = 1;

pub const MOUNT_FLAG_PRIMARY: i32 = 1;
pub const MOUNT_FLAG_VISIBLE_FOR_READ: i32 = 2;
pub const MOUNT_FLAG_VISIBLE_FOR_WRITE: i32 = 4;

pub const PARTITION_TYPE_PUBLIC: i32 = 0;
pub const PARTITION_TYPE_PRIVATE: i32 = 1;
pub const PARTITION_TYPE_MIXED: i32 = 2;

pub const STORAGE_FLAG_DE: i32 = 1;
pub const STORAGE_FLAG_CE: i32 = 2;

pub const REMOUNT_MODE_NONE: i32 = 0;
pub const REMOUNT_MODE_DEFAULT: i32 = 1;
pub const REMOUNT_MODE_INSTALLER: i32 = 2;
pub const REMOUNT_MODE_PASS_THROUGH: i32 = 3;
pub const REMOUNT_MODE_ANDROID_WRITABLE: i32 = 4;

pub const VOLUME_STATE_UNMOUNTED: i32 = 0;
pub const VOLUME_STATE_CHECKING: i32 = 1;
pub const VOLUME_STATE_MOUNTED: i32 = 2;
pub const VOLUME_STATE_MOUNTED_READ_ONLY: i32 = 3;
pub const VOLUME_STATE_FORMATTING: i32 = 4;
pub const VOLUME_STATE_EJECTING: i32 = 5;
pub const VOLUME_STATE_UNMOUNTABLE: i32 = 6;
pub const VOLUME_STATE_REMOVED: i32 = 7;
pub const VOLUME_STATE_BAD_REMOVAL: i32 = 8;

pub const VOLUME_TYPE_PUBLIC: i32 = 0;
pub const VOLUME_TYPE_PRIVATE: i32 = 1;
pub const VOLUME_TYPE_EMULATED: i32 = 2;
pub const VOLUME_TYPE_ASEC: i32 = 3;
pub const VOLUME_TYPE_OBB: i32 = 4;
pub const VOLUME_TYPE_STUB: i32 = 5;

// ============================================================================
// libbinder_ndk Status & Exception Codes (android/binder_status.h)
// ============================================================================

pub type BinderStatusT = i32;
pub type BinderExceptionT = i32;
pub type TransactionCodeT = u32;
pub type BinderFlagsT = u32;

pub const STATUS_OK: BinderStatusT = 0;
pub const STATUS_UNKNOWN_ERROR: BinderStatusT = i32::MIN;
pub const STATUS_NO_MEMORY: BinderStatusT = -12; // -ENOMEM
pub const STATUS_INVALID_OPERATION: BinderStatusT = -38; // -ENOSYS
pub const STATUS_BAD_VALUE: BinderStatusT = -22; // -EINVAL
pub const STATUS_NAME_NOT_FOUND: BinderStatusT = -2; // -ENOENT
pub const STATUS_PERMISSION_DENIED: BinderStatusT = -1; // -EPERM
pub const STATUS_DEAD_OBJECT: BinderStatusT = -32; // -EPIPE
pub const STATUS_UNKNOWN_TRANSACTION: BinderStatusT = -74; // -EBADMSG
pub const STATUS_UNEXPECTED_NULL: BinderStatusT = STATUS_UNKNOWN_ERROR + 8;

pub const EX_NONE: BinderExceptionT = 0;
pub const EX_SECURITY: BinderExceptionT = -1;
pub const EX_BAD_PARCELABLE: BinderExceptionT = -2;
pub const EX_ILLEGAL_ARGUMENT: BinderExceptionT = -3;
pub const EX_NULL_POINTER: BinderExceptionT = -4;
pub const EX_ILLEGAL_STATE: BinderExceptionT = -5;
pub const EX_UNSUPPORTED_OPERATION: BinderExceptionT = -7;
pub const EX_SERVICE_SPECIFIC: BinderExceptionT = -8;
pub const EX_TRANSACTION_FAILED: BinderExceptionT = -129;

pub const FLAG_ONEWAY: BinderFlagsT = 0x01;
pub const FIRST_CALL_TRANSACTION: TransactionCodeT = 0x0000_0001;
pub const INTERFACE_VERSION_TRANSACTION: TransactionCodeT = 0x00ff_ffff;
pub const INTERFACE_HASH_TRANSACTION: TransactionCodeT = 0x00ff_fffe;

// ============================================================================
// Opaque libbinder_ndk Types & Raw FFI Bindings
// ============================================================================

#[repr(C)]
pub struct AIBinder {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AIBinderClass {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AParcel {
    _private: [u8; 0],
}

#[repr(C)]
pub struct AStatus {
    _private: [u8; 0],
}

#[repr(C)]
pub struct APersistableBundle {
    _private: [u8; 0],
}

pub type AIBinderClassOnCreate = unsafe extern "C" fn(args: *mut c_void) -> *mut c_void;
pub type AIBinderClassOnDestroy = unsafe extern "C" fn(user_data: *mut c_void);
pub type AIBinderClassOnTransact = unsafe extern "C" fn(
    binder: *mut AIBinder,
    code: TransactionCodeT,
    in_parcel: *const AParcel,
    out_parcel: *mut AParcel,
) -> BinderStatusT;
pub type AIBinderOnDump = unsafe extern "C" fn(
    binder: *mut AIBinder,
    fd: c_int,
    args: *mut *const c_char,
    num_args: u32,
) -> BinderStatusT;

pub type AParcelStringAllocator = unsafe extern "C" fn(
    string_data: *mut c_void,
    length: i32,
    buffer: *mut *mut c_char,
) -> bool;

pub type AParcelStringArrayAllocator =
    unsafe extern "C" fn(array_data: *mut c_void, length: i32) -> bool;

pub type AParcelStringArrayElementAllocator = unsafe extern "C" fn(
    array_data: *mut c_void,
    index: usize,
    length: i32,
    buffer: *mut *mut c_char,
) -> bool;

pub type AParcelStringArrayElementGetter = unsafe extern "C" fn(
    array_data: *const c_void,
    index: usize,
    out_length: *mut i32,
) -> *const c_char;

pub type AParcelByteArrayAllocator = unsafe extern "C" fn(
    array_data: *mut c_void,
    length: i32,
    out_buffer: *mut *mut i8,
) -> bool;

pub type AParcelInt32ArrayAllocator = unsafe extern "C" fn(
    array_data: *mut c_void,
    length: i32,
    out_buffer: *mut *mut i32,
) -> bool;

pub type AParcelBoolArrayAllocator =
    unsafe extern "C" fn(array_data: *mut c_void, length: i32) -> bool;

pub type AParcelBoolArraySetter =
    unsafe extern "C" fn(array_data: *mut c_void, index: usize, value: bool);

pub type AParcelBoolArrayGetter =
    unsafe extern "C" fn(array_data: *const c_void, index: usize) -> bool;

#[cfg(target_os = "android")]
unsafe extern "C" fn proxy_noop_create(_args: *mut c_void) -> *mut c_void {
    ptr::null_mut()
}

#[cfg(target_os = "android")]
unsafe extern "C" fn proxy_noop_destroy(_user_data: *mut c_void) {}

#[cfg(target_os = "android")]
unsafe extern "C" fn proxy_noop_transact(
    _binder: *mut AIBinder,
    _code: TransactionCodeT,
    _in_parcel: *const AParcel,
    _out_parcel: *mut AParcel,
) -> BinderStatusT {
    STATUS_UNKNOWN_TRANSACTION
}

/// Associates a remote `AIBinder*` proxy with a cached `AIBinder_Class` for `descriptor_nul`
/// (must be NUL-terminated) so `AIBinder_prepareTransaction` succeeds on outgoing IPC calls.
#[cfg(target_os = "android")]
pub unsafe fn associate_proxy_class(binder: *mut AIBinder, descriptor_nul: &'static [u8]) -> bool {
    use std::sync::{Mutex, OnceLock};
    static CLASSES: OnceLock<Mutex<Vec<(&'static [u8], usize)>>> = OnceLock::new();
    if binder.is_null() {
        return false;
    }
    let map = CLASSES.get_or_init(|| Mutex::new(Vec::new()));
    let cls_ptr = {
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, addr)) = guard.iter().find(|&&(d, _)| d == descriptor_nul) {
            addr as *const AIBinderClass
        } else {
            let defined = AIBinder_Class_define(
                descriptor_nul.as_ptr() as *const c_char,
                proxy_noop_create,
                proxy_noop_destroy,
                proxy_noop_transact,
            );
            guard.push((descriptor_nul, defined as usize));
            defined as *const AIBinderClass
        }
    };
    if cls_ptr.is_null() {
        return false;
    }
    AIBinder_associateClass(binder, cls_ptr)
}

#[cfg(target_os = "android")]
#[link(name = "binder_ndk")]
extern "C" {
    // Class & Binder lifecycle
    pub fn AIBinder_Class_define(
        interface_descriptor: *const c_char,
        on_create: AIBinderClassOnCreate,
        on_destroy: AIBinderClassOnDestroy,
        on_transact: AIBinderClassOnTransact,
    ) -> *mut AIBinderClass;
    pub fn AIBinder_Class_setOnDump(clazz: *mut AIBinderClass, on_dump: AIBinderOnDump);
    pub fn AIBinder_new(clazz: *const AIBinderClass, args: *mut c_void) -> *mut AIBinder;
    pub fn AIBinder_getUserData(binder: *mut AIBinder) -> *mut c_void;
    pub fn AIBinder_incStrong(binder: *mut AIBinder);
    pub fn AIBinder_decStrong(binder: *mut AIBinder);
    pub fn AIBinder_associateClass(binder: *mut AIBinder, clazz: *const AIBinderClass) -> bool;
    pub fn AIBinder_markVintfStability(binder: *mut AIBinder);

    // Caller identity
    pub fn AIBinder_getCallingUid() -> u32;
    pub fn AIBinder_getCallingPid() -> i32;

    // Transactions
    pub fn AIBinder_prepareTransaction(
        binder: *mut AIBinder,
        in_parcel: *mut *mut AParcel,
    ) -> BinderStatusT;
    pub fn AIBinder_transact(
        binder: *mut AIBinder,
        code: TransactionCodeT,
        in_parcel: *mut *mut AParcel,
        out_parcel: *mut *mut AParcel,
        flags: BinderFlagsT,
    ) -> BinderStatusT;

    // ServiceManager & Process Threadpool
    pub fn AServiceManager_addService(
        binder: *mut AIBinder,
        instance: *const c_char,
    ) -> BinderExceptionT;
    pub fn AServiceManager_checkService(instance: *const c_char) -> *mut AIBinder;
    pub fn AServiceManager_waitForService(instance: *const c_char) -> *mut AIBinder;
    pub fn AServiceManager_isDeclared(instance: *const c_char) -> bool;

    pub fn ABinderProcess_startThreadPool();
    pub fn ABinderProcess_joinThreadPool();
    pub fn ABinderProcess_setThreadPoolMaxThreadCount(num_threads: u32) -> bool;
    pub fn ABinderProcess_disableBackgroundScheduling(disable: bool);

    // AStatus
    pub fn AStatus_newOk() -> *mut AStatus;
    pub fn AStatus_fromExceptionCode(exception: BinderExceptionT) -> *mut AStatus;
    pub fn AStatus_fromExceptionCodeWithMessage(
        exception: BinderExceptionT,
        message: *const c_char,
    ) -> *mut AStatus;
    pub fn AStatus_fromServiceSpecificError(service_specific: i32) -> *mut AStatus;
    pub fn AStatus_fromServiceSpecificErrorWithMessage(
        service_specific: i32,
        message: *const c_char,
    ) -> *mut AStatus;
    pub fn AStatus_fromStatus(status: BinderStatusT) -> *mut AStatus;
    pub fn AStatus_isOk(status: *const AStatus) -> bool;
    pub fn AStatus_getExceptionCode(status: *const AStatus) -> BinderExceptionT;
    pub fn AStatus_getServiceSpecificError(status: *const AStatus) -> i32;
    pub fn AStatus_getStatus(status: *const AStatus) -> BinderStatusT;
    pub fn AStatus_getMessage(status: *const AStatus) -> *const c_char;
    pub fn AStatus_delete(status: *mut AStatus);

    // AParcel primitives
    pub fn AParcel_delete(parcel: *mut AParcel);
    pub fn AParcel_getDataPosition(parcel: *const AParcel) -> i32;
    pub fn AParcel_setDataPosition(parcel: *const AParcel, position: i32) -> BinderStatusT;

    pub fn AParcel_writeStatusHeader(
        parcel: *mut AParcel,
        status: *const AStatus,
    ) -> BinderStatusT;
    pub fn AParcel_readStatusHeader(
        parcel: *const AParcel,
        status: *mut *mut AStatus,
    ) -> BinderStatusT;

    pub fn AParcel_writeStrongBinder(
        parcel: *mut AParcel,
        binder: *mut AIBinder,
    ) -> BinderStatusT;
    pub fn AParcel_readStrongBinder(
        parcel: *const AParcel,
        binder: *mut *mut AIBinder,
    ) -> BinderStatusT;

    pub fn AParcel_writeParcelFileDescriptor(parcel: *mut AParcel, fd: c_int) -> BinderStatusT;
    pub fn AParcel_readParcelFileDescriptor(
        parcel: *const AParcel,
        fd: *mut c_int,
    ) -> BinderStatusT;
    pub fn vold_shim_parcel_write_raw_fd(parcel: *mut AParcel, fd: c_int) -> BinderStatusT;
    pub fn vold_shim_parcel_read_raw_fd(
        parcel: *const AParcel,
        fd: *mut c_int,
    ) -> BinderStatusT;

    pub fn AParcel_writeInt32(parcel: *mut AParcel, value: i32) -> BinderStatusT;
    pub fn AParcel_readInt32(parcel: *const AParcel, value: *mut i32) -> BinderStatusT;

    pub fn AParcel_writeInt64(parcel: *mut AParcel, value: i64) -> BinderStatusT;
    pub fn AParcel_readInt64(parcel: *const AParcel, value: *mut i64) -> BinderStatusT;

    pub fn AParcel_writeFloat(parcel: *mut AParcel, value: f32) -> BinderStatusT;
    pub fn AParcel_readFloat(parcel: *const AParcel, value: *mut f32) -> BinderStatusT;

    pub fn AParcel_writeBool(parcel: *mut AParcel, value: bool) -> BinderStatusT;
    pub fn AParcel_readBool(parcel: *const AParcel, value: *mut bool) -> BinderStatusT;

    pub fn AParcel_writeString(
        parcel: *mut AParcel,
        string: *const c_char,
        length: i32,
    ) -> BinderStatusT;
    pub fn AParcel_readString(
        parcel: *const AParcel,
        string_data: *mut c_void,
        allocator: AParcelStringAllocator,
    ) -> BinderStatusT;

    pub fn AParcel_writeStringArray(
        parcel: *mut AParcel,
        array_data: *const c_void,
        length: i32,
        getter: AParcelStringArrayElementGetter,
    ) -> BinderStatusT;
    pub fn AParcel_readStringArray(
        parcel: *const AParcel,
        array_data: *mut c_void,
        allocator: AParcelStringArrayAllocator,
        element_allocator: AParcelStringArrayElementAllocator,
    ) -> BinderStatusT;

    pub fn AParcel_writeByteArray(
        parcel: *mut AParcel,
        array_data: *const i8,
        length: i32,
    ) -> BinderStatusT;
    pub fn AParcel_readByteArray(
        parcel: *const AParcel,
        array_data: *mut c_void,
        allocator: AParcelByteArrayAllocator,
    ) -> BinderStatusT;

    pub fn AParcel_writeInt32Array(
        parcel: *mut AParcel,
        array_data: *const i32,
        length: i32,
    ) -> BinderStatusT;
    pub fn AParcel_readInt32Array(
        parcel: *const AParcel,
        array_data: *mut c_void,
        allocator: AParcelInt32ArrayAllocator,
    ) -> BinderStatusT;

    pub fn AParcel_writeBoolArray(
        parcel: *mut AParcel,
        array_data: *const c_void,
        length: i32,
        getter: AParcelBoolArrayGetter,
    ) -> BinderStatusT;
    pub fn AParcel_readBoolArray(
        parcel: *const AParcel,
        array_data: *mut c_void,
        allocator: AParcelBoolArrayAllocator,
        setter: AParcelBoolArraySetter,
    ) -> BinderStatusT;

    // APersistableBundle (API 35+ / Android 15-17)
    pub fn APersistableBundle_new() -> *mut APersistableBundle;
    pub fn APersistableBundle_delete(bundle: *mut APersistableBundle);
    pub fn APersistableBundle_putInt(
        bundle: *mut APersistableBundle,
        key: *const c_char,
        val: i32,
    );
    pub fn APersistableBundle_putLong(
        bundle: *mut APersistableBundle,
        key: *const c_char,
        val: i64,
    );
    pub fn APersistableBundle_putString(
        bundle: *mut APersistableBundle,
        key: *const c_char,
        val: *const c_char,
    );
    pub fn APersistableBundle_writeToParcel(
        bundle: *const APersistableBundle,
        parcel: *mut AParcel,
    ) -> BinderStatusT;
}

// ============================================================================
// Unified Rust Binder Status Type
// ============================================================================

/// Pure Rust representation of Android `binder::Status` / `AStatus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoldBinderStatus {
    Ok,
    Exception { code: BinderExceptionT, msg: String },
    ServiceSpecific { code: i32, msg: String },
    TransactionFailed(BinderStatusT),
}

impl VoldBinderStatus {
    #[inline]
    pub fn ok() -> Self {
        Self::Ok
    }

    #[inline]
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }

    #[inline]
    pub fn exception(code: BinderExceptionT, msg: impl Into<String>) -> Self {
        Self::Exception {
            code,
            msg: msg.into(),
        }
    }

    #[inline]
    pub fn security(msg: impl Into<String>) -> Self {
        Self::Exception {
            code: EX_SECURITY,
            msg: msg.into(),
        }
    }

    #[inline]
    pub fn illegal_argument(msg: impl Into<String>) -> Self {
        Self::Exception {
            code: EX_ILLEGAL_ARGUMENT,
            msg: msg.into(),
        }
    }

    #[inline]
    pub fn service_specific(code: i32, msg: impl Into<String>) -> Self {
        Self::ServiceSpecific {
            code,
            msg: msg.into(),
        }
    }

    #[inline]
    pub fn from_status_code(rc: i32) -> Self {
        if rc == 0 {
            Self::Ok
        } else {
            Self::ServiceSpecific {
                code: rc,
                msg: String::new(),
            }
        }
    }

    #[inline]
    pub fn from_bool(ok: bool) -> Self {
        if ok {
            Self::Ok
        } else {
            Self::ServiceSpecific {
                code: 0,
                msg: String::new(),
            }
        }
    }

    /// Writes this status as the AIDL reply header to `out_parcel`.
    #[cfg(target_os = "android")]
    pub unsafe fn write_to_parcel(&self, out_parcel: *mut AParcel) -> BinderStatusT {
        let astatus = match self {
            Self::Ok => AStatus_newOk(),
            Self::Exception { code, msg } => {
                if msg.is_empty() {
                    AStatus_fromExceptionCode(*code)
                } else if let Ok(c_msg) = CString::new(msg.as_str()) {
                    AStatus_fromExceptionCodeWithMessage(*code, c_msg.as_ptr())
                } else {
                    AStatus_fromExceptionCode(*code)
                }
            }
            Self::ServiceSpecific { code, msg } => {
                if msg.is_empty() {
                    AStatus_fromServiceSpecificError(*code)
                } else if let Ok(c_msg) = CString::new(msg.as_str()) {
                    AStatus_fromServiceSpecificErrorWithMessage(*code, c_msg.as_ptr())
                } else {
                    AStatus_fromServiceSpecificError(*code)
                }
            }
            Self::TransactionFailed(st) => AStatus_fromStatus(*st),
        };
        if astatus.is_null() {
            return STATUS_NO_MEMORY;
        }
        let rc = AParcel_writeStatusHeader(out_parcel, astatus);
        AStatus_delete(astatus);
        rc
    }

    /// Reads an AIDL reply status header from `in_parcel`.
    #[cfg(target_os = "android")]
    pub unsafe fn read_from_parcel(in_parcel: *const AParcel) -> Result<Self, BinderStatusT> {
        let mut astatus: *mut AStatus = ptr::null_mut();
        let rc = AParcel_readStatusHeader(in_parcel, &mut astatus);
        if rc != STATUS_OK {
            return Err(rc);
        }
        if astatus.is_null() {
            return Err(STATUS_UNEXPECTED_NULL);
        }
        let result = if AStatus_isOk(astatus) {
            Self::Ok
        } else {
            let ex = AStatus_getExceptionCode(astatus);
            let msg_ptr = AStatus_getMessage(astatus);
            let msg = if msg_ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
            };
            if ex == EX_SERVICE_SPECIFIC {
                Self::ServiceSpecific {
                    code: AStatus_getServiceSpecificError(astatus),
                    msg,
                }
            } else if ex == EX_TRANSACTION_FAILED {
                Self::TransactionFailed(AStatus_getStatus(astatus))
            } else {
                Self::Exception { code: ex, msg }
            }
        };
        AStatus_delete(astatus);
        Ok(result)
    }
}

impl fmt::Display for VoldBinderStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ok => write!(f, "OK"),
            Self::Exception { code, msg } => {
                if msg.is_empty() {
                    write!(f, "Exception({})", code)
                } else {
                    write!(f, "Exception({}): {}", code, msg)
                }
            }
            Self::ServiceSpecific { code, msg } => {
                if msg.is_empty() {
                    write!(f, "ServiceSpecificError({})", code)
                } else {
                    write!(f, "ServiceSpecificError({}): {}", code, msg)
                }
            }
            Self::TransactionFailed(st) => write!(f, "TransactionFailed({})", st),
        }
    }
}

// ============================================================================
// Strong Reference Wrapper for AIBinder* (Send + Sync)
// ============================================================================

/// Reference-counted RAII wrapper around a raw `AIBinder*`.
pub struct BinderRef {
    ptr: *mut AIBinder,
}

// SAFETY: `AIBinder` is internally reference-counted and thread-safe in libbinder_ndk.
unsafe impl Send for BinderRef {}
unsafe impl Sync for BinderRef {}

impl BinderRef {
    /// Takes ownership of an `AIBinder*` that already holds a strong reference count
    /// (e.g. returned from `AIBinder_new`, `AServiceManager_checkService`, or `AParcel_readStrongBinder`).
    #[inline]
    pub unsafe fn from_owned(ptr: *mut AIBinder) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut AIBinder {
        self.ptr
    }
}

impl Clone for BinderRef {
    fn clone(&self) -> Self {
        #[cfg(target_os = "android")]
        unsafe {
            AIBinder_incStrong(self.ptr);
        }
        Self { ptr: self.ptr }
    }
}

impl Drop for BinderRef {
    fn drop(&mut self) {
        #[cfg(target_os = "android")]
        unsafe {
            if !self.ptr.is_null() {
                AIBinder_decStrong(self.ptr);
            }
        }
    }
}

// ============================================================================
// Safe AParcel Read / Write Helpers (Android target)
// ============================================================================

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_string_allocator(
    string_data: *mut c_void,
    length: i32,
    buffer: *mut *mut c_char,
) -> bool {
    if string_data.is_null() {
        return false;
    }
    let out = &mut *(string_data as *mut Option<Vec<u8>>);
    if length < 0 {
        *out = None;
        if !buffer.is_null() {
            *buffer = ptr::null_mut();
        }
        return true;
    }
    if buffer.is_null() {
        return false;
    }
    let len = length as usize;
    let mut vec = vec![0u8; len];
    *buffer = vec.as_mut_ptr() as *mut c_char;
    *out = Some(vec);
    true
}

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_string_array_allocator(array_data: *mut c_void, length: i32) -> bool {
    if array_data.is_null() {
        return false;
    }
    let out = &mut *(array_data as *mut Option<Vec<Option<Vec<u8>>>>);
    if length < 0 {
        *out = None;
        return true;
    }
    *out = Some(vec![None; length as usize]);
    true
}

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_string_array_element_allocator(
    array_data: *mut c_void,
    index: usize,
    length: i32,
    buffer: *mut *mut c_char,
) -> bool {
    if array_data.is_null() || buffer.is_null() {
        return false;
    }
    let out = &mut *(array_data as *mut Option<Vec<Option<Vec<u8>>>>);
    let Some(vec) = out.as_mut() else {
        return false;
    };
    if index >= vec.len() {
        return false;
    }
    if length < 0 {
        vec[index] = None;
        *buffer = ptr::null_mut();
        return true;
    }
    let mut elem = vec![0u8; length as usize];
    *buffer = elem.as_mut_ptr() as *mut c_char;
    vec[index] = Some(elem);
    true
}

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_string_array_element_getter(
    array_data: *const c_void,
    index: usize,
    out_length: *mut i32,
) -> *const c_char {
    let slice_ref = &*(array_data as *const &[String]);
    if index >= slice_ref.len() {
        *out_length = -1;
        return ptr::null();
    }
    let s = &slice_ref[index];
    *out_length = s.len() as i32;
    s.as_ptr() as *const c_char
}

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_byte_array_allocator(
    array_data: *mut c_void,
    length: i32,
    out_buffer: *mut *mut i8,
) -> bool {
    if array_data.is_null() || out_buffer.is_null() {
        return false;
    }
    let out = &mut *(array_data as *mut Option<Vec<u8>>);
    if length < 0 {
        *out = None;
        *out_buffer = ptr::null_mut();
        return true;
    }
    let mut vec = vec![0u8; length as usize];
    *out_buffer = vec.as_mut_ptr() as *mut i8;
    *out = Some(vec);
    true
}

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_int32_array_allocator(
    array_data: *mut c_void,
    length: i32,
    out_buffer: *mut *mut i32,
) -> bool {
    if array_data.is_null() || out_buffer.is_null() {
        return false;
    }
    let out = &mut *(array_data as *mut Option<Vec<i32>>);
    if length < 0 {
        *out = None;
        *out_buffer = ptr::null_mut();
        return true;
    }
    let mut vec = vec![0i32; length as usize];
    *out_buffer = vec.as_mut_ptr();
    *out = Some(vec);
    true
}

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_bool_array_allocator(array_data: *mut c_void, length: i32) -> bool {
    if array_data.is_null() {
        return false;
    }
    let out = &mut *(array_data as *mut Option<Vec<bool>>);
    if length < 0 {
        *out = None;
        return true;
    }
    *out = Some(vec![false; length as usize]);
    true
}

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_bool_array_setter(array_data: *mut c_void, index: usize, value: bool) {
    let out = &mut *(array_data as *mut Option<Vec<bool>>);
    if let Some(vec) = out.as_mut() {
        if index < vec.len() {
            vec[index] = value;
        }
    }
}

#[cfg(target_os = "android")]
unsafe extern "C" fn rust_bool_array_getter(array_data: *const c_void, index: usize) -> bool {
    let slice_ref = &*(array_data as *const &[bool]);
    slice_ref.get(index).copied().unwrap_or(false)
}

#[cfg(target_os = "android")]
fn trim_trailing_nul(mut bytes: Vec<u8>) -> String {
    if bytes.last() == Some(&0) {
        bytes.pop();
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Safe parcel reader helpers for `libbinder_ndk`.
#[cfg(target_os = "android")]
pub mod parcel {
    use super::*;

    #[inline]
    pub unsafe fn read_i32(p: *const AParcel) -> Result<i32, BinderStatusT> {
        let mut v = 0i32;
        let rc = AParcel_readInt32(p, &mut v);
        if rc == STATUS_OK { Ok(v) } else { Err(rc) }
    }

    #[inline]
    pub unsafe fn write_i32(p: *mut AParcel, v: i32) -> Result<(), BinderStatusT> {
        let rc = AParcel_writeInt32(p, v);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    #[inline]
    pub unsafe fn read_i64(p: *const AParcel) -> Result<i64, BinderStatusT> {
        let mut v = 0i64;
        let rc = AParcel_readInt64(p, &mut v);
        if rc == STATUS_OK { Ok(v) } else { Err(rc) }
    }

    #[inline]
    pub unsafe fn write_i64(p: *mut AParcel, v: i64) -> Result<(), BinderStatusT> {
        let rc = AParcel_writeInt64(p, v);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    #[inline]
    pub unsafe fn read_f32(p: *const AParcel) -> Result<f32, BinderStatusT> {
        let mut v = 0.0f32;
        let rc = AParcel_readFloat(p, &mut v);
        if rc == STATUS_OK { Ok(v) } else { Err(rc) }
    }

    #[inline]
    pub unsafe fn write_f32(p: *mut AParcel, v: f32) -> Result<(), BinderStatusT> {
        let rc = AParcel_writeFloat(p, v);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    #[inline]
    pub unsafe fn read_bool(p: *const AParcel) -> Result<bool, BinderStatusT> {
        let mut v = false;
        let rc = AParcel_readBool(p, &mut v);
        if rc == STATUS_OK { Ok(v) } else { Err(rc) }
    }

    #[inline]
    pub unsafe fn write_bool(p: *mut AParcel, v: bool) -> Result<(), BinderStatusT> {
        let rc = AParcel_writeBool(p, v);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    pub unsafe fn read_nullable_string(p: *const AParcel) -> Result<Option<String>, BinderStatusT> {
        let mut out: Option<Vec<u8>> = None;
        let rc = AParcel_readString(
            p,
            (&mut out as *mut Option<Vec<u8>>) as *mut c_void,
            rust_string_allocator,
        );
        if rc != STATUS_OK {
            return Err(rc);
        }
        Ok(out.map(trim_trailing_nul))
    }

    pub unsafe fn read_string(p: *const AParcel) -> Result<String, BinderStatusT> {
        Ok(read_nullable_string(p)?.unwrap_or_default())
    }

    pub unsafe fn write_string(p: *mut AParcel, s: &str) -> Result<(), BinderStatusT> {
        let rc = AParcel_writeString(p, s.as_ptr() as *const c_char, s.len() as i32);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    pub unsafe fn write_nullable_string(
        p: *mut AParcel,
        s: Option<&str>,
    ) -> Result<(), BinderStatusT> {
        let rc = match s {
            Some(val) => AParcel_writeString(p, val.as_ptr() as *const c_char, val.len() as i32),
            None => AParcel_writeString(p, ptr::null(), -1),
        };
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    pub unsafe fn read_string_vec(p: *const AParcel) -> Result<Vec<String>, BinderStatusT> {
        let mut out: Option<Vec<Option<Vec<u8>>>> = None;
        let rc = AParcel_readStringArray(
            p,
            (&mut out as *mut Option<Vec<Option<Vec<u8>>>>) as *mut c_void,
            rust_string_array_allocator,
            rust_string_array_element_allocator,
        );
        if rc != STATUS_OK {
            return Err(rc);
        }
        let items = out
            .unwrap_or_default()
            .into_iter()
            .map(|opt| opt.map(trim_trailing_nul).unwrap_or_default())
            .collect();
        Ok(items)
    }

    pub unsafe fn write_string_vec(p: *mut AParcel, items: &[String]) -> Result<(), BinderStatusT> {
        let slice_ref: &[String] = items;
        let rc = AParcel_writeStringArray(
            p,
            (&slice_ref as *const &[String]) as *const c_void,
            items.len() as i32,
            rust_string_array_element_getter,
        );
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    pub unsafe fn read_byte_vec(p: *const AParcel) -> Result<Vec<u8>, BinderStatusT> {
        let mut out: Option<Vec<u8>> = None;
        let rc = AParcel_readByteArray(
            p,
            (&mut out as *mut Option<Vec<u8>>) as *mut c_void,
            rust_byte_array_allocator,
        );
        if rc != STATUS_OK {
            return Err(rc);
        }
        Ok(out.unwrap_or_default())
    }

    pub unsafe fn write_byte_vec(p: *mut AParcel, bytes: &[u8]) -> Result<(), BinderStatusT> {
        let rc = AParcel_writeByteArray(p, bytes.as_ptr() as *const i8, bytes.len() as i32);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    pub unsafe fn read_i32_vec(p: *const AParcel) -> Result<Vec<i32>, BinderStatusT> {
        let mut out: Option<Vec<i32>> = None;
        let rc = AParcel_readInt32Array(
            p,
            (&mut out as *mut Option<Vec<i32>>) as *mut c_void,
            rust_int32_array_allocator,
        );
        if rc != STATUS_OK {
            return Err(rc);
        }
        Ok(out.unwrap_or_default())
    }

    pub unsafe fn write_i32_vec(p: *mut AParcel, items: &[i32]) -> Result<(), BinderStatusT> {
        let rc = AParcel_writeInt32Array(p, items.as_ptr(), items.len() as i32);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    pub unsafe fn read_bool_vec(p: *const AParcel) -> Result<Vec<bool>, BinderStatusT> {
        let mut out: Option<Vec<bool>> = None;
        let rc = AParcel_readBoolArray(
            p,
            (&mut out as *mut Option<Vec<bool>>) as *mut c_void,
            rust_bool_array_allocator,
            rust_bool_array_setter,
        );
        if rc != STATUS_OK {
            return Err(rc);
        }
        Ok(out.unwrap_or_default())
    }

    pub unsafe fn write_bool_vec(p: *mut AParcel, items: &[bool]) -> Result<(), BinderStatusT> {
        let slice_ref: &[bool] = items;
        let rc = AParcel_writeBoolArray(
            p,
            (&slice_ref as *const &[bool]) as *const c_void,
            items.len() as i32,
            rust_bool_array_getter,
        );
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    pub unsafe fn read_nullable_binder(p: *const AParcel) -> Result<Option<BinderRef>, BinderStatusT> {
        let mut ptr_out: *mut AIBinder = ptr::null_mut();
        let rc = AParcel_readStrongBinder(p, &mut ptr_out);
        if rc != STATUS_OK {
            return Err(rc);
        }
        Ok(BinderRef::from_owned(ptr_out))
    }

    pub unsafe fn read_binder(p: *const AParcel) -> Result<BinderRef, BinderStatusT> {
        let mut ptr_out: *mut AIBinder = ptr::null_mut();
        let rc = AParcel_readStrongBinder(p, &mut ptr_out);
        if rc != STATUS_OK {
            return Err(rc);
        }
        BinderRef::from_owned(ptr_out).ok_or(STATUS_UNEXPECTED_NULL)
    }

    pub unsafe fn write_pfd(p: *mut AParcel, fd: c_int) -> Result<(), BinderStatusT> {
        let rc = AParcel_writeParcelFileDescriptor(p, fd);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }

    pub unsafe fn read_pfd(p: *const AParcel) -> Result<c_int, BinderStatusT> {
        let mut fd: c_int = -1;
        let rc = AParcel_readParcelFileDescriptor(p, &mut fd);
        if rc == STATUS_OK { Ok(fd) } else { Err(rc) }
    }

    /// Writes a bare AIDL `FileDescriptor` (Java `Parcel.readRawFileDescriptor` wire format).
    pub unsafe fn write_raw_fd(p: *mut AParcel, fd: c_int) -> Result<(), BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            let rc = vold_shim_parcel_write_raw_fd(p, fd);
            if rc == STATUS_OK { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (p, fd);
            Err(STATUS_INVALID_OPERATION)
        }
    }

    /// Reads a bare AIDL `FileDescriptor` (Java `Parcel.writeFileDescriptor` wire format).
    pub unsafe fn read_raw_fd(p: *const AParcel) -> Result<c_int, BinderStatusT> {
        #[cfg(target_os = "android")]
        {
            let mut fd: c_int = -1;
            let rc = vold_shim_parcel_read_raw_fd(p, &mut fd);
            if rc == STATUS_OK { Ok(fd) } else { Err(rc) }
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = p;
            Err(STATUS_INVALID_OPERATION)
        }
    }
}

/// Simple key-value extras map serialized as Android `PersistableBundle` for `IVoldTaskListener`.
#[derive(Debug, Default, Clone)]
pub struct TaskExtras {
    pub ints: Vec<(String, i32)>,
    pub longs: Vec<(String, i64)>,
    pub strings: Vec<(String, String)>,
}

impl TaskExtras {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put_int(&mut self, key: impl Into<String>, value: i32) -> &mut Self {
        self.ints.push((key.into(), value));
        self
    }

    pub fn put_long(&mut self, key: impl Into<String>, value: i64) -> &mut Self {
        self.longs.push((key.into(), value));
        self
    }

    pub fn put_string(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.strings.push((key.into(), value.into()));
        self
    }

    /// Serializes this `TaskExtras` as a non-null `PersistableBundle` into `out_parcel`.
    #[cfg(target_os = "android")]
    pub unsafe fn write_to_parcel(&self, out_parcel: *mut AParcel) -> Result<(), BinderStatusT> {
        let bundle = APersistableBundle_new();
        if bundle.is_null() {
            return Err(STATUS_NO_MEMORY);
        }
        for (k, v) in &self.ints {
            if let Ok(ck) = CString::new(k.as_str()) {
                APersistableBundle_putInt(bundle, ck.as_ptr(), *v);
            }
        }
        for (k, v) in &self.longs {
            if let Ok(ck) = CString::new(k.as_str()) {
                APersistableBundle_putLong(bundle, ck.as_ptr(), *v);
            }
        }
        for (k, v) in &self.strings {
            if let (Ok(ck), Ok(cv)) = (CString::new(k.as_str()), CString::new(v.as_str())) {
                APersistableBundle_putString(bundle, ck.as_ptr(), cv.as_ptr());
            }
        }
        // AIDL parcelable non-null marker + PersistableBundle body
        let mut rc = AParcel_writeInt32(out_parcel, 1);
        if rc == STATUS_OK {
            rc = APersistableBundle_writeToParcel(bundle, out_parcel);
        }
        APersistableBundle_delete(bundle);
        if rc == STATUS_OK { Ok(()) } else { Err(rc) }
    }
}

/// Ensures no unused import warnings on non-Android host builds.
#[allow(unused_imports)]
const _: () = {
    let _ = ptr::null::<c_char>();
    let _ = slice::from_ref::<u8>;
    let _ = CStr::from_bytes_with_nul;
    let _ = CString::new::<&str>;
    let _ = c_uint::MAX;
    let _ = c_int::MAX;
};
