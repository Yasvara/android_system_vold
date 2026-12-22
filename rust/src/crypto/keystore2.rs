// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `libbinder_ndk.so` FFI client for Android 17 Keystore2
//! (`IKeystoreService`, `IKeystoreSecurityLevel`, `IKeystoreOperation`,
//! `IKeystoreMaintenance`), mirroring `system/vold/Keystore.cpp/.h`.
//!
//! Invariants preserved:
//! - `VOLD_NAMESPACE = 100` (`system/sepolicy/private/keystore2_key_contexts`)
//! - `SecurityLevel::TRUSTED_ENVIRONMENT = 1` (NEVER StrongBox)
//! - `Domain::BLOB = 3` (with `nspace = VOLD_NAMESPACE`) and `Domain::SELINUX = 2`
//! - `UPDATE_INPUT_MAX_SIZE = 32 * 1024` (32 KiB) chunked updates with zeroization
//! - `exportKey` (`convertStorageKeyToEphemeral`) intentionally ignores `upgradedBlob`
//!   for `TAG_STORAGE_KEY` hardware-wrapped inline encryption keys (SM8735 UFS ICE)
//! - `KeystoreOperation` aborts on `Drop` if not finished

use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::sync::OnceLock;

use super::{zeroize_bytes, CryptoError, CryptoResult, KeyBuffer};

// ============================================================================
// Keystore2 / KeyMint Constants
// ============================================================================

/// AES-256 key size in bytes (`Keystore.h`).
pub const AES_KEY_BYTES: usize = 32;

/// Sync with `system/sepolicy/private/keystore2_key_contexts`.
pub const VOLD_NAMESPACE: i64 = 100;

/// Sync with `IKeystoreOperation.aidl` (`update()` max chunk size = 32 KiB).
pub const UPDATE_INPUT_MAX_SIZE: usize = 32 * 1024;

/// Service names (`Keystore.cpp` / `keystore2_main.rs`).
pub const KEYSTORE2_SERVICE_NAME: &str = "android.system.keystore2.IKeystoreService/default";
pub const MAINTENANCE_SERVICE_NAME: &str = "android.security.maintenance";

/// AIDL Interface descriptors.
const DESC_KEYSTORE_SERVICE: &str = "android.system.keystore2.IKeystoreService";
const DESC_KEYSTORE_SECURITY_LEVEL: &str = "android.system.keystore2.IKeystoreSecurityLevel";
const DESC_KEYSTORE_OPERATION: &str = "android.system.keystore2.IKeystoreOperation";
const DESC_KEYSTORE_MAINTENANCE: &str = "android.security.maintenance.IKeystoreMaintenance";

// Binder transaction codes (`FIRST_CALL_TRANSACTION = 1`).
const FIRST_CALL_TRANSACTION: u32 = 1;
const FLAG_CLEAR_BUF: u32 = 0x20;

// IKeystoreService transactions
const TX_KS_GET_SECURITY_LEVEL: u32 = FIRST_CALL_TRANSACTION + 0;
const TX_KS_DELETE_KEY: u32 = FIRST_CALL_TRANSACTION + 4;

// IKeystoreSecurityLevel transactions
const TX_SL_CREATE_OPERATION: u32 = FIRST_CALL_TRANSACTION + 0;
const TX_SL_GENERATE_KEY: u32 = FIRST_CALL_TRANSACTION + 1;
const TX_SL_CONVERT_STORAGE_KEY_TO_EPHEMERAL: u32 = FIRST_CALL_TRANSACTION + 4;
const TX_SL_DELETE_KEY: u32 = FIRST_CALL_TRANSACTION + 5;

// IKeystoreOperation transactions
const TX_OP_UPDATE_AAD: u32 = FIRST_CALL_TRANSACTION + 0;
const TX_OP_UPDATE: u32 = FIRST_CALL_TRANSACTION + 1;
const TX_OP_FINISH: u32 = FIRST_CALL_TRANSACTION + 2;
const TX_OP_ABORT: u32 = FIRST_CALL_TRANSACTION + 3;

// IKeystoreMaintenance transactions
const TX_MAINT_EARLY_BOOT_ENDED: u32 = FIRST_CALL_TRANSACTION + 5;
const TX_MAINT_DELETE_ALL_KEYS: u32 = FIRST_CALL_TRANSACTION + 7;

// Binder status / exception constants
const STATUS_OK: i32 = 0;
const EX_NONE: i32 = 0;
const EX_SERVICE_SPECIFIC: i32 = -8;

// ============================================================================
// Keystore2 Domain & KeyMint Enums / Tags
// ============================================================================

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    App = 0,
    Grant = 1,
    Selinux = 2,
    Blob = 3,
    KeyId = 4,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecurityLevel {
    Software = 0,
    TrustedEnvironment = 1,
    StrongBox = 2,
    Keystore = 100,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    Aes = 32,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMode {
    Ecb = 1,
    Cbc = 2,
    Ctr = 3,
    Gcm = 32,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaddingMode {
    None = 1,
    Pkcs7 = 64,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyPurpose {
    Encrypt = 0,
    Decrypt = 1,
    Sign = 2,
    Verify = 3,
    WrapKey = 5,
    AgreeKey = 6,
}

// KeyMint TagType shifts (`TagType.aidl`)
const TAG_TYPE_ENUM: i32 = 1 << 28;
const TAG_TYPE_ENUM_REP: i32 = 2 << 28;
const TAG_TYPE_UINT: i32 = 3 << 28;
const TAG_TYPE_BOOL: i32 = 7 << 28;
const TAG_TYPE_BYTES: i32 = 9 << 28;

// KeyMint Tags (`Tag.aidl`)
pub const TAG_PURPOSE: i32 = TAG_TYPE_ENUM_REP | 1;
pub const TAG_ALGORITHM: i32 = TAG_TYPE_ENUM | 2;
pub const TAG_KEY_SIZE: i32 = TAG_TYPE_UINT | 3;
pub const TAG_BLOCK_MODE: i32 = TAG_TYPE_ENUM_REP | 4;
pub const TAG_PADDING: i32 = TAG_TYPE_ENUM_REP | 6;
pub const TAG_MIN_MAC_LENGTH: i32 = TAG_TYPE_UINT | 8;
pub const TAG_ROLLBACK_RESISTANCE: i32 = TAG_TYPE_BOOL | 303;
pub const TAG_NO_AUTH_REQUIRED: i32 = TAG_TYPE_BOOL | 503;
pub const TAG_APPLICATION_ID: i32 = TAG_TYPE_BYTES | 601;
pub const TAG_STORAGE_KEY: i32 = TAG_TYPE_BOOL | 722;
pub const TAG_NONCE: i32 = TAG_TYPE_BYTES | 1001;
pub const TAG_MAC_LENGTH: i32 = TAG_TYPE_UINT | 1003;

// KeyParameterValue AIDL union discriminants (`KeyParameterValue.aidl`)
const KPV_INVALID: i32 = 0;
const KPV_ALGORITHM: i32 = 1;
const KPV_BLOCK_MODE: i32 = 2;
const KPV_PADDING_MODE: i32 = 3;
const KPV_KEY_PURPOSE: i32 = 7;
const KPV_BOOL_VALUE: i32 = 10;
const KPV_INTEGER: i32 = 11;
const KPV_LONG_INTEGER: i32 = 12;
const KPV_DATE_TIME: i32 = 13;
const KPV_BLOB: i32 = 14;

/// Rust representation of `android.hardware.security.keymint.KeyParameterValue`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyParameterValue {
    Invalid(i32),
    Algorithm(i32),
    BlockMode(i32),
    PaddingMode(i32),
    KeyPurpose(i32),
    BoolValue(bool),
    Integer(i32),
    LongInteger(i64),
    DateTime(i64),
    Blob(Vec<u8>),
    /// Preserves any unrecognized enum variant discriminant + raw i32 value.
    RawEnum { tag_index: i32, value: i32 },
}

/// Rust representation of `android.hardware.security.keymint.KeyParameter`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyParameter {
    pub tag: i32,
    pub value: KeyParameterValue,
}

/// Builder mirroring `km::AuthorizationSetBuilder`.
#[derive(Debug, Clone, Default)]
pub struct AuthorizationSet {
    pub params: Vec<KeyParameter>,
}

impl AuthorizationSet {
    pub fn new() -> Self {
        Self { params: Vec::new() }
    }

    pub fn aes_encryption_key(mut self, key_size_bits: i32) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_ALGORITHM,
            value: KeyParameterValue::Algorithm(Algorithm::Aes as i32),
        });
        self.params.push(KeyParameter {
            tag: TAG_KEY_SIZE,
            value: KeyParameterValue::Integer(key_size_bits),
        });
        self.params.push(KeyParameter {
            tag: TAG_PURPOSE,
            value: KeyParameterValue::KeyPurpose(KeyPurpose::Encrypt as i32),
        });
        self.params.push(KeyParameter {
            tag: TAG_PURPOSE,
            value: KeyParameterValue::KeyPurpose(KeyPurpose::Decrypt as i32),
        });
        self
    }

    pub fn gcm_mode_min_mac_len(mut self, min_mac_bits: i32) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_BLOCK_MODE,
            value: KeyParameterValue::BlockMode(BlockMode::Gcm as i32),
        });
        self.params.push(KeyParameter {
            tag: TAG_PADDING,
            value: KeyParameterValue::PaddingMode(PaddingMode::None as i32),
        });
        self.params.push(KeyParameter {
            tag: TAG_MIN_MAC_LENGTH,
            value: KeyParameterValue::Integer(min_mac_bits),
        });
        self
    }

    pub fn gcm_mode_mac_len(mut self, mac_bits: i32) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_BLOCK_MODE,
            value: KeyParameterValue::BlockMode(BlockMode::Gcm as i32),
        });
        self.params.push(KeyParameter {
            tag: TAG_PADDING,
            value: KeyParameterValue::PaddingMode(PaddingMode::None as i32),
        });
        self.params.push(KeyParameter {
            tag: TAG_MAC_LENGTH,
            value: KeyParameterValue::Integer(mac_bits),
        });
        self
    }

    pub fn application_id(mut self, app_id: &[u8]) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_APPLICATION_ID,
            value: KeyParameterValue::Blob(app_id.to_vec()),
        });
        self
    }

    pub fn no_auth_required(mut self) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_NO_AUTH_REQUIRED,
            value: KeyParameterValue::BoolValue(true),
        });
        self
    }

    pub fn rollback_resistance(mut self) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_ROLLBACK_RESISTANCE,
            value: KeyParameterValue::BoolValue(true),
        });
        self
    }

    pub fn storage_key(mut self) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_STORAGE_KEY,
            value: KeyParameterValue::BoolValue(true),
        });
        self
    }

    pub fn purpose(mut self, p: KeyPurpose) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_PURPOSE,
            value: KeyParameterValue::KeyPurpose(p as i32),
        });
        self
    }

    pub fn nonce(mut self, nonce: &[u8]) -> Self {
        self.params.push(KeyParameter {
            tag: TAG_NONCE,
            value: KeyParameterValue::Blob(nonce.to_vec()),
        });
        self
    }

    pub fn extend_from(&mut self, other: &AuthorizationSet) {
        self.params.extend(other.params.iter().cloned());
    }

    pub fn get_blob_tag(&self, tag: i32) -> Option<&[u8]> {
        for p in &self.params {
            if p.tag == tag {
                if let KeyParameterValue::Blob(ref b) = p.value {
                    return Some(b.as_slice());
                }
            }
        }
        None
    }
}

/// Rust representation of `android.system.keystore2.KeyDescriptor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyDescriptor {
    pub domain: Domain,
    pub nspace: i64,
    pub alias: Option<String>,
    pub blob: Option<Vec<u8>>,
}

impl KeyDescriptor {
    /// Creates a `Domain::BLOB` descriptor in `VOLD_NAMESPACE` (100).
    pub fn vold_blob(blob: Option<Vec<u8>>) -> Self {
        Self {
            domain: Domain::Blob,
            nspace: VOLD_NAMESPACE,
            alias: None,
            blob,
        }
    }

    /// Creates a `Domain::SELINUX` descriptor in `VOLD_NAMESPACE` (100).
    pub fn vold_selinux(alias: impl Into<String>) -> Self {
        Self {
            domain: Domain::Selinux,
            nspace: VOLD_NAMESPACE,
            alias: Some(alias.into()),
            blob: None,
        }
    }
}

// ============================================================================
// libbinder_ndk.so Raw FFI (Android Target Only)
// ============================================================================

use crate::service::{AIBinder, AIBinderClass as AIBinder_Class, AParcel, AStatus};

#[cfg(target_os = "android")]
mod binder_ffi {
    use super::*;

    type OnCreate = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type OnDestroy = unsafe extern "C" fn(*mut c_void);
    type OnTransact = unsafe extern "C" fn(*mut AIBinder, u32, *const AParcel, *mut AParcel) -> i32;
    type ByteArrayAllocator = unsafe extern "C" fn(*mut c_void, i32, *mut *mut i8) -> bool;
    type StringAllocator = unsafe extern "C" fn(*mut c_void, i32, *mut *mut c_char) -> bool;

    extern "C" {
        pub fn AServiceManager_waitForService(instance: *const c_char) -> *mut AIBinder;
        pub fn AIBinder_Class_define(
            interface_descriptor: *const c_char,
            on_create: OnCreate,
            on_destroy: OnDestroy,
            on_transact: OnTransact,
        ) -> *mut AIBinder_Class;
        pub fn AIBinder_Class_disableInterfaceTokenHeader(clazz: *mut AIBinder_Class);
        pub fn AIBinder_associateClass(binder: *mut AIBinder, clazz: *const AIBinder_Class)
            -> bool;
        pub fn AIBinder_incStrong(binder: *mut AIBinder);
        pub fn AIBinder_decStrong(binder: *mut AIBinder);
        pub fn AIBinder_prepareTransaction(binder: *mut AIBinder, in_parcel: *mut *mut AParcel)
            -> i32;
        pub fn AIBinder_transact(
            binder: *mut AIBinder,
            code: u32,
            in_parcel: *mut *mut AParcel,
            out_parcel: *mut *mut AParcel,
            flags: u32,
        ) -> i32;

        pub fn AParcel_delete(parcel: *mut AParcel);
        pub fn AParcel_getDataPosition(parcel: *const AParcel) -> i32;
        pub fn AParcel_setDataPosition(parcel: *const AParcel, position: i32) -> i32;

        pub fn AParcel_writeInt32(parcel: *mut AParcel, value: i32) -> i32;
        pub fn AParcel_readInt32(parcel: *const AParcel, value: *mut i32) -> i32;
        pub fn AParcel_writeInt64(parcel: *mut AParcel, value: i64) -> i32;
        pub fn AParcel_readInt64(parcel: *const AParcel, value: *mut i64) -> i32;
        pub fn AParcel_writeBool(parcel: *mut AParcel, value: bool) -> i32;
        pub fn AParcel_readBool(parcel: *const AParcel, value: *mut bool) -> i32;
        pub fn AParcel_writeString(
            parcel: *mut AParcel,
            string: *const c_char,
            length: i32,
        ) -> i32;
        pub fn AParcel_readString(
            parcel: *const AParcel,
            string_data: *mut c_void,
            allocator: StringAllocator,
        ) -> i32;
        pub fn AParcel_writeByteArray(
            parcel: *mut AParcel,
            array_data: *const i8,
            length: i32,
        ) -> i32;
        pub fn AParcel_readByteArray(
            parcel: *const AParcel,
            array_data: *mut c_void,
            allocator: ByteArrayAllocator,
        ) -> i32;
        pub fn AParcel_readStrongBinder(
            parcel: *const AParcel,
            binder: *mut *mut AIBinder,
        ) -> i32;
        pub fn AParcel_readStatusHeader(
            parcel: *const AParcel,
            status_out: *mut *mut AStatus,
        ) -> i32;

        pub fn AStatus_isOk(status: *const AStatus) -> bool;
        pub fn AStatus_getExceptionCode(status: *const AStatus) -> i32;
        pub fn AStatus_getServiceSpecificError(status: *const AStatus) -> i32;
        pub fn AStatus_getStatus(status: *const AStatus) -> i32;
        pub fn AStatus_delete(status: *mut AStatus);
    }

    extern "C" fn stub_on_create(_args: *mut c_void) -> *mut c_void {
        ptr::null_mut()
    }
    extern "C" fn stub_on_destroy(_data: *mut c_void) {}
    extern "C" fn stub_on_transact(
        _binder: *mut AIBinder,
        _code: u32,
        _in_p: *const AParcel,
        _out_p: *mut AParcel,
    ) -> i32 {
        -38 // STATUS_UNKNOWN_TRANSACTION
    }

    #[derive(Clone, Copy)]
    struct ClassPtr(*mut AIBinder_Class);
    unsafe impl Send for ClassPtr {}
    unsafe impl Sync for ClassPtr {}

    fn define_proxy_class(desc: &str) -> *mut AIBinder_Class {
        let Ok(cstr) = CString::new(desc) else {
            return ptr::null_mut();
        };
        unsafe {
            AIBinder_Class_define(
                cstr.as_ptr(),
                stub_on_create,
                stub_on_destroy,
                stub_on_transact,
            )
        }
    }

    pub fn ks_service_class() -> *mut AIBinder_Class {
        static CLS: OnceLock<ClassPtr> = OnceLock::new();
        CLS.get_or_init(|| ClassPtr(define_proxy_class(DESC_KEYSTORE_SERVICE)))
            .0
    }

    pub fn ks_security_level_class() -> *mut AIBinder_Class {
        static CLS: OnceLock<ClassPtr> = OnceLock::new();
        CLS.get_or_init(|| ClassPtr(define_proxy_class(DESC_KEYSTORE_SECURITY_LEVEL)))
            .0
    }

    pub fn ks_operation_class() -> *mut AIBinder_Class {
        static CLS: OnceLock<ClassPtr> = OnceLock::new();
        CLS.get_or_init(|| ClassPtr(define_proxy_class(DESC_KEYSTORE_OPERATION)))
            .0
    }

    pub fn ks_maintenance_class() -> *mut AIBinder_Class {
        static CLS: OnceLock<ClassPtr> = OnceLock::new();
        CLS.get_or_init(|| ClassPtr(define_proxy_class(DESC_KEYSTORE_MAINTENANCE)))
            .0
    }

    // Parcel allocator callbacks
    extern "C" fn byte_vec_allocator(
        data: *mut c_void,
        length: i32,
        out_buf: *mut *mut i8,
    ) -> bool {
        if data.is_null() {
            return false;
        }
        let opt = unsafe { &mut *(data as *mut Option<Vec<u8>>) };
        if length < 0 {
            *opt = None;
            return true;
        }
        let mut v = vec![0u8; length as usize];
        let p = v.as_mut_ptr() as *mut i8;
        *opt = Some(v);
        if !out_buf.is_null() {
            unsafe {
                *out_buf = p;
            }
        }
        true
    }

    extern "C" fn string_allocator(
        data: *mut c_void,
        length: i32,
        out_buf: *mut *mut c_char,
    ) -> bool {
        if data.is_null() {
            return false;
        }
        let opt = unsafe { &mut *(data as *mut Option<Vec<u8>>) };
        if length < 0 {
            *opt = None;
            return true;
        }
        let mut v = vec![0u8; length as usize];
        let p = v.as_mut_ptr() as *mut c_char;
        *opt = Some(v);
        if !out_buf.is_null() {
            unsafe {
                *out_buf = p;
            }
        }
        true
    }

    pub struct OwnedParcel(*mut AParcel);
    impl OwnedParcel {
        #[inline]
        pub fn raw(&self) -> *mut AParcel {
            self.0
        }
    }
    impl Drop for OwnedParcel {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { AParcel_delete(self.0) };
            }
        }
    }

    fn check_status(rc: i32, ctx: &str) -> CryptoResult<()> {
        if rc == STATUS_OK {
            Ok(())
        } else {
            Err(CryptoError::keystore(rc, ctx))
        }
    }

    pub unsafe fn read_status_header(p: *const AParcel, func_name: &str) -> CryptoResult<()> {
        let mut st: *mut AStatus = ptr::null_mut();
        check_status(AParcel_readStatusHeader(p, &mut st), "readStatusHeader")?;
        if st.is_null() {
            return Err(CryptoError::keystore(-1, "null AStatus"));
        }
        let ok = AStatus_isOk(st);
        let exc = AStatus_getExceptionCode(st);
        let svc = AStatus_getServiceSpecificError(st);
        let raw_st = AStatus_getStatus(st);
        AStatus_delete(st);
        if ok {
            Ok(())
        } else if exc == EX_SERVICE_SPECIFIC {
            Err(CryptoError::keystore(
                svc,
                format!("keystore2 {} service-specific error {}", func_name, svc),
            ))
        } else {
            Err(CryptoError::keystore(
                if exc != EX_NONE { exc } else { raw_st },
                format!(
                    "keystore2 {} binder exception={} status={}",
                    func_name, exc, raw_st
                ),
            ))
        }
    }

    pub unsafe fn write_opt_bytes(p: *mut AParcel, bytes: Option<&[u8]>) -> CryptoResult<()> {
        match bytes {
            None => check_status(AParcel_writeByteArray(p, ptr::null(), -1), "writeNullBytes"),
            Some(b) => {
                let len = i32::try_from(b.len())
                    .map_err(|_| CryptoError::invalid("byte array exceeds i32::MAX"))?;
                check_status(
                    AParcel_writeByteArray(p, b.as_ptr() as *const i8, len),
                    "writeBytes",
                )
            }
        }
    }

    pub unsafe fn read_opt_bytes(p: *const AParcel) -> CryptoResult<Option<Vec<u8>>> {
        let mut out: Option<Vec<u8>> = None;
        check_status(
            AParcel_readByteArray(p, &mut out as *mut _ as *mut c_void, byte_vec_allocator),
            "readBytes",
        )?;
        Ok(out)
    }

    pub unsafe fn write_opt_string(p: *mut AParcel, s: Option<&str>) -> CryptoResult<()> {
        match s {
            None => check_status(AParcel_writeString(p, ptr::null(), -1), "writeNullString"),
            Some(val) => {
                let len = i32::try_from(val.len())
                    .map_err(|_| CryptoError::invalid("string exceeds i32::MAX"))?;
                check_status(
                    AParcel_writeString(p, val.as_ptr() as *const c_char, len),
                    "writeString",
                )
            }
        }
    }

    pub unsafe fn read_opt_string(p: *const AParcel) -> CryptoResult<Option<String>> {
        let mut raw: Option<Vec<u8>> = None;
        check_status(
            AParcel_readString(p, &mut raw as *mut _ as *mut c_void, string_allocator),
            "readString",
        )?;
        match raw {
            None => Ok(None),
            Some(mut bytes) => {
                if bytes.last() == Some(&0) {
                    bytes.pop();
                }
                Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
            }
        }
    }

    /// Writes a non-null structured AIDL parcelable with size prefix.
    pub unsafe fn write_parcelable<F>(p: *mut AParcel, writer: F) -> CryptoResult<()>
    where
        F: FnOnce(*mut AParcel) -> CryptoResult<()>,
    {
        check_status(AParcel_writeInt32(p, 1), "writeParcelablePresent")?;
        let start = AParcel_getDataPosition(p);
        check_status(AParcel_writeInt32(p, 0), "writeParcelableSizePlaceholder")?;
        writer(p)?;
        let end = AParcel_getDataPosition(p);
        check_status(AParcel_setDataPosition(p, start), "seekParcelableStart")?;
        check_status(AParcel_writeInt32(p, end - start), "writeParcelableSize")?;
        check_status(AParcel_setDataPosition(p, end), "seekParcelableEnd")?;
        Ok(())
    }

    /// Reads a nullable structured AIDL parcelable, advancing cleanly to `start + size`.
    pub unsafe fn read_parcelable<T, F>(p: *const AParcel, reader: F) -> CryptoResult<Option<T>>
    where
        F: FnOnce(*const AParcel, i32) -> CryptoResult<T>,
    {
        let mut present: i32 = 0;
        check_status(AParcel_readInt32(p, &mut present), "readParcelablePresent")?;
        if present == 0 {
            return Ok(None);
        }
        let start = AParcel_getDataPosition(p);
        let mut size: i32 = 0;
        check_status(AParcel_readInt32(p, &mut size), "readParcelableSize")?;
        if size < 4 {
            return Err(CryptoError::keystore(-22, "invalid parcelable size"));
        }
        let end = start
            .checked_add(size)
            .ok_or_else(|| CryptoError::keystore(-22, "parcelable size overflow"))?;
        let val = reader(p, end)?;
        check_status(AParcel_setDataPosition(p, end), "seekParcelableEnd")?;
        Ok(Some(val))
    }

    pub unsafe fn write_key_descriptor(
        p: *mut AParcel,
        desc: Option<&KeyDescriptor>,
    ) -> CryptoResult<()> {
        match desc {
            None => check_status(AParcel_writeInt32(p, 0), "writeNullKeyDescriptor"),
            Some(kd) => write_parcelable(p, |p| {
                check_status(AParcel_writeInt32(p, kd.domain as i32), "kd.domain")?;
                check_status(AParcel_writeInt64(p, kd.nspace), "kd.nspace")?;
                write_opt_string(p, kd.alias.as_deref())?;
                write_opt_bytes(p, kd.blob.as_deref())?;
                Ok(())
            }),
        }
    }

    pub unsafe fn read_key_descriptor(p: *const AParcel) -> CryptoResult<Option<KeyDescriptor>> {
        read_parcelable(p, |p, end| {
            let mut domain_raw: i32 = 0;
            let mut nspace: i64 = 0;
            let mut alias = None;
            let mut blob = None;
            if AParcel_getDataPosition(p) < end {
                check_status(AParcel_readInt32(p, &mut domain_raw), "kd.domain")?;
            }
            if AParcel_getDataPosition(p) < end {
                check_status(AParcel_readInt64(p, &mut nspace), "kd.nspace")?;
            }
            if AParcel_getDataPosition(p) < end {
                alias = read_opt_string(p)?;
            }
            if AParcel_getDataPosition(p) < end {
                blob = read_opt_bytes(p)?;
            }
            let domain = match domain_raw {
                0 => Domain::App,
                1 => Domain::Grant,
                2 => Domain::Selinux,
                3 => Domain::Blob,
                4 => Domain::KeyId,
                _ => Domain::App,
            };
            Ok(KeyDescriptor {
                domain,
                nspace,
                alias,
                blob,
            })
        })
    }

    pub unsafe fn write_key_parameter(p: *mut AParcel, kp: &KeyParameter) -> CryptoResult<()> {
        write_parcelable(p, |p| {
            check_status(AParcel_writeInt32(p, kp.tag), "kp.tag")?;
            match &kp.value {
                KeyParameterValue::Invalid(v) => {
                    check_status(AParcel_writeInt32(p, KPV_INVALID), "kpv.tag")?;
                    check_status(AParcel_writeInt32(p, *v), "kpv.invalid")?;
                }
                KeyParameterValue::Algorithm(v) => {
                    check_status(AParcel_writeInt32(p, KPV_ALGORITHM), "kpv.tag")?;
                    check_status(AParcel_writeInt32(p, *v), "kpv.algorithm")?;
                }
                KeyParameterValue::BlockMode(v) => {
                    check_status(AParcel_writeInt32(p, KPV_BLOCK_MODE), "kpv.tag")?;
                    check_status(AParcel_writeInt32(p, *v), "kpv.blockMode")?;
                }
                KeyParameterValue::PaddingMode(v) => {
                    check_status(AParcel_writeInt32(p, KPV_PADDING_MODE), "kpv.tag")?;
                    check_status(AParcel_writeInt32(p, *v), "kpv.paddingMode")?;
                }
                KeyParameterValue::KeyPurpose(v) => {
                    check_status(AParcel_writeInt32(p, KPV_KEY_PURPOSE), "kpv.tag")?;
                    check_status(AParcel_writeInt32(p, *v), "kpv.keyPurpose")?;
                }
                KeyParameterValue::BoolValue(v) => {
                    check_status(AParcel_writeInt32(p, KPV_BOOL_VALUE), "kpv.tag")?;
                    check_status(AParcel_writeBool(p, *v), "kpv.boolValue")?;
                }
                KeyParameterValue::Integer(v) => {
                    check_status(AParcel_writeInt32(p, KPV_INTEGER), "kpv.tag")?;
                    check_status(AParcel_writeInt32(p, *v), "kpv.integer")?;
                }
                KeyParameterValue::LongInteger(v) => {
                    check_status(AParcel_writeInt32(p, KPV_LONG_INTEGER), "kpv.tag")?;
                    check_status(AParcel_writeInt64(p, *v), "kpv.longInteger")?;
                }
                KeyParameterValue::DateTime(v) => {
                    check_status(AParcel_writeInt32(p, KPV_DATE_TIME), "kpv.tag")?;
                    check_status(AParcel_writeInt64(p, *v), "kpv.dateTime")?;
                }
                KeyParameterValue::Blob(bytes) => {
                    check_status(AParcel_writeInt32(p, KPV_BLOB), "kpv.tag")?;
                    write_opt_bytes(p, Some(bytes.as_slice()))?;
                }
                KeyParameterValue::RawEnum { tag_index, value } => {
                    check_status(AParcel_writeInt32(p, *tag_index), "kpv.tag")?;
                    check_status(AParcel_writeInt32(p, *value), "kpv.rawEnum")?;
                }
            }
            Ok(())
        })
    }

    pub unsafe fn read_key_parameter(p: *const AParcel) -> CryptoResult<Option<KeyParameter>> {
        read_parcelable(p, |p, end| {
            let mut tag: i32 = 0;
            let mut kpv_tag: i32 = 0;
            if AParcel_getDataPosition(p) < end {
                check_status(AParcel_readInt32(p, &mut tag), "kp.tag")?;
            }
            let value = if AParcel_getDataPosition(p) < end {
                check_status(AParcel_readInt32(p, &mut kpv_tag), "kpv.tag")?;
                match kpv_tag {
                    KPV_BOOL_VALUE => {
                        let mut b = false;
                        check_status(AParcel_readBool(p, &mut b), "kpv.boolValue")?;
                        KeyParameterValue::BoolValue(b)
                    }
                    KPV_LONG_INTEGER => {
                        let mut v = 0i64;
                        check_status(AParcel_readInt64(p, &mut v), "kpv.longInteger")?;
                        KeyParameterValue::LongInteger(v)
                    }
                    KPV_DATE_TIME => {
                        let mut v = 0i64;
                        check_status(AParcel_readInt64(p, &mut v), "kpv.dateTime")?;
                        KeyParameterValue::DateTime(v)
                    }
                    KPV_BLOB => {
                        let b = read_opt_bytes(p)?.unwrap_or_default();
                        KeyParameterValue::Blob(b)
                    }
                    other => {
                        let mut v = 0i32;
                        check_status(AParcel_readInt32(p, &mut v), "kpv.int32")?;
                        match other {
                            KPV_INVALID => KeyParameterValue::Invalid(v),
                            KPV_ALGORITHM => KeyParameterValue::Algorithm(v),
                            KPV_BLOCK_MODE => KeyParameterValue::BlockMode(v),
                            KPV_PADDING_MODE => KeyParameterValue::PaddingMode(v),
                            KPV_KEY_PURPOSE => KeyParameterValue::KeyPurpose(v),
                            KPV_INTEGER => KeyParameterValue::Integer(v),
                            _ => KeyParameterValue::RawEnum {
                                tag_index: other,
                                value: v,
                            },
                        }
                    }
                }
            } else {
                KeyParameterValue::Invalid(0)
            };
            Ok(KeyParameter { tag, value })
        })
    }

    pub unsafe fn write_key_parameters_array(
        p: *mut AParcel,
        params: &[KeyParameter],
    ) -> CryptoResult<()> {
        let len = i32::try_from(params.len())
            .map_err(|_| CryptoError::invalid("KeyParameter[] exceeds i32::MAX"))?;
        check_status(AParcel_writeInt32(p, len), "kp_array.len")?;
        for kp in params {
            write_key_parameter(p, kp)?;
        }
        Ok(())
    }

    pub unsafe fn read_key_parameters_parcelable(
        p: *const AParcel,
    ) -> CryptoResult<Option<AuthorizationSet>> {
        read_parcelable(p, |p, end| {
            let mut set = AuthorizationSet::new();
            if AParcel_getDataPosition(p) < end {
                let mut len: i32 = 0;
                check_status(AParcel_readInt32(p, &mut len), "KeyParameters.len")?;
                if len > 0 {
                    for _ in 0..len {
                        if let Some(kp) = read_key_parameter(p)? {
                            set.params.push(kp);
                        }
                    }
                }
            }
            Ok(set)
        })
    }

    pub unsafe fn transact(
        binder: *mut AIBinder,
        code: u32,
        flags: u32,
        func_name: &str,
        write_args: impl FnOnce(*mut AParcel) -> CryptoResult<()>,
    ) -> CryptoResult<OwnedParcel> {
        let mut in_p: *mut AParcel = ptr::null_mut();
        check_status(
            AIBinder_prepareTransaction(binder, &mut in_p),
            "prepareTransaction",
        )?;
        let in_guard = OwnedParcel(in_p);
        write_args(in_guard.raw())?;

        // Transfer ownership of in_p to AIBinder_transact (it deletes in_p).
        let mut raw_in = in_guard.0;
        std::mem::forget(in_guard);
        let mut out_p: *mut AParcel = ptr::null_mut();
        let rc = AIBinder_transact(binder, code, &mut raw_in, &mut out_p, flags);
        let out_guard = OwnedParcel(out_p);
        check_status(rc, func_name)?;
        if out_guard.raw().is_null() {
            return Err(CryptoError::keystore(-1, "null reply parcel"));
        }
        read_status_header(out_guard.raw(), func_name)?;
        Ok(out_guard)
    }
}

// ============================================================================
// KeystoreOperation (RAII Abort-on-Drop)
// ============================================================================

/// Active Keystore2 cryptographic operation (`IKeystoreOperation`).
/// Automatically invokes `abort()` on `Drop` if not finished or invalidated.
pub struct KeystoreOperation {
    #[cfg(target_os = "android")]
    op_binder: *mut AIBinder,
    #[cfg(not(target_os = "android"))]
    op_binder: *mut c_void,
    upgraded_blob: Option<Vec<u8>>,
}

unsafe impl Send for KeystoreOperation {}

impl KeystoreOperation {
    pub fn upgraded_blob(&self) -> Option<&[u8]> {
        self.upgraded_blob.as_deref()
    }

    /// Consumes all of `input` in `<= 32 KiB` chunks via `IKeystoreOperation::update()`,
    /// appending output bytes to `output` and securely zeroizing temporary chunk buffers.
    pub fn update_completely(&mut self, input: &[u8], output: &mut Vec<u8>) -> CryptoResult<()> {
        #[cfg(target_os = "android")]
        {
            if self.op_binder.is_null() {
                return Err(CryptoError::keystore(-1, "KeystoreOperation is invalid"));
            }
            let mut offset = 0usize;
            while offset < input.len() {
                let end = (offset + UPDATE_INPUT_MAX_SIZE).min(input.len());
                let mut chunk = input[offset..end].to_vec();
                offset = end;

                let res = unsafe {
                    binder_ffi::transact(
                        self.op_binder,
                        TX_OP_UPDATE,
                        FLAG_CLEAR_BUF,
                        "update",
                        |p| binder_ffi::write_opt_bytes(p, Some(&chunk)),
                    )
                };
                zeroize_bytes(&mut chunk);
                let reply = match res {
                    Ok(r) => r,
                    Err(e) => {
                        self.invalidate();
                        return Err(e);
                    }
                };
                if let Some(mut out_chunk) = unsafe { binder_ffi::read_opt_bytes(reply.raw())? } {
                    output.extend_from_slice(&out_chunk);
                    zeroize_bytes(&mut out_chunk);
                }
            }
            Ok(())
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (input, output);
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Binder unavailable on host",
            ))
        }
    }

    /// Calls `IKeystoreOperation::finish(null, null)` and returns final output bytes (e.g. GCM MAC).
    pub fn finish(&mut self) -> CryptoResult<Vec<u8>> {
        #[cfg(target_os = "android")]
        {
            if self.op_binder.is_null() {
                return Err(CryptoError::keystore(-1, "KeystoreOperation is invalid"));
            }
            let res = unsafe {
                binder_ffi::transact(
                    self.op_binder,
                    TX_OP_FINISH,
                    FLAG_CLEAR_BUF,
                    "finish",
                    |p| {
                        binder_ffi::write_opt_bytes(p, None)?;
                        binder_ffi::write_opt_bytes(p, None)?;
                        Ok(())
                    },
                )
            };
            // Operation is finalized regardless of outcome (except OPERATION_BUSY)
            self.invalidate();
            let reply = res?;
            let out = unsafe { binder_ffi::read_opt_bytes(reply.raw())? };
            Ok(out.unwrap_or_default())
        }
        #[cfg(not(target_os = "android"))]
        {
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Binder unavailable on host",
            ))
        }
    }

    fn invalidate(&mut self) {
        #[cfg(target_os = "android")]
        if !self.op_binder.is_null() {
            unsafe {
                binder_ffi::AIBinder_decStrong(self.op_binder);
            }
            self.op_binder = ptr::null_mut();
        }
    }
}

impl Drop for KeystoreOperation {
    fn drop(&mut self) {
        #[cfg(target_os = "android")]
        if !self.op_binder.is_null() {
            let _ = unsafe {
                binder_ffi::transact(
                    self.op_binder,
                    TX_OP_ABORT,
                    FLAG_CLEAR_BUF,
                    "abort",
                    |_p| Ok(()),
                )
            };
            unsafe {
                binder_ffi::AIBinder_decStrong(self.op_binder);
            }
            self.op_binder = ptr::null_mut();
        }
        if let Some(ref mut blob) = self.upgraded_blob {
            zeroize_bytes(blob);
        }
    }
}

// ============================================================================
// Keystore2 Client (`IKeystoreService` -> `IKeystoreSecurityLevel`)
// ============================================================================

/// Pure Rust Keystore2 client bound to `SecurityLevel::TRUSTED_ENVIRONMENT` (never StrongBox).
pub struct Keystore {
    #[cfg(target_os = "android")]
    security_level: *mut AIBinder,
    #[cfg(not(target_os = "android"))]
    security_level: *mut c_void,
}

unsafe impl Send for Keystore {}

impl Keystore {
    /// Connects to `android.system.keystore2.IKeystoreService/default` and acquires
    /// `IKeystoreSecurityLevel` for `SecurityLevel::TRUSTED_ENVIRONMENT` (never StrongBox).
    pub fn connect() -> CryptoResult<Self> {
        #[cfg(target_os = "android")]
        unsafe {
            let svc_name = CString::new(KEYSTORE2_SERVICE_NAME)
                .map_err(|_| CryptoError::invalid("invalid service name"))?;
            let ks_binder = binder_ffi::AServiceManager_waitForService(svc_name.as_ptr());
            if ks_binder.is_null() {
                return Err(CryptoError::keystore(
                    -1,
                    "vold unable to connect to keystore2",
                ));
            }
            binder_ffi::AIBinder_associateClass(ks_binder, binder_ffi::ks_service_class());

            let reply = binder_ffi::transact(
                ks_binder,
                TX_KS_GET_SECURITY_LEVEL,
                0,
                "getSecurityLevel",
                |p| {
                    let rc = binder_ffi::AParcel_writeInt32(
                        p,
                        SecurityLevel::TrustedEnvironment as i32,
                    );
                    if rc != STATUS_OK {
                        return Err(CryptoError::keystore(rc, "write securityLevel"));
                    }
                    Ok(())
                },
            );
            binder_ffi::AIBinder_decStrong(ks_binder);
            let reply = reply?;

            let mut sl_binder: *mut AIBinder = ptr::null_mut();
            let rc = binder_ffi::AParcel_readStrongBinder(reply.raw(), &mut sl_binder);
            if rc != STATUS_OK || sl_binder.is_null() {
                return Err(CryptoError::keystore(
                    rc,
                    "vold unable to get TRUSTED_ENVIRONMENT security level",
                ));
            }
            binder_ffi::AIBinder_associateClass(sl_binder, binder_ffi::ks_security_level_class());
            Ok(Self {
                security_level: sl_binder,
            })
        }
        #[cfg(not(target_os = "android"))]
        {
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Binder unavailable on host",
            ))
        }
    }

    /// Generates a `Domain::BLOB` key in `VOLD_NAMESPACE` (100) using `IKeystoreSecurityLevel::generateKey`.
    pub fn generate_key(&self, in_params: &AuthorizationSet) -> CryptoResult<KeyBuffer> {
        #[cfg(target_os = "android")]
        unsafe {
            let in_key = KeyDescriptor::vold_blob(None);
            let reply = binder_ffi::transact(
                self.security_level,
                TX_SL_GENERATE_KEY,
                FLAG_CLEAR_BUF,
                "generateKey",
                |p| {
                    binder_ffi::write_key_descriptor(p, Some(&in_key))?;
                    binder_ffi::write_key_descriptor(p, None)?; // attestationKey = null
                    binder_ffi::write_key_parameters_array(p, &in_params.params)?;
                    let rc = binder_ffi::AParcel_writeInt32(p, 0); // flags = 0
                    if rc != STATUS_OK {
                        return Err(CryptoError::keystore(rc, "write flags"));
                    }
                    binder_ffi::write_opt_bytes(p, Some(&[]))?; // entropy = {}
                    Ok(())
                },
            )?;

            // KeyMetadata { KeyDescriptor key; ... } — first field is KeyDescriptor `key`.
            let blob_opt = binder_ffi::read_parcelable(reply.raw(), |p, end| {
                if binder_ffi::AParcel_getDataPosition(p) < end {
                    let kd = binder_ffi::read_key_descriptor(p)?;
                    Ok(kd.and_then(|d| d.blob))
                } else {
                    Ok(None)
                }
            })?
            .flatten();

            match blob_opt {
                Some(blob) => Ok(KeyBuffer::from_vec(blob)),
                None => Err(CryptoError::keystore(
                    -1,
                    "keystore2 generated key blob was null",
                )),
            }
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = in_params;
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Binder unavailable on host",
            ))
        }
    }

    /// Converts a long-term `TAG_STORAGE_KEY` blob into a per-boot ephemeral wrapped key
    /// via `IKeystoreSecurityLevel::convertStorageKeyToEphemeral`.
    /// Intentionally ignores `upgradedBlob` (matching `Keystore.cpp::exportKey`).
    pub fn export_key(&self, ks_key: &KeyBuffer) -> CryptoResult<KeyBuffer> {
        #[cfg(target_os = "android")]
        unsafe {
            let mut storage_key = KeyDescriptor::vold_blob(Some(ks_key.as_slice().to_vec()));
            let res = binder_ffi::transact(
                self.security_level,
                TX_SL_CONVERT_STORAGE_KEY_TO_EPHEMERAL,
                FLAG_CLEAR_BUF,
                "exportKey",
                |p| binder_ffi::write_key_descriptor(p, Some(&storage_key)),
            );
            if let Some(ref mut b) = storage_key.blob {
                zeroize_bytes(b);
            }
            let reply = res?;

            // EphemeralStorageKeyResponse { byte[] ephemeralKey; @nullable byte[] upgradedBlob; }
            let eph = binder_ffi::read_parcelable(reply.raw(), |p, end| {
                if binder_ffi::AParcel_getDataPosition(p) < end {
                    binder_ffi::read_opt_bytes(p)
                } else {
                    Ok(None)
                }
            })?
            .flatten();

            match eph {
                Some(bytes) => Ok(KeyBuffer::from_vec(bytes)),
                None => Err(CryptoError::keystore(
                    -1,
                    "keystore2 returned null ephemeral storage key",
                )),
            }
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = ks_key;
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Binder unavailable on host",
            ))
        }
    }

    /// Permanently deletes a `Domain::BLOB` key from KeyMint via `IKeystoreSecurityLevel::deleteKey`.
    pub fn delete_key(&self, key_blob: &[u8]) -> CryptoResult<()> {
        #[cfg(target_os = "android")]
        unsafe {
            let mut key_desc = KeyDescriptor::vold_blob(Some(key_blob.to_vec()));
            let res = binder_ffi::transact(
                self.security_level,
                TX_SL_DELETE_KEY,
                FLAG_CLEAR_BUF,
                "deleteKey",
                |p| binder_ffi::write_key_descriptor(p, Some(&key_desc)),
            );
            if let Some(ref mut b) = key_desc.blob {
                zeroize_bytes(b);
            }
            res?;
            Ok(())
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = key_blob;
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Binder unavailable on host",
            ))
        }
    }

    /// Begins a cryptographic operation via `IKeystoreSecurityLevel::createOperation(key, params, true)`.
    /// Returns `(KeystoreOperation, Option<AuthorizationSet>)` where the operation also carries
    /// any `upgradedBlob` returned by KeyMint.
    pub fn begin(
        &self,
        key_blob: &[u8],
        in_params: &AuthorizationSet,
    ) -> CryptoResult<(KeystoreOperation, Option<AuthorizationSet>)> {
        #[cfg(target_os = "android")]
        unsafe {
            let mut key_desc = KeyDescriptor::vold_blob(Some(key_blob.to_vec()));
            let res = binder_ffi::transact(
                self.security_level,
                TX_SL_CREATE_OPERATION,
                FLAG_CLEAR_BUF,
                "createOperation",
                |p| {
                    binder_ffi::write_key_descriptor(p, Some(&key_desc))?;
                    binder_ffi::write_key_parameters_array(p, &in_params.params)?;
                    let rc = binder_ffi::AParcel_writeBool(p, true); // forced = true
                    if rc != STATUS_OK {
                        return Err(CryptoError::keystore(rc, "write forced"));
                    }
                    Ok(())
                },
            );
            if let Some(ref mut b) = key_desc.blob {
                zeroize_bytes(b);
            }
            let reply = res?;

            // CreateOperationResponse {
            //   IKeystoreOperation iOperation;
            //   @nullable OperationChallenge operationChallenge;
            //   @nullable KeyParameters parameters;
            //   @nullable byte[] upgradedBlob;
            // }
            let parsed = binder_ffi::read_parcelable(reply.raw(), |p, end| {
                let mut op_binder: *mut AIBinder = ptr::null_mut();
                if binder_ffi::AParcel_getDataPosition(p) < end {
                    let rc = binder_ffi::AParcel_readStrongBinder(p, &mut op_binder);
                    if rc != STATUS_OK {
                        return Err(CryptoError::keystore(rc, "read iOperation"));
                    }
                }
                // Skip optional OperationChallenge parcelable
                if binder_ffi::AParcel_getDataPosition(p) < end {
                    let _ = binder_ffi::read_parcelable(p, |_p, _end| Ok(()))?;
                }
                let out_params = if binder_ffi::AParcel_getDataPosition(p) < end {
                    binder_ffi::read_key_parameters_parcelable(p)?
                } else {
                    None
                };
                let upgraded_blob = if binder_ffi::AParcel_getDataPosition(p) < end {
                    binder_ffi::read_opt_bytes(p)?
                } else {
                    None
                };
                Ok((op_binder, out_params, upgraded_blob))
            })?;

            let (op_binder, out_params, upgraded_blob) = parsed.ok_or_else(|| {
                CryptoError::keystore(-1, "keystore2 createOperation returned null response")
            })?;
            if op_binder.is_null() {
                return Err(CryptoError::keystore(
                    -1,
                    "keystore2 createOperation didn't return an operation",
                ));
            }
            binder_ffi::AIBinder_associateClass(op_binder, binder_ffi::ks_operation_class());

            Ok((
                KeystoreOperation {
                    op_binder,
                    upgraded_blob,
                },
                out_params,
            ))
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (key_blob, in_params);
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Binder unavailable on host",
            ))
        }
    }

    /// Notifies all KeyMint devices via `IKeystoreMaintenance::earlyBootEnded()`.
    pub fn early_boot_ended() -> CryptoResult<()> {
        #[cfg(target_os = "android")]
        unsafe {
            let svc_name = CString::new(MAINTENANCE_SERVICE_NAME)
                .map_err(|_| CryptoError::invalid("invalid maintenance service name"))?;
            let maint = binder_ffi::AServiceManager_waitForService(svc_name.as_ptr());
            if maint.is_null() {
                return Err(CryptoError::keystore(
                    -1,
                    "unable to connect to keystore2 maintenance service for earlyBootEnded",
                ));
            }
            binder_ffi::AIBinder_associateClass(maint, binder_ffi::ks_maintenance_class());
            let res = binder_ffi::transact(
                maint,
                TX_MAINT_EARLY_BOOT_ENDED,
                FLAG_CLEAR_BUF,
                "earlyBootEnded",
                |_p| Ok(()),
            );
            binder_ffi::AIBinder_decStrong(maint);
            res?;
            Ok(())
        }
        #[cfg(not(target_os = "android"))]
        {
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Maintenance Binder unavailable on host",
            ))
        }
    }

    /// Deletes all rollback-protected keys via `IKeystoreMaintenance::deleteAllKeys()`.
    pub fn delete_all_keys() -> CryptoResult<()> {
        #[cfg(target_os = "android")]
        unsafe {
            let svc_name = CString::new(MAINTENANCE_SERVICE_NAME)
                .map_err(|_| CryptoError::invalid("invalid maintenance service name"))?;
            let maint = binder_ffi::AServiceManager_waitForService(svc_name.as_ptr());
            if maint.is_null() {
                return Err(CryptoError::keystore(
                    -1,
                    "unable to connect to keystore2 maintenance service for deleteAllKeys",
                ));
            }
            binder_ffi::AIBinder_associateClass(maint, binder_ffi::ks_maintenance_class());
            let res = binder_ffi::transact(
                maint,
                TX_MAINT_DELETE_ALL_KEYS,
                FLAG_CLEAR_BUF,
                "deleteAllKeys",
                |_p| Ok(()),
            );
            binder_ffi::AIBinder_decStrong(maint);
            res?;
            Ok(())
        }
        #[cfg(not(target_os = "android"))]
        {
            Err(CryptoError::keystore(
                -38,
                "Keystore2 Maintenance Binder unavailable on host",
            ))
        }
    }
}

impl Drop for Keystore {
    fn drop(&mut self) {
        #[cfg(target_os = "android")]
        if !self.security_level.is_null() {
            unsafe {
                binder_ffi::AIBinder_decStrong(self.security_level);
            }
            self.security_level = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keymint_tag_and_namespace_invariants() {
        assert_eq!(VOLD_NAMESPACE, 100);
        assert_eq!(Domain::Selinux as i32, 2);
        assert_eq!(Domain::Blob as i32, 3);
        assert_eq!(SecurityLevel::TrustedEnvironment as i32, 1);
        assert_eq!(TAG_STORAGE_KEY, (7 << 28) | 722);
        assert_eq!(TAG_APPLICATION_ID, (9 << 28) | 601);
        assert_eq!(TAG_NONCE, (9 << 28) | 1001);
        assert_eq!(TAG_NO_AUTH_REQUIRED, (7 << 28) | 503);
        assert_eq!(TAG_ROLLBACK_RESISTANCE, (7 << 28) | 303);
    }

    #[test]
    fn auth_set_builder_contains_expected_tags() {
        let set = AuthorizationSet::new()
            .aes_encryption_key(256)
            .gcm_mode_min_mac_len(128)
            .application_id(b"test-app-id")
            .no_auth_required()
            .rollback_resistance();
        assert_eq!(set.get_blob_tag(TAG_APPLICATION_ID), Some(&b"test-app-id"[..]));
        assert!(set.params.iter().any(|p| p.tag == TAG_ROLLBACK_RESISTANCE));
        assert!(set.params.iter().any(|p| p.tag == TAG_NO_AUTH_REQUIRED));
    }
}
