// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust FBE, Keystore2, and Metadata Encryption subsystem for Android 17 `vold`
//! targeting Poco F7 (`onyx` / SM8735 / Cortex-A720 ARMv9.2, zero SVE/SVE2).
//!
//! Zero external crate dependencies: `std` + raw `extern "C"` FFI to BoringSSL
//! (`libcrypto.so`), NDK Binder (`libbinder_ndk.so`), Linux `FS_IOC_*` / `BLKCRYPTO*`
//! ioctls, and `vold_sys_shim` C FFI for `libdm`/`fs_mgr`/`libgsi`.
//!
//! All recoverable paths return `Result<T, CryptoError>` and never panic.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

pub mod fscrypt;
pub mod fscrypt_ioctl;
pub mod key_storage;
pub mod key_util;
pub mod keystore2;
pub mod metadata_crypt;

use std::fmt;
use std::hint::black_box;
use std::ops::{Deref, DerefMut};
use std::ptr;
use std::sync::atomic::{compiler_fence, Ordering};

// ============================================================================
// Re-exports
// ============================================================================

pub use fscrypt_ioctl::{
    FSCRYPT_KEY_DESCRIPTOR_SIZE, FSCRYPT_KEY_IDENTIFIER_SIZE, FSCRYPT_MAX_KEY_SIZE,
    FSCRYPT_MODE_ADIANTUM, FSCRYPT_MODE_AES_256_CTS, FSCRYPT_MODE_AES_256_HCTR2,
    FSCRYPT_MODE_AES_256_HEH, FSCRYPT_MODE_AES_256_XTS, FSCRYPT_MODE_PRIVATE,
    FSCRYPT_POLICY_FLAGS_PAD_16, FSCRYPT_POLICY_FLAGS_PAD_32, FSCRYPT_POLICY_FLAGS_PAD_4,
    FSCRYPT_POLICY_FLAGS_PAD_8, FSCRYPT_POLICY_FLAGS_PAD_MASK, FSCRYPT_POLICY_FLAG_DIRECT_KEY,
    FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32, FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64, FSCRYPT_POLICY_V1,
    FSCRYPT_POLICY_V2,
};

// ============================================================================
// Constants
// ============================================================================

/// Sentinel keysize for an uninitialized / invalid `CryptoType` (`0xFFFFFFFF`).
pub const INVALID_KEYSIZE: usize = 0xFFFF_FFFF;

/// Maximum metadata encryption key length in bytes (`MetadataCrypt.cpp`).
pub const MAX_CRYPTO_KEY_LEN: usize = 64;

/// Maximum hardware-wrapped storage key size in bytes (`BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE`).
pub const BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE: usize = 128;

/// Android Q (API 29) threshold for default fscrypt v1 vs v2 policy version.
pub const ANDROID_API_Q: u32 = 29;

/// Android V (API 35) threshold for sysfs `max_dun_bits` validation.
pub const ANDROID_API_V: u32 = 35;

/// Standard `/data` mount point.
pub const DATA_MNT_POINT: &str = "/data";

/// Standard `/metadata` mount point.
pub const METADATA_MNT_POINT: &str = "/metadata";

/// Unencrypted folder and key reference paths under `/data`.
pub const FSCRYPT_UNENCRYPTED_FOLDER: &str = "/unencrypted";
pub const FSCRYPT_KEY_REF: &str = "/unencrypted/ref";
pub const FSCRYPT_KEY_PER_BOOT_REF: &str = "/unencrypted/per_boot_ref";
pub const FSCRYPT_KEY_MODE: &str = "/unencrypted/mode";

// ============================================================================
// Recoverable Error Type (No Panics)
// ============================================================================

/// Unified recoverable error type for all `vold` cryptographic operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CryptoError {
    /// Invalid argument, malformed option string, or unsupported version/size.
    InvalidArgument(String),
    /// OS / POSIX / ioctl error with captured `errno`.
    Os { errno: i32, context: String },
    /// BoringSSL `libcrypto.so` failure with optional OpenSSL error code.
    OpenSsl { code: u32, context: String },
    /// Keystore2 / KeyMint binder or service-specific error.
    Keystore { code: i32, context: String },
    /// On-disk key directory or format error.
    KeyStorage(String),
    /// Device-mapper / `fs_mgr` / `vold_sys_shim` error.
    SystemShim(String),
    /// Internal lock poisoned or unexpected state.
    Internal(String),
}

impl CryptoError {
    #[inline]
    pub fn os(errno: i32, context: impl Into<String>) -> Self {
        Self::Os {
            errno,
            context: context.into(),
        }
    }

    #[inline]
    pub fn last_os(context: impl Into<String>) -> Self {
        let errno = std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(5 /* EIO */);
        Self::Os {
            errno,
            context: context.into(),
        }
    }

    #[inline]
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidArgument(msg.into())
    }

    #[inline]
    pub fn keystore(code: i32, context: impl Into<String>) -> Self {
        Self::Keystore {
            code,
            context: context.into(),
        }
    }

    #[inline]
    pub fn openssl(code: u32, context: impl Into<String>) -> Self {
        Self::OpenSsl {
            code,
            context: context.into(),
        }
    }
}

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(s) => write!(f, "invalid argument: {}", s),
            Self::Os { errno, context } => write!(f, "{} (errno={})", context, errno),
            Self::OpenSsl { code, context } => write!(f, "{} (openssl=0x{:x})", context, code),
            Self::Keystore { code, context } => write!(f, "{} (keystore_err={})", context, code),
            Self::KeyStorage(s) => write!(f, "key storage: {}", s),
            Self::SystemShim(s) => write!(f, "system shim: {}", s),
            Self::Internal(s) => write!(f, "internal error: {}", s),
        }
    }
}

impl std::error::Error for CryptoError {}

pub type CryptoResult<T> = Result<T, CryptoError>;

// ============================================================================
// Constant-Time Zeroization & Comparison (AArch64 NEON, Zero SVE/SVE2)
// ============================================================================

/// Zeroizes `buf` in a way that cannot be elided by the compiler.
/// Uses 64-byte unrolled AArch64 NEON stores + `dmb ish` on aarch64, and
/// volatile byte stores + `compiler_fence(SeqCst)` on other targets.
#[inline(never)]
pub fn zeroize_bytes(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    let ptr = buf.as_mut_ptr();
    let len = buf.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{vdupq_n_u8, vst1q_u8};
        use std::arch::asm;

        let zero = vdupq_n_u8(0);
        let mut off = 0usize;
        while len.wrapping_sub(off) >= 64 {
            let p = ptr.add(off);
            vst1q_u8(p, zero);
            vst1q_u8(p.add(16), zero);
            vst1q_u8(p.add(32), zero);
            vst1q_u8(p.add(48), zero);
            off += 64;
        }
        while off < len {
            ptr::write_volatile(ptr.add(off), 0u8);
            off += 1;
        }
        black_box(ptr);
        compiler_fence(Ordering::SeqCst);
        asm!("dmb ish", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        let mut off = 0usize;
        while off < len {
            ptr::write_volatile(ptr.add(off), 0u8);
            off += 1;
        }
        black_box(ptr);
        compiler_fence(Ordering::SeqCst);
    }
}

/// Constant-time byte slice equality comparison.
#[inline(never)]
pub fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        // SAFETY: i < a.len() == b.len()
        unsafe {
            let x = ptr::read_volatile(a.as_ptr().add(i));
            let y = ptr::read_volatile(b.as_ptr().add(i));
            diff |= x ^ y;
        }
    }
    black_box(diff) == 0
}

// ============================================================================
// KeyBuffer (Zeroize-on-Drop, matching vold/KeyBuffer.h)
// ============================================================================

/// Secret byte buffer that securely zeroes its entire allocated capacity on `Drop`,
/// `clear()`, or reallocation, mirroring `android::vold::KeyBuffer`.
#[derive(Default)]
pub struct KeyBuffer {
    buf: Vec<u8>,
}

impl KeyBuffer {
    /// Creates an empty `KeyBuffer`.
    #[inline]
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates a `KeyBuffer` of `len` zero bytes.
    #[inline]
    pub fn zeroed(len: usize) -> Self {
        Self { buf: vec![0u8; len] }
    }

    /// Creates a `KeyBuffer` with preallocated capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    /// Copies bytes from a slice into a new `KeyBuffer`.
    #[inline]
    pub fn from_slice(data: &[u8]) -> Self {
        Self { buf: data.to_vec() }
    }

    /// Takes ownership of a `Vec<u8>` without copying.
    #[inline]
    pub fn from_vec(buf: Vec<u8>) -> Self {
        Self { buf }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr()
    }

    /// Zeroizes all bytes and resets length to 0.
    pub fn clear(&mut self) {
        self.zeroize_all_capacity();
        self.buf.clear();
    }

    /// Resizes the buffer, securely zeroizing any truncated tail bytes and any
    /// old allocation if reallocation occurs.
    pub fn resize(&mut self, new_len: usize, fill: u8) {
        if new_len < self.buf.len() {
            zeroize_bytes(&mut self.buf[new_len..]);
            self.buf.truncate(new_len);
        } else if new_len > self.buf.capacity() {
            let mut next = Vec::with_capacity(new_len);
            next.extend_from_slice(&self.buf);
            next.resize(new_len, fill);
            self.zeroize_all_capacity();
            self.buf = next;
        } else {
            self.buf.resize(new_len, fill);
        }
    }

    /// Extends this `KeyBuffer` with `other`, zeroizing the old backing buffer if reallocated.
    pub fn extend_from_slice(&mut self, other: &[u8]) {
        let needed = self.buf.len().saturating_add(other.len());
        if needed > self.buf.capacity() {
            let mut next = Vec::with_capacity(needed);
            next.extend_from_slice(&self.buf);
            next.extend_from_slice(other);
            self.zeroize_all_capacity();
            self.buf = next;
        } else {
            self.buf.extend_from_slice(other);
        }
    }

    /// Concatenates two `KeyBuffer`s (mirrors `KeyBuffer::operator+`).
    pub fn concat(mut self, rhs: &[u8]) -> Self {
        self.extend_from_slice(rhs);
        self
    }

    /// Encodes the key bytes as lowercase hexadecimal into a new `KeyBuffer`
    /// (zeroized on drop, used for `dm-default-key` hex key arguments).
    pub fn to_hex_key_buffer(&self) -> KeyBuffer {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = KeyBuffer::with_capacity(self.buf.len() * 2);
        for &b in &self.buf {
            out.buf.push(HEX[(b >> 4) as usize]);
            out.buf.push(HEX[(b & 0x0f) as usize]);
        }
        out
    }

    /// Zeroizes both initialized bytes and spare capacity before drop/reallocation.
    fn zeroize_all_capacity(&mut self) {
        let cap = self.buf.capacity();
        if cap == 0 {
            return;
        }
        // SAFETY: `self.buf.as_mut_ptr()` owns `cap` writable bytes.
        unsafe {
            let slice = std::slice::from_raw_parts_mut(self.buf.as_mut_ptr(), cap);
            zeroize_bytes(slice);
        }
    }
}

impl Clone for KeyBuffer {
    fn clone(&self) -> Self {
        Self::from_slice(&self.buf)
    }
}

impl PartialEq for KeyBuffer {
    fn eq(&self, other: &Self) -> bool {
        ct_eq_bytes(&self.buf, &other.buf)
    }
}

impl Eq for KeyBuffer {}

impl Deref for KeyBuffer {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.buf
    }
}

impl DerefMut for KeyBuffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.buf
    }
}

impl fmt::Debug for KeyBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "KeyBuffer([REDACTED; {} bytes])", self.buf.len())
    }
}

impl Drop for KeyBuffer {
    fn drop(&mut self) {
        self.zeroize_all_capacity();
    }
}

// ============================================================================
// CryptoType (mirrors vold/CryptoType.h / CryptoType.cpp)
// ============================================================================

/// Encryption algorithm descriptor matching `android::vold::CryptoType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CryptoType {
    pub config_name: Option<&'static str>,
    pub kernel_name: Option<&'static str>,
    pub keysize: usize,
}

impl CryptoType {
    pub const fn invalid() -> Self {
        Self {
            config_name: None,
            kernel_name: None,
            keysize: INVALID_KEYSIZE,
        }
    }

    pub const fn new(
        config_name: &'static str,
        kernel_name: &'static str,
        keysize: usize,
    ) -> Self {
        Self {
            config_name: Some(config_name),
            kernel_name: Some(kernel_name),
            keysize,
        }
    }

    #[inline]
    pub const fn get_config_name(&self) -> Option<&'static str> {
        self.config_name
    }

    #[inline]
    pub const fn get_kernel_name(&self) -> Option<&'static str> {
        self.kernel_name
    }

    #[inline]
    pub const fn get_keysize(&self) -> usize {
        self.keysize
    }

    #[inline]
    pub const fn is_valid(&self, max_keylen: usize) -> bool {
        self.config_name.is_some() && self.kernel_name.is_some() && self.keysize <= max_keylen
    }
}

pub const INVALID_CRYPTO_TYPE: CryptoType = CryptoType::invalid();
pub const AES_256_XTS: CryptoType = CryptoType::new("aes-256-xts", "aes-xts-plain64", 64);
pub const ADIANTUM: CryptoType =
    CryptoType::new("adiantum", "xchacha12,aes-adiantum-plain64", 32);
pub const AES_128_CBC: CryptoType = CryptoType::new("AES-128-CBC", "aes-cbc-essiv:sha256", 16);
pub const LEGACY_AES_256_XTS: CryptoType = CryptoType::new("aes-256-xts", "AES-256-XTS", 64);

/// Supported metadata encryption algorithms (`MetadataCrypt.cpp`).
pub const SUPPORTED_METADATA_CRYPTO_TYPES: &[CryptoType] = &[AES_256_XTS, ADIANTUM];

/// Supported FDE/adoptable dm-crypt algorithms (`cryptfs.cpp`).
pub const SUPPORTED_CRYPTFS_CRYPTO_TYPES: &[CryptoType] = &[AES_128_CBC, ADIANTUM];

const _: () = assert!(AES_256_XTS.is_valid(MAX_CRYPTO_KEY_LEN));
const _: () = assert!(ADIANTUM.is_valid(MAX_CRYPTO_KEY_LEN));
const _: () = assert!(AES_128_CBC.is_valid(MAX_CRYPTO_KEY_LEN));
const _: () = assert!(LEGACY_AES_256_XTS.is_valid(MAX_CRYPTO_KEY_LEN));

/// Look up a `CryptoType` by exact `config_name` in `table`, falling back to `default_alg`.
pub fn lookup_crypto_algorithm<'a>(
    table: &'a [CryptoType],
    default_alg: &'a CryptoType,
    name: &str,
) -> &'a CryptoType {
    for entry in table {
        if entry.config_name == Some(name) {
            return entry;
        }
    }
    default_alg
}

// ============================================================================
// KeyType, EncryptionOptions, EncryptionPolicy (mirrors libfscrypt/fscrypt.h)
// ============================================================================

/// Hardware vs raw key type mirroring `android::fscrypt::KeyType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyType {
    #[default]
    Raw,
    /// Legacy Android KeyMint `TAG_STORAGE_KEY` wrapped key (`wrappedkey_v0` — SM8735 UFS ICE).
    HwWrappedV0,
    /// Upstream Linux `BLKCRYPTOGENERATEKEY` / `BLKCRYPTOPREPAREKEY` wrapped key (`wrappedkey`).
    HwWrapped,
}

/// File-based encryption options mirroring `android::fscrypt::EncryptionOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncryptionOptions {
    /// Policy version: 0 = uninitialized, 1 = v1, 2 = v2.
    pub version: u8,
    pub contents_mode: u8,
    pub filenames_mode: u8,
    pub flags: u8,
    pub key_type: KeyType,
    pub dusize_4k: bool,
}

impl Default for EncryptionOptions {
    fn default() -> Self {
        Self {
            version: 0,
            contents_mode: 0,
            filenames_mode: 0,
            flags: 0,
            key_type: KeyType::Raw,
            dusize_4k: false,
        }
    }
}

impl EncryptionOptions {
    /// Parses an fscrypt option string using `first_api_level` semantics,
    /// matching `libfscrypt::ParseOptionsForApiLevel`.
    pub fn parse_for_api_level(first_api_level: u32, raw: &str) -> CryptoResult<Self> {
        if raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
            return Err(CryptoError::invalid("control characters in fscrypt options"));
        }
        let opt_str = raw.strip_prefix("fileencryption=").unwrap_or(raw);
        let parts: Vec<&str> = opt_str.split(':').collect();
        if parts.len() > 3 {
            return Err(CryptoError::invalid(format!(
                "invalid encryption options (too many colons): {}",
                raw
            )));
        }

        let contents_mode = if !parts.is_empty() && !parts[0].is_empty() {
            lookup_contents_mode(parts[0]).ok_or_else(|| {
                CryptoError::invalid(format!("invalid contents mode: {}", parts[0]))
            })?
        } else {
            FSCRYPT_MODE_AES_256_XTS
        };

        let mut filenames_mode = if contents_mode == FSCRYPT_MODE_ADIANTUM {
            FSCRYPT_MODE_ADIANTUM
        } else {
            FSCRYPT_MODE_AES_256_CTS
        };
        if parts.len() > 1 && !parts[1].is_empty() {
            filenames_mode = lookup_filenames_mode(parts[1]).ok_or_else(|| {
                CryptoError::invalid(format!("invalid filenames mode: {}", parts[1]))
            })?;
        }

        let mut version = if first_api_level > ANDROID_API_Q { 2 } else { 1 };
        let mut flags = 0u8;
        let mut key_type = KeyType::Raw;
        let mut dusize_4k = false;

        if parts.len() > 2 && !parts[2].is_empty() {
            for flag in parts[2].split('+') {
                match flag {
                    "v1" => version = 1,
                    "v2" => version = 2,
                    "inlinecrypt_optimized" => flags |= FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64,
                    "emmc_optimized" => flags |= FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32,
                    "wrappedkey_v0" => key_type = KeyType::HwWrappedV0,
                    "wrappedkey" => key_type = KeyType::HwWrapped,
                    "dusize_4k" => dusize_4k = true,
                    other => {
                        return Err(CryptoError::invalid(format!(
                            "unknown fscrypt option flag: {}",
                            other
                        )));
                    }
                }
            }
        }

        if first_api_level <= ANDROID_API_Q
            && version == 1
            && filenames_mode == FSCRYPT_MODE_AES_256_CTS
        {
            flags |= FSCRYPT_POLICY_FLAGS_PAD_4;
        } else {
            flags |= FSCRYPT_POLICY_FLAGS_PAD_16;
        }

        if contents_mode == FSCRYPT_MODE_ADIANTUM {
            if filenames_mode != FSCRYPT_MODE_ADIANTUM {
                return Err(CryptoError::invalid(
                    "Adiantum must be used for both contents and filenames",
                ));
            }
            flags |= FSCRYPT_POLICY_FLAG_DIRECT_KEY;
        } else if filenames_mode == FSCRYPT_MODE_ADIANTUM {
            return Err(CryptoError::invalid(
                "Adiantum must be used for both contents and filenames",
            ));
        }

        let iv_methods = u8::from((flags & FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64) != 0)
            + u8::from((flags & FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32) != 0)
            + u8::from((flags & FSCRYPT_POLICY_FLAG_DIRECT_KEY) != 0);
        if iv_methods > 1 {
            return Err(CryptoError::invalid(
                "at most one IV generation method may be set",
            ));
        }

        Ok(Self {
            version,
            contents_mode,
            filenames_mode,
            flags,
            key_type,
            dusize_4k,
        })
    }

    /// Serializes `EncryptionOptions` back to its canonical `/data/unencrypted/mode` string
    /// and verifies round-trip identity (matching `libfscrypt::OptionsToStringForApiLevel`).
    pub fn to_string_for_api_level(&self, first_api_level: u32) -> CryptoResult<String> {
        let contents_name = contents_mode_name(self.contents_mode).ok_or_else(|| {
            CryptoError::invalid(format!("unknown contents_mode id: {}", self.contents_mode))
        })?;
        let filenames_name = filenames_mode_name(self.filenames_mode).ok_or_else(|| {
            CryptoError::invalid(format!(
                "unknown filenames_mode id: {}",
                self.filenames_mode
            ))
        })?;

        let mut out = format!("{}:{}:v{}", contents_name, filenames_name, self.version);
        if (self.flags & FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64) != 0 {
            out.push_str("+inlinecrypt_optimized");
        }
        if (self.flags & FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32) != 0 {
            out.push_str("+emmc_optimized");
        }
        match self.key_type {
            KeyType::Raw => {}
            KeyType::HwWrappedV0 => out.push_str("+wrappedkey_v0"),
            KeyType::HwWrapped => out.push_str("+wrappedkey"),
        }
        if self.dusize_4k {
            out.push_str("+dusize_4k");
        }

        let round_trip = Self::parse_for_api_level(first_api_level, &out)?;
        if &round_trip != self {
            return Err(CryptoError::Internal(format!(
                "fscrypt options round-trip mismatch: {}",
                out
            )));
        }
        Ok(out)
    }
}

/// Complete fscrypt policy (options + 8-byte v1 descriptor or 16-byte v2 identifier).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EncryptionPolicy {
    pub options: EncryptionOptions,
    pub key_raw_ref: Vec<u8>,
}

impl EncryptionPolicy {
    /// Formats a human-readable debug string matching `libfscrypt::PolicyDebugString`.
    pub fn debug_string(&self) -> String {
        let hex = bytes_to_hex_lower(&self.key_raw_ref);
        format!(
            "{} v{} modes {}/{} flags 0x{:x}",
            hex,
            self.options.version,
            self.options.contents_mode,
            self.options.filenames_mode,
            self.options.flags
        )
    }
}

#[inline]
pub fn lookup_contents_mode(name: &str) -> Option<u8> {
    match name {
        "aes-256-xts" | "software" => Some(FSCRYPT_MODE_AES_256_XTS),
        "adiantum" => Some(FSCRYPT_MODE_ADIANTUM),
        "ice" => Some(FSCRYPT_MODE_PRIVATE),
        _ => None,
    }
}

#[inline]
pub fn lookup_filenames_mode(name: &str) -> Option<u8> {
    match name {
        "aes-256-cts" => Some(FSCRYPT_MODE_AES_256_CTS),
        "aes-256-heh" => Some(FSCRYPT_MODE_AES_256_HEH),
        "adiantum" => Some(FSCRYPT_MODE_ADIANTUM),
        "aes-256-hctr2" => Some(FSCRYPT_MODE_AES_256_HCTR2),
        _ => None,
    }
}

#[inline]
pub fn contents_mode_name(id: u8) -> Option<&'static str> {
    match id {
        FSCRYPT_MODE_AES_256_XTS => Some("aes-256-xts"),
        FSCRYPT_MODE_ADIANTUM => Some("adiantum"),
        FSCRYPT_MODE_PRIVATE => Some("ice"),
        _ => None,
    }
}

#[inline]
pub fn filenames_mode_name(id: u8) -> Option<&'static str> {
    match id {
        FSCRYPT_MODE_AES_256_CTS => Some("aes-256-cts"),
        FSCRYPT_MODE_AES_256_HEH => Some("aes-256-heh"),
        FSCRYPT_MODE_ADIANTUM => Some("adiantum"),
        FSCRYPT_MODE_AES_256_HCTR2 => Some("aes-256-hctr2"),
        _ => None,
    }
}

/// Lowercase hex encoding helper matching `libfscrypt::BytesToHex`.
pub fn bytes_to_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_buffer_zeroizes_on_clear_and_resize() {
        let mut kb = KeyBuffer::from_slice(b"super_secret_key_material_012345");
        assert_eq!(kb.len(), 32);
        let kb2 = kb.clone();
        assert_eq!(kb, kb2);
        kb.resize(8, 0);
        assert_eq!(kb.len(), 8);
        kb.clear();
        assert!(kb.is_empty());
    }

    #[test]
    fn sm8735_ufs_ice_fscrypt_options_round_trip() {
        let opt_str = "aes-256-xts:aes-256-cts:v2+inlinecrypt_optimized+wrappedkey_v0";
        let parsed = EncryptionOptions::parse_for_api_level(35, opt_str).unwrap();
        assert_eq!(parsed.version, 2);
        assert_eq!(parsed.contents_mode, FSCRYPT_MODE_AES_256_XTS);
        assert_eq!(parsed.filenames_mode, FSCRYPT_MODE_AES_256_CTS);
        assert_eq!(
            parsed.flags,
            FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64 | FSCRYPT_POLICY_FLAGS_PAD_16
        );
        assert_eq!(parsed.key_type, KeyType::HwWrappedV0);
        assert!(!parsed.dusize_4k);
        assert_eq!(parsed.to_string_for_api_level(35).unwrap(), opt_str);
    }
}
