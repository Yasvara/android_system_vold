// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust `std` implementation of AOSP `vold` CryptoType lookup/validation,
//! KeyStorage version & stretching header parsing, key directory path building,
//! and fscrypt v1/v2 key-reference length validation.
//!
//! Zero external crates; safe, non-panicking `extern "C"` FFI exports for
//! Yasvara OS 17 (`onyx` / SM8735 / Cortex-A720 ARMv9.2).

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::slice;

// ============================================================================
// Constants matching CryptoType.h, KeyStorage.cpp, and KeyUtil.cpp
// ============================================================================

/// Sentinel keysize for an uninitialized / invalid `CryptoType` (`0xFFFFFFFF`).
pub const INVALID_KEYSIZE: usize = 0xFFFF_FFFF;

/// Maximum metadata encryption key length in bytes (`MetadataCrypt.cpp`).
pub const MAX_CRYPTO_KEY_LEN: usize = 64;

/// Maximum fscrypt raw key size in bytes (`FSCRYPT_MAX_KEY_SIZE`).
pub const FSCRYPT_MAX_KEY_SIZE: usize = 64;

/// Maximum hardware-wrapped storage key size in bytes (`BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE`).
pub const BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE: usize = 128;

/// fscrypt v1 key descriptor length in bytes (`FSCRYPT_KEY_DESCRIPTOR_SIZE`).
pub const FSCRYPT_KEY_DESCRIPTOR_SIZE: usize = 8;

/// fscrypt v2 key identifier length in bytes (`FSCRYPT_KEY_IDENTIFIER_SIZE`).
pub const FSCRYPT_KEY_IDENTIFIER_SIZE: usize = 16;

/// AES-GCM nonce length in bytes (`KeyStorage.cpp`).
pub const GCM_NONCE_BYTES: usize = 12;

/// AES-GCM MAC/tag length in bytes (`KeyStorage.cpp`).
pub const GCM_MAC_BYTES: usize = 16;

/// Secdiscardable file size in bytes (`1 << 14`, `KeyStorage.cpp`).
pub const SECDISCARDABLE_BYTES: usize = 1 << 14;

/// Current KeyStorage on-disk format version (`kCurrentVersion = "1"`).
pub const KEYSTORAGE_CURRENT_VERSION: i32 = 1;

/// KeyStorage directory filenames (`KeyStorage.cpp`).
pub const FN_ENCRYPTED_KEY: &str = "encrypted_key";
pub const FN_KEYMASTER_KEY_BLOB: &str = "keymaster_key_blob";
pub const FN_KEYMASTER_KEY_BLOB_UPGRADED: &str = "keymaster_key_blob_upgraded";
pub const FN_SECDISCARDABLE: &str = "secdiscardable";
pub const FN_VERSION: &str = "version";
pub const FN_STRETCHING: &str = "stretching";
pub const FN_SALT: &str = "salt";

/// FFI stretching kind discriminants.
pub const STRETCHING_KIND_NOPASSWORD: i32 = 0;
pub const STRETCHING_KIND_DEFAULT_KEY: i32 = 1;
pub const STRETCHING_KIND_SCRYPT: i32 = 2;

// ============================================================================
// CryptoType Table & Validation (CryptoType.h / CryptoType.cpp)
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

    pub const fn new(config_name: &'static str, kernel_name: &'static str, keysize: usize) -> Self {
        Self {
            config_name: Some(config_name),
            kernel_name: Some(kernel_name),
            keysize,
        }
    }

    pub const fn set_config_name(self, config_name: &'static str) -> Self {
        Self {
            config_name: Some(config_name),
            kernel_name: self.kernel_name,
            keysize: self.keysize,
        }
    }

    pub const fn set_kernel_name(self, kernel_name: &'static str) -> Self {
        Self {
            config_name: self.config_name,
            kernel_name: Some(kernel_name),
            keysize: self.keysize,
        }
    }

    pub const fn set_keysize(self, keysize: usize) -> Self {
        Self {
            config_name: self.config_name,
            kernel_name: self.kernel_name,
            keysize,
        }
    }

    pub const fn get_config_name(&self) -> Option<&'static str> {
        self.config_name
    }

    pub const fn get_kernel_name(&self) -> Option<&'static str> {
        self.kernel_name
    }

    pub const fn get_keysize(&self) -> usize {
        self.keysize
    }
}

pub const INVALID_CRYPTO_TYPE: CryptoType = CryptoType::invalid();

pub const AES_256_XTS: CryptoType = CryptoType::invalid()
    .set_config_name("aes-256-xts")
    .set_kernel_name("aes-xts-plain64")
    .set_keysize(64);

pub const ADIANTUM: CryptoType = CryptoType::invalid()
    .set_config_name("adiantum")
    .set_kernel_name("xchacha12,aes-adiantum-plain64")
    .set_keysize(32);

pub const AES_128_CBC: CryptoType = CryptoType::invalid()
    .set_config_name("AES-128-CBC")
    .set_kernel_name("aes-cbc-essiv:sha256")
    .set_keysize(16);

pub const LEGACY_AES_256_XTS: CryptoType = CryptoType::invalid()
    .set_config_name("aes-256-xts")
    .set_kernel_name("AES-256-XTS")
    .set_keysize(64);

/// Supported metadata encryption algorithms (`MetadataCrypt.cpp`).
pub const SUPPORTED_METADATA_CRYPTO_TYPES: &[CryptoType] = &[AES_256_XTS, ADIANTUM];

/// Full table of `vold` crypto algorithms (`CryptoType.h` + `MetadataCrypt.cpp` + `cryptfs.cpp`).
pub const SUPPORTED_CRYPTO_TYPES: &[CryptoType] = &[AES_256_XTS, ADIANTUM, AES_128_CBC];

/// Matches `isValidCryptoType(max_keylen, crypto_type)` in `CryptoType.h`.
pub const fn is_valid_crypto_type(max_keylen: usize, crypto_type: &CryptoType) -> bool {
    crypto_type.config_name.is_some()
        && crypto_type.kernel_name.is_some()
        && crypto_type.keysize <= max_keylen
}

/// Matches `validateSupportedCryptoTypes(max_keylen, types, len)` in `CryptoType.h`.
pub const fn validate_supported_crypto_types(max_keylen: usize, types: &[CryptoType]) -> bool {
    let mut i = 0;
    while i < types.len() {
        if !is_valid_crypto_type(max_keylen, &types[i]) {
            return false;
        }
        i += 1;
    }
    true
}

// Compile-time assertions mirroring static_assert in MetadataCrypt.cpp / cryptfs.cpp.
const _: () = assert!(validate_supported_crypto_types(
    MAX_CRYPTO_KEY_LEN,
    SUPPORTED_CRYPTO_TYPES
));
const _: () = assert!(is_valid_crypto_type(
    MAX_CRYPTO_KEY_LEN,
    &LEGACY_AES_256_XTS
));

/// Look up a `CryptoType` by exact `config_name` in `table`, falling back to `default_alg`
/// (mirrors `lookup_crypto_algorithm` in `CryptoType.cpp`).
pub fn lookup_crypto_algorithm<'a>(
    table: &'a [CryptoType],
    default_alg: &'a CryptoType,
    name: &str,
) -> &'a CryptoType {
    for entry in table {
        if let Some(cfg) = entry.config_name {
            if cfg == name {
                return entry;
            }
        }
    }
    default_alg
}

/// Strict lookup in `SUPPORTED_CRYPTO_TYPES` returning `None` if unknown.
pub fn find_crypto_type(name: &str) -> Option<&'static CryptoType> {
    for entry in SUPPORTED_CRYPTO_TYPES {
        if entry.config_name == Some(name) {
            return Some(entry);
        }
    }
    None
}

// ============================================================================
// KeyStorage Version & Stretching Header Parsers (KeyStorage.cpp)
// ============================================================================

/// Parsed `KeyStorage` stretching header (`nopassword`, `default_key`, or `scrypt:N:r:p`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StretchingMode {
    NoPassword,
    DefaultKey,
    Scrypt { n: u32, r: u32, p: u32 },
}

impl StretchingMode {
    pub const fn kind_code(&self) -> i32 {
        match self {
            StretchingMode::NoPassword => STRETCHING_KIND_NOPASSWORD,
            StretchingMode::DefaultKey => STRETCHING_KIND_DEFAULT_KEY,
            StretchingMode::Scrypt { .. } => STRETCHING_KIND_SCRYPT,
        }
    }

    pub const fn scrypt_params(&self) -> (u32, u32, u32) {
        match *self {
            StretchingMode::NoPassword | StretchingMode::DefaultKey => (0, 0, 0),
            StretchingMode::Scrypt { n, r, p } => (n, r, p),
        }
    }
}

/// Parse a strictly decimal ASCII unsigned integer (`u32`), rejecting signs, whitespace,
/// empty strings, and overflow.
fn parse_strict_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc: u32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(acc)
}

/// Trim leading and trailing ASCII whitespace (` `, `\t`, `\r`, `\n`).
fn trim_ascii_bytes(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if first == b' ' || first == b'\t' || first == b'\r' || first == b'\n' {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = bytes.last() {
        if last == b' ' || last == b'\t' || last == b'\r' || last == b'\n' {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

/// Parse a KeyStorage `version` file payload into a non-negative `i32` version number.
/// Returns `None` on empty, negative, non-numeric, or overflowing input.
pub fn parse_keystorage_version(bytes: &[u8]) -> Option<i32> {
    let trimmed = trim_ascii_bytes(bytes);
    let val = parse_strict_u32(trimmed)?;
    i32::try_from(val).ok()
}

/// Parse a KeyStorage `stretching` header (`nopassword`, `default_key`, or `scrypt:N:r:p`).
pub fn parse_keystorage_stretching(bytes: &[u8]) -> Option<StretchingMode> {
    let trimmed = trim_ascii_bytes(bytes);
    if trimmed == b"nopassword" {
        return Some(StretchingMode::NoPassword);
    }
    if trimmed == b"default_key" {
        return Some(StretchingMode::DefaultKey);
    }
    let rest = trimmed.strip_prefix(b"scrypt:")?;
    let mut parts = rest.split(|&b| b == b':');
    let n_bytes = parts.next()?;
    let r_bytes = parts.next()?;
    let p_bytes = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let n = parse_strict_u32(n_bytes)?;
    let r = parse_strict_u32(r_bytes)?;
    let p = parse_strict_u32(p_bytes)?;
    if n == 0 || r == 0 || p == 0 {
        return None;
    }
    Some(StretchingMode::Scrypt { n, r, p })
}

// ============================================================================
// Key Directory Path Builder (KeyStorage.cpp)
// ============================================================================

/// Helper for constructing canonical file paths inside a `KeyStorage` directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyDirPaths {
    base_dir: String,
}

impl KeyDirPaths {
    /// Construct a `KeyDirPaths` builder from `dir`.
    /// Rejects empty paths and paths containing NUL bytes; normalizes trailing `/`.
    pub fn new(dir: &str) -> Option<Self> {
        if dir.is_empty() || dir.as_bytes().contains(&0) {
            return None;
        }
        let normalized = if dir == "/" {
            "/"
        } else {
            let trimmed = dir.trim_end_matches('/');
            if trimmed.is_empty() {
                "/"
            } else {
                trimmed
            }
        };
        Some(Self {
            base_dir: normalized.to_string(),
        })
    }

    pub fn base_dir(&self) -> &str {
        &self.base_dir
    }

    pub fn child(&self, filename: &str) -> Option<String> {
        if filename.is_empty()
            || filename.contains('/')
            || filename == "."
            || filename == ".."
            || filename.as_bytes().contains(&0)
        {
            return None;
        }
        if self.base_dir == "/" {
            let mut out = String::with_capacity(1 + filename.len());
            out.push('/');
            out.push_str(filename);
            Some(out)
        } else {
            let mut out = String::with_capacity(self.base_dir.len() + 1 + filename.len());
            out.push_str(&self.base_dir);
            out.push('/');
            out.push_str(filename);
            Some(out)
        }
    }

    pub fn version_path(&self) -> String {
        self.child(FN_VERSION).unwrap_or_default()
    }

    pub fn encrypted_key_path(&self) -> String {
        self.child(FN_ENCRYPTED_KEY).unwrap_or_default()
    }

    pub fn keymaster_key_blob_path(&self) -> String {
        self.child(FN_KEYMASTER_KEY_BLOB).unwrap_or_default()
    }

    pub fn keymaster_key_blob_upgraded_path(&self) -> String {
        self.child(FN_KEYMASTER_KEY_BLOB_UPGRADED)
            .unwrap_or_default()
    }

    pub fn secdiscardable_path(&self) -> String {
        self.child(FN_SECDISCARDABLE).unwrap_or_default()
    }

    pub fn stretching_path(&self) -> String {
        self.child(FN_STRETCHING).unwrap_or_default()
    }

    pub fn salt_path(&self) -> String {
        self.child(FN_SALT).unwrap_or_default()
    }
}

// ============================================================================
// fscrypt v1/v2 Key-Reference Validation (KeyUtil.cpp)
// ============================================================================

/// Validate an fscrypt raw key reference length against the policy version
/// (mirrors `buildKeySpecifier` in `KeyUtil.cpp`):
/// - v1 (`FSCRYPT_KEY_SPEC_TYPE_DESCRIPTOR`): 8 bytes
/// - v2 (`FSCRYPT_KEY_SPEC_TYPE_IDENTIFIER`): 16 bytes
pub const fn validate_fscrypt_raw_ref(policy_version: i32, ref_len: usize) -> bool {
    match policy_version {
        1 => ref_len == FSCRYPT_KEY_DESCRIPTOR_SIZE,
        2 => ref_len == FSCRYPT_KEY_IDENTIFIER_SIZE,
        _ => false,
    }
}

/// Format raw key reference bytes as lowercase hexadecimal (mirrors `keyrefstring` in `KeyUtil.cpp`).
pub fn key_ref_to_hex(raw_ref: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(raw_ref.len() * 2);
    for &b in raw_ref {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

// ============================================================================
// Safe FFI Slice Helper (Never Panics)
// ============================================================================

#[inline]
unsafe fn ffi_bytes<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() || len > isize::MAX as usize {
        return None;
    }
    Some(slice::from_raw_parts(ptr, len))
}

// ============================================================================
// Exported C FFI Functions
// ============================================================================

/// Look up a `CryptoType` by `config_name` and return its keysize in bytes, or `-1` if unknown.
#[no_mangle]
pub extern "C" fn yasvara_vold_crypto_type_keysize(name: *const u8, len: usize) -> i32 {
    let bytes = match unsafe { ffi_bytes(name, len) } {
        Some(b) => b,
        None => return -1,
    };
    let name_str = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return -1,
    };
    match find_crypto_type(name_str) {
        Some(ct) => i32::try_from(ct.keysize).unwrap_or(-1),
        None => -1,
    }
}

/// Parse a KeyStorage `version` buffer. Returns version `>= 0`, or `-1` on error.
#[no_mangle]
pub extern "C" fn yasvara_vold_keystorage_parse_version(buf: *const u8, len: usize) -> i32 {
    let bytes = match unsafe { ffi_bytes(buf, len) } {
        Some(b) => b,
        None => return -1,
    };
    parse_keystorage_version(bytes).unwrap_or(-1)
}

/// Parse a KeyStorage `stretching` header (`nopassword`, `default_key`, `scrypt:N:r:p`).
///
/// Writes parsed outputs to any non-null out-pointers (`out_kind`, `out_n`, `out_r`, `out_p`)
/// and returns `true` on success, or `false` on invalid input.
///
/// `out_kind` values:
/// - `0`: `nopassword`
/// - `1`: `default_key`
/// - `2`: `scrypt:N:r:p`
#[no_mangle]
pub extern "C" fn yasvara_vold_keystorage_parse_stretching(
    buf: *const u8,
    len: usize,
    out_kind: *mut i32,
    out_n: *mut u32,
    out_r: *mut u32,
    out_p: *mut u32,
) -> bool {
    let bytes = match unsafe { ffi_bytes(buf, len) } {
        Some(b) => b,
        None => return false,
    };
    let mode = match parse_keystorage_stretching(bytes) {
        Some(m) => m,
        None => return false,
    };
    let (n, r, p) = mode.scrypt_params();
    unsafe {
        if !out_kind.is_null() {
            *out_kind = mode.kind_code();
        }
        if !out_n.is_null() {
            *out_n = n;
        }
        if !out_r.is_null() {
            *out_r = r;
        }
        if !out_p.is_null() {
            *out_p = p;
        }
    }
    true
}

/// Validate fscrypt raw key reference length for policy version 1 (8 bytes) or 2 (16 bytes).
#[no_mangle]
pub extern "C" fn yasvara_vold_key_validate_raw_ref(policy_version: i32, ref_len: usize) -> bool {
    validate_fscrypt_raw_ref(policy_version, ref_len)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn test_crypto_type_validation_and_lookup() {
        assert!(!is_valid_crypto_type(MAX_CRYPTO_KEY_LEN, &INVALID_CRYPTO_TYPE));
        assert!(is_valid_crypto_type(MAX_CRYPTO_KEY_LEN, &AES_256_XTS));
        assert!(is_valid_crypto_type(MAX_CRYPTO_KEY_LEN, &ADIANTUM));
        assert!(is_valid_crypto_type(MAX_CRYPTO_KEY_LEN, &AES_128_CBC));
        assert!(is_valid_crypto_type(MAX_CRYPTO_KEY_LEN, &LEGACY_AES_256_XTS));
        assert!(!is_valid_crypto_type(32, &AES_256_XTS));
        assert!(validate_supported_crypto_types(
            MAX_CRYPTO_KEY_LEN,
            SUPPORTED_CRYPTO_TYPES
        ));
        assert!(validate_supported_crypto_types(
            MAX_CRYPTO_KEY_LEN,
            SUPPORTED_METADATA_CRYPTO_TYPES
        ));

        let found = lookup_crypto_algorithm(SUPPORTED_METADATA_CRYPTO_TYPES, &AES_256_XTS, "adiantum");
        assert_eq!(*found, ADIANTUM);
        let fallback = lookup_crypto_algorithm(SUPPORTED_METADATA_CRYPTO_TYPES, &AES_256_XTS, "unknown");
        assert_eq!(*fallback, AES_256_XTS);
    }

    #[test]
    fn test_ffi_crypto_type_keysize() {
        let cases: &[(&[u8], i32)] = &[
            (b"aes-256-xts", 64),
            (b"adiantum", 32),
            (b"AES-128-CBC", 16),
            (b"aes-128-cbc", -1),
            (b"AES-256-XTS", -1),
            (b"chacha20", -1),
            (b"", -1),
        ];
        for &(name, expected) in cases {
            let got = yasvara_vold_crypto_type_keysize(name.as_ptr(), name.len());
            assert_eq!(got, expected, "failed for {:?}", std::str::from_utf8(name));
        }
        assert_eq!(yasvara_vold_crypto_type_keysize(ptr::null(), 0), -1);
        assert_eq!(yasvara_vold_crypto_type_keysize(ptr::null(), 5), -1);
        let invalid_utf8 = [0xffu8, 0xfe];
        assert_eq!(
            yasvara_vold_crypto_type_keysize(invalid_utf8.as_ptr(), invalid_utf8.len()),
            -1
        );
    }

    #[test]
    fn test_ffi_keystorage_parse_version() {
        assert_eq!(yasvara_vold_keystorage_parse_version(b"1".as_ptr(), 1), 1);
        assert_eq!(yasvara_vold_keystorage_parse_version(b"0".as_ptr(), 1), 0);
        assert_eq!(
            yasvara_vold_keystorage_parse_version(b" 1\r\n".as_ptr(), 4),
            1
        );
        assert_eq!(
            yasvara_vold_keystorage_parse_version(b"2147483647".as_ptr(), 10),
            i32::MAX
        );
        // Overflow i32::MAX
        assert_eq!(
            yasvara_vold_keystorage_parse_version(b"2147483648".as_ptr(), 10),
            -1
        );
        // Negative, signed, empty, garbage, null
        assert_eq!(yasvara_vold_keystorage_parse_version(b"-1".as_ptr(), 2), -1);
        assert_eq!(yasvara_vold_keystorage_parse_version(b"+1".as_ptr(), 2), -1);
        assert_eq!(yasvara_vold_keystorage_parse_version(b"1a".as_ptr(), 2), -1);
        assert_eq!(yasvara_vold_keystorage_parse_version(b"".as_ptr(), 0), -1);
        assert_eq!(yasvara_vold_keystorage_parse_version(b"   ".as_ptr(), 3), -1);
        assert_eq!(yasvara_vold_keystorage_parse_version(ptr::null(), 4), -1);
    }

    #[test]
    fn test_ffi_keystorage_parse_stretching() {
        let (mut kind, mut n, mut r, mut p) = (-1i32, 99u32, 99u32, 99u32);

        assert!(yasvara_vold_keystorage_parse_stretching(
            b"nopassword".as_ptr(),
            10,
            &mut kind,
            &mut n,
            &mut r,
            &mut p
        ));
        assert_eq!((kind, n, r, p), (STRETCHING_KIND_NOPASSWORD, 0, 0, 0));

        assert!(yasvara_vold_keystorage_parse_stretching(
            b"default_key\n".as_ptr(),
            12,
            &mut kind,
            &mut n,
            &mut r,
            &mut p
        ));
        assert_eq!((kind, n, r, p), (STRETCHING_KIND_DEFAULT_KEY, 0, 0, 0));

        assert!(yasvara_vold_keystorage_parse_stretching(
            b"scrypt:15:8:1".as_ptr(),
            13,
            &mut kind,
            &mut n,
            &mut r,
            &mut p
        ));
        assert_eq!((kind, n, r, p), (STRETCHING_KIND_SCRYPT, 15, 8, 1));

        assert!(yasvara_vold_keystorage_parse_stretching(
            b"  scrypt:16384:8:1\r\n".as_ptr(),
            20,
            &mut kind,
            &mut n,
            &mut r,
            &mut p
        ));
        assert_eq!((kind, n, r, p), (STRETCHING_KIND_SCRYPT, 16384, 8, 1));

        // Null out pointers must not crash
        assert!(yasvara_vold_keystorage_parse_stretching(
            b"scrypt:15:8:1".as_ptr(),
            13,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut()
        ));

        // Invalid stretching headers
        let invalid: &[&[u8]] = &[
            b"",
            b"scrypt",
            b"scrypt:15:8",
            b"scrypt:15:8:1:2",
            b"scrypt:0:8:1",
            b"scrypt:15:0:1",
            b"scrypt:15:8:0",
            b"scrypt:-1:8:1",
            b"scrypt:15:a:1",
            b"scrypt:4294967296:8:1",
            b"pbkdf2:1000",
        ];
        for &inp in invalid {
            assert!(
                !yasvara_vold_keystorage_parse_stretching(
                    inp.as_ptr(),
                    inp.len(),
                    &mut kind,
                    &mut n,
                    &mut r,
                    &mut p
                ),
                "expected failure for {:?}",
                std::str::from_utf8(inp)
            );
        }
        assert!(!yasvara_vold_keystorage_parse_stretching(
            ptr::null(),
            5,
            &mut kind,
            &mut n,
            &mut r,
            &mut p
        ));
    }

    #[test]
    fn test_key_dir_paths_builder() {
        let dir = KeyDirPaths::new("/data/misc/vold/user_keys/de/0///").unwrap();
        assert_eq!(dir.base_dir(), "/data/misc/vold/user_keys/de/0");
        assert_eq!(dir.version_path(), "/data/misc/vold/user_keys/de/0/version");
        assert_eq!(
            dir.encrypted_key_path(),
            "/data/misc/vold/user_keys/de/0/encrypted_key"
        );
        assert_eq!(
            dir.keymaster_key_blob_path(),
            "/data/misc/vold/user_keys/de/0/keymaster_key_blob"
        );
        assert_eq!(
            dir.keymaster_key_blob_upgraded_path(),
            "/data/misc/vold/user_keys/de/0/keymaster_key_blob_upgraded"
        );
        assert_eq!(
            dir.secdiscardable_path(),
            "/data/misc/vold/user_keys/de/0/secdiscardable"
        );
        assert_eq!(
            dir.stretching_path(),
            "/data/misc/vold/user_keys/de/0/stretching"
        );
        assert_eq!(dir.salt_path(), "/data/misc/vold/user_keys/de/0/salt");

        assert_eq!(dir.child(".."), None);
        assert_eq!(dir.child("."), None);
        assert_eq!(dir.child("a/b"), None);
        assert_eq!(dir.child(""), None);
        assert!(KeyDirPaths::new("").is_none());
        assert!(KeyDirPaths::new("/bad\0path").is_none());

        let root = KeyDirPaths::new("/").unwrap();
        assert_eq!(root.version_path(), "/version");
    }

    #[test]
    fn test_ffi_key_validate_raw_ref_and_hex() {
        assert!(yasvara_vold_key_validate_raw_ref(1, 8));
        assert!(!yasvara_vold_key_validate_raw_ref(1, 16));
        assert!(!yasvara_vold_key_validate_raw_ref(1, 0));

        assert!(yasvara_vold_key_validate_raw_ref(2, 16));
        assert!(!yasvara_vold_key_validate_raw_ref(2, 8));
        assert!(!yasvara_vold_key_validate_raw_ref(2, 32));

        assert!(!yasvara_vold_key_validate_raw_ref(0, 8));
        assert!(!yasvara_vold_key_validate_raw_ref(3, 16));
        assert!(!yasvara_vold_key_validate_raw_ref(-1, 8));

        let raw = [0x01u8, 0x23, 0xab, 0xcd, 0x00, 0xff, 0x10, 0x9e];
        assert_eq!(key_ref_to_hex(&raw), "0123abcd00ff109e");
    }
}
