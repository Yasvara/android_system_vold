// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Zero-allocation fscrypt option parser, policy mode mapper, user ID validator,
//! and dm-default-key metadata cipher validator for AOSP `vold` on Yasvara OS 17
//! (Poco F7 `onyx` / SM8735 / Cortex-A720 ARMv9.2).
//!
//! Pure Rust `std` implementation with zero external crate dependencies and
//! panic-free `extern "C"` FFI entry points matching `libfscrypt` (`fscrypt.cpp`),
//! `vold/FsCrypt.cpp`, and `vold/MetadataCrypt.cpp`.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::slice;
use std::str;

// ---------------------------------------------------------------------------
// Linux <linux/fscrypt.h> encryption modes & legacy Android mode extensions
// ---------------------------------------------------------------------------

/// Linux `FSCRYPT_MODE_AES_256_XTS` (contents encryption).
pub const FSCRYPT_MODE_AES_256_XTS: u8 = 1;
/// Linux `FSCRYPT_MODE_AES_256_CTS` (filenames encryption).
pub const FSCRYPT_MODE_AES_256_CTS: u8 = 4;
/// Linux `FSCRYPT_MODE_ADIANTUM` (contents & filenames encryption).
pub const FSCRYPT_MODE_ADIANTUM: u8 = 9;
/// Linux `FSCRYPT_MODE_AES_256_HCTR2` (filenames encryption, Android 14+).
pub const FSCRYPT_MODE_AES_256_HCTR2: u8 = 10;
/// Legacy Android non-upstream `FSCRYPT_MODE_AES_256_HEH`.
pub const FSCRYPT_MODE_AES_256_HEH: u8 = 126;
/// Legacy Android non-upstream `FSCRYPT_MODE_PRIVATE` (`ice`).
pub const FSCRYPT_MODE_PRIVATE: u8 = 127;

// ---------------------------------------------------------------------------
// Linux <linux/fscrypt.h> policy flags
// ---------------------------------------------------------------------------

/// 4-byte filename padding (`FSCRYPT_POLICY_FLAGS_PAD_4`).
pub const FSCRYPT_POLICY_FLAGS_PAD_4: u8 = 0x00;
/// 8-byte filename padding (`FSCRYPT_POLICY_FLAGS_PAD_8`).
pub const FSCRYPT_POLICY_FLAGS_PAD_8: u8 = 0x01;
/// 16-byte filename padding (`FSCRYPT_POLICY_FLAGS_PAD_16`).
pub const FSCRYPT_POLICY_FLAGS_PAD_16: u8 = 0x02;
/// 32-byte filename padding (`FSCRYPT_POLICY_FLAGS_PAD_32`).
pub const FSCRYPT_POLICY_FLAGS_PAD_32: u8 = 0x03;
/// Mask for filename padding bits (`FSCRYPT_POLICY_FLAGS_PAD_MASK`).
pub const FSCRYPT_POLICY_FLAGS_PAD_MASK: u8 = 0x03;
/// Direct-key IV derivation (`FSCRYPT_POLICY_FLAG_DIRECT_KEY`, used by Adiantum).
pub const FSCRYPT_POLICY_FLAG_DIRECT_KEY: u8 = 0x04;
/// Inline-crypto 64-bit IV_INO_LBLK (`FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64`).
pub const FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64: u8 = 0x08;
/// eMMC 32-bit DUN IV_INO_LBLK (`FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32`).
pub const FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32: u8 = 0x10;

/// Android Q API level threshold for default v1 vs v2 fscrypt policies.
pub const ANDROID_API_Q: u32 = 29;
/// Default target API level for Yasvara OS 17 (Android 17 / SM8735).
pub const DEFAULT_FIRST_API_LEVEL: u32 = 35;

/// Android `AID_USER_OFFSET` (`100_000`) used to compute `uid = user_id * 100_000 + app_id`.
pub const AID_USER_OFFSET: i32 = 100_000;
/// Maximum concrete Android `userid_t` that does not overflow signed 32-bit `uid_t` (`21474`).
pub const MAX_VALID_USER_ID: i32 = i32::MAX / AID_USER_OFFSET;

/// Upper bound on option/cipher string length accepted across FFI to guard against bogus lengths.
const MAX_FFI_STR_LEN: usize = 512;

/// FFI-compatible fscrypt policy options structure.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoldFscryptOptions {
    pub version: u8,
    pub contents_mode: u8,
    pub filenames_mode: u8,
    pub flags: u8,
    pub use_hw_wrapped_key: bool,
}

impl Default for VoldFscryptOptions {
    fn default() -> Self {
        Self {
            version: 0,
            contents_mode: 0,
            filenames_mode: 0,
            flags: 0,
            use_hw_wrapped_key: false,
        }
    }
}

/// Hardware/raw key type mirroring `android::fscrypt::KeyType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FscryptKeyType {
    Raw,
    HwWrappedV0,
    HwWrapped,
}

/// Full parsed fscrypt options including extended Android 14+ fields (`dusize_4k`, key version).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedFscryptOptions {
    pub options: VoldFscryptOptions,
    pub key_type: FscryptKeyType,
    pub dusize_4k: bool,
}

/// Supported `dm-default-key` metadata encryption ciphers from `vold/CryptoType.h` &
/// `vold/MetadataCrypt.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataCipher {
    Aes256Xts,
    Adiantum,
    LegacyAes256Xts,
}

impl MetadataCipher {
    /// Fstab / property configuration name.
    pub const fn config_name(self) -> &'static str {
        match self {
            Self::Aes256Xts | Self::LegacyAes256Xts => "aes-256-xts",
            Self::Adiantum => "adiantum",
        }
    }

    /// Kernel `dm-default-key` target cipher string.
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::Aes256Xts => "aes-xts-plain64",
            Self::Adiantum => "xchacha12,aes-adiantum-plain64",
            Self::LegacyAes256Xts => "AES-256-XTS",
        }
    }

    /// Key size in bytes.
    pub const fn key_size(self) -> usize {
        match self {
            Self::Aes256Xts | Self::LegacyAes256Xts => 64,
            Self::Adiantum => 32,
        }
    }
}

/// Parsed `dm-default-key` metadata encryption options from `vold/MetadataCrypt.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetadataCryptoOptions {
    pub cipher: MetadataCipher,
    pub key_type: FscryptKeyType,
    pub use_legacy_options_format: bool,
    pub set_dun: bool,
}

/// Map a contents encryption mode name to its Linux/Android `FSCRYPT_MODE_*` constant.
#[inline]
pub fn lookup_contents_mode(name: &str) -> Option<u8> {
    match name {
        "aes-256-xts" | "software" => Some(FSCRYPT_MODE_AES_256_XTS),
        "adiantum" => Some(FSCRYPT_MODE_ADIANTUM),
        "ice" => Some(FSCRYPT_MODE_PRIVATE),
        _ => None,
    }
}

/// Map a filenames encryption mode name to its Linux/Android `FSCRYPT_MODE_*` constant.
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

/// Returns `true` if `s` contains no NUL bytes or ASCII control characters.
#[inline]
fn is_clean_option_str(s: &str) -> bool {
    !s.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f)
}

/// Parse an fscrypt option string (`ro.crypto.volume.options` or fstab `fileencryption=` value)
/// using the specified `first_api_level` semantics (matching `libfscrypt::ParseOptionsForApiLevel`).
pub fn parse_fscrypt_options_for_api_level(
    first_api_level: u32,
    raw: &str,
) -> Option<ParsedFscryptOptions> {
    if !is_clean_option_str(raw) {
        return None;
    }

    // Allow either the raw option value ("aes-256-xts:aes-256-cts:v2+...") or an fstab token
    // prefixed with "fileencryption=".
    let opt_str = raw.strip_prefix("fileencryption=").unwrap_or(raw);

    let mut parts_iter = opt_str.split(':');
    let part0 = parts_iter.next().unwrap_or("");
    let part1 = parts_iter.next();
    let part2 = parts_iter.next();
    // More than 3 colon-separated parts is invalid.
    if parts_iter.next().is_some() {
        return None;
    }

    // 1. Contents encryption mode (defaults to AES-256-XTS).
    let contents_mode = if part0.is_empty() {
        FSCRYPT_MODE_AES_256_XTS
    } else {
        lookup_contents_mode(part0)?
    };

    // 2. Filenames encryption mode (defaults to Adiantum if contents is Adiantum, else AES-256-CTS).
    let default_filenames = if contents_mode == FSCRYPT_MODE_ADIANTUM {
        FSCRYPT_MODE_ADIANTUM
    } else {
        FSCRYPT_MODE_AES_256_CTS
    };
    let filenames_mode = match part1 {
        Some(p1) if !p1.is_empty() => lookup_filenames_mode(p1)?,
        _ => default_filenames,
    };

    // 3. Policy version and '+'-separated flags.
    let mut version: u8 = if first_api_level > ANDROID_API_Q { 2 } else { 1 };
    let mut flags: u8 = 0;
    let mut key_type = FscryptKeyType::Raw;
    let mut dusize_4k = false;

    if let Some(p2) = part2 {
        if !p2.is_empty() {
            for flag in p2.split('+') {
                match flag {
                    "v1" => version = 1,
                    "v2" => version = 2,
                    "inlinecrypt_optimized" => flags |= FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64,
                    "emmc_optimized" => flags |= FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32,
                    "wrappedkey_v0" => key_type = FscryptKeyType::HwWrappedV0,
                    "wrappedkey" => key_type = FscryptKeyType::HwWrapped,
                    "dusize_4k" => dusize_4k = true,
                    _ => return None,
                }
            }
        }
    }

    // 4. Filename padding policy (PAD_4 only for legacy API <= Q + v1 + AES-256-CTS, else PAD_16).
    if first_api_level <= ANDROID_API_Q
        && version == 1
        && filenames_mode == FSCRYPT_MODE_AES_256_CTS
    {
        flags |= FSCRYPT_POLICY_FLAGS_PAD_4;
    } else {
        flags |= FSCRYPT_POLICY_FLAGS_PAD_16;
    }

    // 5. Adiantum must be used for both contents and filenames, and implies DIRECT_KEY.
    if contents_mode == FSCRYPT_MODE_ADIANTUM {
        if filenames_mode != FSCRYPT_MODE_ADIANTUM {
            return None;
        }
        flags |= FSCRYPT_POLICY_FLAG_DIRECT_KEY;
    } else if filenames_mode == FSCRYPT_MODE_ADIANTUM {
        return None;
    }

    // 6. IV generation methods (IV_INO_LBLK_64, IV_INO_LBLK_32, DIRECT_KEY) are mutually exclusive.
    let iv_methods = u8::from((flags & FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64) != 0)
        + u8::from((flags & FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32) != 0)
        + u8::from((flags & FSCRYPT_POLICY_FLAG_DIRECT_KEY) != 0);
    if iv_methods > 1 {
        return None;
    }

    let use_hw_wrapped_key = !matches!(key_type, FscryptKeyType::Raw);

    Some(ParsedFscryptOptions {
        options: VoldFscryptOptions {
            version,
            contents_mode,
            filenames_mode,
            flags,
            use_hw_wrapped_key,
        },
        key_type,
        dusize_4k,
    })
}

/// Parse an fscrypt option string using Yasvara OS 17 (API 35+, v2 / PAD_16) defaults.
#[inline]
pub fn parse_fscrypt_options(opt_str: &str) -> Option<VoldFscryptOptions> {
    parse_fscrypt_options_for_api_level(DEFAULT_FIRST_API_LEVEL, opt_str).map(|p| p.options)
}

/// Parse a `dm-default-key` metadata encryption option string matching `MetadataCrypt.cpp`'s
/// `parse_options` (format: `[cipher][:wrappedkey_v0|wrappedkey]`).
pub fn parse_metadata_options(raw: &str) -> Option<MetadataCryptoOptions> {
    if !is_clean_option_str(raw) {
        return None;
    }

    let opt_str = raw.strip_prefix("metadata_encryption=").unwrap_or(raw);

    let mut parts = opt_str.split(':');
    let cipher_part = parts.next().unwrap_or("");
    let flag_part = parts.next();
    if parts.next().is_some() {
        return None;
    }

    let cipher = match cipher_part {
        "" | "aes-256-xts" => MetadataCipher::Aes256Xts,
        "adiantum" => MetadataCipher::Adiantum,
        _ => return None,
    };

    let key_type = match flag_part {
        None => FscryptKeyType::Raw,
        Some("wrappedkey_v0") => FscryptKeyType::HwWrappedV0,
        Some("wrappedkey") => FscryptKeyType::HwWrapped,
        Some(_) => return None,
    };

    Some(MetadataCryptoOptions {
        cipher,
        key_type,
        use_legacy_options_format: false,
        set_dun: true,
    })
}

/// Validate a `dm-default-key` cipher or `metadata_encryption=` cipher/option specification.
///
/// Accepts:
/// - Config cipher names from `vold/MetadataCrypt.cpp`: `"aes-256-xts"`, `"adiantum"`,
///   optionally followed by `":wrappedkey_v0"` or `":wrappedkey"`.
/// - Kernel `dm-default-key` target cipher names from `vold/CryptoType.h`:
///   `"aes-xts-plain64"`, `"xchacha12,aes-adiantum-plain64"`, `"AES-256-XTS"`.
pub fn validate_metadata_cipher(cipher: &str) -> bool {
    if cipher.is_empty() || !is_clean_option_str(cipher) {
        return false;
    }

    // Kernel dm-default-key target cipher names (exact match, no option suffix).
    if matches!(
        cipher,
        "aes-xts-plain64" | "xchacha12,aes-adiantum-plain64" | "AES-256-XTS"
    ) {
        return true;
    }

    // Config cipher or cipher:wrappedkey[_v0] option string (non-empty cipher name required).
    let stripped = cipher.strip_prefix("metadata_encryption=").unwrap_or(cipher);
    let mut parts = stripped.split(':');
    let cipher_name = match parts.next() {
        Some(c) if !c.is_empty() => c,
        _ => return false,
    };
    let flag_part = parts.next();
    if parts.next().is_some() {
        return false;
    }

    if !matches!(cipher_name, "aes-256-xts" | "adiantum") {
        return false;
    }

    match flag_part {
        None | Some("wrappedkey_v0") | Some("wrappedkey") => true,
        Some(_) => false,
    }
}

/// Validate a concrete Android `userid_t` for fscrypt key/storage operations.
///
/// Rejects negative sentinel user IDs (`USER_ALL = -1`, `USER_CURRENT = -2`,
/// `USER_CURRENT_OR_SELF = -3`, `USER_NULL = -10000`) and values that would overflow
/// `user_id * AID_USER_OFFSET` (`> 21474`).
#[inline]
pub const fn is_valid_user_id(user_id: i32) -> bool {
    user_id >= 0 && user_id <= MAX_VALID_USER_ID
}

// ---------------------------------------------------------------------------
// Helper for safe FFI byte-slice decoding (zero-panic, bounded length)
// ---------------------------------------------------------------------------

#[inline]
unsafe fn ffi_bytes_to_str<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if len > MAX_FFI_STR_LEN {
        return None;
    }
    if len == 0 {
        if ptr.is_null() {
            return None;
        }
        return Some("");
    }
    if ptr.is_null() {
        return None;
    }
    let bytes = slice::from_raw_parts(ptr, len);
    str::from_utf8(bytes).ok()
}

// ---------------------------------------------------------------------------
// Exported C FFI surface (never panics across FFI)
// ---------------------------------------------------------------------------

/// Parse a `ro.crypto.volume.options` or fstab `fileencryption=` option string into
/// `VoldFscryptOptions`.
///
/// Returns `true` on success and writes the parsed options to `*out`.
/// Returns `false` if `opt_str` or `out` is null, `len` exceeds bounds, the input is not
/// valid UTF-8, or the option string is malformed. Leaves `*out` untouched on error.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_fscrypt_parse_options(
    opt_str: *const u8,
    len: usize,
    out: *mut VoldFscryptOptions,
) -> bool {
    if out.is_null() {
        return false;
    }
    let s = match ffi_bytes_to_str(opt_str, len) {
        Some(v) => v,
        None => return false,
    };
    match parse_fscrypt_options(s) {
        Some(parsed) => {
            out.write(parsed);
            true
        }
        None => false,
    }
}

/// Return `true` if `user_id` is a valid concrete Android `userid_t` (`0..=21474`).
#[no_mangle]
pub extern "C" fn yasvara_vold_fscrypt_is_valid_user_id(user_id: i32) -> bool {
    is_valid_user_id(user_id)
}

/// Validate a `dm-default-key` metadata encryption cipher or `cipher:flag` string.
///
/// Returns `false` on null pointers, empty/oversized inputs, invalid UTF-8, or
/// unsupported cipher/option combinations.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_metadata_validate_cipher(
    cipher: *const u8,
    len: usize,
) -> bool {
    if len == 0 {
        return false;
    }
    let s = match ffi_bytes_to_str(cipher, len) {
        Some(v) => v,
        None => return false,
    };
    validate_metadata_cipher(s)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sm8735_android17_fileencryption_wrappedkey_v0() {
        let s = "aes-256-xts:aes-256-cts:v2+inlinecrypt_optimized+wrappedkey_v0";
        let parsed = parse_fscrypt_options_for_api_level(35, s).expect("valid SM8735 options");
        assert_eq!(parsed.options.version, 2);
        assert_eq!(parsed.options.contents_mode, FSCRYPT_MODE_AES_256_XTS);
        assert_eq!(parsed.options.filenames_mode, FSCRYPT_MODE_AES_256_CTS);
        assert_eq!(
            parsed.options.flags,
            FSCRYPT_POLICY_FLAGS_PAD_16 | FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64
        );
        assert!(parsed.options.use_hw_wrapped_key);
        assert_eq!(parsed.key_type, FscryptKeyType::HwWrappedV0);
        assert!(!parsed.dusize_4k);
    }

    #[test]
    fn test_sm8735_android17_hctr2_wrappedkey_dusize4k() {
        let s = "fileencryption=aes-256-xts:aes-256-hctr2:v2+inlinecrypt_optimized+wrappedkey+dusize_4k";
        let parsed = parse_fscrypt_options_for_api_level(36, s).expect("valid Android 17 options");
        assert_eq!(parsed.options.version, 2);
        assert_eq!(parsed.options.contents_mode, FSCRYPT_MODE_AES_256_XTS);
        assert_eq!(parsed.options.filenames_mode, FSCRYPT_MODE_AES_256_HCTR2);
        assert_eq!(
            parsed.options.flags,
            FSCRYPT_POLICY_FLAGS_PAD_16 | FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64
        );
        assert!(parsed.options.use_hw_wrapped_key);
        assert_eq!(parsed.key_type, FscryptKeyType::HwWrapped);
        assert!(parsed.dusize_4k);
    }

    #[test]
    fn test_default_shorthand_strings_api30_plus() {
        let defaults = [
            "",
            ":",
            "::",
            "software",
            "aes-256-xts",
            "aes-256-xts:",
            "aes-256-xts::",
            "aes-256-xts:aes-256-cts",
            "aes-256-xts:aes-256-cts:",
            ":aes-256-cts",
            ":aes-256-cts:",
            "::v2",
        ];
        for s in defaults {
            let opt = parse_fscrypt_options(s).unwrap_or_else(|| panic!("failed on {s:?}"));
            assert_eq!(opt.version, 2, "input={s:?}");
            assert_eq!(opt.contents_mode, FSCRYPT_MODE_AES_256_XTS, "input={s:?}");
            assert_eq!(opt.filenames_mode, FSCRYPT_MODE_AES_256_CTS, "input={s:?}");
            assert_eq!(opt.flags, FSCRYPT_POLICY_FLAGS_PAD_16, "input={s:?}");
            assert!(!opt.use_hw_wrapped_key, "input={s:?}");
        }
    }

    #[test]
    fn test_legacy_api29_v1_pad4_and_ice_heh() {
        let p = parse_fscrypt_options_for_api_level(29, "aes-256-xts:aes-256-cts").unwrap();
        assert_eq!(p.options.version, 1);
        assert_eq!(p.options.flags, FSCRYPT_POLICY_FLAGS_PAD_4);

        // Explicit v1 on API 30+ still uses PAD_16 per libfscrypt.
        let p30 = parse_fscrypt_options_for_api_level(30, "::v1").unwrap();
        assert_eq!(p30.options.version, 1);
        assert_eq!(p30.options.flags, FSCRYPT_POLICY_FLAGS_PAD_16);

        let ice_heh = parse_fscrypt_options_for_api_level(29, "ice:aes-256-heh").unwrap();
        assert_eq!(ice_heh.options.contents_mode, FSCRYPT_MODE_PRIVATE);
        assert_eq!(ice_heh.options.filenames_mode, FSCRYPT_MODE_AES_256_HEH);
        assert_eq!(ice_heh.options.flags, FSCRYPT_POLICY_FLAGS_PAD_16);
    }

    #[test]
    fn test_adiantum_and_emmc_optimized() {
        let ad = parse_fscrypt_options("adiantum").unwrap();
        assert_eq!(ad.version, 2);
        assert_eq!(ad.contents_mode, FSCRYPT_MODE_ADIANTUM);
        assert_eq!(ad.filenames_mode, FSCRYPT_MODE_ADIANTUM);
        assert_eq!(
            ad.flags,
            FSCRYPT_POLICY_FLAGS_PAD_16 | FSCRYPT_POLICY_FLAG_DIRECT_KEY
        );
        assert!(!ad.use_hw_wrapped_key);

        let emmc = parse_fscrypt_options("::emmc_optimized").unwrap();
        assert_eq!(
            emmc.flags,
            FSCRYPT_POLICY_FLAGS_PAD_16 | FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32
        );
    }

    #[test]
    fn test_malformed_fscrypt_options_rejected() {
        let invalid = [
            "blah",
            "ice:blah",
            "adiantum:aes-256-cts",
            "aes-256-xts:adiantum",
            "::inlinecrypt_optimized+emmc_optimized",
            "adiantum::inlinecrypt_optimized",
            "adiantum::emmc_optimized",
            "aes-256-xts:aes-256-cts:v2:",
            "aes-256-xts:aes-256-cts:v2:extra",
            "aes-256-xts:aes-256-cts:blah",
            "aes-256-xts:aes-256-cts:v3",
            "aes-256-xts:aes-256-cts:v2+",
            "aes-256-xts:aes-256-cts:+v2",
            "aes-256-xts:aes-256-cts:v2++wrappedkey_v0",
            "aes-256-xts\0:aes-256-cts:v2",
            "aes-256-xts:aes-256-cts:v2\n",
        ];
        for s in invalid {
            assert!(
                parse_fscrypt_options(s).is_none(),
                "expected malformed option {s:?} to fail"
            );
        }
    }

    #[test]
    fn test_metadata_dm_default_key_parser_and_validator() {
        let m1 = parse_metadata_options("aes-256-xts:wrappedkey_v0").unwrap();
        assert_eq!(m1.cipher, MetadataCipher::Aes256Xts);
        assert_eq!(m1.cipher.kernel_name(), "aes-xts-plain64");
        assert_eq!(m1.cipher.key_size(), 64);
        assert_eq!(m1.key_type, FscryptKeyType::HwWrappedV0);
        assert!(m1.set_dun);

        let m2 = parse_metadata_options("adiantum:wrappedkey").unwrap();
        assert_eq!(m2.cipher, MetadataCipher::Adiantum);
        assert_eq!(m2.cipher.kernel_name(), "xchacha12,aes-adiantum-plain64");
        assert_eq!(m2.cipher.key_size(), 32);
        assert_eq!(m2.key_type, FscryptKeyType::HwWrapped);

        let m_def = parse_metadata_options("").unwrap();
        assert_eq!(m_def.cipher, MetadataCipher::Aes256Xts);
        assert_eq!(m_def.key_type, FscryptKeyType::Raw);

        // Valid cipher strings for FFI validator
        for valid in [
            "aes-256-xts",
            "adiantum",
            "aes-256-xts:wrappedkey_v0",
            "aes-256-xts:wrappedkey",
            "adiantum:wrappedkey_v0",
            "metadata_encryption=aes-256-xts:wrappedkey_v0",
            "aes-xts-plain64",
            "xchacha12,aes-adiantum-plain64",
            "AES-256-XTS",
        ] {
            assert!(
                validate_metadata_cipher(valid),
                "expected valid metadata cipher {valid:?}"
            );
        }

        // Invalid cipher strings
        for bad in [
            "",
            ":wrappedkey_v0",
            "aes-128-xts",
            "aes-256-cbc",
            "aes-256-xts:unknown",
            "aes-256-xts:wrappedkey_v0:extra",
            "aes-xts-plain64:wrappedkey_v0",
            "aes-256-xts ",
            "aes-256-xts\0",
        ] {
            assert!(
                !validate_metadata_cipher(bad),
                "expected invalid metadata cipher {bad:?}"
            );
        }
    }

    #[test]
    fn test_user_id_validation() {
        assert!(yasvara_vold_fscrypt_is_valid_user_id(0));
        assert!(yasvara_vold_fscrypt_is_valid_user_id(10));
        assert!(yasvara_vold_fscrypt_is_valid_user_id(11));
        assert!(yasvara_vold_fscrypt_is_valid_user_id(999));
        assert!(yasvara_vold_fscrypt_is_valid_user_id(MAX_VALID_USER_ID));

        assert!(!yasvara_vold_fscrypt_is_valid_user_id(-1));
        assert!(!yasvara_vold_fscrypt_is_valid_user_id(-2));
        assert!(!yasvara_vold_fscrypt_is_valid_user_id(-3));
        assert!(!yasvara_vold_fscrypt_is_valid_user_id(-10000));
        assert!(!yasvara_vold_fscrypt_is_valid_user_id(i32::MIN));
        assert!(!yasvara_vold_fscrypt_is_valid_user_id(MAX_VALID_USER_ID + 1));
        assert!(!yasvara_vold_fscrypt_is_valid_user_id(i32::MAX));
    }

    #[test]
    fn test_ffi_entry_points_and_safety() {
        let s = b"aes-256-xts:aes-256-cts:v2+inlinecrypt_optimized+wrappedkey_v0";
        let mut out = VoldFscryptOptions::default();

        unsafe {
            assert!(yasvara_vold_fscrypt_parse_options(s.as_ptr(), s.len(), &mut out));
            assert_eq!(out.version, 2);
            assert_eq!(out.contents_mode, FSCRYPT_MODE_AES_256_XTS);
            assert_eq!(out.filenames_mode, FSCRYPT_MODE_AES_256_CTS);
            assert_eq!(
                out.flags,
                FSCRYPT_POLICY_FLAGS_PAD_16 | FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64
            );
            assert!(out.use_hw_wrapped_key);

            // Null pointers and invalid inputs must return false without panicking or clobbering `out`.
            let saved = out;
            assert!(!yasvara_vold_fscrypt_parse_options(std::ptr::null(), 10, &mut out));
            assert!(!yasvara_vold_fscrypt_parse_options(s.as_ptr(), s.len(), std::ptr::null_mut()));
            assert!(!yasvara_vold_fscrypt_parse_options(s.as_ptr(), MAX_FFI_STR_LEN + 1, &mut out));
            let bad_utf8: [u8; 3] = [0xff, 0xfe, 0xfd];
            assert!(!yasvara_vold_fscrypt_parse_options(bad_utf8.as_ptr(), bad_utf8.len(), &mut out));
            assert_eq!(out, saved);

            // Metadata cipher FFI checks
            let c = b"aes-256-xts:wrappedkey_v0";
            assert!(yasvara_vold_metadata_validate_cipher(c.as_ptr(), c.len()));
            assert!(!yasvara_vold_metadata_validate_cipher(std::ptr::null(), 5));
            assert!(!yasvara_vold_metadata_validate_cipher(c.as_ptr(), 0));
            assert!(!yasvara_vold_metadata_validate_cipher(c.as_ptr(), MAX_FFI_STR_LEN + 1));
            assert!(!yasvara_vold_metadata_validate_cipher(bad_utf8.as_ptr(), bad_utf8.len()));
        }
    }
}
