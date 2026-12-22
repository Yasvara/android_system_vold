//! Handwritten AArch64 NEON SIMD validators and `blkid` key-value scanner for `vold`.
//!
//! Matches the exact semantics of:
//! - `android::vold::CheckArgumentId` (`VoldNativeServiceValidation.cpp`)
//! - `android::vold::CheckArgumentPath` (`VoldNativeServiceValidation.cpp`)
//! - `android::vold::CheckArgumentHex` (`VoldNativeServiceValidation.cpp`)
//! - `android::vold::CheckIncrementalPath` (`VoldNativeServiceValidation.cpp`)
//! - `android::vold::FindValue` (`Utils.cpp`)
//!
//! Zero external crates, zero heap allocations, panic-free FFI boundary.
//! Uses 16-byte AArch64 NEON SIMD on `target_arch = "aarch64"` (Cortex-A720 / ARMv9.2)
//! with an exact portable scalar fallback for non-AArch64 hosts.

#![deny(unsafe_op_in_unsafe_fn)]

extern crate core;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    uint8x16_t, vaddv_u8, vandq_u8, vceqq_u8, vcleq_u8, vdupq_n_u8, vget_high_u8, vget_low_u8,
    vld1q_u8, vmaxvq_u8, vminvq_u8, vorrq_u8, vsubq_u8,
};

/// Validation result codes.
pub const VOLD_VALID_OK: i32 = 0;
pub const VOLD_ERR_EMPTY: i32 = 1;
pub const VOLD_ERR_MALFORMED: i32 = 2;

/// Path-specific validation result codes (`CheckArgumentPath` / `CheckIncrementalPath`).
pub const VOLD_PATH_ERR_EMPTY: i32 = 1;
pub const VOLD_PATH_ERR_RELATIVE: i32 = 2;
pub const VOLD_PATH_ERR_SHADY: i32 = 3;
pub const VOLD_PATH_ERR_MALFORMED: i32 = 4;
pub const VOLD_PATH_ERR_NOT_ALLOWED: i32 = 5;

/// Matches `android::vold::IncrementalPathKind` in `VoldNativeServiceValidation.h`.
pub const INCREMENTAL_PATH_MOUNT_SOURCE: i32 = 0;
pub const INCREMENTAL_PATH_MOUNT_TARGET: i32 = 1;
pub const INCREMENTAL_PATH_BIND: i32 = 2;
pub const INCREMENTAL_PATH_ANY: i32 = 3;

const INCREMENTAL_MT_PREFIX: &[u8] = b"/data/incremental/MT_";
const INCREMENTAL_APP_PREFIX: &[u8] = b"/data/app/";
const INCREMENTAL_MOUNT_SUFFIX: &[u8] = b"/mount";
const INCREMENTAL_MOUNT_INFIX: &[u8] = b"/mount/";
const INCREMENTAL_BACKING_SUFFIX: &[u8] = b"/backing_store";
const INCREMENTAL_BACKING_INFIX: &[u8] = b"/backing_store/";

#[inline(always)]
unsafe fn slice_from_raw<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        Some(&[])
    } else if ptr.is_null() || len > isize::MAX as usize {
        None
    } else {
        Some(unsafe { core::slice::from_raw_parts(ptr, len) })
    }
}

#[inline(always)]
const fn is_valid_id_byte(b: u8) -> bool {
    let lower = b | 0x20;
    let is_alpha = lower.wrapping_sub(b'a') <= 25;
    // '0'..='9' (0x30..=0x39), ':' (0x3A), ';' (0x3B) form one contiguous range.
    let is_digit_colon_semi = b.wrapping_sub(b'0') <= 11;
    is_alpha || is_digit_colon_semi || b == b','
}

#[inline(always)]
const fn is_valid_hex_byte(b: u8) -> bool {
    let lower = b | 0x20;
    let is_hex_alpha = lower.wrapping_sub(b'a') <= 5;
    // '0'..='9' (0x30..=0x39), ':' (0x3A) form one contiguous range.
    let is_digit_colon = b.wrapping_sub(b'0') <= 10;
    is_hex_alpha || is_digit_colon || b == b'-'
}

#[inline(always)]
fn is_shady_at_slash(bytes: &[u8], pos: usize) -> bool {
    pos + 3 <= bytes.len()
        && bytes[pos + 1] == b'.'
        && bytes[pos + 2] == b'.'
        && (pos + 3 == bytes.len() || bytes[pos + 3] == b'/')
}

// ============================================================================
// AArch64 NEON 16-byte SIMD kernels
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
#[inline]
unsafe fn neon_movemask_u8(v: uint8x16_t) -> u16 {
    // Each lane in `v` is 0x00 or 0xFF. Map lane `i` to bit `i` of a u16 mask.
    const MASK_BITS: [u8; 16] = [
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
    ];
    unsafe {
        let bits = vld1q_u8(MASK_BITS.as_ptr());
        let masked = vandq_u8(v, bits);
        let lo = vaddv_u8(vget_low_u8(masked)) as u16;
        let hi = vaddv_u8(vget_high_u8(masked)) as u16;
        lo | (hi << 8)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn validate_id_neon(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;

    unsafe {
        let v_0x20 = vdupq_n_u8(0x20);
        let v_a = vdupq_n_u8(b'a');
        let v_25 = vdupq_n_u8(25);
        let v_0 = vdupq_n_u8(b'0');
        let v_11 = vdupq_n_u8(11);
        let v_comma = vdupq_n_u8(b',');

        while i + 16 <= len {
            let v = vld1q_u8(ptr.add(i));
            let lower = vorrq_u8(v, v_0x20);
            let is_alpha = vcleq_u8(vsubq_u8(lower, v_a), v_25);
            let is_digit_colon_semi = vcleq_u8(vsubq_u8(v, v_0), v_11);
            let is_comma = vceqq_u8(v, v_comma);
            let valid = vorrq_u8(vorrq_u8(is_alpha, is_digit_colon_semi), is_comma);
            if vminvq_u8(valid) == 0 {
                return false;
            }
            i += 16;
        }
    }

    while i < len {
        if !is_valid_id_byte(bytes[i]) {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn validate_hex_neon(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;

    unsafe {
        let v_0x20 = vdupq_n_u8(0x20);
        let v_a = vdupq_n_u8(b'a');
        let v_5 = vdupq_n_u8(5);
        let v_0 = vdupq_n_u8(b'0');
        let v_10 = vdupq_n_u8(10);
        let v_dash = vdupq_n_u8(b'-');

        while i + 16 <= len {
            let v = vld1q_u8(ptr.add(i));
            let lower = vorrq_u8(v, v_0x20);
            let is_hex_alpha = vcleq_u8(vsubq_u8(lower, v_a), v_5);
            let is_digit_colon = vcleq_u8(vsubq_u8(v, v_0), v_10);
            let is_dash = vceqq_u8(v, v_dash);
            let valid = vorrq_u8(vorrq_u8(is_hex_alpha, is_digit_colon), is_dash);
            if vminvq_u8(valid) == 0 {
                return false;
            }
            i += 16;
        }
    }

    while i < len {
        if !is_valid_hex_byte(bytes[i]) {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn scan_path_neon(bytes: &[u8]) -> i32 {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    let mut has_bad_byte = false;

    unsafe {
        let v_slash = vdupq_n_u8(b'/');
        let v_nul = vdupq_n_u8(0);
        let v_lf = vdupq_n_u8(b'\n');

        while i + 16 <= len {
            let v = vld1q_u8(ptr.add(i));

            // Detect NUL or LF, but defer returning ERR_MALFORMED so shady ("/../" or "/..")
            // preserves exact C++ precedence if it appears later in the path.
            if !has_bad_byte {
                let bad = vorrq_u8(vceqq_u8(v, v_nul), vceqq_u8(v, v_lf));
                if vmaxvq_u8(bad) != 0 {
                    has_bad_byte = true;
                }
            }

            let is_slash = vceqq_u8(v, v_slash);
            if vmaxvq_u8(is_slash) != 0 {
                let mut mask = neon_movemask_u8(is_slash);
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    if is_shady_at_slash(bytes, i + bit) {
                        return VOLD_PATH_ERR_SHADY;
                    }
                    mask &= mask - 1;
                }
            }

            i += 16;
        }
    }

    while i < len {
        let b = bytes[i];
        if b == 0 || b == b'\n' {
            has_bad_byte = true;
        } else if b == b'/' && is_shady_at_slash(bytes, i) {
            return VOLD_PATH_ERR_SHADY;
        }
        i += 1;
    }

    if has_bad_byte {
        VOLD_PATH_ERR_MALFORMED
    } else {
        VOLD_VALID_OK
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn memchr_neon(haystack: &[u8], needle: u8) -> Option<usize> {
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let mut i = 0usize;

    unsafe {
        let v_needle = vdupq_n_u8(needle);

        while i + 16 <= len {
            let v = vld1q_u8(ptr.add(i));
            let eq = vceqq_u8(v, v_needle);
            if vmaxvq_u8(eq) != 0 {
                let mask = neon_movemask_u8(eq);
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 16;
        }
    }

    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn contains_subslice_neon(haystack: &[u8], needle: &[u8]) -> bool {
    let nlen = needle.len();
    if nlen == 0 {
        return true;
    }
    if haystack.len() < nlen {
        return false;
    }

    let first = needle[0];
    let last = needle[nlen - 1];
    let ptr = haystack.as_ptr();
    let limit = haystack.len() - nlen + 1;
    let mut i = 0usize;

    unsafe {
        let v_first = vdupq_n_u8(first);
        let v_last = vdupq_n_u8(last);

        while i + 16 <= limit {
            let vf = vld1q_u8(ptr.add(i));
            let vl = vld1q_u8(ptr.add(i + nlen - 1));
            let cand = vandq_u8(vceqq_u8(vf, v_first), vceqq_u8(vl, v_last));
            if vmaxvq_u8(cand) != 0 {
                let mut mask = neon_movemask_u8(cand);
                while mask != 0 {
                    let pos = i + mask.trailing_zeros() as usize;
                    if &haystack[pos..pos + nlen] == needle {
                        return true;
                    }
                    mask &= mask - 1;
                }
            }
            i += 16;
        }
    }

    while i < limit {
        if haystack[i] == first
            && haystack[i + nlen - 1] == last
            && &haystack[i..i + nlen] == needle
        {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_unsafe)]
unsafe fn find_value_neon(raw: &[u8], key: &[u8]) -> Option<(usize, usize)> {
    let qual_len = key.len().checked_add(2)?;
    if raw.len() < qual_len {
        return None;
    }

    let first = if key.is_empty() { b'=' } else { key[0] };
    let ptr = raw.as_ptr();
    let limit = raw.len() - qual_len + 1;
    let mut i = 0usize;
    let mut matched_pos: Option<usize> = None;

    'search: {
        unsafe {
            let v_first = vdupq_n_u8(first);
            let v_quote = vdupq_n_u8(b'"');

            while i + 16 <= limit {
                let vf = vld1q_u8(ptr.add(i));
                let vq = vld1q_u8(ptr.add(i + qual_len - 1));
                let cand = vandq_u8(vceqq_u8(vf, v_first), vceqq_u8(vq, v_quote));
                if vmaxvq_u8(cand) != 0 {
                    let mut mask = neon_movemask_u8(cand);
                    while mask != 0 {
                        let pos = i + mask.trailing_zeros() as usize;
                        if (pos == 0 || raw[pos - 1] == b' ')
                            && raw[pos + key.len()] == b'='
                            && &raw[pos..pos + key.len()] == key
                        {
                            matched_pos = Some(pos);
                            break 'search;
                        }
                        mask &= mask - 1;
                    }
                }
                i += 16;
            }
        }

        while i < limit {
            if (i == 0 || raw[i - 1] == b' ')
                && raw[i + key.len()] == b'='
                && raw[i + key.len() + 1] == b'"'
                && &raw[i..i + key.len()] == key
            {
                matched_pos = Some(i);
                break 'search;
            }
            i += 1;
        }
    }

    let val_start = matched_pos? + qual_len;
    let rel_end = unsafe { memchr_neon(&raw[val_start..], b'"') }?;
    Some((val_start, rel_end))
}

// ============================================================================
// Portable scalar fallbacks (non-AArch64 hosts & unit-test cross-verification)
// ============================================================================

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn validate_id_scalar(bytes: &[u8]) -> bool {
    for &b in bytes {
        if !is_valid_id_byte(b) {
            return false;
        }
    }
    true
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn validate_hex_scalar(bytes: &[u8]) -> bool {
    for &b in bytes {
        if !is_valid_hex_byte(b) {
            return false;
        }
    }
    true
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn scan_path_scalar(bytes: &[u8]) -> i32 {
    let mut has_bad_byte = false;
    for (i, &b) in bytes.iter().enumerate() {
        if b == 0 || b == b'\n' {
            has_bad_byte = true;
        } else if b == b'/' && is_shady_at_slash(bytes, i) {
            return VOLD_PATH_ERR_SHADY;
        }
    }
    if has_bad_byte {
        VOLD_PATH_ERR_MALFORMED
    } else {
        VOLD_VALID_OK
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn contains_subslice_scalar(haystack: &[u8], needle: &[u8]) -> bool {
    let nlen = needle.len();
    if nlen == 0 {
        return true;
    }
    if haystack.len() < nlen {
        return false;
    }
    let first = needle[0];
    let last = needle[nlen - 1];
    let limit = haystack.len() - nlen + 1;
    let mut i = 0;
    while i < limit {
        if haystack[i] == first
            && haystack[i + nlen - 1] == last
            && &haystack[i..i + nlen] == needle
        {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn find_value_scalar(raw: &[u8], key: &[u8]) -> Option<(usize, usize)> {
    let qual_len = key.len().checked_add(2)?;
    if raw.len() < qual_len {
        return None;
    }
    let limit = raw.len() - qual_len + 1;
    let mut pos = 0;
    let mut matched = None;
    while pos < limit {
        if (pos == 0 || raw[pos - 1] == b' ')
            && raw[pos + key.len()] == b'='
            && raw[pos + key.len() + 1] == b'"'
            && &raw[pos..pos + key.len()] == key
        {
            matched = Some(pos);
            break;
        }
        pos += 1;
    }
    let val_start = matched? + qual_len;
    let mut end = val_start;
    while end < raw.len() {
        if raw[end] == b'"' {
            return Some((val_start, end - val_start));
        }
        end += 1;
    }
    None
}

// ============================================================================
// Architecture dispatch
// ============================================================================

#[inline(always)]
fn check_argument_id_slice(bytes: &[u8]) -> i32 {
    if bytes.is_empty() {
        return VOLD_ERR_EMPTY;
    }
    let ok = {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { validate_id_neon(bytes) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            validate_id_scalar(bytes)
        }
    };
    if ok {
        VOLD_VALID_OK
    } else {
        VOLD_ERR_MALFORMED
    }
}

#[inline(always)]
fn check_argument_path_slice(bytes: &[u8]) -> i32 {
    if bytes.is_empty() {
        return VOLD_PATH_ERR_EMPTY;
    }
    if bytes[0] != b'/' {
        return VOLD_PATH_ERR_RELATIVE;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { scan_path_neon(bytes) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scan_path_scalar(bytes)
    }
}

#[inline(always)]
fn check_argument_hex_slice(bytes: &[u8]) -> i32 {
    // Empty hex strings are allowed.
    let ok = {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { validate_hex_neon(bytes) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            validate_hex_scalar(bytes)
        }
    };
    if ok {
        VOLD_VALID_OK
    } else {
        VOLD_ERR_MALFORMED
    }
}

#[inline(always)]
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { contains_subslice_neon(haystack, needle) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        contains_subslice_scalar(haystack, needle)
    }
}

#[inline(always)]
fn check_incremental_path_slice(kind: i32, path: &[u8]) -> i32 {
    let base = check_argument_path_slice(path);
    if base != VOLD_VALID_OK {
        return base;
    }

    if kind == INCREMENTAL_PATH_MOUNT_SOURCE
        || kind == INCREMENTAL_PATH_MOUNT_TARGET
        || kind == INCREMENTAL_PATH_ANY
    {
        if path.starts_with(INCREMENTAL_MT_PREFIX) {
            if kind != INCREMENTAL_PATH_MOUNT_SOURCE
                && (path.ends_with(INCREMENTAL_MOUNT_SUFFIX)
                    || contains_subslice(path, INCREMENTAL_MOUNT_INFIX))
            {
                return VOLD_VALID_OK;
            }
            if kind != INCREMENTAL_PATH_MOUNT_TARGET
                && (path.ends_with(INCREMENTAL_BACKING_SUFFIX)
                    || contains_subslice(path, INCREMENTAL_BACKING_INFIX))
            {
                return VOLD_VALID_OK;
            }
        }
    }

    if kind == INCREMENTAL_PATH_BIND || kind == INCREMENTAL_PATH_ANY {
        if path.starts_with(INCREMENTAL_APP_PREFIX) {
            return VOLD_VALID_OK;
        }
    }

    VOLD_PATH_ERR_NOT_ALLOWED
}

#[inline(always)]
fn find_value_slice(raw: &[u8], key: &[u8]) -> Option<(usize, usize)> {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { find_value_neon(raw, key) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        find_value_scalar(raw, key)
    }
}

// ============================================================================
// C FFI exports
// ============================================================================

/// Validates a vold argument ID (`[A-Za-z0-9:,;]+`).
///
/// Returns: `0` = ok, `1` = empty, `2` = malformed (or null pointer with `len > 0`).
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_check_argument_id(ptr: *const u8, len: usize) -> i32 {
    match unsafe { slice_from_raw(ptr, len) } {
        Some(bytes) => check_argument_id_slice(bytes),
        None => VOLD_ERR_MALFORMED,
    }
}

/// Validates a vold argument path (non-empty, absolute, no `/../` or trailing `/..`, no NUL/LF).
///
/// Returns: `0` = ok, `1` = empty, `2` = relative, `3` = shady, `4` = malformed (NUL/LF or null ptr).
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_check_argument_path(ptr: *const u8, len: usize) -> i32 {
    match unsafe { slice_from_raw(ptr, len) } {
        Some(bytes) => check_argument_path_slice(bytes),
        None => VOLD_PATH_ERR_MALFORMED,
    }
}

/// Validates a vold hex argument (`[0-9A-Fa-f:-]*`; empty string is valid).
///
/// Returns: `0` = ok, `2` = malformed (or null pointer with `len > 0`).
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_check_argument_hex(ptr: *const u8, len: usize) -> i32 {
    match unsafe { slice_from_raw(ptr, len) } {
        Some(bytes) => check_argument_hex_slice(bytes),
        None => VOLD_ERR_MALFORMED,
    }
}

/// Validates an incremental filesystem path against `IncrementalPathKind`.
///
/// `kind`: `0` = `MountSource`, `1` = `MountTarget`, `2` = `Bind`, `3` = `Any`.
/// Returns: `0` = ok, `1..=4` = `CheckArgumentPath` error code, `5` = path not allowed.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_check_incremental_path(
    kind: i32,
    ptr: *const u8,
    len: usize,
) -> i32 {
    match unsafe { slice_from_raw(ptr, len) } {
        Some(bytes) => check_incremental_path_slice(kind, bytes),
        None => VOLD_PATH_ERR_MALFORMED,
    }
}

/// Finds `key="value"` in `raw` (e.g. `blkid` output), matching `android::vold::FindValue`.
///
/// On match, writes the byte offset and byte length of `value` into `out_start` and `out_len`
/// (if non-null) and returns `true`. Otherwise returns `false` without modifying outputs.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_find_value(
    raw: *const u8,
    raw_len: usize,
    key: *const u8,
    key_len: usize,
    out_start: *mut usize,
    out_len: *mut usize,
) -> bool {
    let raw_slice = match unsafe { slice_from_raw(raw, raw_len) } {
        Some(s) => s,
        None => return false,
    };
    let key_slice = match unsafe { slice_from_raw(key, key_len) } {
        Some(s) => s,
        None => return false,
    };

    if let Some((start, len)) = find_value_slice(raw_slice, key_slice) {
        if !out_start.is_null() {
            unsafe { *out_start = start };
        }
        if !out_len.is_null() {
            unsafe { *out_len = len };
        }
        true
    } else {
        false
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;

    fn call_id(s: &[u8]) -> i32 {
        unsafe { yasvara_vold_check_argument_id(s.as_ptr(), s.len()) }
    }

    fn call_path(s: &[u8]) -> i32 {
        unsafe { yasvara_vold_check_argument_path(s.as_ptr(), s.len()) }
    }

    fn call_hex(s: &[u8]) -> i32 {
        unsafe { yasvara_vold_check_argument_hex(s.as_ptr(), s.len()) }
    }

    fn call_inc(kind: i32, s: &[u8]) -> i32 {
        unsafe { yasvara_vold_check_incremental_path(kind, s.as_ptr(), s.len()) }
    }

    fn call_find<'a>(raw: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
        let mut start = usize::MAX;
        let mut len = usize::MAX;
        let found = unsafe {
            yasvara_vold_find_value(
                raw.as_ptr(),
                raw.len(),
                key.as_ptr(),
                key.len(),
                &mut start,
                &mut len,
            )
        };
        if found {
            Some(&raw[start..start + len])
        } else {
            None
        }
    }

    #[test]
    fn test_null_and_zero_len_safety() {
        unsafe {
            assert_eq!(yasvara_vold_check_argument_id(ptr::null(), 0), VOLD_ERR_EMPTY);
            assert_eq!(yasvara_vold_check_argument_id(ptr::null(), 5), VOLD_ERR_MALFORMED);

            assert_eq!(
                yasvara_vold_check_argument_path(ptr::null(), 0),
                VOLD_PATH_ERR_EMPTY
            );
            assert_eq!(
                yasvara_vold_check_argument_path(ptr::null(), 5),
                VOLD_PATH_ERR_MALFORMED
            );

            assert_eq!(yasvara_vold_check_argument_hex(ptr::null(), 0), VOLD_VALID_OK);
            assert_eq!(yasvara_vold_check_argument_hex(ptr::null(), 5), VOLD_ERR_MALFORMED);

            assert_eq!(
                yasvara_vold_check_incremental_path(INCREMENTAL_PATH_ANY, ptr::null(), 0),
                VOLD_PATH_ERR_EMPTY
            );
            assert_eq!(
                yasvara_vold_check_incremental_path(INCREMENTAL_PATH_ANY, ptr::null(), 4),
                VOLD_PATH_ERR_MALFORMED
            );

            let mut start = 99;
            let mut len = 99;
            assert!(!yasvara_vold_find_value(
                ptr::null(),
                0,
                b"TYPE".as_ptr(),
                4,
                &mut start,
                &mut len
            ));
            assert!(!yasvara_vold_find_value(
                ptr::null(),
                10,
                b"TYPE".as_ptr(),
                4,
                &mut start,
                &mut len
            ));
            assert!(!yasvara_vold_find_value(
                b"TYPE=\"ext4\"".as_ptr(),
                11,
                ptr::null(),
                4,
                &mut start,
                &mut len
            ));
            assert_eq!(start, 99);
            assert_eq!(len, 99);

            // Null output pointers must not crash on match.
            assert!(yasvara_vold_find_value(
                b"TYPE=\"ext4\"".as_ptr(),
                11,
                b"TYPE".as_ptr(),
                4,
                ptr::null_mut(),
                ptr::null_mut()
            ));
        }
    }

    #[test]
    fn test_byte_classification_exhaustive_256() {
        for b in 0u8..=255u8 {
            let expected_id = b.is_ascii_alphanumeric() || matches!(b, b':' | b',' | b';');
            assert_eq!(is_valid_id_byte(b), expected_id, "id byte {b:#04x}");
            assert_eq!(
                call_id(&[b]),
                if expected_id { VOLD_VALID_OK } else { VOLD_ERR_MALFORMED },
                "ffi id byte {b:#04x}"
            );

            let expected_hex = b.is_ascii_hexdigit() || matches!(b, b':' | b'-');
            assert_eq!(is_valid_hex_byte(b), expected_hex, "hex byte {b:#04x}");
            assert_eq!(
                call_hex(&[b]),
                if expected_hex { VOLD_VALID_OK } else { VOLD_ERR_MALFORMED },
                "ffi hex byte {b:#04x}"
            );
        }
    }

    #[test]
    fn test_id_boundary_lengths_0_to_65() {
        let alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:,;";
        assert_eq!(call_id(b""), VOLD_ERR_EMPTY);

        for len in 1..=65 {
            let mut buf: Vec<u8> = (0..len).map(|i| alphabet[i % alphabet.len()]).collect();
            assert_eq!(call_id(&buf), VOLD_VALID_OK, "valid id len={len}");

            // Corrupt first, middle, and last byte positions.
            for &pos in &[0, len / 2, len - 1] {
                let orig = buf[pos];
                for &bad in &[b'/', b'-', b'_', b' ', b'.', 0x00, 0x7F, 0x80, 0xFF] {
                    buf[pos] = bad;
                    assert_eq!(
                        call_id(&buf),
                        VOLD_ERR_MALFORMED,
                        "invalid id len={len} pos={pos} bad={bad:#04x}"
                    );
                }
                buf[pos] = orig;
            }
        }
    }

    #[test]
    fn test_hex_boundary_lengths_0_to_65() {
        let alphabet = b"0123456789abcdefABCDEF:-";
        assert_eq!(call_hex(b""), VOLD_VALID_OK);

        for len in 1..=65 {
            let mut buf: Vec<u8> = (0..len).map(|i| alphabet[i % alphabet.len()]).collect();
            assert_eq!(call_hex(&buf), VOLD_VALID_OK, "valid hex len={len}");

            for &pos in &[0, len / 2, len - 1] {
                let orig = buf[pos];
                for &bad in &[b'g', b'G', b'z', b';', b',', b'/', b' ', 0x00, 0x80, 0xFF] {
                    buf[pos] = bad;
                    assert_eq!(
                        call_hex(&buf),
                        VOLD_ERR_MALFORMED,
                        "invalid hex len={len} pos={pos} bad={bad:#04x}"
                    );
                }
                buf[pos] = orig;
            }
        }
    }

    #[test]
    fn test_path_boundary_lengths_0_to_65() {
        assert_eq!(call_path(b""), VOLD_PATH_ERR_EMPTY);

        for len in 1..=65 {
            let mut buf = vec![b'a'; len];
            buf[0] = b'/';
            assert_eq!(call_path(&buf), VOLD_VALID_OK, "valid path len={len}");

            // Relative path.
            buf[0] = b'a';
            assert_eq!(call_path(&buf), VOLD_PATH_ERR_RELATIVE, "relative len={len}");
            buf[0] = b'/';

            // Malformed NUL / LF at every boundary position.
            if len >= 2 {
                for &pos in &[1, len / 2, len - 1] {
                    buf[pos] = 0;
                    assert_eq!(call_path(&buf), VOLD_PATH_ERR_MALFORMED, "nul len={len} pos={pos}");
                    buf[pos] = b'\n';
                    assert_eq!(call_path(&buf), VOLD_PATH_ERR_MALFORMED, "lf len={len} pos={pos}");
                    buf[pos] = b'a';
                }
            }

            // Shady trailing "/.." for every length >= 3 (including across 16-byte boundaries).
            if len >= 3 {
                let mut shady_end = vec![b'x'; len];
                shady_end[0] = b'/';
                shady_end[len - 3] = b'/';
                shady_end[len - 2] = b'.';
                shady_end[len - 1] = b'.';
                assert_eq!(call_path(&shady_end), VOLD_PATH_ERR_SHADY, "shady end len={len}");
            }

            // Shady interior "/../" placed at every offset (including 14, 15, 16, 31, 32).
            if len >= 4 {
                for offset in 0..=(len - 4) {
                    let mut shady_mid = vec![b'x'; len];
                    shady_mid[0] = b'/';
                    shady_mid[offset] = b'/';
                    shady_mid[offset + 1] = b'.';
                    shady_mid[offset + 2] = b'.';
                    shady_mid[offset + 3] = b'/';
                    assert_eq!(
                        call_path(&shady_mid),
                        VOLD_PATH_ERR_SHADY,
                        "shady mid len={len} offset={offset}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_path_traversal_edge_cases_and_precedence() {
        // Shady traversal forms.
        assert_eq!(call_path(b"/.."), VOLD_PATH_ERR_SHADY);
        assert_eq!(call_path(b"/../"), VOLD_PATH_ERR_SHADY);
        assert_eq!(call_path(b"/../a"), VOLD_PATH_ERR_SHADY);
        assert_eq!(call_path(b"/a/b/.."), VOLD_PATH_ERR_SHADY);
        assert_eq!(call_path(b"/a/../b"), VOLD_PATH_ERR_SHADY);
        assert_eq!(call_path(b"/a/../../b"), VOLD_PATH_ERR_SHADY);

        // Non-shady dot forms that C++ CheckArgumentPath accepts.
        assert_eq!(call_path(b"/"), VOLD_VALID_OK);
        assert_eq!(call_path(b"/."), VOLD_VALID_OK);
        assert_eq!(call_path(b"/./a"), VOLD_VALID_OK);
        assert_eq!(call_path(b"/a/..b"), VOLD_VALID_OK);
        assert_eq!(call_path(b"/a/b.."), VOLD_VALID_OK);
        assert_eq!(call_path(b"/a/.../b"), VOLD_VALID_OK);
        assert_eq!(call_path(b"/a/..."), VOLD_VALID_OK);
        assert_eq!(call_path(b"/..hidden"), VOLD_VALID_OK);

        // Precedence: relative beats shady and NUL/LF; shady beats NUL/LF.
        assert_eq!(call_path(b"../a\n"), VOLD_PATH_ERR_RELATIVE);
        assert_eq!(call_path(b"/a\nb/../c"), VOLD_PATH_ERR_SHADY);
        assert_eq!(call_path(b"/a\0/.."), VOLD_PATH_ERR_SHADY);
        assert_eq!(call_path(b"/a/../b\0"), VOLD_PATH_ERR_SHADY);
    }

    #[test]
    fn test_incremental_path() {
        let mount_exact = b"/data/incremental/MT_abc/mount";
        let mount_sub = b"/data/incremental/MT_abc/mount/pkg/base.apk";
        let backing_exact = b"/data/incremental/MT_abc/backing_store";
        let backing_sub = b"/data/incremental/MT_abc/backing_store/st_0";
        let app_path = b"/data/app/~~hash==/com.example-1/base.apk";

        // MountSource (0): only backing_store under /data/incremental/MT_
        assert_eq!(call_inc(INCREMENTAL_PATH_MOUNT_SOURCE, backing_exact), VOLD_VALID_OK);
        assert_eq!(call_inc(INCREMENTAL_PATH_MOUNT_SOURCE, backing_sub), VOLD_VALID_OK);
        assert_eq!(
            call_inc(INCREMENTAL_PATH_MOUNT_SOURCE, mount_exact),
            VOLD_PATH_ERR_NOT_ALLOWED
        );
        assert_eq!(
            call_inc(INCREMENTAL_PATH_MOUNT_SOURCE, app_path),
            VOLD_PATH_ERR_NOT_ALLOWED
        );

        // MountTarget (1): only mount under /data/incremental/MT_
        assert_eq!(call_inc(INCREMENTAL_PATH_MOUNT_TARGET, mount_exact), VOLD_VALID_OK);
        assert_eq!(call_inc(INCREMENTAL_PATH_MOUNT_TARGET, mount_sub), VOLD_VALID_OK);
        assert_eq!(
            call_inc(INCREMENTAL_PATH_MOUNT_TARGET, backing_exact),
            VOLD_PATH_ERR_NOT_ALLOWED
        );
        assert_eq!(
            call_inc(INCREMENTAL_PATH_MOUNT_TARGET, app_path),
            VOLD_PATH_ERR_NOT_ALLOWED
        );

        // Bind (2): only /data/app/
        assert_eq!(call_inc(INCREMENTAL_PATH_BIND, app_path), VOLD_VALID_OK);
        assert_eq!(call_inc(INCREMENTAL_PATH_BIND, b"/data/app"), VOLD_PATH_ERR_NOT_ALLOWED);
        assert_eq!(
            call_inc(INCREMENTAL_PATH_BIND, mount_exact),
            VOLD_PATH_ERR_NOT_ALLOWED
        );

        // Any (3): all three forms allowed
        assert_eq!(call_inc(INCREMENTAL_PATH_ANY, mount_exact), VOLD_VALID_OK);
        assert_eq!(call_inc(INCREMENTAL_PATH_ANY, mount_sub), VOLD_VALID_OK);
        assert_eq!(call_inc(INCREMENTAL_PATH_ANY, backing_exact), VOLD_VALID_OK);
        assert_eq!(call_inc(INCREMENTAL_PATH_ANY, backing_sub), VOLD_VALID_OK);
        assert_eq!(call_inc(INCREMENTAL_PATH_ANY, app_path), VOLD_VALID_OK);

        // Look-alike / disallowed paths
        assert_eq!(
            call_inc(INCREMENTAL_PATH_ANY, b"/data/incremental/MT_abc/mount_extra"),
            VOLD_PATH_ERR_NOT_ALLOWED
        );
        assert_eq!(
            call_inc(INCREMENTAL_PATH_ANY, b"/data/incremental/MT_abc/backing_store2"),
            VOLD_PATH_ERR_NOT_ALLOWED
        );
        assert_eq!(
            call_inc(INCREMENTAL_PATH_ANY, b"/data/incremental/other/mount"),
            VOLD_PATH_ERR_NOT_ALLOWED
        );
        assert_eq!(call_inc(99, app_path), VOLD_PATH_ERR_NOT_ALLOWED);

        // Underlying CheckArgumentPath errors propagate first
        assert_eq!(call_inc(INCREMENTAL_PATH_ANY, b""), VOLD_PATH_ERR_EMPTY);
        assert_eq!(call_inc(INCREMENTAL_PATH_ANY, b"data/app/x"), VOLD_PATH_ERR_RELATIVE);
        assert_eq!(
            call_inc(INCREMENTAL_PATH_ANY, b"/data/app/../etc/passwd"),
            VOLD_PATH_ERR_SHADY
        );
        assert_eq!(
            call_inc(INCREMENTAL_PATH_ANY, b"/data/app/foo\nbar"),
            VOLD_PATH_ERR_MALFORMED
        );
    }

    #[test]
    fn test_find_value_blkid_cases() {
        let blkid_line =
            b"/dev/block/dm-0: UUID=\"1234-5678-ABCD\" BLOCK_SIZE=\"4096\" TYPE=\"f2fs\" LABEL=\"Yasvara Data\" PARTUUID=\"9999\"";

        assert_eq!(call_find(blkid_line, b"UUID"), Some(&b"1234-5678-ABCD"[..]));
        assert_eq!(call_find(blkid_line, b"TYPE"), Some(&b"f2fs"[..]));
        assert_eq!(call_find(blkid_line, b"LABEL"), Some(&b"Yasvara Data"[..]));
        assert_eq!(call_find(blkid_line, b"PARTUUID"), Some(&b"9999"[..]));
        assert_eq!(call_find(blkid_line, b"MISSING"), None);

        // Key must start at index 0 or immediately after a space:
        // "PARTUUID" must NOT match "UUID", and "SUBTYPE" must NOT match "TYPE".
        let prefix_trap = b"/dev/block/sda1: PARTUUID=\"wrong\" SUBTYPE=\"nope\" UUID=\"right\" TYPE=\"ext4\"";
        assert_eq!(call_find(prefix_trap, b"UUID"), Some(&b"right"[..]));
        assert_eq!(call_find(prefix_trap, b"TYPE"), Some(&b"ext4"[..]));

        // Only a prefixed occurrence (no space-delimited match).
        assert_eq!(call_find(b"PARTUUID=\"only\"", b"UUID"), None);

        // Match at index 0.
        assert_eq!(call_find(b"TYPE=\"vfat\" UUID=\"ABCD\"", b"TYPE"), Some(&b"vfat"[..]));

        // Empty value.
        assert_eq!(call_find(b"LABEL=\"\" TYPE=\"exfat\"", b"LABEL"), Some(&b""[..]));

        // Unterminated quote returns false (does not skip to later occurrences, matching C++).
        assert_eq!(call_find(b"TYPE=\"unterminated", b"TYPE"), None);
        assert_eq!(call_find(b"TYPE=\"no_close TYPE=\"later\"", b"TYPE"), Some(&b"no_close TYPE="[..]));

        // Empty key matches C++ `qual = "=\""` behavior.
        assert_eq!(call_find(b"=\"val\"", b""), Some(&b"val"[..]));
        assert_eq!(call_find(b"a=\"nope\" =\"ok\"", b""), Some(&b"ok"[..]));

        // Boundary lengths 0..=65 for padding before key and value length.
        for pad_len in 0..=65 {
            let mut line = vec![b'x'; pad_len];
            if pad_len > 0 {
                line[pad_len - 1] = b' ';
            }
            line.extend_from_slice(b"TYPE=\"ext4\"");
            assert_eq!(call_find(&line, b"TYPE"), Some(&b"ext4"[..]), "pad_len={pad_len}");
        }
    }
}
