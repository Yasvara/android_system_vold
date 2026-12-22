//! Hardware-accelerated AArch64 NEON hex codec and normalizer for Android `vold`.
//!
//! Matches the exact semantics of `StrToHex`, `HexToStr`, and `NormalizeHex` in
//! `system/vold/Utils.cpp` and `KeyBuffer.h`:
//! - `yasvara_vold_bytes_to_hex`: 16-byte NEON SIMD encode (`vqtbl1q_u8` + `vzip1q_u8`/`vzip2q_u8`)
//!   with lowercase (`uppercase == false`, AOSP default) or uppercase hex digits.
//! - `yasvara_vold_hex_to_bytes`: 32-byte-to-16-byte NEON SIMD decode (`vuzp1q_u8`/`vuzp2q_u8` +
//!   branchless range validation) with exact AOSP separator skipping (`' '`, `'-'`, `':'`) and
//!   odd-length rejection (`-EINVAL`).
//! - `yasvara_vold_normalize_hex`: Single-pass zero-allocation 16-byte NEON SIMD normalizer
//!   (strips `' '`, `'-'`, `':'`, validates hex digits and even digit count, lowercases `'A'..='F'`).
//!
//! Zero external crates; portable scalar fallbacks are provided for non-AArch64 hosts.

extern crate core;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    uint8x16_t, vandq_u8, vbslq_u8, vcgeq_u8, vcleq_u8, vdupq_n_u8, vld1q_u8, vminvq_u8, vorrq_u8,
    vqtbl1q_u8, vshlq_n_u8, vshrq_n_u8, vst1q_u8, vsubq_u8, vuzp1q_u8, vuzp2q_u8, vzip1q_u8,
    vzip2q_u8,
};

/// POSIX/Linux `EINVAL` (invalid argument, non-hex byte, odd hex length, or null pointer).
const EINVAL: isize = 22;
/// POSIX/Linux `ERANGE` (destination buffer capacity too small).
const ERANGE: isize = 34;
/// POSIX/Linux `EOVERFLOW` (output length overflows `usize` or `isize::MAX`).
const EOVERFLOW: isize = 75;

const HEX_LOWER: [u8; 16] = *b"0123456789abcdef";
const HEX_UPPER: [u8; 16] = *b"0123456789ABCDEF";

#[inline(always)]
fn is_separator(b: u8) -> bool {
    b == b' ' || b == b'-' || b == b':'
}

#[inline(always)]
fn decode_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline(always)]
fn normalize_hex_byte(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' | b'a'..=b'f' => Some(b),
        b'A'..=b'F' => Some(b | 0x20),
        _ => None,
    }
}

// ============================================================================
// Portable Scalar Implementations
// ============================================================================

#[inline]
unsafe fn bytes_to_hex_scalar(src: *const u8, src_len: usize, dst: *mut u8, table: &[u8; 16]) {
    let mut i = 0usize;
    while i < src_len {
        unsafe {
            let b = *src.add(i);
            *dst.add(i * 2) = *table.get_unchecked((b >> 4) as usize);
            *dst.add(i * 2 + 1) = *table.get_unchecked((b & 0x0F) as usize);
        }
        i += 1;
    }
}

#[inline]
unsafe fn hex_to_bytes_scalar_range(
    src: *const u8,
    start: usize,
    end: usize,
    dst: *mut u8,
    dst_cap: usize,
    out_len: &mut usize,
    even: &mut bool,
    cur: &mut u8,
) -> isize {
    let mut i = start;
    while i < end {
        let b = unsafe { *src.add(i) };
        i += 1;
        if is_separator(b) {
            continue;
        }
        let val = match decode_nibble(b) {
            Some(v) => v,
            None => return -EINVAL,
        };
        if *even {
            *cur = val << 4;
        } else {
            if *out_len >= dst_cap {
                return -ERANGE;
            }
            if *out_len >= isize::MAX as usize {
                return -EOVERFLOW;
            }
            unsafe {
                *dst.add(*out_len) = *cur | val;
            }
            *out_len += 1;
            *cur = 0;
        }
        *even = !*even;
    }
    0
}

#[inline]
unsafe fn normalize_hex_scalar_range(
    src: *const u8,
    start: usize,
    end: usize,
    dst: *mut u8,
    dst_cap: usize,
    out_len: &mut usize,
) -> isize {
    let mut i = start;
    while i < end {
        let b = unsafe { *src.add(i) };
        i += 1;
        if is_separator(b) {
            continue;
        }
        let norm = match normalize_hex_byte(b) {
            Some(c) => c,
            None => return -EINVAL,
        };
        if *out_len >= dst_cap {
            return -ERANGE;
        }
        if *out_len >= isize::MAX as usize {
            return -EOVERFLOW;
        }
        unsafe {
            *dst.add(*out_len) = norm;
        }
        *out_len += 1;
    }
    0
}

// ============================================================================
// AArch64 NEON SIMD Implementations
// ============================================================================

/// 16-byte NEON SIMD hex encoder using `vqtbl1q_u8` + `vzip1q_u8`/`vzip2q_u8`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn bytes_to_hex_neon(src: *const u8, src_len: usize, dst: *mut u8, table: &[u8; 16]) {
    unsafe {
        let lut = vld1q_u8(table.as_ptr());
        let mask_0f = vdupq_n_u8(0x0F);

        let mut i = 0usize;
        while i + 16 <= src_len {
            let v = vld1q_u8(src.add(i));
            let hi_nib = vshrq_n_u8::<4>(v);
            let lo_nib = vandq_u8(v, mask_0f);

            let hi_hex = vqtbl1q_u8(lut, hi_nib);
            let lo_hex = vqtbl1q_u8(lut, lo_nib);

            let out0 = vzip1q_u8(hi_hex, lo_hex);
            let out1 = vzip2q_u8(hi_hex, lo_hex);

            vst1q_u8(dst.add(i * 2), out0);
            vst1q_u8(dst.add(i * 2 + 16), out1);
            i += 16;
        }

        if i < src_len {
            bytes_to_hex_scalar(src.add(i), src_len - i, dst.add(i * 2), table);
        }
    }
}

/// Branchless NEON validation and ASCII-to-nibble conversion for 16 hex characters.
/// Returns `(nibbles, valid_mask)` where each lane of `valid_mask` is `0xFF` iff valid.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neon_hex_chars_to_nibbles(c: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    let v_0 = vdupq_n_u8(b'0');
    let v_9 = vdupq_n_u8(b'9');
    let v_a = vdupq_n_u8(b'a');
    let v_f = vdupq_n_u8(b'f');
    let v_case_bit = vdupq_n_u8(0x20);
    let v_alpha_off = vdupq_n_u8(b'a' - 10);

    let is_digit = vandq_u8(vcgeq_u8(c, v_0), vcleq_u8(c, v_9));
    let c_lower = vorrq_u8(c, v_case_bit);
    let is_alpha = vandq_u8(vcgeq_u8(c_lower, v_a), vcleq_u8(c_lower, v_f));
    let is_valid = vorrq_u8(is_digit, is_alpha);

    let digit_val = vsubq_u8(c, v_0);
    let alpha_val = vsubq_u8(c_lower, v_alpha_off);
    let nibbles = vbslq_u8(is_digit, digit_val, alpha_val);
    (nibbles, is_valid)
}

/// 32-byte-to-16-byte NEON SIMD hex decoder (`vuzp1q_u8`/`vuzp2q_u8` + branchless validation).
/// Transparently handles AOSP separators (`' '`, `'-'`, `':'`) by delegating separator-bearing
/// chunks to the scalar state machine and resuming NEON SIMD whenever nibble alignment is even.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hex_to_bytes_neon(
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> isize {
    let mut i = 0usize;
    let mut out_len = 0usize;
    let mut even = true;
    let mut cur = 0u8;

    unsafe {
        while i + 32 <= src_len && dst_cap - out_len >= 16 {
            if even {
                let in0 = vld1q_u8(src.add(i));
                let in1 = vld1q_u8(src.add(i + 16));

                let hi_chars = vuzp1q_u8(in0, in1);
                let lo_chars = vuzp2q_u8(in0, in1);

                let (hi_nib, hi_valid) = neon_hex_chars_to_nibbles(hi_chars);
                let (lo_nib, lo_valid) = neon_hex_chars_to_nibbles(lo_chars);

                let all_valid = vandq_u8(hi_valid, lo_valid);
                if vminvq_u8(all_valid) == 0xFF {
                    if out_len > (isize::MAX as usize) - 16 {
                        return -EOVERFLOW;
                    }
                    let packed = vorrq_u8(vshlq_n_u8::<4>(hi_nib), lo_nib);
                    vst1q_u8(dst.add(out_len), packed);
                    i += 32;
                    out_len += 16;
                    continue;
                }
            }

            // Chunk contains a separator, invalid char, or odd nibble carryover.
            let chunk_end = i + 32;
            let rc = hex_to_bytes_scalar_range(
                src,
                i,
                chunk_end,
                dst,
                dst_cap,
                &mut out_len,
                &mut even,
                &mut cur,
            );
            if rc < 0 {
                return rc;
            }
            i = chunk_end;

            // If a separator left an odd nibble at the chunk boundary, consume up to the next
            // valid hex digit so the following 32-byte block can re-enter the NEON fast path.
            while !even && i < src_len {
                let rc = hex_to_bytes_scalar_range(
                    src,
                    i,
                    i + 1,
                    dst,
                    dst_cap,
                    &mut out_len,
                    &mut even,
                    &mut cur,
                );
                if rc < 0 {
                    return rc;
                }
                i += 1;
            }
        }

        if i < src_len {
            let rc = hex_to_bytes_scalar_range(
                src,
                i,
                src_len,
                dst,
                dst_cap,
                &mut out_len,
                &mut even,
                &mut cur,
            );
            if rc < 0 {
                return rc;
            }
        }
    }

    if even {
        out_len as isize
    } else {
        -EINVAL
    }
}

/// 16-byte NEON SIMD `NormalizeHex` matching exact AOSP `vold::NormalizeHex` semantics:
/// strips `' '`, `'-'`, `':'`, rejects invalid characters and odd hex digit counts (`-EINVAL`),
/// and lowercases `'A'..='F'` in a single pass with zero heap allocation.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn normalize_hex_neon(
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> isize {
    let mut i = 0usize;
    let mut out_len = 0usize;

    unsafe {
        let v_0 = vdupq_n_u8(b'0');
        let v_9 = vdupq_n_u8(b'9');
        let v_a = vdupq_n_u8(b'a');
        let v_f = vdupq_n_u8(b'f');
        let v_case_bit = vdupq_n_u8(0x20);

        while i + 16 <= src_len && dst_cap - out_len >= 16 {
            let c = vld1q_u8(src.add(i));
            let is_digit = vandq_u8(vcgeq_u8(c, v_0), vcleq_u8(c, v_9));
            let c_lower = vorrq_u8(c, v_case_bit);
            let is_alpha = vandq_u8(vcgeq_u8(c_lower, v_a), vcleq_u8(c_lower, v_f));
            let is_valid = vorrq_u8(is_digit, is_alpha);

            if vminvq_u8(is_valid) == 0xFF {
                if out_len > (isize::MAX as usize) - 16 {
                    return -EOVERFLOW;
                }
                let norm = vbslq_u8(is_digit, c, c_lower);
                vst1q_u8(dst.add(out_len), norm);
                i += 16;
                out_len += 16;
                continue;
            }

            let chunk_end = i + 16;
            let rc = normalize_hex_scalar_range(src, i, chunk_end, dst, dst_cap, &mut out_len);
            if rc < 0 {
                return rc;
            }
            i = chunk_end;
        }

        if i < src_len {
            let rc = normalize_hex_scalar_range(src, i, src_len, dst, dst_cap, &mut out_len);
            if rc < 0 {
                return rc;
            }
        }
    }

    if (out_len & 1) != 0 {
        -EINVAL
    } else {
        out_len as isize
    }
}

// ============================================================================
// C FFI Exports
// ============================================================================

/// Encodes `src_len` raw bytes from `src` into `2 * src_len` ASCII hex bytes in `dst`.
///
/// - `uppercase == false`: lowercase `"0123456789abcdef"` (exact AOSP `vold::StrToHex`).
/// - `uppercase == true`: uppercase `"0123456789ABCDEF"`.
/// - Returns number of bytes written (`>= 0`) on success, or negative errno:
///   `-EINVAL` (null pointer when `src_len > 0`), `-EOVERFLOW` (length overflow),
///   `-ERANGE` (`dst_cap < src_len * 2`).
#[no_mangle]
pub extern "C" fn yasvara_vold_bytes_to_hex(
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
    uppercase: bool,
) -> isize {
    if src_len == 0 {
        return 0;
    }
    if src.is_null() || dst.is_null() {
        return -EINVAL;
    }
    let out_len = match src_len.checked_mul(2) {
        Some(n) if n <= isize::MAX as usize => n,
        _ => return -EOVERFLOW,
    };
    if out_len > dst_cap {
        return -ERANGE;
    }

    let table = if uppercase { &HEX_UPPER } else { &HEX_LOWER };
    unsafe {
        #[cfg(target_arch = "aarch64")]
        {
            bytes_to_hex_neon(src, src_len, dst, table);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            bytes_to_hex_scalar(src, src_len, dst, table);
        }
    }
    out_len as isize
}

/// Decodes ASCII hex bytes from `src` into raw bytes in `dst`, matching AOSP `vold::HexToStr`.
///
/// - Ignores `' '`, `'-'`, and `':'` separators anywhere in the input.
/// - Accepts `'0'..='9'`, `'a'..='f'`, and `'A'..='F'`.
/// - Returns number of bytes written (`>= 0`) on success, or negative errno:
///   `-EINVAL` (null pointer when `src_len > 0`, invalid character, or odd hex digit count),
///   `-ERANGE` (`dst_cap` too small), `-EOVERFLOW`.
#[no_mangle]
pub extern "C" fn yasvara_vold_hex_to_bytes(
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> isize {
    if src_len == 0 {
        return 0;
    }
    if src.is_null() || dst.is_null() {
        return -EINVAL;
    }

    unsafe {
        #[cfg(target_arch = "aarch64")]
        {
            hex_to_bytes_neon(src, src_len, dst, dst_cap)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out_len = 0usize;
            let mut even = true;
            let mut cur = 0u8;
            let rc = hex_to_bytes_scalar_range(
                src,
                0,
                src_len,
                dst,
                dst_cap,
                &mut out_len,
                &mut even,
                &mut cur,
            );
            if rc < 0 {
                return rc;
            }
            if even {
                out_len as isize
            } else {
                -EINVAL
            }
        }
    }
}

/// Normalizes an ASCII hex string from `src` into `dst`, matching AOSP `vold::NormalizeHex`.
///
/// - Strips `' '`, `'-'`, and `':'` separators, lowercases `'A'..='F'` to `'a'..='f'`,
///   and validates that all remaining characters are valid hex digits with an even count.
/// - Returns number of bytes written (`>= 0`) on success, or negative errno:
///   `-EINVAL` (null pointer when `src_len > 0`, invalid character, or odd hex digit count),
///   `-ERANGE` (`dst_cap` too small), `-EOVERFLOW`.
#[no_mangle]
pub extern "C" fn yasvara_vold_normalize_hex(
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> isize {
    if src_len == 0 {
        return 0;
    }
    if src.is_null() || dst.is_null() {
        return -EINVAL;
    }

    unsafe {
        #[cfg(target_arch = "aarch64")]
        {
            normalize_hex_neon(src, src_len, dst, dst_cap)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out_len = 0usize;
            let rc = normalize_hex_scalar_range(src, 0, src_len, dst, dst_cap, &mut out_len);
            if rc < 0 {
                return rc;
            }
            if (out_len & 1) != 0 {
                -EINVAL
            } else {
                out_len as isize
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    const TEST_LENGTHS: [usize; 11] = [0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 65];

    fn make_pattern(len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        for i in 0..len {
            v.push(((i.wrapping_mul(37)).wrapping_add(0xA5) & 0xFF) as u8);
        }
        v
    }

    fn ref_encode(bytes: &[u8], uppercase: bool) -> Vec<u8> {
        let lut = if uppercase { &HEX_UPPER } else { &HEX_LOWER };
        let mut out = Vec::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(lut[(b >> 4) as usize]);
            out.push(lut[(b & 0x0F) as usize]);
        }
        out
    }

    #[test]
    fn test_encode_decode_roundtrip_all_lengths() {
        for &len in &TEST_LENGTHS {
            let raw = make_pattern(len);
            for &uppercase in &[false, true] {
                let expected_hex = ref_encode(&raw, uppercase);
                let mut hex_buf = vec![0xCCu8; len * 2];
                let enc_rc = yasvara_vold_bytes_to_hex(
                    raw.as_ptr(),
                    raw.len(),
                    hex_buf.as_mut_ptr(),
                    hex_buf.len(),
                    uppercase,
                );
                assert_eq!(enc_rc, (len * 2) as isize, "encode len={}", len);
                assert_eq!(hex_buf, expected_hex, "encode data len={}", len);

                let mut dec_buf = vec![0xDDu8; len];
                let dec_rc = yasvara_vold_hex_to_bytes(
                    hex_buf.as_ptr(),
                    hex_buf.len(),
                    dec_buf.as_mut_ptr(),
                    dec_buf.len(),
                );
                assert_eq!(dec_rc, len as isize, "decode len={}", len);
                assert_eq!(dec_buf, raw, "roundtrip len={}", len);
            }
        }
    }

    #[test]
    fn test_normalize_all_lengths_and_mixed_case() {
        for &len in &TEST_LENGTHS {
            let raw = make_pattern(len);
            let upper = ref_encode(&raw, true);
            let lower = ref_encode(&raw, false);

            // Mix upper and lower case
            let mut mixed = upper.clone();
            for (idx, b) in mixed.iter_mut().enumerate() {
                if idx % 3 == 0 {
                    *b = lower[idx];
                }
            }

            let mut norm_buf = vec![0u8; mixed.len()];
            let rc = yasvara_vold_normalize_hex(
                mixed.as_ptr(),
                mixed.len(),
                norm_buf.as_mut_ptr(),
                norm_buf.len(),
            );
            assert_eq!(rc, lower.len() as isize, "normalize len={}", len);
            assert_eq!(norm_buf, lower, "normalize data len={}", len);
        }
    }

    #[test]
    fn test_all_byte_values_encode_decode() {
        let all: Vec<u8> = (0u8..=255u8).collect();
        let mut hex = vec![0u8; 512];
        assert_eq!(
            yasvara_vold_bytes_to_hex(all.as_ptr(), all.len(), hex.as_mut_ptr(), hex.len(), false),
            512
        );
        let mut dec = vec![0u8; 256];
        assert_eq!(
            yasvara_vold_hex_to_bytes(hex.as_ptr(), hex.len(), dec.as_mut_ptr(), dec.len()),
            256
        );
        assert_eq!(dec, all);
    }

    #[test]
    fn test_aosp_separators_guid_and_mac() {
        // Standard UUID / partition GUID format used in vold Disk.cpp & VolumeManager.cpp
        let guid = b"550E8400-e29b-41D4-A716-446655440000";
        let expected_norm = b"550e8400e29b41d4a716446655440000";
        let expected_bytes: [u8; 16] = [
            0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44,
            0x00, 0x00,
        ];

        let mut out_bytes = [0u8; 16];
        let rc = yasvara_vold_hex_to_bytes(
            guid.as_ptr(),
            guid.len(),
            out_bytes.as_mut_ptr(),
            out_bytes.len(),
        );
        assert_eq!(rc, 16);
        assert_eq!(out_bytes, expected_bytes);

        let mut out_norm = [0u8; 32];
        let rc = yasvara_vold_normalize_hex(
            guid.as_ptr(),
            guid.len(),
            out_norm.as_mut_ptr(),
            out_norm.len(),
        );
        assert_eq!(rc, 32);
        assert_eq!(&out_norm, expected_norm);

        // Separators between nibbles (space, colon, dash)
        let spaced = b" A : b - C 0 : F-f ";
        let mut b3 = [0u8; 3];
        assert_eq!(
            yasvara_vold_hex_to_bytes(spaced.as_ptr(), spaced.len(), b3.as_mut_ptr(), b3.len()),
            3
        );
        assert_eq!(b3, [0xAB, 0xC0, 0xFF]);

        let mut n6 = [0u8; 6];
        assert_eq!(
            yasvara_vold_normalize_hex(spaced.as_ptr(), spaced.len(), n6.as_mut_ptr(), n6.len()),
            6
        );
        assert_eq!(&n6, b"abc0ff");

        // Separator-only input -> 0 bytes written (matches AOSP HexToStr/NormalizeHex)
        let only_seps = b"  --- ::: - : ";
        let mut dummy = [0u8; 4];
        assert_eq!(
            yasvara_vold_hex_to_bytes(
                only_seps.as_ptr(),
                only_seps.len(),
                dummy.as_mut_ptr(),
                dummy.len()
            ),
            0
        );
        assert_eq!(
            yasvara_vold_normalize_hex(
                only_seps.as_ptr(),
                only_seps.len(),
                dummy.as_mut_ptr(),
                dummy.len()
            ),
            0
        );
    }

    #[test]
    fn test_odd_lengths_rejected() {
        let odd_cases: &[&[u8]] = &[
            b"a",
            b"abc",
            b"0123456789abcde",                   // 15 chars
            b"0123456789abcdef0",                 // 17 chars
            b"0123456789abcdef0123456789abcde",   // 31 chars
            b"0123456789abcdef0123456789abcdef0", // 33 chars
            b"aa-bb-c",                           // odd after stripping dashes
            b" : f : ",                           // single nibble with separators
        ];
        let mut buf = [0u8; 64];
        for &case in odd_cases {
            assert_eq!(
                yasvara_vold_hex_to_bytes(case.as_ptr(), case.len(), buf.as_mut_ptr(), buf.len()),
                -EINVAL,
                "hex_to_bytes should reject odd len: {:?}",
                case
            );
            assert_eq!(
                yasvara_vold_normalize_hex(case.as_ptr(), case.len(), buf.as_mut_ptr(), buf.len()),
                -EINVAL,
                "normalize_hex should reject odd len: {:?}",
                case
            );
        }
    }

    #[test]
    fn test_invalid_characters_rejected() {
        // Test every non-hex, non-separator byte including boundary chars around '0','9','A','F','a','f'
        let invalid_bytes: &[u8] = &[
            0x00, 0x09, b'\n', b'\r', b'/', b';', b'@', b'G', b'Z', b'[', b'`', b'g', b'z', b'_',
            0x7F, 0x80, 0xFF,
        ];
        let mut buf = [0u8; 64];

        for &bad in invalid_bytes {
            // Short input (2 bytes)
            let short = [b'a', bad];
            assert_eq!(
                yasvara_vold_hex_to_bytes(short.as_ptr(), short.len(), buf.as_mut_ptr(), buf.len()),
                -EINVAL
            );
            assert_eq!(
                yasvara_vold_normalize_hex(
                    short.as_ptr(),
                    short.len(),
                    buf.as_mut_ptr(),
                    buf.len()
                ),
                -EINVAL
            );

            // Long input (> 32 bytes) with invalid char at various offsets
            for &pos in &[0usize, 15, 16, 31, 32, 47] {
                let mut long = vec![b'a'; 48];
                long[pos] = bad;
                assert_eq!(
                    yasvara_vold_hex_to_bytes(
                        long.as_ptr(),
                        long.len(),
                        buf.as_mut_ptr(),
                        buf.len()
                    ),
                    -EINVAL
                );
                assert_eq!(
                    yasvara_vold_normalize_hex(
                        long.as_ptr(),
                        long.len(),
                        buf.as_mut_ptr(),
                        buf.len()
                    ),
                    -EINVAL
                );
            }
        }
    }

    #[test]
    fn test_null_pointers_and_capacity_and_overflow() {
        let mut buf = [0u8; 16];
        let src = [0xABu8; 4];
        let hex = b"deadbeef";

        // Zero length is always safe, even with null pointers
        assert_eq!(
            yasvara_vold_bytes_to_hex(ptr::null(), 0, ptr::null_mut(), 0, false),
            0
        );
        assert_eq!(
            yasvara_vold_hex_to_bytes(ptr::null(), 0, ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            yasvara_vold_normalize_hex(ptr::null(), 0, ptr::null_mut(), 0),
            0
        );

        // Non-zero length with null src or dst -> -EINVAL
        assert_eq!(
            yasvara_vold_bytes_to_hex(ptr::null(), 4, buf.as_mut_ptr(), buf.len(), false),
            -EINVAL
        );
        assert_eq!(
            yasvara_vold_bytes_to_hex(src.as_ptr(), 4, ptr::null_mut(), 8, false),
            -EINVAL
        );
        assert_eq!(
            yasvara_vold_hex_to_bytes(ptr::null(), 8, buf.as_mut_ptr(), buf.len()),
            -EINVAL
        );
        assert_eq!(
            yasvara_vold_hex_to_bytes(hex.as_ptr(), 8, ptr::null_mut(), 4),
            -EINVAL
        );
        assert_eq!(
            yasvara_vold_normalize_hex(ptr::null(), 8, buf.as_mut_ptr(), buf.len()),
            -EINVAL
        );
        assert_eq!(
            yasvara_vold_normalize_hex(hex.as_ptr(), 8, ptr::null_mut(), 8),
            -EINVAL
        );

        // Insufficient dst_cap -> -ERANGE
        assert_eq!(
            yasvara_vold_bytes_to_hex(src.as_ptr(), 4, buf.as_mut_ptr(), 7, false),
            -ERANGE
        );
        assert_eq!(
            yasvara_vold_hex_to_bytes(hex.as_ptr(), 8, buf.as_mut_ptr(), 3),
            -ERANGE
        );
        assert_eq!(
            yasvara_vold_normalize_hex(hex.as_ptr(), 8, buf.as_mut_ptr(), 7),
            -ERANGE
        );

        // Overflow on encode length -> -EOVERFLOW
        assert_eq!(
            yasvara_vold_bytes_to_hex(
                src.as_ptr(),
                (isize::MAX as usize / 2) + 1,
                buf.as_mut_ptr(),
                usize::MAX,
                false
            ),
            -EOVERFLOW
        );
    }

    #[test]
    fn test_in_place_decode_and_normalize() {
        let mut buf = *b"DEADBEEF-0123-4567-89AB-CDEF01234567";
        let len = buf.len();
        let rc = yasvara_vold_normalize_hex(buf.as_ptr(), len, buf.as_mut_ptr(), len);
        assert_eq!(rc, 32);
        assert_eq!(&buf[..32], b"deadbeef0123456789abcdef01234567");

        let rc = yasvara_vold_hex_to_bytes(buf.as_ptr(), 32, buf.as_mut_ptr(), 32);
        assert_eq!(rc, 16);
        assert_eq!(
            &buf[..16],
            &[
                0xde, 0xad, 0xbe, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23,
                0x45, 0x67
            ]
        );
    }
}
