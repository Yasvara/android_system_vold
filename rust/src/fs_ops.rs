#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

//! Yasvara OS 17 `vold` filesystem operations (Poco F7 `onyx` / SM8735 / Cortex-A720 ARMv9.2).
//!
//! Pure Rust `std` + `core::arch::aarch64` (zero external crates).
//! Provides handwritten AArch64 NEON volume label sanitization and mount option validation
//! with bit-for-bit identical portable scalar fallbacks, plus F2FS/ext4 geometry and
//! Linux `mount(2)` flag builders.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// Filesystem kind constants for [`yasvara_vold_fs_sanitize_label`].
pub const FS_KIND_VFAT: i32 = 0;
pub const FS_KIND_EXFAT: i32 = 1;
pub const FS_KIND_EXT4: i32 = 2;
pub const FS_KIND_F2FS: i32 = 3;
pub const FS_KIND_NTFS: i32 = 4;

/// Maximum volume label lengths (in bytes, excluding trailing NUL).
pub const MAX_LABEL_VFAT: usize = 11;
pub const MAX_LABEL_EXFAT: usize = 15;
pub const MAX_LABEL_EXT4: usize = 16;
pub const MAX_LABEL_F2FS: usize = 16;
pub const MAX_LABEL_NTFS: usize = 32;

/// Maximum allowed mount option string length (Linux single-page `mount(2)` data limit).
pub const MAX_MOUNT_OPTS_LEN: usize = 4096;

/// Linux `<sys/mount.h>` ABI flags used by `vold`.
pub const MS_RDONLY: u64 = 1 << 0;
pub const MS_NOSUID: u64 = 1 << 1;
pub const MS_NODEV: u64 = 1 << 2;
pub const MS_NOEXEC: u64 = 1 << 3;
pub const MS_DIRSYNC: u64 = 1 << 7;
pub const MS_NOATIME: u64 = 1 << 10;

/// Returns the maximum sanitized label length for a given `fs_kind`, or `None` if unknown.
#[inline]
const fn max_label_len(fs_kind: i32) -> Option<usize> {
    match fs_kind {
        FS_KIND_VFAT => Some(MAX_LABEL_VFAT),
        FS_KIND_EXFAT => Some(MAX_LABEL_EXFAT),
        FS_KIND_EXT4 => Some(MAX_LABEL_EXT4),
        FS_KIND_F2FS => Some(MAX_LABEL_F2FS),
        FS_KIND_NTFS => Some(MAX_LABEL_NTFS),
        _ => None,
    }
}

/// Scalar character predicate for VFAT volume labels (input already uppercased if ASCII).
/// Allows `A-Z`, `0-9`, ` `, `-`, `_`.
#[inline]
const fn is_vfat_safe_upper(b: u8) -> bool {
    matches!(b, b'A'..=b'Z' | b'0'..=b'9' | b' ' | b'-' | b'_')
}

/// Scalar character predicate for exFAT / ext4 / f2fs / NTFS volume labels.
/// Allows printable ASCII `0x20..=0x7E` excluding path separators, Windows/FAT forbidden
/// characters, and shell metacharacters.
#[inline]
const fn is_general_label_safe(b: u8) -> bool {
    if b < 0x20 || b > 0x7E {
        return false;
    }
    !matches!(
        b,
        b'/' | b'\\'
            | b'"'
            | b'\''
            | b'`'
            | b'$'
            | b';'
            | b'&'
            | b'|'
            | b'<'
            | b'>'
            | b'*'
            | b'?'
            | b':'
    )
}

/// Scalar character predicate for Linux `mount(2)` / `mount.ntfs` option strings.
/// Allows `A-Z`, `a-z`, `0-9`, `,`, `=`, `_`, `-`, `.`, `:`, `/`.
/// Rejects NUL, all control chars, whitespace, non-ASCII, and shell metacharacters.
#[inline]
const fn is_mount_opt_char_safe(b: u8) -> bool {
    matches!(
        b,
        b'A'..=b'Z'
            | b'a'..=b'z'
            | b'0'..=b'9'
            | b','
            | b'='
            | b'_'
            | b'-'
            | b'.'
            | b':'
            | b'/'
    )
}

/// Scalar fallback: sanitize `src` into `out` (up to `max_out` bytes), returning byte count.
fn sanitize_label_scalar(fs_kind: i32, src: &[u8], out: &mut [u8], max_out: usize) -> usize {
    let limit = if max_out < out.len() {
        max_out
    } else {
        out.len()
    };
    let mut written = 0usize;

    if fs_kind == FS_KIND_VFAT {
        for &raw in src {
            if written >= limit {
                break;
            }
            let up = if raw >= b'a' && raw <= b'z' {
                raw - 0x20
            } else {
                raw
            };
            if is_vfat_safe_upper(up) {
                if written == 0 && up == b' ' {
                    continue;
                }
                out[written] = up;
                written += 1;
            }
        }
    } else {
        for &raw in src {
            if written >= limit {
                break;
            }
            if is_general_label_safe(raw) {
                if written == 0 && raw == b' ' {
                    continue;
                }
                out[written] = raw;
                written += 1;
            }
        }
    }

    while written > 0 && out[written - 1] == b' ' {
        written -= 1;
    }
    written
}

/// Handwritten AArch64 NEON fast path for volume label sanitization.
/// Processes 16 bytes per iteration using vector range comparisons and branchless
/// ASCII uppercasing, then compacts valid lanes and trims leading/trailing spaces.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sanitize_label_neon(fs_kind: i32, src: &[u8], out: &mut [u8], max_out: usize) -> usize {
    let limit = if max_out < out.len() {
        max_out
    } else {
        out.len()
    };
    if limit == 0 || src.is_empty() {
        return 0;
    }

    let mut written = 0usize;
    let mut idx = 0usize;
    let len = src.len();

    if fs_kind == FS_KIND_VFAT {
        let v_a_lo = vdupq_n_u8(b'a');
        let v_z_lo = vdupq_n_u8(b'z');
        let v_case_diff = vdupq_n_u8(0x20);
        let v_a_hi = vdupq_n_u8(b'A');
        let v_z_hi = vdupq_n_u8(b'Z');
        let v_0 = vdupq_n_u8(b'0');
        let v_9 = vdupq_n_u8(b'9');
        let v_sp = vdupq_n_u8(b' ');
        let v_dash = vdupq_n_u8(b'-');
        let v_under = vdupq_n_u8(b'_');

        while idx + 16 <= len && written < limit {
            let v = vld1q_u8(src.as_ptr().add(idx));
            let is_lower = vandq_u8(vcgeq_u8(v, v_a_lo), vcleq_u8(v, v_z_lo));
            let upper = vsubq_u8(v, vandq_u8(is_lower, v_case_diff));

            let is_upper = vandq_u8(vcgeq_u8(upper, v_a_hi), vcleq_u8(upper, v_z_hi));
            let is_digit = vandq_u8(vcgeq_u8(upper, v_0), vcleq_u8(upper, v_9));
            let is_extra = vorrq_u8(
                vorrq_u8(vceqq_u8(upper, v_sp), vceqq_u8(upper, v_dash)),
                vceqq_u8(upper, v_under),
            );
            let valid = vorrq_u8(vorrq_u8(is_upper, is_digit), is_extra);

            let mut up_buf = [0u8; 16];
            let mut mask_buf = [0u8; 16];
            vst1q_u8(up_buf.as_mut_ptr(), upper);

            if vminvq_u8(valid) == 0xFF {
                for &b in &up_buf {
                    if written >= limit {
                        break;
                    }
                    if written == 0 && b == b' ' {
                        continue;
                    }
                    out[written] = b;
                    written += 1;
                }
            } else {
                vst1q_u8(mask_buf.as_mut_ptr(), valid);
                for lane in 0..16 {
                    if written >= limit {
                        break;
                    }
                    if mask_buf[lane] != 0 {
                        let b = up_buf[lane];
                        if written == 0 && b == b' ' {
                            continue;
                        }
                        out[written] = b;
                        written += 1;
                    }
                }
            }
            idx += 16;
        }

        while idx < len && written < limit {
            let raw = src[idx];
            let up = if raw >= b'a' && raw <= b'z' {
                raw - 0x20
            } else {
                raw
            };
            if is_vfat_safe_upper(up) {
                if !(written == 0 && up == b' ') {
                    out[written] = up;
                    written += 1;
                }
            }
            idx += 1;
        }
    } else {
        let v_lo = vdupq_n_u8(0x20);
        let v_hi = vdupq_n_u8(0x7E);
        let v_slash = vdupq_n_u8(b'/');
        let v_bslash = vdupq_n_u8(b'\\');
        let v_dquot = vdupq_n_u8(b'"');
        let v_squot = vdupq_n_u8(b'\'');
        let v_btick = vdupq_n_u8(b'`');
        let v_dollar = vdupq_n_u8(b'$');
        let v_semi = vdupq_n_u8(b';');
        let v_amp = vdupq_n_u8(b'&');
        let v_pipe = vdupq_n_u8(b'|');
        let v_lt = vdupq_n_u8(b'<');
        let v_gt = vdupq_n_u8(b'>');
        let v_star = vdupq_n_u8(b'*');
        let v_qmark = vdupq_n_u8(b'?');
        let v_colon = vdupq_n_u8(b':');

        while idx + 16 <= len && written < limit {
            let v = vld1q_u8(src.as_ptr().add(idx));
            let in_range = vandq_u8(vcgeq_u8(v, v_lo), vcleq_u8(v, v_hi));

            let bad0 = vorrq_u8(
                vorrq_u8(vceqq_u8(v, v_slash), vceqq_u8(v, v_bslash)),
                vorrq_u8(vceqq_u8(v, v_dquot), vceqq_u8(v, v_squot)),
            );
            let bad1 = vorrq_u8(
                vorrq_u8(vceqq_u8(v, v_btick), vceqq_u8(v, v_dollar)),
                vorrq_u8(vceqq_u8(v, v_semi), vceqq_u8(v, v_amp)),
            );
            let bad2 = vorrq_u8(
                vorrq_u8(vceqq_u8(v, v_pipe), vceqq_u8(v, v_lt)),
                vorrq_u8(vceqq_u8(v, v_gt), vceqq_u8(v, v_star)),
            );
            let bad3 = vorrq_u8(vceqq_u8(v, v_qmark), vceqq_u8(v, v_colon));
            let forbidden = vorrq_u8(vorrq_u8(bad0, bad1), vorrq_u8(bad2, bad3));
            let valid = vbicq_u8(in_range, forbidden);

            if vminvq_u8(valid) == 0xFF {
                let mut lane_buf = [0u8; 16];
                vst1q_u8(lane_buf.as_mut_ptr(), v);
                for &b in &lane_buf {
                    if written >= limit {
                        break;
                    }
                    if written == 0 && b == b' ' {
                        continue;
                    }
                    out[written] = b;
                    written += 1;
                }
            } else {
                let mut mask_buf = [0u8; 16];
                vst1q_u8(mask_buf.as_mut_ptr(), valid);
                for lane in 0..16 {
                    if written >= limit {
                        break;
                    }
                    if mask_buf[lane] != 0 {
                        let b = src[idx + lane];
                        if written == 0 && b == b' ' {
                            continue;
                        }
                        out[written] = b;
                        written += 1;
                    }
                }
            }
            idx += 16;
        }

        while idx < len && written < limit {
            let raw = src[idx];
            if is_general_label_safe(raw) {
                if !(written == 0 && raw == b' ') {
                    out[written] = raw;
                    written += 1;
                }
            }
            idx += 1;
        }
    }

    while written > 0 && out[written - 1] == b' ' {
        written -= 1;
    }
    written
}

/// Scalar character-class check for mount option bytes.
fn validate_mount_opt_chars_scalar(bytes: &[u8]) -> bool {
    for &b in bytes {
        if !is_mount_opt_char_safe(b) {
            return false;
        }
    }
    true
}

/// Handwritten AArch64 NEON character-class validator for mount option strings.
/// Validates 16 bytes per iteration in parallel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn validate_mount_opt_chars_neon(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let mut idx = 0usize;

    let v_a_hi = vdupq_n_u8(b'A');
    let v_z_hi = vdupq_n_u8(b'Z');
    let v_a_lo = vdupq_n_u8(b'a');
    let v_z_lo = vdupq_n_u8(b'z');
    let v_0 = vdupq_n_u8(b'0');
    let v_9 = vdupq_n_u8(b'9');
    let v_comma = vdupq_n_u8(b',');
    let v_eq = vdupq_n_u8(b'=');
    let v_under = vdupq_n_u8(b'_');
    let v_dash = vdupq_n_u8(b'-');
    let v_dot = vdupq_n_u8(b'.');
    let v_colon = vdupq_n_u8(b':');
    let v_slash = vdupq_n_u8(b'/');

    while idx + 16 <= len {
        let v = vld1q_u8(bytes.as_ptr().add(idx));

        let is_upper = vandq_u8(vcgeq_u8(v, v_a_hi), vcleq_u8(v, v_z_hi));
        let is_lower = vandq_u8(vcgeq_u8(v, v_a_lo), vcleq_u8(v, v_z_lo));
        let is_digit = vandq_u8(vcgeq_u8(v, v_0), vcleq_u8(v, v_9));

        let p0 = vorrq_u8(
            vorrq_u8(vceqq_u8(v, v_comma), vceqq_u8(v, v_eq)),
            vorrq_u8(vceqq_u8(v, v_under), vceqq_u8(v, v_dash)),
        );
        let p1 = vorrq_u8(
            vorrq_u8(vceqq_u8(v, v_dot), vceqq_u8(v, v_colon)),
            vceqq_u8(v, v_slash),
        );

        let allowed = vorrq_u8(
            vorrq_u8(is_upper, is_lower),
            vorrq_u8(is_digit, vorrq_u8(p0, p1)),
        );

        if vminvq_u8(allowed) != 0xFF {
            return false;
        }
        idx += 16;
    }

    while idx < len {
        if !is_mount_opt_char_safe(bytes[idx]) {
            return false;
        }
        idx += 1;
    }
    true
}

/// ASCII case-insensitive equality against a lowercase literal.
#[inline]
fn eq_ignore_ascii_case(a: &[u8], lower_literal: &[u8]) -> bool {
    if a.len() != lower_literal.len() {
        return false;
    }
    for i in 0..a.len() {
        let c = if a[i] >= b'A' && a[i] <= b'Z' {
            a[i] + 0x20
        } else {
            a[i]
        };
        if c != lower_literal[i] {
            return false;
        }
    }
    true
}

/// Validates comma-separated mount option tokens for structural and injection safety.
fn validate_mount_opt_tokens(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }

    for token in bytes.split(|&b| b == b',') {
        // Reject empty tokens (leading ',', trailing ',', or ',,').
        if token.is_empty() {
            return false;
        }
        // Reject CLI option flag injection (e.g. "-o", "--bind").
        if token[0] == b'-' {
            return false;
        }
        // Reject path traversal ("..").
        if token.windows(2).any(|w| w == b"..") {
            return false;
        }

        // Split key[=value]; reject empty key ("=val"), empty value ("key="), or extra '='.
        let mut eq_pos: Option<usize> = None;
        for (i, &b) in token.iter().enumerate() {
            if b == b'=' {
                if eq_pos.is_some() {
                    return false;
                }
                eq_pos = Some(i);
            }
        }

        let key = match eq_pos {
            Some(pos) => {
                if pos == 0 || pos + 1 >= token.len() {
                    return false;
                }
                &token[..pos]
            }
            None => token,
        };

        // Reject privilege-escalation / device-node mount options.
        if eq_ignore_ascii_case(key, b"suid") || eq_ignore_ascii_case(key, b"dev") {
            return false;
        }
    }

    true
}

/// Sanitizes a volume label for the specified filesystem kind and writes a NUL-terminated
/// result into `dst`.
///
/// - `fs_kind`: `0` = vfat (max 11, uppercase/safe), `1` = exfat (max 15),
///   `2` = ext4 (max 16), `3` = f2fs (max 16), `4` = ntfs (max 32).
/// - Returns the number of bytes written (excluding the trailing NUL) on success,
///   or `-1` on invalid arguments (unknown `fs_kind`, null `dst`, zero `dst_cap`,
///   or null `src` with non-zero `src_len`).
#[no_mangle]
pub extern "C" fn yasvara_vold_fs_sanitize_label(
    fs_kind: i32,
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> isize {
    let fs_max = match max_label_len(fs_kind) {
        Some(m) => m,
        None => return -1,
    };

    if dst.is_null() || dst_cap == 0 {
        return -1;
    }

    if src.is_null() {
        if src_len == 0 {
            unsafe {
                *dst = 0;
            }
            return 0;
        }
        return -1;
    }

    let max_out = if dst_cap - 1 < fs_max {
        dst_cap - 1
    } else {
        fs_max
    };

    let src_slice = unsafe { core::slice::from_raw_parts(src, src_len) };
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, dst_cap) };

    let written = {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { sanitize_label_neon(fs_kind, src_slice, dst_slice, max_out) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            sanitize_label_scalar(fs_kind, src_slice, dst_slice, max_out)
        }
    };

    dst_slice[written] = 0;
    written as isize
}

/// Validates a Linux filesystem mount option string.
///
/// Rejects NUL bytes, ASCII control characters, whitespace, non-ASCII bytes,
/// shell/command injection metacharacters, path traversal (`..`), CLI flag injection,
/// malformed comma/`=` syntax, and dangerous options (`suid`, `dev`).
/// Empty options (`len == 0`) are valid and return `true`.
#[no_mangle]
pub extern "C" fn yasvara_vold_fs_validate_mount_opts(opts: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if opts.is_null() || len > MAX_MOUNT_OPTS_LEN {
        return false;
    }

    let bytes = unsafe { core::slice::from_raw_parts(opts, len) };

    let chars_ok = {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { validate_mount_opt_chars_neon(bytes) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            validate_mount_opt_chars_scalar(bytes)
        }
    };

    if !chars_ok {
        return false;
    }

    validate_mount_opt_tokens(bytes)
}

/// Calculates the number of F2FS sectors for a partition of `size_bytes` and `sector_size`.
/// Returns `0` if `sector_size == 0`.
#[no_mangle]
pub extern "C" fn yasvara_vold_fs_f2fs_calc_sectors(size_bytes: u64, sector_size: u32) -> u64 {
    if sector_size == 0 {
        return 0;
    }
    let ss = sector_size as u64;
    if ss.is_power_of_two() {
        size_bytes >> ss.trailing_zeros()
    } else {
        size_bytes / ss
    }
}

/// Calculates the number of ext4 blocks for a partition of `size_bytes` and `block_size`.
/// Returns `0` if `block_size == 0`.
#[no_mangle]
pub extern "C" fn yasvara_vold_fs_ext4_calc_blocks(size_bytes: u64, block_size: u32) -> u64 {
    if block_size == 0 {
        return 0;
    }
    let bs = block_size as u64;
    if bs.is_power_of_two() {
        size_bytes >> bs.trailing_zeros()
    } else {
        size_bytes / bs
    }
}

/// Builds Linux `mount(2)` flags following AOSP `vold` conventions:
/// - Always sets `MS_NOATIME | MS_NODEV | MS_NOSUID`.
/// - Sets `MS_RDONLY` when `ro` is `true`.
/// - Sets `MS_NOEXEC` when `executable` is `false`.
/// - Sets `MS_DIRSYNC` when `!trusted || dirsync`.
#[no_mangle]
pub extern "C" fn yasvara_vold_fs_build_mount_flags(
    ro: bool,
    executable: bool,
    trusted: bool,
    dirsync: bool,
) -> u64 {
    let mut flags = MS_NOATIME | MS_NODEV | MS_NOSUID;
    if ro {
        flags |= MS_RDONLY;
    }
    if !executable {
        flags |= MS_NOEXEC;
    }
    if !trusted || dirsync {
        flags |= MS_DIRSYNC;
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_sanitize(fs_kind: i32, input: &[u8], cap: usize) -> (isize, String) {
        let mut buf = vec![0xAAu8; cap];
        let n = yasvara_vold_fs_sanitize_label(
            fs_kind,
            input.as_ptr(),
            input.len(),
            buf.as_mut_ptr(),
            buf.len(),
        );
        if n < 0 {
            return (n, String::new());
        }
        let nu = n as usize;
        assert_eq!(buf[nu], 0, "output must be NUL-terminated");
        let s = String::from_utf8(buf[..nu].to_vec()).expect("sanitized label must be ASCII");
        (n, s)
    }

    #[test]
    fn test_sanitize_vfat_uppercase_and_truncation() {
        let (n, s) = run_sanitize(FS_KIND_VFAT, b"  my_usb-drive_2026  ", 32);
        assert_eq!(n, 11);
        assert_eq!(s, "MY_USB-DRIV");
    }

    #[test]
    fn test_sanitize_vfat_strips_forbidden_and_controls() {
        let (n, s) = run_sanitize(
            FS_KIND_VFAT,
            b"\x00\x01sd/card:*?\"<>|;\n123\x7F\xFF",
            32,
        );
        assert_eq!(n, 9);
        assert_eq!(s, "SDCARD123");
    }

    #[test]
    fn test_sanitize_exfat_ext4_f2fs_ntfs_limits() {
        let long = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_extra";
        let (n1, s1) = run_sanitize(FS_KIND_EXFAT, long, 64);
        assert_eq!(n1, 15);
        assert_eq!(s1.len(), 15);

        let (n2, s2) = run_sanitize(FS_KIND_EXT4, long, 64);
        assert_eq!(n2, 16);
        assert_eq!(s2.len(), 16);

        let (n3, s3) = run_sanitize(FS_KIND_F2FS, long, 64);
        assert_eq!(n3, 16);
        assert_eq!(s3.len(), 16);

        let (n4, s4) = run_sanitize(FS_KIND_NTFS, long, 64);
        assert_eq!(n4, 32);
        assert_eq!(s4.len(), 32);
    }

    #[test]
    fn test_sanitize_preserves_case_for_non_vfat_and_strips_injections() {
        let (n, s) = run_sanitize(FS_KIND_EXT4, b"  Yasvara$(rm -rf /)17  ", 32);
        assert_eq!(n, 16);
        assert_eq!(s, "Yasvara(rm -rf )");

        let (n_ntfs, s_ntfs) = run_sanitize(FS_KIND_NTFS, b"Backup_Disk:2026;reboot", 64);
        assert_eq!(n_ntfs, 21);
        assert_eq!(s_ntfs, "Backup_Disk2026reboot");
    }

    #[test]
    fn test_sanitize_edge_cases_and_null_safety() {
        let mut buf = [0x55u8; 8];
        // Unknown fs_kind
        assert_eq!(
            yasvara_vold_fs_sanitize_label(99, b"ok".as_ptr(), 2, buf.as_mut_ptr(), 8),
            -1
        );
        assert_eq!(
            yasvara_vold_fs_sanitize_label(-1, b"ok".as_ptr(), 2, buf.as_mut_ptr(), 8),
            -1
        );
        // Null dst or zero cap
        assert_eq!(
            yasvara_vold_fs_sanitize_label(FS_KIND_VFAT, b"ok".as_ptr(), 2, core::ptr::null_mut(), 8),
            -1
        );
        assert_eq!(
            yasvara_vold_fs_sanitize_label(FS_KIND_VFAT, b"ok".as_ptr(), 2, buf.as_mut_ptr(), 0),
            -1
        );
        // Null src with non-zero len
        assert_eq!(
            yasvara_vold_fs_sanitize_label(FS_KIND_VFAT, core::ptr::null(), 4, buf.as_mut_ptr(), 8),
            -1
        );
        // Null src with zero len succeeds with empty string
        assert_eq!(
            yasvara_vold_fs_sanitize_label(FS_KIND_VFAT, core::ptr::null(), 0, buf.as_mut_ptr(), 8),
            0
        );
        assert_eq!(buf[0], 0);
        // dst_cap == 1 only fits NUL
        let (n_tiny, s_tiny) = run_sanitize(FS_KIND_VFAT, b"HELLO", 1);
        assert_eq!(n_tiny, 0);
        assert_eq!(s_tiny, "");
        // dst_cap smaller than fs_max
        let (n_small, s_small) = run_sanitize(FS_KIND_NTFS, b"ABCDEFGHIJ", 5);
        assert_eq!(n_small, 4);
        assert_eq!(s_small, "ABCD");
    }

    #[test]
    fn test_validate_mount_opts_valid_vold_strings() {
        let valid_cases: &[&[u8]] = &[
            b"",
            b"errors=remount-ro",
            b"context=u:object_r:sdcard_posix:s0",
            b"uid=1023,gid=1023,fmask=7,dmask=7",
            b"utf8,uid=1023,gid=1023,fmask=7,dmask=7,shortname=mixed,time_offset=420",
            b"utf8,uid=1023,gid=1023,fmask=7,dmask=7,shortname=mixed,nodev,nosuid,dirsync,noatime,noexec",
            b"background_gc=on,discard,no_heap,user_xattr,inline_xattr,acl,mode=adaptive,active_logs=6",
        ];
        for &case in valid_cases {
            assert!(
                yasvara_vold_fs_validate_mount_opts(case.as_ptr(), case.len()),
                "expected valid mount opts: {:?}",
                core::str::from_utf8(case)
            );
        }
        // Null pointer with len 0 is valid
        assert!(yasvara_vold_fs_validate_mount_opts(core::ptr::null(), 0));
    }

    #[test]
    fn test_validate_mount_opts_rejects_injections_and_malformed() {
        let invalid_cases: &[&[u8]] = &[
            b"uid=1023\x00,gid=1023",
            b"uid=1023\nremount",
            b"uid=1023\r\ngid=1023",
            b"uid=1023;rm -rf /",
            b"uid=1023|sh",
            b"uid=1023&id",
            b"uid=$(id)",
            b"uid=`id`",
            b"uid=1023, gid=1023",
            b"uid=1023,suid",
            b"SUID,noatime",
            b"dev,noatime",
            b"noatime,DEV",
            b"-o,uid=1023",
            b"uid=1023,--bind",
            b"lowerdir=/data/../etc",
            b",uid=1023",
            b"uid=1023,",
            b"uid=1023,,gid=1023",
            b"=1023",
            b"uid=",
            b"uid=1=2",
            b"utf8,nonascii=\xC3\xA9",
        ];
        for &case in invalid_cases {
            assert!(
                !yasvara_vold_fs_validate_mount_opts(case.as_ptr(), case.len()),
                "expected invalid mount opts: {:?}",
                case
            );
        }
        // Null pointer with non-zero len
        assert!(!yasvara_vold_fs_validate_mount_opts(core::ptr::null(), 5));
        // Overlong mount options
        let huge = vec![b'a'; MAX_MOUNT_OPTS_LEN + 1];
        assert!(!yasvara_vold_fs_validate_mount_opts(
            huge.as_ptr(),
            huge.len()
        ));
    }

    #[test]
    fn test_f2fs_calc_sectors() {
        assert_eq!(yasvara_vold_fs_f2fs_calc_sectors(0, 4096), 0);
        assert_eq!(yasvara_vold_fs_f2fs_calc_sectors(4096, 0), 0);
        assert_eq!(yasvara_vold_fs_f2fs_calc_sectors(4096, 4096), 1);
        assert_eq!(yasvara_vold_fs_f2fs_calc_sectors(4095, 4096), 0);
        assert_eq!(
            yasvara_vold_fs_f2fs_calc_sectors(128 * 1024 * 1024 * 1024, 4096),
            33_554_432
        );
        assert_eq!(yasvara_vold_fs_f2fs_calc_sectors(1024 * 1024, 512), 2048);
        assert_eq!(yasvara_vold_fs_f2fs_calc_sectors(1000, 300), 3);
    }

    #[test]
    fn test_ext4_calc_blocks() {
        assert_eq!(yasvara_vold_fs_ext4_calc_blocks(0, 4096), 0);
        assert_eq!(yasvara_vold_fs_ext4_calc_blocks(65536, 0), 0);
        assert_eq!(yasvara_vold_fs_ext4_calc_blocks(4096, 4096), 1);
        assert_eq!(yasvara_vold_fs_ext4_calc_blocks(16384, 4096), 4);
        assert_eq!(
            yasvara_vold_fs_ext4_calc_blocks(256 * 1024 * 1024 * 1024, 4096),
            67_108_864
        );
        assert_eq!(yasvara_vold_fs_ext4_calc_blocks(65536, 16384), 4);
        assert_eq!(yasvara_vold_fs_ext4_calc_blocks(1000, 300), 3);
    }

    #[test]
    fn test_build_mount_flags() {
        let base = MS_NOATIME | MS_NODEV | MS_NOSUID;

        // Trusted, RW, executable, no dirsync (e.g. adopted storage)
        assert_eq!(
            yasvara_vold_fs_build_mount_flags(false, true, true, false),
            base
        );
        // Trusted, RW, non-executable, explicit dirsync
        assert_eq!(
            yasvara_vold_fs_build_mount_flags(false, false, true, true),
            base | MS_NOEXEC | MS_DIRSYNC
        );
        // Untrusted, RW, non-executable (always forces MS_DIRSYNC like Ext4/F2fs/Exfat/Vfat)
        assert_eq!(
            yasvara_vold_fs_build_mount_flags(false, false, false, false),
            base | MS_NOEXEC | MS_DIRSYNC
        );
        // Untrusted, RO, non-executable, dirsync
        assert_eq!(
            yasvara_vold_fs_build_mount_flags(true, false, false, true),
            base | MS_RDONLY | MS_NOEXEC | MS_DIRSYNC
        );
        // Trusted, RO, executable, no dirsync
        assert_eq!(
            yasvara_vold_fs_build_mount_flags(true, true, true, false),
            base | MS_RDONLY
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_neon_scalar_parity() {
        let samples: &[&[u8]] = &[
            b"short",
            b"   exactly_sixteen  ",
            b"0123456789abcdef_and_more_chars_with/bad:chars*?",
            b"\x00\x01\x1f  mixedCase_Label-99  \x7f\x80",
        ];
        for &fs_kind in &[
            FS_KIND_VFAT,
            FS_KIND_EXFAT,
            FS_KIND_EXT4,
            FS_KIND_F2FS,
            FS_KIND_NTFS,
        ] {
            let max_out = max_label_len(fs_kind).unwrap();
            for &sample in samples {
                let mut out_scalar = [0u8; 64];
                let mut out_neon = [0u8; 64];
                let ns = sanitize_label_scalar(fs_kind, sample, &mut out_scalar, max_out);
                let nn = unsafe { sanitize_label_neon(fs_kind, sample, &mut out_neon, max_out) };
                assert_eq!(ns, nn);
                assert_eq!(&out_scalar[..ns], &out_neon[..nn]);
            }
        }

        let opt_samples: &[&[u8]] = &[
            b"uid=1023,gid=1023,fmask=7,dmask=7,shortname=mixed,time_offset=420",
            b"context=u:object_r:sdcard_posix:s0,noatime,nodev,nosuid",
            b"background_gc=on,discard,bad;cmd,extra_padding_bytes",
            b"0123456789abcdef\x00trailing_bytes_here",
        ];
        for &opt in opt_samples {
            let s = validate_mount_opt_chars_scalar(opt);
            let n = unsafe { validate_mount_opt_chars_neon(opt) };
            assert_eq!(s, n);
        }
    }
}
