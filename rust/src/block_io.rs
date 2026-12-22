// Copyright (C) 2026 Yasvara OS
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Native block I/O utilities for Yasvara OS `vold` (Poco F7 `onyx` / SM8735 / Cortex-A720).
//!
//! Pure `std` + `core::arch::aarch64` implementation with zero external crates:
//! - Hardware-accelerated AArch64 CRC32C (`__crc32cd`/`__crc32cw`/`__crc32ch`/`__crc32cb`)
//!   with a portable slicing-by-4 Castagnoli (`0x82F63B78`) fallback.
//! - Zero-allocation `/proc/filesystems` token parser matching `vold::IsFilesystemSupported`
//!   semantics while eliminating partial-prefix/suffix false positives.
//! - Checked, overflow-safe block wipe/discard (`BLKDISCARD`) range alignment planner.

use std::ffi::{c_char, CStr};
use std::fs::File;
use std::io::{ErrorKind, Read};

const PROC_FILESYSTEMS_PATH: &str = "/proc/filesystems";

/// Reflected Castagnoli (CRC-32C / iSCSI / RFC 3720) polynomial.
const CRC32C_POLY: u32 = 0x82F6_3B78;

/// Slicing-by-4 Castagnoli lookup tables generated at compile time (4 KiB `.rodata`).
#[cfg_attr(all(target_arch = "aarch64", target_feature = "crc"), allow(dead_code))]
const CRC32C_TABLES: [[u32; 256]; 4] = {
    let mut tables = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 4 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
};

/// Portable table-driven Castagnoli CRC32C (slicing-by-4).
#[cfg_attr(all(target_arch = "aarch64", target_feature = "crc"), allow(dead_code))]
#[inline]
pub fn crc32c_software(init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    let mut chunks = data.chunks_exact(4);
    for chunk in &mut chunks {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        crc ^= word;
        crc = CRC32C_TABLES[3][(crc & 0xFF) as usize]
            ^ CRC32C_TABLES[2][((crc >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[1][((crc >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[0][((crc >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ CRC32C_TABLES[0][((crc ^ (b as u32)) & 0xFF) as usize];
    }
    !crc
}

/// Hardware-accelerated AArch64 CRC32C using ARMv8/v9 `crc32c*` instructions.
///
/// # Safety
/// Caller must ensure the CPU supports the AArch64 `crc` feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64_hw(init: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};

    let mut crc = !init;
    let mut ptr = data.as_ptr();
    let mut rem = data.len();

    // Align pointer to 8-byte boundary for optimal u64 loads on Cortex-A720.
    while rem > 0 && (ptr as usize & 7) != 0 {
        crc = __crc32cb(crc, *ptr);
        ptr = ptr.add(1);
        rem -= 1;
    }

    // Main 8-byte (64-bit) hardware CRC32C loop.
    while rem >= 8 {
        let val = std::ptr::read(ptr as *const u64).to_le();
        crc = __crc32cd(crc, val);
        ptr = ptr.add(8);
        rem -= 8;
    }

    // Tail: 4-byte, 2-byte, and 1-byte hardware instructions.
    if rem >= 4 {
        let val = std::ptr::read_unaligned(ptr as *const u32).to_le();
        crc = __crc32cw(crc, val);
        ptr = ptr.add(4);
        rem -= 4;
    }
    if rem >= 2 {
        let val = std::ptr::read_unaligned(ptr as *const u16).to_le();
        crc = __crc32ch(crc, val);
        ptr = ptr.add(2);
        rem -= 2;
    }
    if rem == 1 {
        crc = __crc32cb(crc, *ptr);
    }

    !crc
}

/// Computes CRC32C (Castagnoli / RFC 3720) using AArch64 hardware instructions when available,
/// falling back to the portable slicing-by-4 table implementation on other targets.
#[inline]
pub fn crc32c(init: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(target_feature = "crc")]
        {
            // SAFETY: `+crc` is enabled at compile time (e.g. Cortex-A720 / ARMv9.2).
            unsafe { crc32c_aarch64_hw(init, data) }
        }
        #[cfg(not(target_feature = "crc"))]
        {
            if std::arch::is_aarch64_feature_detected!("crc") {
                // SAFETY: Runtime CPU feature detection confirmed AArch64 `crc` support.
                unsafe { crc32c_aarch64_hw(init, data) }
            } else {
                crc32c_software(init, data)
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        crc32c_software(init, data)
    }
}

/// Trims leading and trailing ASCII horizontal whitespace (`' '` and `'\t'`) and `'\r'`.
#[inline]
fn trim_line_ws(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first == b' ' || first == b'\t' || first == b'\r' {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last == b' ' || last == b'\t' || last == b'\r' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

/// Extracts the filesystem name token from a single `/proc/filesystems` line.
///
/// Linux `fs/filesystems.c` formats each entry as:
///   `"%s\t%s\n", (fs_flags & FS_REQUIRES_DEV) ? "" : "nodev", name`
/// and `vold::IsFilesystemSupported` also considers `"fuse\tntfs\n"`.
///
/// Rules:
/// - If a line contains a tab (`'\t'`), the filesystem name is the trimmed token after the last
///   tab; the optional prefix column (`"nodev"`, `"fuse"`, or empty) is never matched as a fs name.
/// - If a line has no tab, whitespace-separated fields are inspected: a two-field line like
///   `"nodev tmpfs"` yields `"tmpfs"`, a lone `"nodev"` yields `None`, and a single non-`"nodev"`
///   token yields that token.
#[inline]
fn extract_proc_fs_token(line: &[u8]) -> Option<&[u8]> {
    // Strip trailing '\r' and horizontal whitespace first.
    let mut end = line.len();
    while end > 0 && matches!(line[end - 1], b'\r' | b' ' | b'\t') {
        end -= 1;
    }
    let line = &line[..end];
    if line.is_empty() {
        return None;
    }

    // Standard `/proc/filesystems` format uses a tab delimiter between the optional flag column
    // (empty or "nodev" or "fuse") and the filesystem name.
    if let Some(tab_pos) = line.iter().rposition(|&b| b == b'\t') {
        let token = trim_line_ws(&line[tab_pos + 1..]);
        if token.is_empty() {
            return None;
        }
        return Some(token);
    }

    // Fallback for space-delimited lines (e.g. "nodev sysfs" or "  ext4").
    let trimmed = trim_line_ws(line);
    if trimmed.is_empty() {
        return None;
    }

    if let Some(space_pos) = trimmed.iter().position(|&b| b == b' ') {
        let rest = trim_line_ws(&trimmed[space_pos + 1..]);
        if rest.is_empty() {
            return None;
        }
        if let Some(last_sp) = rest.iter().rposition(|&b| b == b' ') {
            let tok = &rest[last_sp + 1..];
            return if tok.is_empty() { None } else { Some(tok) };
        }
        return Some(rest);
    }

    // Single token with no whitespace: reject bare "nodev".
    if trimmed == b"nodev" {
        return None;
    }
    Some(trimmed)
}

/// Zero-allocation `/proc/filesystems` buffer scanner.
///
/// Returns `true` iff `fs_type` exactly matches the filesystem-name token on any line of
/// `proc_fs_buf`. Rejects empty `fs_type`, `"nodev"` prefix matches, and partial prefix/suffix
/// matches (e.g. `"fat"` does not match `"vfat"` or `"exfat"`).
#[inline]
pub fn is_fs_supported_buf(proc_fs_buf: &[u8], fs_type: &[u8]) -> bool {
    if fs_type.is_empty() || proc_fs_buf.is_empty() {
        return false;
    }
    // Filesystem names cannot contain newlines or whitespace.
    if fs_type
        .iter()
        .any(|&b| matches!(b, b'\n' | b'\r' | b'\t' | b' '))
    {
        return false;
    }

    for line in proc_fs_buf.split(|&b| b == b'\n') {
        if let Some(token) = extract_proc_fs_token(line) {
            if token == fs_type {
                return true;
            }
        }
    }
    false
}

/// Checks whether `fs_type` is supported by reading `/proc/filesystems` into a fixed stack buffer
/// (zero heap allocations).
///
/// Matches `android::vold::IsFilesystemSupported` in `Utils.cpp`, including the synthetic
/// `"fuse\tntfs\n"` entry once `/proc/filesystems` is successfully opened and read.
pub fn is_filesystem_supported(fs_type: &[u8]) -> bool {
    if fs_type.is_empty()
        || fs_type
            .iter()
            .any(|&b| matches!(b, b'\n' | b'\r' | b'\t' | b' '))
    {
        return false;
    }

    let mut file = match File::open(PROC_FILESYSTEMS_PATH) {
        Ok(f) => f,
        Err(_) => return false,
    };

    // Stream `/proc/filesystems` line-by-line using a fixed stack buffer (zero heap allocations).
    let mut buf = [0u8; 4096];
    let mut buffered = 0usize;

    loop {
        if buffered == buf.len() {
            // Single line exceeded 4096 bytes; inspect it and reset.
            if let Some(token) = extract_proc_fs_token(&buf[..buffered]) {
                if token == fs_type {
                    return true;
                }
            }
            buffered = 0;
        }

        match file.read(&mut buf[buffered..]) {
            Ok(0) => {
                if buffered > 0 {
                    if let Some(token) = extract_proc_fs_token(&buf[..buffered]) {
                        if token == fs_type {
                            return true;
                        }
                    }
                }
                break;
            }
            Ok(n) => {
                buffered += n;
                let mut start = 0usize;
                while let Some(rel_nl) = buf[start..buffered].iter().position(|&b| b == b'\n') {
                    let line = &buf[start..start + rel_nl];
                    if let Some(token) = extract_proc_fs_token(line) {
                        if token == fs_type {
                            return true;
                        }
                    }
                    start += rel_nl + 1;
                }
                if start > 0 {
                    let remaining = buffered - start;
                    buf.copy_within(start..buffered, 0);
                    buffered = remaining;
                }
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }

    // Match `Utils.cpp`: `supported.append("fuse\tntfs\n")` after a successful read.
    is_fs_supported_buf(b"fuse\tntfs\n", fs_type)
}

/// Computes the largest `block_size`-aligned `[aligned_offset, aligned_offset + aligned_length)`
/// sub-range strictly contained within `[offset, offset + length)` for safe `BLKDISCARD` / wipe.
///
/// Returns `None` if:
/// - `block_size == 0` or `length == 0`,
/// - `offset + length` overflows `u64`,
/// - rounding `offset` up to `block_size` overflows `u64`, or
/// - no full aligned block fits inside `[offset, offset + length)`.
#[inline]
pub fn align_discard_range(offset: u64, length: u64, block_size: u64) -> Option<(u64, u64)> {
    if block_size == 0 || length == 0 {
        return None;
    }

    let end = offset.checked_add(length)?;

    let (aligned_start, aligned_end) = if block_size.is_power_of_two() {
        let mask = block_size - 1;
        let start = offset.checked_add(mask)? & !mask;
        let stop = end & !mask;
        (start, stop)
    } else {
        let rem = offset % block_size;
        let start = if rem == 0 {
            offset
        } else {
            offset.checked_add(block_size - rem)?
        };
        let stop = end - (end % block_size);
        (start, stop)
    };

    if aligned_end <= aligned_start {
        return None;
    }

    Some((aligned_start, aligned_end - aligned_start))
}

// ============================================================================
// C ABI Exports (never panic across FFI)
// ============================================================================

/// Computes CRC32C (Castagnoli / RFC 3720) over `data[..len]` chained from `init`.
///
/// Returns `init` unchanged if `data` is null, `len == 0`, or `len > isize::MAX`.
#[no_mangle]
pub extern "C" fn yasvara_vold_crc32c(init: u32, data: *const u8, len: usize) -> u32 {
    if data.is_null() || len == 0 || len > isize::MAX as usize {
        return init;
    }
    // SAFETY: Caller guarantees `data` is valid for `len` bytes; null and `isize::MAX` checked.
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    crc32c(init, slice)
}

/// Checks whether `fs_type[..fs_len]` is listed as a filesystem token in `proc_fs_buf[..buf_len]`.
///
/// Returns `false` if any pointer is null, any length is 0, or any length exceeds `isize::MAX`.
#[no_mangle]
pub extern "C" fn yasvara_vold_is_fs_supported_buf(
    proc_fs_buf: *const u8,
    buf_len: usize,
    fs_type: *const u8,
    fs_len: usize,
) -> bool {
    if proc_fs_buf.is_null()
        || fs_type.is_null()
        || buf_len == 0
        || fs_len == 0
        || buf_len > isize::MAX as usize
        || fs_len > isize::MAX as usize
    {
        return false;
    }
    // SAFETY: Caller guarantees both buffers are valid for their respective lengths.
    let proc_slice = unsafe { std::slice::from_raw_parts(proc_fs_buf, buf_len) };
    let fs_slice = unsafe { std::slice::from_raw_parts(fs_type, fs_len) };
    is_fs_supported_buf(proc_slice, fs_slice)
}

/// Checks whether the NUL-terminated `fs_type_cstr` is supported in `/proc/filesystems`.
///
/// Returns `false` if `fs_type_cstr` is null, empty, or `/proc/filesystems` cannot be read.
#[no_mangle]
pub extern "C" fn yasvara_vold_is_filesystem_supported(fs_type_cstr: *const u8) -> bool {
    if fs_type_cstr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `fs_type_cstr` is a valid NUL-terminated C string.
    let fs_bytes = unsafe { CStr::from_ptr(fs_type_cstr as *const c_char) }.to_bytes();
    is_filesystem_supported(fs_bytes)
}

/// Aligns `[offset, offset + length)` inward to `block_size` boundaries for `BLKDISCARD`.
///
/// On success writes the aligned offset and length to `*out_offset` and `*out_length` and returns
/// `true`. On failure (null outputs, zero block_size/length, overflow, or empty aligned range)
/// zeroes non-null output pointers and returns `false`.
#[no_mangle]
pub extern "C" fn yasvara_vold_align_discard_range(
    offset: u64,
    length: u64,
    block_size: u64,
    out_offset: *mut u64,
    out_length: *mut u64,
) -> bool {
    if out_offset.is_null() || out_length.is_null() {
        return false;
    }

    match align_discard_range(offset, length, block_size) {
        Some((aligned_off, aligned_len)) => {
            // SAFETY: Non-null pointers checked above.
            unsafe {
                *out_offset = aligned_off;
                *out_length = aligned_len;
            }
            true
        }
        None => {
            // SAFETY: Non-null pointers checked above.
            unsafe {
                *out_offset = 0;
                *out_length = 0;
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ------------------------------------------------------------------------
    // CRC32C Tests
    // ------------------------------------------------------------------------

    #[test]
    fn crc32c_rfc3720_standard_vector() {
        let input = b"123456789";
        let expected: u32 = 0xE306_9283;
        assert_eq!(crc32c(0, input), expected);
        assert_eq!(crc32c_software(0, input), expected);
        assert_eq!(
            yasvara_vold_crc32c(0, input.as_ptr(), input.len()),
            expected
        );
    }

    #[test]
    fn crc32c_rfc3720_additional_vectors() {
        // RFC 3720 B.4 test vectors (32-byte blocks):
        // 32 bytes of zeros -> 0x8A9136AA
        let zeros = [0u8; 32];
        assert_eq!(crc32c(0, &zeros), 0x8A91_36AA);

        // 32 bytes of 0xFF -> 0x62A8AB43
        let ones = [0xFFu8; 32];
        assert_eq!(crc32c(0, &ones), 0x62A8_AB43);

        // 32 bytes of ascending 0x00..=0x1F -> 0x46DD794E
        let mut asc = [0u8; 32];
        for (i, b) in asc.iter_mut().enumerate() {
            *b = i as u8;
        }
        assert_eq!(crc32c(0, &asc), 0x46DD_794E);

        // 32 bytes of descending 0x1F..=0x00 -> 0x113FDB5C
        let mut desc = [0u8; 32];
        for (i, b) in desc.iter_mut().enumerate() {
            *b = (31 - i) as u8;
        }
        assert_eq!(crc32c(0, &desc), 0x113F_DB5C);
    }

    #[test]
    fn crc32c_incremental_and_unaligned_slices() {
        let full = b"123456789";
        for split in 0..=full.len() {
            let c1 = crc32c(0, &full[..split]);
            let c2 = crc32c(c1, &full[split..]);
            assert_eq!(c2, 0xE306_9283, "failed split at {}", split);
        }

        // Test various lengths and pointer alignments (0..=15 byte offsets, lengths 0..=131).
        let mut buf = [0u8; 256];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        for offset in 0..16 {
            for &len in &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 63, 64, 131] {
                let slice = &buf[offset..offset + len];
                let sw = crc32c_software(0x1234_5678, slice);
                let hw_or_sw = crc32c(0x1234_5678, slice);
                let ffi = yasvara_vold_crc32c(0x1234_5678, slice.as_ptr(), slice.len());
                assert_eq!(hw_or_sw, sw);
                assert_eq!(ffi, sw);
            }
        }
    }

    #[test]
    fn crc32c_ffi_null_and_empty_never_panic() {
        assert_eq!(yasvara_vold_crc32c(0, std::ptr::null(), 0), 0);
        assert_eq!(
            yasvara_vold_crc32c(0xDEAD_BEEF, std::ptr::null(), 100),
            0xDEAD_BEEF
        );
        let b = [1u8; 4];
        assert_eq!(yasvara_vold_crc32c(0xCAFE_BABE, b.as_ptr(), 0), 0xCAFE_BABE);
        assert_eq!(
            yasvara_vold_crc32c(0xCAFE_BABE, b.as_ptr(), usize::MAX),
            0xCAFE_BABE
        );
    }

    // ------------------------------------------------------------------------
    // /proc/filesystems Parser Tests
    // ------------------------------------------------------------------------

    const SAMPLE_PROC_FS: &[u8] = b"\
nodev\tsysfs
nodev\ttmpfs
nodev\tbdev
nodev\tproc
nodev\tcgroup
nodev\tcgroup2
nodev\tfuse
\text3
\text2
\text4
\tvfat
\texfat
\tf2fs
\terofs
nodev\tfuseblk
nodev\tfusectl
nodev\toverlay
fuse\tntfs
";

    #[test]
    fn proc_fs_exact_matches_with_tabs_and_nodev() {
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"ext4"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"f2fs"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"vfat"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"exfat"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"erofs"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"sysfs"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"tmpfs"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"fuse"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"fuseblk"));
        assert!(is_fs_supported_buf(SAMPLE_PROC_FS, b"ntfs"));
    }

    #[test]
    fn proc_fs_rejects_nodev_column_and_partial_prefix_or_suffix() {
        // Must not match the "nodev" prefix column itself.
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"nodev"));
        // Partial prefix non-matches:
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"ext"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"f2"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"vfa"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"exf"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"sys"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"fuseb"));
        // Partial suffix non-matches (AOSP Utils.cpp `find(fsType + "\n")` bug!):
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"fat"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"4"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"fs"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"blk"));
        // Non-existent filesystems:
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"btrfs"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"xfs"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"sdcardfs"));
        // Empty or whitespace-containing queries:
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b""));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"ext4\n"));
        assert!(!is_fs_supported_buf(SAMPLE_PROC_FS, b"\text4"));
    }

    #[test]
    fn proc_fs_handles_crlf_trailing_spaces_and_no_trailing_newline() {
        let buf = b"nodev\tsysfs\r\n\text4  \r\nnodev   tmpfs\n\tf2fs";
        assert!(is_fs_supported_buf(buf, b"sysfs"));
        assert!(is_fs_supported_buf(buf, b"ext4"));
        assert!(is_fs_supported_buf(buf, b"tmpfs"));
        assert!(is_fs_supported_buf(buf, b"f2fs"));
        assert!(!is_fs_supported_buf(buf, b"nodev"));
        assert!(!is_fs_supported_buf(buf, b"ext"));
    }

    #[test]
    fn proc_fs_ffi_buf_and_live_cstr() {
        assert!(yasvara_vold_is_fs_supported_buf(
            SAMPLE_PROC_FS.as_ptr(),
            SAMPLE_PROC_FS.len(),
            b"f2fs".as_ptr(),
            4
        ));
        assert!(!yasvara_vold_is_fs_supported_buf(
            SAMPLE_PROC_FS.as_ptr(),
            SAMPLE_PROC_FS.len(),
            b"fat".as_ptr(),
            3
        ));
        // Null / zero-length safety checks:
        assert!(!yasvara_vold_is_fs_supported_buf(
            std::ptr::null(),
            10,
            b"ext4".as_ptr(),
            4
        ));
        assert!(!yasvara_vold_is_fs_supported_buf(
            SAMPLE_PROC_FS.as_ptr(),
            SAMPLE_PROC_FS.len(),
            std::ptr::null(),
            4
        ));
        assert!(!yasvara_vold_is_fs_supported_buf(
            SAMPLE_PROC_FS.as_ptr(),
            0,
            b"ext4".as_ptr(),
            4
        ));
        assert!(!yasvara_vold_is_filesystem_supported(std::ptr::null()));
        assert!(!yasvara_vold_is_filesystem_supported(b"\0".as_ptr()));
        assert!(!yasvara_vold_is_filesystem_supported(b"nodev\0".as_ptr()));

        // On Linux hosts, /proc/filesystems always includes proc & sysfs, plus synthetic ntfs.
        if std::path::Path::new(PROC_FILESYSTEMS_PATH).exists() {
            assert!(yasvara_vold_is_filesystem_supported(b"proc\0".as_ptr()));
            assert!(yasvara_vold_is_filesystem_supported(b"sysfs\0".as_ptr()));
            assert!(yasvara_vold_is_filesystem_supported(b"ntfs\0".as_ptr()));
            assert!(!yasvara_vold_is_filesystem_supported(
                b"nonexistent_yasvara_fs\0".as_ptr()
            ));
        }
    }

    // ------------------------------------------------------------------------
    // Block Discard Alignment Tests
    // ------------------------------------------------------------------------

    #[test]
    fn discard_alignment_already_aligned() {
        let mut out_off = 999u64;
        let mut out_len = 999u64;
        assert!(yasvara_vold_align_discard_range(
            0,
            1024 * 1024,
            4096,
            &mut out_off,
            &mut out_len
        ));
        assert_eq!(out_off, 0);
        assert_eq!(out_len, 1024 * 1024);

        assert!(yasvara_vold_align_discard_range(
            8192,
            16384,
            4096,
            &mut out_off,
            &mut out_len
        ));
        assert_eq!(out_off, 8192);
        assert_eq!(out_len, 16384);
    }

    #[test]
    fn discard_alignment_inward_shrink() {
        let mut out_off = 0u64;
        let mut out_len = 0u64;
        // [100, 10100) aligned to 4096 -> [4096, 8192) => offset=4096, length=4096.
        assert!(yasvara_vold_align_discard_range(
            100,
            10_000,
            4096,
            &mut out_off,
            &mut out_len
        ));
        assert_eq!(out_off, 4096);
        assert_eq!(out_len, 4096);

        // Full device whose trailing tail is not a full 4 KiB block (e.g. +512 bytes).
        assert!(yasvara_vold_align_discard_range(
            0,
            4096 * 10 + 512,
            4096,
            &mut out_off,
            &mut out_len
        ));
        assert_eq!(out_off, 0);
        assert_eq!(out_len, 4096 * 10);
    }

    #[test]
    fn discard_alignment_non_power_of_two_block_size() {
        let mut out_off = 0u64;
        let mut out_len = 0u64;
        // block_size = 1536 (3 * 512): [500, 500 + 4600 = 5100) -> [1536, 4608), len = 3072.
        assert!(yasvara_vold_align_discard_range(
            500,
            4600,
            1536,
            &mut out_off,
            &mut out_len
        ));
        assert_eq!(out_off, 1536);
        assert_eq!(out_len, 3072);
    }

    #[test]
    fn discard_alignment_invalid_and_overflow_cases() {
        let mut out_off = 123u64;
        let mut out_len = 456u64;

        // Range smaller than block_size.
        assert!(!yasvara_vold_align_discard_range(
            0,
            4095,
            4096,
            &mut out_off,
            &mut out_len
        ));
        assert_eq!((out_off, out_len), (0, 0));

        // Straddles a single boundary without containing a full block.
        assert!(!yasvara_vold_align_discard_range(
            2048,
            4096,
            4096,
            &mut out_off,
            &mut out_len
        ));
        assert_eq!((out_off, out_len), (0, 0));

        // Zero block_size or zero length.
        assert!(!yasvara_vold_align_discard_range(
            0,
            4096,
            0,
            &mut out_off,
            &mut out_len
        ));
        assert!(!yasvara_vold_align_discard_range(
            0,
            0,
            4096,
            &mut out_off,
            &mut out_len
        ));

        // Overflow on offset + length.
        assert!(!yasvara_vold_align_discard_range(
            u64::MAX - 10,
            100,
            4096,
            &mut out_off,
            &mut out_len
        ));

        // Overflow on aligning offset up near u64::MAX.
        assert!(!yasvara_vold_align_discard_range(
            u64::MAX - 100,
            50,
            4096,
            &mut out_off,
            &mut out_len
        ));

        // Null output pointers never panic.
        assert!(!yasvara_vold_align_discard_range(
            0,
            8192,
            4096,
            std::ptr::null_mut(),
            &mut out_len
        ));
        assert!(!yasvara_vold_align_discard_range(
            0,
            8192,
            4096,
            &mut out_off,
            std::ptr::null_mut()
        ));
    }
}
