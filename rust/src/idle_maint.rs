// Copyright (C) 2026 Yasvara OS Project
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

//! Zero-allocation F2FS sysfs metric parser and integer/fixed-point GC &
//! UFS/eMMC storage-lifetime decision engine for `vold` (`IdleMaint.cpp`).
//!
//! Pure `std` implementation with zero external crates and panic-free `extern "C"`
//! FFI boundaries for Yasvara OS 17 (Poco F7 `onyx` / SM8735 / ARMv9.2).

use std::ffi::OsStr;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Default dirty-segments threshold from `IdleMaint.cpp` (`DIRTY_SEGMENTS_THRESHOLD`).
pub const DIRTY_SEGMENTS_THRESHOLD: u64 = 100;
/// One minute in milliseconds from `IdleMaint.cpp` (`ONE_MINUTE_IN_MS`).
pub const ONE_MINUTE_IN_MS: u64 = 60_000;
/// Kilobytes per F2FS segment from `IdleMaint.cpp` (`KBYTES_IN_SEGMENT`).
pub const KBYTES_IN_SEGMENT: u64 = 2048;
/// F2FS `gc_urgent` normal mode (`GC_NORMAL_MODE`).
pub const GC_NORMAL_MODE: u32 = 0;
/// F2FS `gc_urgent` mid urgent mode (`GC_URGENT_MID_MODE`).
pub const GC_URGENT_MID_MODE: u32 = 3;

/// Maximum C-string path length accepted across FFI (Linux `PATH_MAX`).
const MAX_PATH_LEN: usize = 4096;
/// Fixed stack buffer for reading a single sysfs integer counter.
const SYSFS_BUF_LEN: usize = 64;

/// JEDEC UFS/eMMC `bDeviceLifeTimeEstA/B` valid bounds (`0x01`..=`0x0B`).
const JEDEC_LIFETIME_MIN: u32 = 0x01;
const JEDEC_LIFETIME_MAX: u32 = 0x0B;

/// JEDEC UFS/eMMC `bPreEOLInfo` warning (80% reserved blocks consumed).
const JEDEC_PRE_EOL_WARNING: u32 = 0x02;
/// JEDEC UFS/eMMC `bPreEOLInfo` urgent (90% reserved blocks consumed).
const JEDEC_PRE_EOL_URGENT: u32 = 0x03;

/// Returns `true` for ASCII whitespace characters matching `std::isspace`.
#[inline]
const fn is_ascii_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Zero-allocation parser for an unsigned 64-bit integer from sysfs bytes.
///
/// Supports decimal (`12345`) and `0x`/`0X`-prefixed hexadecimal (`0x0a`),
/// trims leading and trailing ASCII whitespace, and rejects empty inputs,
/// negative signs, trailing garbage, and `u64` overflow.
pub fn parse_u64_bytes(raw: &[u8]) -> Option<u64> {
    let mut start = 0usize;
    let mut end = raw.len();

    while start < end && is_ascii_space(raw[start]) {
        start += 1;
    }
    while end > start && is_ascii_space(raw[end - 1]) {
        end -= 1;
    }

    let s = &raw[start..end];
    if s.is_empty() {
        return None;
    }

    // Optional leading '+' is rejected only if empty; '-' is always invalid for u64.
    if s[0] == b'-' {
        return None;
    }

    let (digits, radix): (&[u8], u64) = if s.len() >= 2 && s[0] == b'0' && (s[1] == b'x' || s[1] == b'X') {
        (&s[2..], 16)
    } else {
        (s, 10)
    };

    if digits.is_empty() {
        return None;
    }

    let mut acc: u64 = 0;
    for &b in digits {
        let d: u64 = match b {
            b'0'..=b'9' => (b - b'0') as u64,
            b'a'..=b'f' if radix == 16 => (b - b'a' + 10) as u64,
            b'A'..=b'F' if radix == 16 => (b - b'A' + 10) as u64,
            _ => return None,
        };
        acc = acc.checked_mul(radix)?.checked_add(d)?;
    }

    Some(acc)
}

/// Reads and parses a `u64` sysfs file into a fixed stack buffer (zero heap allocations).
fn read_u64_from_path(path: &Path) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let mut buf = [0u8; SYSFS_BUF_LEN];
    let mut total = 0usize;

    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }

    // If the stack buffer completely filled, verify no non-whitespace bytes remain.
    if total == buf.len() {
        let mut probe = [0u8; 16];
        loop {
            match file.read(&mut probe) {
                Ok(0) => break,
                Ok(n) => {
                    for &b in &probe[..n] {
                        if !is_ascii_space(b) {
                            return None;
                        }
                    }
                }
                Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return None,
            }
        }
    }

    parse_u64_bytes(&buf[..total])
}

/// Safely scans a NUL-terminated C string pointer up to `MAX_PATH_LEN` bytes.
///
/// # Safety
/// Caller must ensure `ptr` points to a readable NUL-terminated C string.
unsafe fn cstr_bytes_bounded<'a>(ptr: *const u8) -> Option<&'a [u8]> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < MAX_PATH_LEN {
        if *ptr.add(len) == 0 {
            break;
        }
        len += 1;
    }
    if len == 0 || len == MAX_PATH_LEN {
        return None;
    }
    Some(std::slice::from_raw_parts(ptr, len))
}

/// Pure-Rust decision helper for F2FS GC urgency.
///
/// Mirrors `IdleMaint.cpp` (`waitForGc` & `SetGCUrgentPace`):
/// - If `dirty_segments == 0`, nothing can be reclaimed (`false`).
/// - Computes `usable_free = free_segments.saturating_sub(ovp_segments)`.
/// - Triggers GC if usable free space is exhausted (`usable_free == 0`) or
///   `dirty_segments > dirty_threshold`.
#[inline]
pub const fn f2fs_should_run_gc(
    dirty_segments: u64,
    free_segments: u64,
    ovp_segments: u64,
    dirty_threshold: u64,
) -> bool {
    if dirty_segments == 0 {
        return false;
    }
    let usable_free = free_segments.saturating_sub(ovp_segments);
    usable_free == 0 || dirty_segments > dirty_threshold
}

/// Pure-Rust UFS/eMMC lifetime percentage estimator matching `IdleMaint.cpp::GetStorageLifeTime()`.
///
/// - Valid JEDEC `life_time_a` / `life_time_b` values are `0x01..=0x0B`:
///   - `0x01` => `10` (0–10% used)
///   - `0x0A` => `100` (90–100% used)
///   - `0x0B` => `110` (exceeded maximum estimated lifetime)
/// - `0x00` or values `> 0x0B` are treated as undefined/invalid.
/// - Takes `max(valid_a, valid_b) * 10`.
/// - When both `life_time_a` and `life_time_b` are invalid/undefined, falls back to
///   JEDEC `pre_eol_info` warning (`0x02` => `80`) or urgent (`0x03` => `90`), otherwise `-1`.
#[inline]
pub const fn ufs_lifetime_pct(pre_eol_info: u32, life_time_a: u32, life_time_b: u32) -> i32 {
    let a = if life_time_a >= JEDEC_LIFETIME_MIN && life_time_a <= JEDEC_LIFETIME_MAX {
        life_time_a
    } else {
        0
    };
    let b = if life_time_b >= JEDEC_LIFETIME_MIN && life_time_b <= JEDEC_LIFETIME_MAX {
        life_time_b
    } else {
        0
    };

    let max_est = if a >= b { a } else { b };
    if max_est > 0 {
        return (max_est * 10) as i32;
    }

    match pre_eol_info {
        JEDEC_PRE_EOL_WARNING => 80,
        JEDEC_PRE_EOL_URGENT => 90,
        _ => -1,
    }
}

/// Pure-Rust integer GC urgent sleep time calculator (milliseconds).
///
/// Scales inversely with `dirty_segments` using `ONE_MINUTE_IN_MS` (60,000 ms) from
/// `IdleMaint.cpp`, clamped safely to `[min_sleep_ms, max_sleep_ms]` (auto-ordered if inverted).
/// Returns `max_sleep_ms` when `dirty_segments == 0`.
#[inline]
pub const fn calc_gc_sleep_ms(dirty_segments: u64, min_sleep_ms: u32, max_sleep_ms: u32) -> u32 {
    let (lo, hi) = if min_sleep_ms <= max_sleep_ms {
        (min_sleep_ms, max_sleep_ms)
    } else {
        (max_sleep_ms, min_sleep_ms)
    };

    if dirty_segments == 0 {
        return hi;
    }

    let raw = ONE_MINUTE_IN_MS / dirty_segments;
    let lo_u64 = lo as u64;
    let hi_u64 = hi as u64;

    if raw <= lo_u64 {
        lo
    } else if raw >= hi_u64 {
        hi
    } else {
        raw as u32
    }
}

/// Parses an unsigned 64-bit integer (decimal or `0x` hex) from a sysfs file at `path_cstr`.
///
/// Returns `true` and writes `*out` on success; returns `false` on any I/O, null-pointer,
/// or parse error. Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_f2fs_parse_u64_file(path_cstr: *const u8, out: *mut u64) -> bool {
    if path_cstr.is_null() || out.is_null() {
        return false;
    }
    let path_bytes = match unsafe { cstr_bytes_bounded(path_cstr) } {
        Some(b) => b,
        None => return false,
    };
    let path = Path::new(OsStr::from_bytes(path_bytes));
    match read_u64_from_path(path) {
        Some(val) => {
            unsafe {
                *out = val;
            }
            true
        }
        None => false,
    }
}

/// Determines whether F2FS garbage collection should run given segment counters and threshold.
///
/// Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_f2fs_should_run_gc(
    dirty_segments: u64,
    free_segments: u64,
    ovp_segments: u64,
    dirty_threshold: u64,
) -> bool {
    f2fs_should_run_gc(dirty_segments, free_segments, ovp_segments, dirty_threshold)
}

/// Computes UFS/eMMC storage lifetime percentage matching `IdleMaint.cpp::GetStorageLifeTime()`.
///
/// Returns `10..=110` for valid `0x01..=0x0B` estimates, `80`/`90` for Pre-EOL warning/urgent
/// fallback when A/B are undefined, or `-1` when unavailable/invalid. Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_ufs_lifetime_pct(
    pre_eol_info: u32,
    life_time_a: u32,
    life_time_b: u32,
) -> i32 {
    ufs_lifetime_pct(pre_eol_info, life_time_a, life_time_b)
}

/// Computes F2FS `gc_urgent_sleep_time` in milliseconds using integer arithmetic.
///
/// Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_calc_gc_sleep_ms(
    dirty_segments: u64,
    min_sleep_ms: u32,
    max_sleep_ms: u32,
) -> u32 {
    calc_gc_sleep_ms(dirty_segments, min_sleep_ms, max_sleep_ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_sysfs_file(name: &str, content: &[u8]) -> (std::path::PathBuf, CString) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "yasvara_vold_{}_{}_{}",
            name,
            std::process::id(),
            nanos
        ));
        let mut f = File::create(&path).expect("create temp sysfs file");
        f.write_all(content).expect("write temp sysfs file");
        let cstr = CString::new(path.as_os_str().as_bytes()).expect("valid cstr");
        (path, cstr)
    }

    #[test]
    fn test_ufs_lifetime_all_valid_jedec_values() {
        for est in 0x01u32..=0x0Bu32 {
            let expected = (est * 10) as i32;
            assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, est, 0x01), expected);
            assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, 0x01, est), expected);
            assert_eq!(yasvara_vold_ufs_lifetime_pct(0x00, est, 0x00), expected);
            assert_eq!(yasvara_vold_ufs_lifetime_pct(0x00, 0x00, est), expected);
        }
        // Specific boundary checks
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, 0x01, 0x01), 10);
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, 0x0A, 0x04), 100);
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, 0x03, 0x0B), 110);
    }

    #[test]
    fn test_ufs_lifetime_invalid_and_eol_fallback() {
        // Invalid 0x00 with undefined or normal pre_eol_info -> -1
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x00, 0x00, 0x00), -1);
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, 0x00, 0x00), -1);
        // Out-of-range (> 0x0B) ignored
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, 0x0C, 0xFF), -1);
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, 0x0C, 0x05), 50);
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x01, 0x07, u32::MAX), 70);
        // Pre-EOL fallback when A/B are both 0x00
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x02, 0x00, 0x00), 80);
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x03, 0x00, 0x00), 90);
        // Unknown pre_eol_info with 0x00 A/B -> -1
        assert_eq!(yasvara_vold_ufs_lifetime_pct(0x04, 0x00, 0x00), -1);
    }

    #[test]
    fn test_f2fs_should_run_gc_thresholds() {
        // Zero dirty segments never runs GC even if free <= ovp
        assert!(!yasvara_vold_f2fs_should_run_gc(0, 100, 200, 100));
        assert!(!yasvara_vold_f2fs_should_run_gc(0, 0, 0, 0));

        // Strict > threshold matching IdleMaint.cpp (DIRTY_SEGMENTS_THRESHOLD = 100)
        assert!(!yasvara_vold_f2fs_should_run_gc(100, 1000, 200, 100));
        assert!(yasvara_vold_f2fs_should_run_gc(101, 1000, 200, 100));
        assert!(!yasvara_vold_f2fs_should_run_gc(50, 1000, 200, 100));

        // Free segments exhausted at/below OVP reserve triggers GC whenever dirty > 0
        assert!(yasvara_vold_f2fs_should_run_gc(1, 200, 200, 100));
        assert!(yasvara_vold_f2fs_should_run_gc(10, 150, 200, 100));
        assert!(!yasvara_vold_f2fs_should_run_gc(10, 201, 200, 100));

        // Zero threshold triggers for any dirty > 0
        assert!(yasvara_vold_f2fs_should_run_gc(1, 500, 100, 0));
    }

    #[test]
    fn test_calc_gc_sleep_ms() {
        // Zero dirty -> max_sleep_ms
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(0, 50, 5000), 5000);
        // Very low dirty -> clamped to max_sleep_ms
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(1, 50, 5000), 5000);
        // Normal scaling: 60_000 / dirty_segments
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(100, 50, 5000), 600);
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(200, 50, 5000), 300);
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(1200, 50, 5000), 50);
        // Very high dirty -> clamped to min_sleep_ms
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(10_000, 50, 5000), 50);
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(u64::MAX, 50, 5000), 50);
        // Inverted min/max does not panic and normalizes safely
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(0, 5000, 50), 5000);
        assert_eq!(yasvara_vold_calc_gc_sleep_ms(10_000, 5000, 50), 50);
    }

    #[test]
    fn test_parse_u64_bytes_edge_cases() {
        assert_eq!(parse_u64_bytes(b"0\n"), Some(0));
        assert_eq!(parse_u64_bytes(b"  12345 \r\n"), Some(12345));
        assert_eq!(parse_u64_bytes(b"18446744073709551615\n"), Some(u64::MAX));
        assert_eq!(parse_u64_bytes(b"0x0a\n"), Some(10));
        assert_eq!(parse_u64_bytes(b"0X0B"), Some(11));
        assert_eq!(parse_u64_bytes(b"0xffffffffffffffff"), Some(u64::MAX));

        // Invalid cases
        assert_eq!(parse_u64_bytes(b""), None);
        assert_eq!(parse_u64_bytes(b"   \n\t"), None);
        assert_eq!(parse_u64_bytes(b"-1"), None);
        assert_eq!(parse_u64_bytes(b"0x"), None);
        assert_eq!(parse_u64_bytes(b"123abc"), None);
        assert_eq!(parse_u64_bytes(b"18446744073709551616"), None); // u64::MAX + 1
        assert_eq!(parse_u64_bytes(b"0x10000000000000000"), None);
    }

    #[test]
    fn test_ffi_parse_u64_file() {
        // Null pointer guards
        let mut out: u64 = 999;
        assert!(!yasvara_vold_f2fs_parse_u64_file(std::ptr::null(), &mut out));
        assert_eq!(out, 999);

        // Decimal sysfs counter
        let (p1, c1) = make_temp_sysfs_file("dirty_segments", b"  4321\n");
        assert!(!yasvara_vold_f2fs_parse_u64_file(
            c1.as_ptr() as *const u8,
            std::ptr::null_mut()
        ));
        assert!(yasvara_vold_f2fs_parse_u64_file(
            c1.as_ptr() as *const u8,
            &mut out
        ));
        assert_eq!(out, 4321);
        let _ = fs::remove_file(&p1);

        // Hex UFS lifetime sysfs file
        let (p2, c2) = make_temp_sysfs_file("life_time_a", b"0x0B\n");
        assert!(yasvara_vold_f2fs_parse_u64_file(
            c2.as_ptr() as *const u8,
            &mut out
        ));
        assert_eq!(out, 11);
        let _ = fs::remove_file(&p2);

        // Corrupted sysfs content leaves `out` untouched and returns false
        let (p3, c3) = make_temp_sysfs_file("corrupt", b"not_a_number\n");
        out = 777;
        assert!(!yasvara_vold_f2fs_parse_u64_file(
            c3.as_ptr() as *const u8,
            &mut out
        ));
        assert_eq!(out, 777);
        let _ = fs::remove_file(&p3);

        // Missing file returns false
        let missing = CString::new("/tmp/yasvara_vold_nonexistent_sysfs_node_xyz").unwrap();
        assert!(!yasvara_vold_f2fs_parse_u64_file(
            missing.as_ptr() as *const u8,
            &mut out
        ));
    }
}
