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

//! Pure-Rust (`std` only, zero external crates) UFS 4.0 WriteBooster sysfs parser
//! and overflow-safe `u128` geometry calculator for `vold` (`WriteBooster.cpp`).
//!
//! Design goals:
//! - Exact behavioral parity with AOSP `system/vold/WriteBooster.cpp` sysfs paths,
//!   hex/decimal parsing, validation bounds, and `-1` error sentinel returns.
//! - Zero heap allocations on the hot sysfs read/parse path (fixed stack buffers).
//! - Overflow-safe `u128` intermediate geometry math (eliminating `u64` multiplication
//!   edge cases).
//! - Panic-free FFI boundary (`extern "C"`).

use std::convert::TryFrom;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::Path;

#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;

/// Maximum supported byte length for a joined sysfs file path on the stack.
const MAX_SYSFS_PATH_LEN: usize = 1024;

/// Single stack buffer size for reading numeric sysfs attributes.
/// A 64-bit integer in decimal (20 chars) or `0x`-prefixed hex (18 chars) plus
/// whitespace fits comfortably within 64 bytes.
const SYSFS_READ_BUF_LEN: usize = 64;

/// Number of 512-byte sectors in 1 MiB (`1024 * 1024 / 512`).
const SECTORS_PER_MIB: u128 = 2048;

const PATH_ALLOCATION_UNIT_SIZE: &[u8] = b"geometry_descriptor/allocation_unit_size";
const PATH_SEGMENT_SIZE: &[u8] = b"geometry_descriptor/segment_size";
const PATH_WB_CUR_BUF: &[u8] = b"attributes/wb_cur_buf";
const PATH_RAW_DEVICE_CAPACITY: &[u8] = b"geometry_descriptor/raw_device_capacity";
const PATH_WB_AVAIL_BUF: &[u8] = b"attributes/wb_avail_buf";
const PATH_WB_LIFE_TIME_EST: &[u8] = b"attributes/wb_life_time_est";

#[inline]
const fn is_c_ascii_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Trims leading and trailing C/ASCII whitespace from a byte slice without allocating.
#[inline]
fn trim_ascii_whitespace(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if is_c_ascii_space(first) {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if is_c_ascii_space(last) {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

/// Parses an unsigned 64-bit integer from an ASCII byte slice.
///
/// Matches `android::base::Trim` + `android::base::ParseUint<uint64_t>`:
/// - Trims leading/trailing ASCII whitespace.
/// - Accepts `0x` / `0X` prefix for hexadecimal, otherwise base-10 decimal.
/// - Rejects empty strings, signs, trailing garbage, embedded NULs, and overflow.
fn parse_sysfs_u64_slice(input: &[u8]) -> Option<u64> {
    let trimmed = trim_ascii_whitespace(input);
    if trimmed.is_empty() {
        return None;
    }

    let (radix, digits) = if trimmed.len() >= 2
        && trimmed[0] == b'0'
        && (trimmed[1] == b'x' || trimmed[1] == b'X')
    {
        (16u64, &trimmed[2..])
    } else {
        (10u64, trimmed)
    };

    if digits.is_empty() {
        return None;
    }

    let mut acc: u64 = 0;
    for &b in digits {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u64,
            b'a'..=b'f' if radix == 16 => (b - b'a' + 10) as u64,
            b'A'..=b'F' if radix == 16 => (b - b'A' + 10) as u64,
            _ => return None,
        };
        acc = acc.checked_mul(radix)?.checked_add(digit)?;
    }

    Some(acc)
}

/// Converts a NUL-terminated C string pointer into a bounded byte slice.
/// Returns `None` if `ptr` is null, empty, or lacks a NUL terminator within
/// `MAX_SYSFS_PATH_LEN` bytes.
///
/// # Safety
/// `ptr` must be either null or point to a readable NUL-terminated C string.
unsafe fn cstr_to_bounded_bytes<'a>(ptr: *const u8) -> Option<&'a [u8]> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < MAX_SYSFS_PATH_LEN {
        // SAFETY: Caller guarantees readable memory up to the NUL terminator.
        let byte = unsafe { *ptr.add(len) };
        if byte == 0 {
            if len == 0 {
                return None;
            }
            // SAFETY: `len` bytes starting at `ptr` are valid and initialized.
            return Some(unsafe { core::slice::from_raw_parts(ptr, len) });
        }
        len += 1;
    }
    None
}

/// Reads and parses a `u64` sysfs attribute at `<root>/<rel_path>` using only
/// fixed stack buffers (no heap `String` / `PathBuf` / `Vec` allocations).
fn read_sysfs_u64(root: &[u8], rel_path: &[u8]) -> Option<u64> {
    if root.is_empty() || rel_path.is_empty() {
        return None;
    }

    // Strip redundant trailing slashes from root (preserving "/" if root is "/").
    let mut clean_root = root;
    while clean_root.len() > 1 && clean_root[clean_root.len() - 1] == b'/' {
        clean_root = &clean_root[..clean_root.len() - 1];
    }

    let need_sep = clean_root != b"/";
    let total_len = clean_root
        .len()
        .checked_add(usize::from(need_sep))?
        .checked_add(rel_path.len())?;
    if total_len > MAX_SYSFS_PATH_LEN {
        return None;
    }

    let mut path_buf = [0u8; MAX_SYSFS_PATH_LEN];
    let mut pos = 0usize;
    path_buf[pos..pos + clean_root.len()].copy_from_slice(clean_root);
    pos += clean_root.len();
    if need_sep {
        path_buf[pos] = b'/';
        pos += 1;
    }
    path_buf[pos..pos + rel_path.len()].copy_from_slice(rel_path);
    pos += rel_path.len();

    #[cfg(unix)]
    let os_path = OsStr::from_bytes(&path_buf[..pos]);
    #[cfg(not(unix))]
    let os_path = OsStr::new(core::str::from_utf8(&path_buf[..pos]).ok()?);

    let mut file = File::open(Path::new(os_path)).ok()?;

    let mut read_buf = [0u8; SYSFS_READ_BUF_LEN];
    let mut filled = 0usize;
    loop {
        if filled == read_buf.len() {
            // Verify there are no unread bytes remaining (avoid silent truncation).
            let mut extra = [0u8; 1];
            match file.read(&mut extra) {
                Ok(0) => break,
                Ok(_) => return None,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return None,
            }
        }
        match file.read(&mut read_buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }

    parse_sysfs_u64_slice(&read_buf[..filled])
}

#[inline]
fn read_sysfs_u8(root: &[u8], rel_path: &[u8]) -> Option<u8> {
    u8::try_from(read_sysfs_u64(root, rel_path)?).ok()
}

#[inline]
fn read_sysfs_u32(root: &[u8], rel_path: &[u8]) -> Option<u32> {
    u32::try_from(read_sysfs_u64(root, rel_path)?).ok()
}

/// Parses an ASCII hex (`0x`/`0X`) or decimal `u64` from `buf[..len]` into `*out`.
///
/// Returns `true` on success and writes the parsed value to `*out`.
/// Returns `false` on null pointers, empty/invalid input, or `u64` overflow,
/// leaving `*out` unmodified. Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_parse_sysfs_u64(
    buf: *const u8,
    len: usize,
    out: *mut u64,
) -> bool {
    if buf.is_null() || out.is_null() || len == 0 || len > (isize::MAX as usize) {
        return false;
    }
    // SAFETY: Caller guarantees `buf` is valid for `len` bytes and `out` is writable.
    let slice = unsafe { core::slice::from_raw_parts(buf, len) };
    match parse_sysfs_u64_slice(slice) {
        Some(val) => {
            unsafe {
                *out = val;
            }
            true
        }
        None => false,
    }
}

/// Computes the UFS WriteBooster buffer size in MiB using overflow-safe `u128` math.
///
/// Units (per JEDEC UFS 4.0 / AOSP `WriteBooster.cpp`):
/// - `alloc_unit_size`: in units of segments (1-byte field, must be > 0).
/// - `segment_size`: in units of 512-byte sectors (4-byte field, must be > 0).
/// - `wb_cur_buf`: in units of allocation units (4-byte field).
/// - `raw_dev_cap`: raw device capacity in units of 512-byte sectors (8-byte field).
///
/// Returns the buffer size in MiB (`0..=i32::MAX`), or `-1` on invalid geometry,
/// `wb_cur_buf` exceeding `raw_dev_cap`, or `i32::MAX` overflow.
#[no_mangle]
pub extern "C" fn yasvara_vold_wb_calc_buffer_mib(
    alloc_unit_size: u8,
    segment_size: u32,
    wb_cur_buf: u32,
    raw_dev_cap: u64,
) -> i32 {
    if alloc_unit_size == 0 || segment_size == 0 {
        return -1;
    }

    // Max product: u32::MAX * u32::MAX * u8::MAX < 2^72, guaranteed never to overflow u128.
    let wb_sectors: u128 = (wb_cur_buf as u128)
        * (segment_size as u128)
        * (alloc_unit_size as u128);

    // Exact equivalence: for B > 0, A > floor(C / B)  <==>  A * B > C.
    if wb_sectors > (raw_dev_cap as u128) {
        return -1;
    }

    let wb_mib: u128 = wb_sectors / SECTORS_PER_MIB;
    if wb_mib > (i32::MAX as u128) {
        return -1;
    }

    wb_mib as i32
}

/// Converts UFS `wb_avail_buf` (`0x00..=0x0A`, 10% granularity) to a percentage (`0..=100`).
///
/// Returns `-1` for reserved values (`> 10`).
#[no_mangle]
pub extern "C" fn yasvara_vold_wb_calc_avail_pct(wb_avail_buf: u32) -> i32 {
    if wb_avail_buf > 10 {
        return -1;
    }
    (wb_avail_buf * 10) as i32
}

/// Converts UFS `wb_life_time_est` (`0x01..=0x0B`) to lifetime used percentage (`0..=100`).
///
/// - `0x00`: Information not available / WriteBooster disabled -> `-1`.
/// - `0x01..=0x0A`: `0%..=90%` (`10 * (val - 1)`).
/// - `0x0B`: Exceeded maximum estimated lifetime -> `100`.
/// - `> 0x0B`: Reserved -> `-1`.
#[no_mangle]
pub extern "C" fn yasvara_vold_wb_calc_lifetime_pct(wb_life_time_est: u32) -> i32 {
    if wb_life_time_est == 0 || wb_life_time_est > 11 {
        return -1;
    }
    (10 * (wb_life_time_est - 1)) as i32
}

/// Reads UFS geometry/attribute sysfs nodes under `sysfs_root_cstr` and returns
/// the WriteBooster buffer size in MiB, or `-1` on any read/parse/bounds error.
#[no_mangle]
pub extern "C" fn yasvara_vold_wb_get_buffer_size(sysfs_root_cstr: *const u8) -> i32 {
    // SAFETY: Bounded NUL-terminated check handles null pointers safely.
    let Some(root) = (unsafe { cstr_to_bounded_bytes(sysfs_root_cstr) }) else {
        return -1;
    };

    let Some(alloc_unit_size) = read_sysfs_u8(root, PATH_ALLOCATION_UNIT_SIZE) else {
        return -1;
    };
    let Some(segment_size) = read_sysfs_u32(root, PATH_SEGMENT_SIZE) else {
        return -1;
    };
    let Some(wb_cur_buf) = read_sysfs_u32(root, PATH_WB_CUR_BUF) else {
        return -1;
    };
    let Some(raw_dev_cap) = read_sysfs_u64(root, PATH_RAW_DEVICE_CAPACITY) else {
        return -1;
    };

    yasvara_vold_wb_calc_buffer_mib(alloc_unit_size, segment_size, wb_cur_buf, raw_dev_cap)
}

/// Reads `attributes/wb_avail_buf` under `sysfs_root_cstr` and returns the
/// remaining WriteBooster buffer capacity percentage (`0..=100`), or `-1` on error.
#[no_mangle]
pub extern "C" fn yasvara_vold_wb_get_buffer_avail_pct(sysfs_root_cstr: *const u8) -> i32 {
    // SAFETY: Bounded NUL-terminated check handles null pointers safely.
    let Some(root) = (unsafe { cstr_to_bounded_bytes(sysfs_root_cstr) }) else {
        return -1;
    };

    let Some(avail_buf) = read_sysfs_u8(root, PATH_WB_AVAIL_BUF) else {
        return -1;
    };

    yasvara_vold_wb_calc_avail_pct(avail_buf as u32)
}

/// Reads `attributes/wb_life_time_est` under `sysfs_root_cstr` and returns the
/// WriteBooster lifetime used percentage (`0..=100`), or `-1` if disabled/invalid.
#[no_mangle]
pub extern "C" fn yasvara_vold_wb_get_lifetime_pct(sysfs_root_cstr: *const u8) -> i32 {
    // SAFETY: Bounded NUL-terminated check handles null pointers safely.
    let Some(root) = (unsafe { cstr_to_bounded_bytes(sysfs_root_cstr) }) else {
        return -1;
    };

    let Some(life_time_est) = read_sysfs_u8(root, PATH_WB_LIFE_TIME_EST) else {
        return -1;
    };

    yasvara_vold_wb_calc_lifetime_pct(life_time_est as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempSysfsDir {
        root: PathBuf,
    }

    impl TempSysfsDir {
        fn new(label: &str) -> Self {
            let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let root = std::env::temp_dir().join(format!("yasvara_vold_wb_{label}_{pid}_{id}"));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(root.join("geometry_descriptor")).unwrap();
            fs::create_dir_all(root.join("attributes")).unwrap();
            Self { root }
        }

        fn write_attr(&self, rel: &str, content: &str) {
            let full = self.root.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(full, content).unwrap();
        }

        fn root_cstr(&self) -> CString {
            CString::new(self.root.to_str().unwrap()).unwrap()
        }

        fn root_cstr_with_trailing_slash(&self) -> CString {
            let s = format!("{}/", self.root.to_str().unwrap());
            CString::new(s).unwrap()
        }
    }

    impl Drop for TempSysfsDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn call_parse(s: &[u8]) -> Option<u64> {
        let mut out: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let ok = yasvara_vold_parse_sysfs_u64(s.as_ptr(), s.len(), &mut out);
        if ok {
            Some(out)
        } else {
            assert_eq!(out, 0xDEAD_BEEF_CAFE_BABE, "out must remain untouched on error");
            None
        }
    }

    #[test]
    fn test_parse_sysfs_u64_valid_hex_and_decimal() {
        assert_eq!(call_parse(b"0"), Some(0));
        assert_eq!(call_parse(b"42"), Some(42));
        assert_eq!(call_parse(b"  1234567890\n"), Some(1_234_567_890));
        assert_eq!(call_parse(b"\t\r\x0b\x0c 18446744073709551615 \n"), Some(u64::MAX));
        assert_eq!(call_parse(b"010"), Some(10)); // decimal, not octal

        assert_eq!(call_parse(b"0x0"), Some(0));
        assert_eq!(call_parse(b"0X0"), Some(0));
        assert_eq!(call_parse(b"0x0a\n"), Some(10));
        assert_eq!(call_parse(b"  0XDeAdBeEf \r\n"), Some(0xDEAD_BEEF));
        assert_eq!(call_parse(b"0xffffffffffffffff"), Some(u64::MAX));
        assert_eq!(call_parse(b"0x000000000000000000000001"), Some(1));
    }

    #[test]
    fn test_parse_sysfs_u64_invalid_and_overflow() {
        assert_eq!(call_parse(b""), None);
        assert_eq!(call_parse(b"   \n\t\r  "), None);
        assert_eq!(call_parse(b"0x"), None);
        assert_eq!(call_parse(b"0X"), None);
        assert_eq!(call_parse(b"-1"), None);
        assert_eq!(call_parse(b"-0x1"), None);
        assert_eq!(call_parse(b"+1"), None);
        assert_eq!(call_parse(b"123abc"), None);
        assert_eq!(call_parse(b"0x1g"), None);
        assert_eq!(call_parse(b"12 34"), None);
        assert_eq!(call_parse(b"42\0"), None);
        // u64::MAX + 1 in decimal and hex
        assert_eq!(call_parse(b"18446744073709551616"), None);
        assert_eq!(call_parse(b"0x10000000000000000"), None);
        assert_eq!(call_parse(b"999999999999999999999999999999"), None);
    }

    #[test]
    fn test_parse_sysfs_u64_ffi_null_guards() {
        let mut out: u64 = 77;
        assert!(!yasvara_vold_parse_sysfs_u64(core::ptr::null(), 4, &mut out));
        assert_eq!(out, 77);
        assert!(!yasvara_vold_parse_sysfs_u64(b"123".as_ptr(), 3, core::ptr::null_mut()));
        assert!(!yasvara_vold_parse_sysfs_u64(b"123".as_ptr(), 0, &mut out));
        assert_eq!(out, 77);
    }

    #[test]
    fn test_calc_buffer_mib_normal_and_ufs4_geometry() {
        // Realistic UFS 4.0 512GB device:
        // alloc_unit_size = 1, segment_size = 0x2000 (8192 sectors = 4 MiB),
        // wb_cur_buf = 0x2000 (8192 AUs -> 32768 MiB = 32 GiB), raw_dev_cap = 1_000_000_000 sectors.
        assert_eq!(
            yasvara_vold_wb_calc_buffer_mib(1, 0x2000, 0x2000, 1_000_000_000),
            32_768
        );

        // alloc_unit_size = 4, segment_size = 0x2000, wb_cur_buf = 256 -> 4096 MiB (4 GiB)
        assert_eq!(
            yasvara_vold_wb_calc_buffer_mib(4, 0x2000, 256, 1_000_000_000),
            4_096
        );

        // Sub-MiB truncation matches integer division by 2048
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(1, 2047, 1, 10_000), 0);
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(1, 2048, 1, 10_000), 1);
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(1, 4095, 1, 10_000), 1);

        // Zero wb_cur_buf is valid (0 MiB), even if raw_dev_cap == 0
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(1, 2048, 0, 0), 0);
    }

    #[test]
    fn test_calc_buffer_mib_boundaries_and_overflows() {
        // Zero allocation_unit_size or segment_size -> -1
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(0, 2048, 1, 1_000_000), -1);
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(1, 0, 1, 1_000_000), -1);

        // Exact raw_dev_cap boundary vs +1 sector over
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(4, 2048, 10, 4 * 2048 * 10), 40);
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(4, 2048, 10, 4 * 2048 * 10 - 1), -1);

        // Non-divisible raw_dev_cap check: floor(10 / 3) = 3; A=3 OK, A=4 rejected
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(3, 1, 3, 10), 0);
        assert_eq!(yasvara_vold_wb_calc_buffer_mib(3, 1, 4, 10), -1);

        // Extreme u128 overflow guard: u8::MAX * u32::MAX * u32::MAX > u64::MAX
        assert_eq!(
            yasvara_vold_wb_calc_buffer_mib(u8::MAX, u32::MAX, u32::MAX, u64::MAX),
            -1
        );

        // Exact i32::MAX MiB boundary
        assert_eq!(
            yasvara_vold_wb_calc_buffer_mib(1, 2048, i32::MAX as u32, u64::MAX),
            i32::MAX
        );

        // i32::MAX + 1 MiB overflow -> -1
        assert_eq!(
            yasvara_vold_wb_calc_buffer_mib(1, 2048, (i32::MAX as u32) + 1, u64::MAX),
            -1
        );
    }

    #[test]
    fn test_calc_avail_pct() {
        for raw in 0..=10u32 {
            assert_eq!(yasvara_vold_wb_calc_avail_pct(raw), (raw * 10) as i32);
        }
        assert_eq!(yasvara_vold_wb_calc_avail_pct(11), -1);
        assert_eq!(yasvara_vold_wb_calc_avail_pct(0xFF), -1);
        assert_eq!(yasvara_vold_wb_calc_avail_pct(u32::MAX), -1);
    }

    #[test]
    fn test_calc_lifetime_pct() {
        assert_eq!(yasvara_vold_wb_calc_lifetime_pct(0), -1);
        for raw in 1..=11u32 {
            assert_eq!(
                yasvara_vold_wb_calc_lifetime_pct(raw),
                (10 * (raw - 1)) as i32
            );
        }
        assert_eq!(yasvara_vold_wb_calc_lifetime_pct(12), -1);
        assert_eq!(yasvara_vold_wb_calc_lifetime_pct(0xFF), -1);
        assert_eq!(yasvara_vold_wb_calc_lifetime_pct(u32::MAX), -1);
    }

    #[test]
    fn test_synthetic_sysfs_hex_and_trailing_slash() {
        let dir = TempSysfsDir::new("hex_ok");
        dir.write_attr("geometry_descriptor/allocation_unit_size", "0x04\n");
        dir.write_attr("geometry_descriptor/segment_size", "0x00002000\n");
        dir.write_attr("attributes/wb_cur_buf", "0x00000100\n");
        dir.write_attr("geometry_descriptor/raw_device_capacity", "0x000000003b9e0000\n");
        dir.write_attr("attributes/wb_avail_buf", "0x07\n");
        dir.write_attr("attributes/wb_life_time_est", "0x02\n");

        let root = dir.root_cstr();
        assert_eq!(yasvara_vold_wb_get_buffer_size(root.as_ptr() as *const u8), 4_096);
        assert_eq!(yasvara_vold_wb_get_buffer_avail_pct(root.as_ptr() as *const u8), 70);
        assert_eq!(yasvara_vold_wb_get_lifetime_pct(root.as_ptr() as *const u8), 10);

        let root_slash = dir.root_cstr_with_trailing_slash();
        assert_eq!(
            yasvara_vold_wb_get_buffer_size(root_slash.as_ptr() as *const u8),
            4_096
        );
        assert_eq!(
            yasvara_vold_wb_get_buffer_avail_pct(root_slash.as_ptr() as *const u8),
            70
        );
        assert_eq!(
            yasvara_vold_wb_get_lifetime_pct(root_slash.as_ptr() as *const u8),
            10
        );
    }

    #[test]
    fn test_synthetic_sysfs_decimal_and_edge_values() {
        let dir = TempSysfsDir::new("dec_ok");
        dir.write_attr("geometry_descriptor/allocation_unit_size", " 2 \n");
        dir.write_attr("geometry_descriptor/segment_size", "4096\n");
        dir.write_attr("attributes/wb_cur_buf", "128\n");
        dir.write_attr("geometry_descriptor/raw_device_capacity", "100000000\n");
        dir.write_attr("attributes/wb_avail_buf", "10\n");
        dir.write_attr("attributes/wb_life_time_est", "11\n");

        let root = dir.root_cstr();
        // 2 * 4096 * 128 = 1_048_576 sectors / 2048 = 512 MiB
        assert_eq!(yasvara_vold_wb_get_buffer_size(root.as_ptr() as *const u8), 512);
        assert_eq!(yasvara_vold_wb_get_buffer_avail_pct(root.as_ptr() as *const u8), 100);
        assert_eq!(yasvara_vold_wb_get_lifetime_pct(root.as_ptr() as *const u8), 100);
    }

    #[test]
    fn test_synthetic_sysfs_errors_and_narrowing_overflows() {
        // Null and empty root pointers
        assert_eq!(yasvara_vold_wb_get_buffer_size(core::ptr::null()), -1);
        assert_eq!(yasvara_vold_wb_get_buffer_avail_pct(core::ptr::null()), -1);
        assert_eq!(yasvara_vold_wb_get_lifetime_pct(core::ptr::null()), -1);

        let empty = CString::new("").unwrap();
        assert_eq!(yasvara_vold_wb_get_buffer_size(empty.as_ptr() as *const u8), -1);
        assert_eq!(yasvara_vold_wb_get_buffer_avail_pct(empty.as_ptr() as *const u8), -1);
        assert_eq!(yasvara_vold_wb_get_lifetime_pct(empty.as_ptr() as *const u8), -1);

        // Missing files
        let dir = TempSysfsDir::new("errors");
        let root = dir.root_cstr();
        assert_eq!(yasvara_vold_wb_get_buffer_size(root.as_ptr() as *const u8), -1);
        assert_eq!(yasvara_vold_wb_get_buffer_avail_pct(root.as_ptr() as *const u8), -1);
        assert_eq!(yasvara_vold_wb_get_lifetime_pct(root.as_ptr() as *const u8), -1);

        // Out-of-range u8 narrowing (0x100 > u8::MAX) & disabled lifetime (0x00)
        dir.write_attr("geometry_descriptor/allocation_unit_size", "0x100\n");
        dir.write_attr("geometry_descriptor/segment_size", "0x2000\n");
        dir.write_attr("attributes/wb_cur_buf", "0x10\n");
        dir.write_attr("geometry_descriptor/raw_device_capacity", "0x3b9e0000\n");
        dir.write_attr("attributes/wb_avail_buf", "0x100\n");
        dir.write_attr("attributes/wb_life_time_est", "0x00\n");
        assert_eq!(yasvara_vold_wb_get_buffer_size(root.as_ptr() as *const u8), -1);
        assert_eq!(yasvara_vold_wb_get_buffer_avail_pct(root.as_ptr() as *const u8), -1);
        assert_eq!(yasvara_vold_wb_get_lifetime_pct(root.as_ptr() as *const u8), -1);

        // Out-of-range u32 narrowing (0x100000000 > u32::MAX)
        dir.write_attr("geometry_descriptor/allocation_unit_size", "0x01\n");
        dir.write_attr("geometry_descriptor/segment_size", "0x100000000\n");
        assert_eq!(yasvara_vold_wb_get_buffer_size(root.as_ptr() as *const u8), -1);

        // Oversized sysfs file (> 64 bytes) rejected without silent truncation
        let oversized = format!("{}1\n", " ".repeat(80));
        dir.write_attr("attributes/wb_avail_buf", &oversized);
        assert_eq!(yasvara_vold_wb_get_buffer_avail_pct(root.as_ptr() as *const u8), -1);

        // Non-numeric garbage
        dir.write_attr("attributes/wb_life_time_est", "not_a_number\n");
        assert_eq!(yasvara_vold_wb_get_lifetime_pct(root.as_ptr() as *const u8), -1);
    }
}
