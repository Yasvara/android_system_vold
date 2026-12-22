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

//! Zero-allocation `/proc` scanner for `vold` (`Process.cpp`).
//!
//! Replaces per-line `getline` + `std::string` allocations in `checkMaps()` and
//! `setmntent`/`getmntent` overhead in `KillProcessesWithTmpfsMounts()` with
//! fixed stack-buffered raw `open`/`read`/`close` loops and an AArch64 NEON
//! (`vceqq_u8`) byte scanner for `'/'` and `'\n'` (with a portable scalar
//! fallback for host tests).

use std::panic::{catch_unwind, AssertUnwindSafe};

// Linux O_RDONLY | O_CLOEXEC (identical on aarch64 Android Bionic and x86_64 Linux glibc).
const O_RDONLY: i32 = 0;
const O_CLOEXEC: i32 = 0o2000000;
const EINTR: i32 = 4;

/// Fixed stack read buffer size (8 KiB) for zero-allocation `/proc` streaming.
const IO_BUF_SIZE: usize = 8192;

/// Stack cache capacity for prefix slices to avoid repeated `strlen` per line.
const STACK_PREFIX_CAP: usize = 32;

/// Defensive upper bound for C-string length scanning.
const MAX_CSTR_LEN: usize = 65536;

extern "C" {
    fn open(pathname: *const core::ffi::c_char, flags: core::ffi::c_int, ...) -> core::ffi::c_int;
    fn read(fd: core::ffi::c_int, buf: *mut core::ffi::c_void, count: usize) -> isize;
    fn close(fd: core::ffi::c_int) -> core::ffi::c_int;

    #[cfg(target_os = "android")]
    fn __errno() -> *mut i32;

    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    fn __errno_location() -> *mut i32;
}

#[inline]
fn last_errno() -> i32 {
    #[cfg(target_os = "android")]
    unsafe {
        let ptr = __errno();
        if ptr.is_null() {
            0
        } else {
            *ptr
        }
    }

    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    unsafe {
        let ptr = __errno_location();
        if ptr.is_null() {
            0
        } else {
            *ptr
        }
    }

    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        0
    }
}

/// RAII guard for a raw POSIX file descriptor.
struct OwnedFd(i32);

impl OwnedFd {
    #[inline]
    unsafe fn open_ro_cloexec(path_cstr: *const u8) -> Option<Self> {
        if path_cstr.is_null() {
            return None;
        }
        loop {
            let fd = open(path_cstr as *const core::ffi::c_char, O_RDONLY | O_CLOEXEC);
            if fd >= 0 {
                return Some(Self(fd));
            }
            if last_errno() != EINTR {
                return None;
            }
        }
    }

    #[inline]
    fn read_chunk(&self, dst: &mut [u8]) -> Result<usize, ()> {
        loop {
            let n = unsafe { read(self.0, dst.as_mut_ptr() as *mut core::ffi::c_void, dst.len()) };
            if n >= 0 {
                return Ok(n as usize);
            }
            if last_errno() != EINTR {
                return Err(());
            }
        }
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                let _ = close(self.0);
            }
        }
    }
}

/// Portable scalar byte search fallback.
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
fn find_byte_scalar(haystack: &[u8], needle: u8) -> Option<usize> {
    let mut i = 0;
    let len = haystack.len();
    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Handwritten AArch64 NEON (`vceqq_u8`) byte scanner for `'/'` and `'\n'`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn find_byte_neon(haystack: &[u8], needle: u8) -> Option<usize> {
    use core::arch::aarch64::{
        vceqq_u8, vdupq_n_u8, vgetq_lane_u64, vld1q_u8, vmaxvq_u8, vreinterpretq_u64_u8,
    };

    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let target = vdupq_n_u8(needle);
    let mut i = 0usize;

    while i + 16 <= len {
        let chunk = vld1q_u8(ptr.add(i));
        let cmp = vceqq_u8(chunk, target);
        if vmaxvq_u8(cmp) != 0 {
            let lanes = vreinterpretq_u64_u8(cmp);
            let lo = vgetq_lane_u64::<0>(lanes);
            if lo != 0 {
                #[cfg(target_endian = "little")]
                let offset = (lo.trailing_zeros() as usize) >> 3;
                #[cfg(target_endian = "big")]
                let offset = (lo.leading_zeros() as usize) >> 3;
                return Some(i + offset);
            }
            let hi = vgetq_lane_u64::<1>(lanes);
            #[cfg(target_endian = "little")]
            let offset = 8 + ((hi.trailing_zeros() as usize) >> 3);
            #[cfg(target_endian = "big")]
            let offset = 8 + ((hi.leading_zeros() as usize) >> 3);
            return Some(i + offset);
        }
        i += 16;
    }

    while i < len {
        if *ptr.add(i) == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Dispatches to NEON on AArch64 and scalar fallback elsewhere.
#[inline]
fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { find_byte_neon(haystack, needle) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        find_byte_scalar(haystack, needle)
    }
}

/// Converts a NUL-terminated C string pointer into a byte slice without allocating.
#[inline]
unsafe fn cstr_to_bytes<'a>(ptr: *const u8) -> Option<&'a [u8]> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < MAX_CSTR_LEN && *ptr.add(len) != 0 {
        len += 1;
    }
    Some(core::slice::from_raw_parts(ptr, len))
}

/// Zero-allocation prefix matcher over a C array of NUL-terminated prefix strings.
struct PrefixList<'a> {
    cached: [&'a [u8]; STACK_PREFIX_CAP],
    cached_len: usize,
    raw_ptrs: *const *const u8,
    raw_count: usize,
    max_prefix_len: usize,
}

impl<'a> PrefixList<'a> {
    unsafe fn from_raw(prefixes: *const *const u8, prefix_count: usize) -> Option<Self> {
        if prefixes.is_null() || prefix_count == 0 {
            return None;
        }
        let mut cached = [&[][..]; STACK_PREFIX_CAP];
        let mut cached_len = 0usize;
        let mut max_prefix_len = 0usize;

        let initial = if prefix_count < STACK_PREFIX_CAP {
            prefix_count
        } else {
            STACK_PREFIX_CAP
        };

        let mut i = 0usize;
        while i < initial {
            let p = *prefixes.add(i);
            if let Some(bytes) = cstr_to_bytes(p) {
                if !bytes.is_empty() {
                    cached[cached_len] = bytes;
                    cached_len += 1;
                    if bytes.len() > max_prefix_len {
                        max_prefix_len = bytes.len();
                    }
                }
            }
            i += 1;
        }

        // Scan any overflow prefixes once just to compute max_prefix_len.
        while i < prefix_count {
            let p = *prefixes.add(i);
            if let Some(bytes) = cstr_to_bytes(p) {
                if bytes.len() > max_prefix_len {
                    max_prefix_len = bytes.len();
                }
            }
            i += 1;
        }

        if max_prefix_len == 0 {
            return None;
        }

        Some(Self {
            cached,
            cached_len,
            raw_ptrs: prefixes,
            raw_count: prefix_count,
            max_prefix_len,
        })
    }

    #[inline]
    fn any_matches(&self, candidate: &[u8]) -> bool {
        let mut i = 0usize;
        while i < self.cached_len {
            if candidate.starts_with(self.cached[i]) {
                return true;
            }
            i += 1;
        }

        if self.raw_count > STACK_PREFIX_CAP {
            let mut j = STACK_PREFIX_CAP;
            while j < self.raw_count {
                let p = unsafe { *self.raw_ptrs.add(j) };
                if let Some(bytes) = unsafe { cstr_to_bytes(p) } {
                    if !bytes.is_empty() && candidate.starts_with(bytes) {
                        return true;
                    }
                }
                j += 1;
            }
        }
        false
    }
}

/// Checks a single `/proc/<pid>/maps` line (without trailing `'\n'`) for any matching prefix.
#[inline]
fn match_maps_line(line: &[u8], prefixes: &PrefixList<'_>) -> bool {
    if let Some(slash_pos) = find_byte(line, b'/') {
        if let Some(path_part) = line.get(slash_pos..) {
            return prefixes.any_matches(path_part);
        }
    }
    false
}

/// Scans an in-memory `/proc/<pid>/maps` buffer line-by-line without allocating.
fn scan_maps_slice(buf: &[u8], prefixes: &PrefixList<'_>) -> bool {
    let mut rest = buf;
    while !rest.is_empty() {
        match find_byte(rest, b'\n') {
            Some(nl) => {
                if let Some(line) = rest.get(..nl) {
                    if match_maps_line(line, prefixes) {
                        return true;
                    }
                }
                rest = match rest.get(nl + 1..) {
                    Some(tail) => tail,
                    None => break,
                };
            }
            None => {
                return match_maps_line(rest, prefixes);
            }
        }
    }
    false
}

/// Decodes Linux procfs octal escapes (`\040`, `\011`, `\012`, `\134`, etc.) on the fly
/// and checks whether the unescaped `raw_field` starts with `prefix`.
fn starts_with_unescaped(raw_field: &[u8], prefix: &[u8]) -> bool {
    if prefix.is_empty() {
        return false;
    }
    // Fast path: no backslash escapes in the raw field.
    if find_byte(raw_field, b'\\').is_none() {
        return raw_field.starts_with(prefix);
    }

    let mut ri = 0usize;
    let mut pi = 0usize;
    let rlen = raw_field.len();
    let plen = prefix.len();

    while pi < plen {
        if ri >= rlen {
            return false;
        }
        let b = if raw_field[ri] == b'\\' && ri + 3 < rlen {
            let d0 = raw_field[ri + 1];
            let d1 = raw_field[ri + 2];
            let d2 = raw_field[ri + 3];
            if (b'0'..=b'3').contains(&d0)
                && (b'0'..=b'7').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
            {
                ri += 4;
                ((d0 - b'0') << 6) | ((d1 - b'0') << 3) | (d2 - b'0')
            } else {
                ri += 1;
                b'\\'
            }
        } else {
            let ch = raw_field[ri];
            ri += 1;
            ch
        };

        if b != prefix[pi] {
            return false;
        }
        pi += 1;
    }
    true
}

#[inline]
fn is_all_ascii_digits(s: &[u8]) -> bool {
    if s.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < s.len() {
        if !s[i].is_ascii_digit() {
            return false;
        }
        i += 1;
    }
    true
}

/// Checks a single `/proc/<pid>/mountinfo` (or `/proc/<pid>/mounts`) line for a `tmpfs`
/// mount whose mountpoint starts with `prefix`.
///
/// `/proc/<pid>/mountinfo` format:
///   `<id> <parent_id> <maj:min> <root> <mount_point> <opts> [opt_fields...] - <fstype> <source> <super_opts>`
///
/// `/proc/<pid>/mounts` fallback format:
///   `<fsname> <mount_point> <fstype> <opts> <dump> <pass>`
fn match_mountinfo_tmpfs_line(line: &[u8], prefix: &[u8]) -> bool {
    if line.is_empty() || prefix.is_empty() {
        return false;
    }

    let mut iter = line.split(|&b| b == b' ' || b == b'\t').filter(|f| !f.is_empty());

    let f0 = match iter.next() {
        Some(v) => v,
        None => return false,
    };
    let f1 = match iter.next() {
        Some(v) => v,
        None => return false,
    };
    let f2 = match iter.next() {
        Some(v) => v,
        None => return false,
    };

    // Detect `/proc/<pid>/mountinfo` by numeric mount ID + parent ID.
    if is_all_ascii_digits(f0) && is_all_ascii_digits(f1) {
        // f2 = maj:min, f3 = root, f4 = mount_point
        let _f3 = match iter.next() {
            Some(v) => v,
            None => return false,
        };
        let mount_point = match iter.next() {
            Some(v) => v,
            None => return false,
        };

        // Fast reject on mount_point prefix before scanning optional fields.
        if !starts_with_unescaped(mount_point, prefix) {
            return false;
        }

        // Advance past mount options and optional fields until the `-` separator.
        for field in iter.by_ref() {
            if field == b"-" {
                let fs_type = match iter.next() {
                    Some(v) => v,
                    None => return false,
                };
                return fs_type == b"tmpfs";
            }
        }
        return false;
    }

    // Fallback for `/proc/<pid>/mounts`: `<fsname> <mount_point> <fstype> ...`
    // Matches vold's original `strncmp(mnt_fsname, "tmpfs", 5) == 0` and also checks `fstype`.
    let is_tmpfs = f0.starts_with(b"tmpfs") || f2 == b"tmpfs";
    is_tmpfs && starts_with_unescaped(f1, prefix)
}

/// Streams a `/proc` file in fixed 8 KiB stack chunks and evaluates `line_matcher`
/// on every line without heap allocation.
fn stream_proc_file<F>(path_cstr: *const u8, max_interest_len: usize, mut line_matcher: F) -> bool
where
    F: FnMut(&[u8]) -> bool,
{
    let fd = match unsafe { OwnedFd::open_ro_cloexec(path_cstr) } {
        Some(f) => f,
        None => return false,
    };

    let mut buf = [0u8; IO_BUF_SIZE];
    let mut carry = 0usize;
    let mut skip_to_newline = false;

    loop {
        let dst = match buf.get_mut(carry..) {
            Some(s) if !s.is_empty() => s,
            _ => return false,
        };

        let n = match fd.read_chunk(dst) {
            Ok(0) => break,
            Ok(n) => n,
            Err(()) => return false,
        };

        let valid_len = carry + n;
        let mut pos = 0usize;

        while pos < valid_len {
            let slice = match buf.get(pos..valid_len) {
                Some(s) => s,
                None => break,
            };
            match find_byte(slice, b'\n') {
                Some(rel_nl) => {
                    if !skip_to_newline {
                        if let Some(line) = slice.get(..rel_nl) {
                            if line_matcher(line) {
                                return true;
                            }
                        }
                    }
                    skip_to_newline = false;
                    pos += rel_nl + 1;
                }
                None => {
                    // Partial line without '\n' in current chunk.
                    break;
                }
            }
        }

        let rem = valid_len.saturating_sub(pos);
        if rem == 0 {
            carry = 0;
        } else if rem < IO_BUF_SIZE {
            if skip_to_newline {
                carry = 0;
            } else {
                buf.copy_within(pos..valid_len, 0);
                carry = rem;
            }
        } else {
            // Single line exceeded IO_BUF_SIZE without a newline.
            // Evaluate the buffered prefix once, then skip the remainder of this overly long line.
            if !skip_to_newline {
                if let Some(full) = buf.get(..valid_len) {
                    if line_matcher(full) {
                        return true;
                    }
                    // If a '/' hasn't even appeared yet, keep scanning subsequent chunks for it.
                    // Otherwise if enough bytes after '/' were checked, skip until '\n'.
                    if max_interest_len == 0 || find_byte(full, b'/').is_some() {
                        skip_to_newline = true;
                    }
                }
            }
            carry = 0;
        }
    }

    if !skip_to_newline && carry > 0 {
        if let Some(line) = buf.get(..carry) {
            if line_matcher(line) {
                return true;
            }
        }
    }

    false
}

/// Parses an ASCII PID byte slice (`d_name`) into a positive `i32`, or `-1` if invalid.
#[inline]
fn parse_pid_slice(bytes: &[u8]) -> i32 {
    // Valid Linux PIDs are positive integers in 1..=i32::MAX (1..=10 ASCII digits, no leading '0').
    if bytes.is_empty() || bytes.len() > 10 || bytes[0] == b'0' {
        return -1;
    }

    let mut acc: i32 = 0;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if !b.is_ascii_digit() {
            return -1;
        }
        let digit = (b - b'0') as i32;
        acc = match acc.checked_mul(10).and_then(|v| v.checked_add(digit)) {
            Some(v) => v,
            None => return -1,
        };
        i += 1;
    }

    if acc > 0 {
        acc
    } else {
        -1
    }
}

// ============================================================================
// C FFI Exports
// ============================================================================

/// Scans `/proc/<pid>/maps` at `maps_path_cstr` for any mapped path starting with
/// any NUL-terminated prefix in `prefixes[0..prefix_count]`.
///
/// Zero heap allocations. Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_check_maps_prefix(
    maps_path_cstr: *const u8,
    prefixes: *const *const u8,
    prefix_count: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if maps_path_cstr.is_null() {
            return false;
        }
        let prefix_list = match unsafe { PrefixList::from_raw(prefixes, prefix_count) } {
            Some(list) => list,
            None => return false,
        };
        stream_proc_file(maps_path_cstr, prefix_list.max_prefix_len, |line| {
            match_maps_line(line, &prefix_list)
        })
    }))
    .unwrap_or(false)
}

/// Pure buffer scanner for `/proc/<pid>/maps` data (`buf[0..buf_len]`).
///
/// Zero heap allocations. Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_scan_maps_buf(
    buf: *const u8,
    buf_len: usize,
    prefixes: *const *const u8,
    prefix_count: usize,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || buf_len == 0 {
            return false;
        }
        let prefix_list = match unsafe { PrefixList::from_raw(prefixes, prefix_count) } {
            Some(list) => list,
            None => return false,
        };
        let slice = unsafe { core::slice::from_raw_parts(buf, buf_len) };
        scan_maps_slice(slice, &prefix_list)
    }))
    .unwrap_or(false)
}

/// Scans `/proc/<pid>/mountinfo` (or `/proc/<pid>/mounts`) at `mountinfo_path_cstr`
/// for any `tmpfs` mount whose mountpoint starts with `prefix_cstr`.
///
/// Zero heap allocations. Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_check_mountinfo_tmpfs(
    mountinfo_path_cstr: *const u8,
    prefix_cstr: *const u8,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if mountinfo_path_cstr.is_null() || prefix_cstr.is_null() {
            return false;
        }
        let prefix = match unsafe { cstr_to_bytes(prefix_cstr) } {
            Some(p) if !p.is_empty() => p,
            _ => return false,
        };
        stream_proc_file(mountinfo_path_cstr, 0, |line| {
            match_mountinfo_tmpfs_line(line, prefix)
        })
    }))
    .unwrap_or(false)
}

/// Parses a `/proc` directory entry name (`name[0..len]`) as a positive PID (`> 0`).
/// Returns `-1` on null/empty/non-digit/zero/leading-zero/overflow input.
///
/// Never panics across FFI.
#[no_mangle]
pub extern "C" fn yasvara_vold_parse_pid_bytes(name: *const u8, len: usize) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if name.is_null() || len == 0 || len > 10 {
            return -1;
        }
        let bytes = unsafe { core::slice::from_raw_parts(name, len) };
        parse_pid_slice(bytes)
    }))
    .unwrap_or(-1)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn write_temp_file(tag: &str, contents: &[u8]) -> (std::path::PathBuf, CString) {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("yasvara_vold_{}_{}_{}.tmp", tag, pid, id));
        fs::write(&path, contents).expect("failed to write temp test file");
        let cstr = CString::new(path.to_str().expect("utf8 path")).expect("cstring");
        (path, cstr)
    }

    // ---- PID parsing tests ----

    #[test]
    fn test_parse_pid_valid() {
        assert_eq!(yasvara_vold_parse_pid_bytes(b"1".as_ptr(), 1), 1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"42".as_ptr(), 2), 42);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"999999".as_ptr(), 6), 999999);
        assert_eq!(
            yasvara_vold_parse_pid_bytes(b"2147483647".as_ptr(), 10),
            i32::MAX
        );
    }

    #[test]
    fn test_parse_pid_invalid_and_edge_cases() {
        // Null and empty
        assert_eq!(yasvara_vold_parse_pid_bytes(core::ptr::null(), 0), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(core::ptr::null(), 5), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"".as_ptr(), 0), -1);

        // Zero and leading zeros
        assert_eq!(yasvara_vold_parse_pid_bytes(b"0".as_ptr(), 1), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"00".as_ptr(), 2), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"0123".as_ptr(), 4), -1);

        // Non-numeric / procfs entries
        assert_eq!(yasvara_vold_parse_pid_bytes(b"self".as_ptr(), 4), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"thread-self".as_ptr(), 11), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"-123".as_ptr(), 4), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"+123".as_ptr(), 4), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"12a3".as_ptr(), 4), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"123 ".as_ptr(), 4), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b" 123".as_ptr(), 4), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"123\0".as_ptr(), 4), -1);

        // Overflow past i32::MAX (2147483647)
        assert_eq!(yasvara_vold_parse_pid_bytes(b"2147483648".as_ptr(), 10), -1);
        assert_eq!(yasvara_vold_parse_pid_bytes(b"9999999999".as_ptr(), 10), -1);
        assert_eq!(
            yasvara_vold_parse_pid_bytes(b"10000000000".as_ptr(), 11),
            -1
        );
    }

    // ---- Byte scanner tests ----

    #[test]
    fn test_find_byte_all_alignments() {
        let mut data = [b'x'; 64];
        for pos in 0..data.len() {
            data[pos] = b'/';
            assert_eq!(find_byte(&data, b'/'), Some(pos));
            assert_eq!(find_byte_scalar(&data, b'/'), Some(pos));
            data[pos] = b'x';
        }
        assert_eq!(find_byte(&data, b'/'), None);
        assert_eq!(find_byte(b"", b'\n'), None);
    }

    // ---- /proc/<pid>/maps buffer scanner tests ----

    #[test]
    fn test_scan_maps_buf_matches_and_misses() {
        let maps = concat!(
            "7f8a100000-7f8a104000 r-xp 00000000 fc:00 101 /system/lib64/libc.so\n",
            "7f8a104000-7f8a108000 rw-p 00000000 00:00 0   [anon:libc_malloc]\n",
            "7f8a200000-7f8a209000 r--s 00000000 00:55 202 /mnt/media_rw/ABCD-1234/DCIM/photo.jpg\n",
            "7f8a300000-7f8a301000 rw-p 00000000 00:00 0\n"
        );

        let p1 = CString::new("/storage/emulated/0").unwrap();
        let p2 = CString::new("/mnt/media_rw/ABCD-1234").unwrap();
        let ptrs = [p1.as_ptr() as *const u8, p2.as_ptr() as *const u8];

        assert!(yasvara_vold_scan_maps_buf(
            maps.as_ptr(),
            maps.len(),
            ptrs.as_ptr(),
            ptrs.len()
        ));

        let miss = CString::new("/mnt/media_rw/WXYZ-9999").unwrap();
        let miss_ptrs = [miss.as_ptr() as *const u8];
        assert!(!yasvara_vold_scan_maps_buf(
            maps.as_ptr(),
            maps.len(),
            miss_ptrs.as_ptr(),
            miss_ptrs.len()
        ));
    }

    #[test]
    fn test_scan_maps_buf_no_trailing_newline_and_null_safety() {
        let maps = b"7000-8000 r--p 0000 00:01 1 /mnt/expand/vol1/app/base.apk";
        let p = CString::new("/mnt/expand/vol1").unwrap();
        let ptrs = [core::ptr::null(), p.as_ptr() as *const u8];

        assert!(yasvara_vold_scan_maps_buf(
            maps.as_ptr(),
            maps.len(),
            ptrs.as_ptr(),
            ptrs.len()
        ));

        // Null / zero-length guards
        assert!(!yasvara_vold_scan_maps_buf(
            core::ptr::null(),
            10,
            ptrs.as_ptr(),
            ptrs.len()
        ));
        assert!(!yasvara_vold_scan_maps_buf(
            maps.as_ptr(),
            0,
            ptrs.as_ptr(),
            ptrs.len()
        ));
        assert!(!yasvara_vold_scan_maps_buf(
            maps.as_ptr(),
            maps.len(),
            core::ptr::null(),
            1
        ));
        assert!(!yasvara_vold_scan_maps_buf(
            maps.as_ptr(),
            maps.len(),
            ptrs.as_ptr(),
            0
        ));

        // Empty prefix should not falsely match
        let empty = CString::new("").unwrap();
        let empty_ptrs = [empty.as_ptr() as *const u8];
        assert!(!yasvara_vold_scan_maps_buf(
            maps.as_ptr(),
            maps.len(),
            empty_ptrs.as_ptr(),
            empty_ptrs.len()
        ));
    }

    #[test]
    fn test_scan_maps_buf_more_than_stack_cache_prefixes() {
        let maps = b"7000-8000 r--p 0000 00:01 1 /mnt/target/hit_40/file.bin\n";
        let mut cstrings = Vec::new();
        for i in 0..45 {
            cstrings.push(CString::new(format!("/mnt/target/hit_{}", i)).unwrap());
        }
        let ptrs: Vec<*const u8> = cstrings.iter().map(|c| c.as_ptr() as *const u8).collect();
        assert!(yasvara_vold_scan_maps_buf(
            maps.as_ptr(),
            maps.len(),
            ptrs.as_ptr(),
            ptrs.len()
        ));
    }

    // ---- /proc/<pid>/maps file streaming tests ----

    #[test]
    fn test_check_maps_prefix_across_chunk_boundary() {
        // Generate > 16 KiB of non-matching lines so the target line straddles an 8 KiB boundary.
        let mut content = String::new();
        for i in 0..220 {
            content.push_str(&format!(
                "7f{:08x}-7f{:08x} r-xp 00000000 fc:00 {} /system/lib64/libdummy_{:04}.so\n",
                i * 4096,
                (i + 1) * 4096,
                i,
                i
            ));
        }
        content.push_str(
            "7fffffff0000-7fffffff1000 r--p 00000000 00:99 999 /storage/emulated/0/Download/test.bin\n",
        );

        let (path, path_cstr) = write_temp_file("maps_chunk", content.as_bytes());
        let p = CString::new("/storage/emulated/0").unwrap();
        let ptrs = [p.as_ptr() as *const u8];

        assert!(yasvara_vold_check_maps_prefix(
            path_cstr.as_ptr() as *const u8,
            ptrs.as_ptr(),
            ptrs.len()
        ));

        let miss = CString::new("/storage/emulated/10").unwrap();
        let miss_ptrs = [miss.as_ptr() as *const u8];
        assert!(!yasvara_vold_check_maps_prefix(
            path_cstr.as_ptr() as *const u8,
            miss_ptrs.as_ptr(),
            miss_ptrs.len()
        ));

        let _ = fs::remove_file(&path);

        // Non-existent path returns false without panicking.
        let missing = CString::new("/proc/999999999/does_not_exist_maps").unwrap();
        assert!(!yasvara_vold_check_maps_prefix(
            missing.as_ptr() as *const u8,
            ptrs.as_ptr(),
            ptrs.len()
        ));
    }

    // ---- /proc/<pid>/mountinfo & mounts tmpfs tests ----

    #[test]
    fn test_check_mountinfo_tmpfs_standard_and_optional_fields() {
        let mountinfo = concat!(
            "21 1 0:19 / /dev rw,nosuid,relatime shared:2 - tmpfs tmpfs rw,seclabel,mode=755\n",
            "45 21 254:1 / /data rw,nosuid,nodev,noatime shared:10 - f2fs /dev/block/dm-5 rw\n",
            "88 45 0:52 / /storage/emulated/0/Android/obb rw,nosuid,nodev master:12 shared:13 - tmpfs tmpfs rw,mode=755\n",
            "89 45 0:53 / /mnt/user/0/emulated/0 rw,nosuid - fuse /dev/fuse rw\n"
        );

        let (path, path_cstr) = write_temp_file("mountinfo", mountinfo.as_bytes());

        let hit = CString::new("/storage/emulated/0/Android/obb").unwrap();
        assert!(yasvara_vold_check_mountinfo_tmpfs(
            path_cstr.as_ptr() as *const u8,
            hit.as_ptr() as *const u8
        ));

        // Prefix match on parent directory
        let hit_parent = CString::new("/storage/emulated/0").unwrap();
        assert!(yasvara_vold_check_mountinfo_tmpfs(
            path_cstr.as_ptr() as *const u8,
            hit_parent.as_ptr() as *const u8
        ));

        // Non-tmpfs mount at matching prefix must NOT match
        let fuse_prefix = CString::new("/mnt/user/0").unwrap();
        assert!(!yasvara_vold_check_mountinfo_tmpfs(
            path_cstr.as_ptr() as *const u8,
            fuse_prefix.as_ptr() as *const u8
        ));

        // f2fs mount at /data must NOT match
        let data_prefix = CString::new("/data").unwrap();
        assert!(!yasvara_vold_check_mountinfo_tmpfs(
            path_cstr.as_ptr() as *const u8,
            data_prefix.as_ptr() as *const u8
        ));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_check_mountinfo_tmpfs_octal_escapes_and_mounts_fallback() {
        // Mountpoint containing an octal-escaped space (\040)
        let mountinfo = "102 45 0:60 / /mnt/media\\040rw/vol1 rw - tmpfs tmpfs rw\n";
        let (path1, path1_cstr) = write_temp_file("mountinfo_esc", mountinfo.as_bytes());
        let prefix_space = CString::new("/mnt/media rw/vol1").unwrap();
        assert!(yasvara_vold_check_mountinfo_tmpfs(
            path1_cstr.as_ptr() as *const u8,
            prefix_space.as_ptr() as *const u8
        ));
        let _ = fs::remove_file(&path1);

        // /proc/<pid>/mounts format compatibility
        let mounts = concat!(
            "/dev/block/dm-5 /data f2fs rw,noatime 0 0\n",
            "tmpfs /storage/emulated/0/Android/data tmpfs rw,nosuid,nodev 0 0\n"
        );
        let (path2, path2_cstr) = write_temp_file("mounts_compat", mounts.as_bytes());
        let hit = CString::new("/storage/emulated/0").unwrap();
        assert!(yasvara_vold_check_mountinfo_tmpfs(
            path2_cstr.as_ptr() as *const u8,
            hit.as_ptr() as *const u8
        ));
        let miss = CString::new("/data").unwrap();
        assert!(!yasvara_vold_check_mountinfo_tmpfs(
            path2_cstr.as_ptr() as *const u8,
            miss.as_ptr() as *const u8
        ));
        let _ = fs::remove_file(&path2);

        // Null / empty safety
        assert!(!yasvara_vold_check_mountinfo_tmpfs(
            core::ptr::null(),
            hit.as_ptr() as *const u8
        ));
        assert!(!yasvara_vold_check_mountinfo_tmpfs(
            path2_cstr.as_ptr() as *const u8,
            core::ptr::null()
        ));
        let empty = CString::new("").unwrap();
        assert!(!yasvara_vold_check_mountinfo_tmpfs(
            path2_cstr.as_ptr() as *const u8,
            empty.as_ptr() as *const u8
        ));
    }
}
