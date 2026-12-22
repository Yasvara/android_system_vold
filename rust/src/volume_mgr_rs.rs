// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Hardware-optimized, zero-allocation path builders and lock-free mount epoch
//! counter for AOSP `vold` (`Utils.cpp` / `VolumeManager.cpp`), targeting
//! Poco F7 (`onyx` / SM8735, Cortex-A720 ARMv9.2).
//!
//! Pure Rust `std` with zero external crates. All FFI entry points are
//! guaranteed not to panic across the C ABI boundary and write NUL-terminated
//! paths directly into caller-provided buffers.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

/// Path kind constants matching `yasvara_vold_build_user_path`.
pub const PATH_KIND_USER_CE: i32 = 0;
pub const PATH_KIND_USER_DE: i32 = 1;
pub const PATH_KIND_MEDIA_CE: i32 = 2;
pub const PATH_KIND_MISC_CE: i32 = 3;
pub const PATH_KIND_MISC_DE: i32 = 4;
pub const PATH_KIND_SYSTEM_CE: i32 = 5;
pub const PATH_KIND_SYSTEM_DE: i32 = 6;
pub const PATH_KIND_VENDOR_CE: i32 = 7;
pub const PATH_KIND_VENDOR_DE: i32 = 8;
pub const PATH_KIND_PROFILES_DE: i32 = 9;
pub const PATH_KIND_SYSTEM_LEGACY: i32 = 10;

const DATA_ROOT: &[u8] = b"/data";
const EXPAND_PREFIX: &[u8] = b"/mnt/expand/";
const FUSE_USER_PREFIX: &[u8] = b"/mnt/user/";

/// Cache-line aligned atomic generation counter to avoid false sharing on
/// Cortex-A720 / Cortex-X4 (64-byte cache lines). Under `+lse`, `fetch_add`
/// compiles directly to a single `LDADDAL` instruction.
#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

static VM_MOUNT_EPOCH: AlignedAtomicU64 = AlignedAtomicU64(AtomicU64::new(0));

/// Validates a volume UUID filename component matching AOSP `Utils.cpp`'s
/// `isValidFilename` (non-empty, not `.`, not `..`, no `/`), plus rejects
/// embedded NUL bytes for C-string safety.
#[inline]
fn is_valid_filename(name: &[u8]) -> bool {
    if name.is_empty() || name == b"." || name == b".." {
        return false;
    }
    let mut i = 0;
    while i < name.len() {
        let b = name[i];
        if b == b'/' || b == 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Validates a relative path component for FUSE mounts (no embedded NUL).
#[inline]
fn has_no_nul(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Zero-allocation unsigned 32-bit decimal formatter into a 10-byte stack buffer.
/// Returns the subslice containing the formatted ASCII digits.
#[inline]
fn format_u32(mut val: u32, buf: &mut [u8; 10]) -> &[u8] {
    if val == 0 {
        buf[9] = b'0';
        return &buf[9..];
    }
    let mut pos = 10usize;
    while val > 0 {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    &buf[pos..]
}

/// Safely converts an FFI `(ptr, len)` pair into a byte slice.
/// Returns `Some(&[])` when `len == 0` (even if `ptr` is null), or `None` if
/// `len > 0` and `ptr` is null or `len > isize::MAX as usize`.
#[inline]
unsafe fn ffi_slice<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() || len > isize::MAX as usize {
        return None;
    }
    Some(slice::from_raw_parts(ptr, len))
}

/// Zero-allocation scatter-gather writer that concatenates `parts` into `out`
/// with a trailing NUL terminator, checking capacity and integer overflow
/// before touching memory. Returns the byte length (excluding NUL), or `-1`.
#[inline]
unsafe fn write_parts_nul(parts: &[&[u8]], out: *mut u8, cap: usize) -> isize {
    if out.is_null() || cap == 0 {
        return -1;
    }

    let mut total: usize = 0;
    for part in parts {
        match total.checked_add(part.len()) {
            Some(next) => total = next,
            None => {
                *out = 0;
                return -1;
            }
        }
    }

    let needed = match total.checked_add(1) {
        Some(n) => n,
        None => {
            *out = 0;
            return -1;
        }
    };

    if needed > cap || total > isize::MAX as usize {
        *out = 0;
        return -1;
    }

    let mut offset = 0usize;
    for part in parts {
        let len = part.len();
        if len > 0 {
            ptr::copy_nonoverlapping(part.as_ptr(), out.add(offset), len);
            offset += len;
        }
    }
    *out.add(offset) = 0;

    offset as isize
}

/// Maps `kind` to `(middle_segment, supports_adoptable_uuid)` matching AOSP
/// `src/system/vold/Utils.cpp`:
/// - Kinds 0..=4 (`user_ce`, `user_de`, `media_ce`, `misc_ce`, `misc_de`) take
///   `volumeUuid` and root at `/data` or `/mnt/expand/<uuid>`.
/// - Kinds 5..=10 (`system_ce`, `system_de`, `vendor_ce`, `vendor_de`,
///   `profiles_de`, `system_legacy`) always root at `/data` (`BuildDataPath("")`).
#[inline]
fn user_path_spec(kind: i32) -> Option<(&'static [u8], bool)> {
    match kind {
        PATH_KIND_USER_CE => Some((b"/user/", true)),
        PATH_KIND_USER_DE => Some((b"/user_de/", true)),
        PATH_KIND_MEDIA_CE => Some((b"/media/", true)),
        PATH_KIND_MISC_CE => Some((b"/misc_ce/", true)),
        PATH_KIND_MISC_DE => Some((b"/misc_de/", true)),
        PATH_KIND_SYSTEM_CE => Some((b"/system_ce/", false)),
        PATH_KIND_SYSTEM_DE => Some((b"/system_de/", false)),
        PATH_KIND_VENDOR_CE => Some((b"/vendor_ce/", false)),
        PATH_KIND_VENDOR_DE => Some((b"/vendor_de/", false)),
        PATH_KIND_PROFILES_DE => Some((b"/misc/profiles/cur/", false)),
        PATH_KIND_SYSTEM_LEGACY => Some((b"/system/users/", false)),
        _ => None,
    }
}

/// Builds `BuildDataPath(volumeUuid)`:
/// - Empty `uuid` -> `"/data"`
/// - Non-empty valid `uuid` -> `"/mnt/expand/<uuid>"`
///
/// Writes a NUL-terminated UTF-8/byte path into `out[..cap]` and returns the
/// written byte length (excluding NUL), or `-1` on invalid input or insufficient
/// capacity. Never panics across FFI.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_build_data_path(
    uuid: *const u8,
    uuid_len: usize,
    out: *mut u8,
    cap: usize,
) -> isize {
    if out.is_null() || cap == 0 {
        return -1;
    }
    let uuid_bytes = match ffi_slice(uuid, uuid_len) {
        Some(s) => s,
        None => {
            *out = 0;
            return -1;
        }
    };

    if uuid_bytes.is_empty() {
        write_parts_nul(&[DATA_ROOT], out, cap)
    } else {
        if !is_valid_filename(uuid_bytes) {
            *out = 0;
            return -1;
        }
        write_parts_nul(&[EXPAND_PREFIX, uuid_bytes], out, cap)
    }
}

/// Builds user-scoped AOSP data paths matching `Utils.cpp`:
/// - `0` (`user_ce`): `<root>/user/<user_id>`
/// - `1` (`user_de`): `<root>/user_de/<user_id>`
/// - `2` (`media_ce`): `<root>/media/<user_id>`
/// - `3` (`misc_ce`): `<root>/misc_ce/<user_id>`
/// - `4` (`misc_de`): `<root>/misc_de/<user_id>`
/// - `5` (`system_ce`): `/data/system_ce/<user_id>`
/// - `6` (`system_de`): `/data/system_de/<user_id>`
/// - `7` (`vendor_ce`): `/data/vendor_ce/<user_id>`
/// - `8` (`vendor_de`): `/data/vendor_de/<user_id>`
/// - `9` (`profiles_de`): `/data/misc/profiles/cur/<user_id>`
/// - `10` (`system_legacy`): `/data/system/users/<user_id>`
///
/// Writes a NUL-terminated path into `out[..cap]` and returns the written byte
/// length (excluding NUL), or `-1` on error. Never panics across FFI.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_build_user_path(
    kind: i32,
    uuid: *const u8,
    uuid_len: usize,
    user_id: u32,
    out: *mut u8,
    cap: usize,
) -> isize {
    if out.is_null() || cap == 0 {
        return -1;
    }

    let (mid, uses_uuid) = match user_path_spec(kind) {
        Some(spec) => spec,
        None => {
            *out = 0;
            return -1;
        }
    };

    let mut uid_buf = [0u8; 10];
    let uid_bytes = format_u32(user_id, &mut uid_buf);

    if uses_uuid {
        let uuid_bytes = match ffi_slice(uuid, uuid_len) {
            Some(s) => s,
            None => {
                *out = 0;
                return -1;
            }
        };

        if uuid_bytes.is_empty() {
            write_parts_nul(&[DATA_ROOT, mid, uid_bytes], out, cap)
        } else {
            if !is_valid_filename(uuid_bytes) {
                *out = 0;
                return -1;
            }
            write_parts_nul(&[EXPAND_PREFIX, uuid_bytes, mid, uid_bytes], out, cap)
        }
    } else {
        write_parts_nul(&[DATA_ROOT, mid, uid_bytes], out, cap)
    }
}

/// Builds `GetFuseMountPathForUser(user_id, relative_upper_path)`:
/// `"/mnt/user/<user_id>/<rel>"`.
///
/// Writes a NUL-terminated path into `out[..cap]` and returns the written byte
/// length (excluding NUL), or `-1` on error. Never panics across FFI.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_build_fuse_mount_path(
    user_id: u32,
    rel: *const u8,
    rel_len: usize,
    out: *mut u8,
    cap: usize,
) -> isize {
    if out.is_null() || cap == 0 {
        return -1;
    }

    let rel_bytes = match ffi_slice(rel, rel_len) {
        Some(s) => s,
        None => {
            *out = 0;
            return -1;
        }
    };

    if !has_no_nul(rel_bytes) {
        *out = 0;
        return -1;
    }

    let mut uid_buf = [0u8; 10];
    let uid_bytes = format_u32(user_id, &mut uid_buf);

    write_parts_nul(&[FUSE_USER_PREFIX, uid_bytes, b"/", rel_bytes], out, cap)
}

/// Lock-free LSE atomic increment of the `VolumeManager` mount epoch counter.
/// Returns the new epoch value after incrementing.
#[no_mangle]
pub extern "C" fn yasvara_vold_vm_bump_epoch() -> u64 {
    VM_MOUNT_EPOCH.0.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
}

/// Lock-free atomic load of the current `VolumeManager` mount epoch counter.
#[no_mangle]
pub extern "C" fn yasvara_vold_vm_current_epoch() -> u64 {
    VM_MOUNT_EPOCH.0.load(Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn call_build_data_path(uuid: &str) -> Result<String, isize> {
        let mut buf = [0xAAu8; 256];
        let n = unsafe {
            yasvara_vold_build_data_path(uuid.as_ptr(), uuid.len(), buf.as_mut_ptr(), buf.len())
        };
        if n < 0 {
            return Err(n);
        }
        let len = n as usize;
        assert_eq!(buf[len], 0, "output must be NUL-terminated");
        Ok(String::from_utf8(buf[..len].to_vec()).unwrap())
    }

    fn call_build_user_path(kind: i32, uuid: &str, user_id: u32) -> Result<String, isize> {
        let mut buf = [0xAAu8; 256];
        let n = unsafe {
            yasvara_vold_build_user_path(
                kind,
                uuid.as_ptr(),
                uuid.len(),
                user_id,
                buf.as_mut_ptr(),
                buf.len(),
            )
        };
        if n < 0 {
            return Err(n);
        }
        let len = n as usize;
        assert_eq!(buf[len], 0, "output must be NUL-terminated");
        Ok(String::from_utf8(buf[..len].to_vec()).unwrap())
    }

    fn call_build_fuse_path(user_id: u32, rel: &str) -> Result<String, isize> {
        let mut buf = [0xAAu8; 256];
        let n = unsafe {
            yasvara_vold_build_fuse_mount_path(
                user_id,
                rel.as_ptr(),
                rel.len(),
                buf.as_mut_ptr(),
                buf.len(),
            )
        };
        if n < 0 {
            return Err(n);
        }
        let len = n as usize;
        assert_eq!(buf[len], 0, "output must be NUL-terminated");
        Ok(String::from_utf8(buf[..len].to_vec()).unwrap())
    }

    #[test]
    fn test_build_data_path_empty_and_uuid() {
        assert_eq!(call_build_data_path("").unwrap(), "/data");

        // Null pointer with zero length must also map to "/data".
        let mut buf = [0xFFu8; 16];
        let n = unsafe { yasvara_vold_build_data_path(ptr::null(), 0, buf.as_mut_ptr(), buf.len()) };
        assert_eq!(n, 5);
        assert_eq!(&buf[..5], b"/data");
        assert_eq!(buf[5], 0);

        assert_eq!(
            call_build_data_path("1234-5678").unwrap(),
            "/mnt/expand/1234-5678"
        );
        assert_eq!(
            call_build_data_path("550e8400-e29b-41d4-a716-446655440000").unwrap(),
            "/mnt/expand/550e8400-e29b-41d4-a716-446655440000"
        );
    }

    #[test]
    fn test_build_data_path_validation_and_bounds() {
        assert_eq!(call_build_data_path("."), Err(-1));
        assert_eq!(call_build_data_path(".."), Err(-1));
        assert_eq!(call_build_data_path("a/b"), Err(-1));
        assert_eq!(call_build_data_path("/etc"), Err(-1));
        assert_eq!(call_build_data_path("bad\0uuid"), Err(-1));

        // Null uuid with non-zero len.
        let mut buf = [0u8; 64];
        assert_eq!(
            unsafe { yasvara_vold_build_data_path(ptr::null(), 4, buf.as_mut_ptr(), buf.len()) },
            -1
        );

        // Null output / zero capacity.
        assert_eq!(
            unsafe { yasvara_vold_build_data_path(ptr::null(), 0, ptr::null_mut(), 64) },
            -1
        );
        assert_eq!(
            unsafe { yasvara_vold_build_data_path(ptr::null(), 0, buf.as_mut_ptr(), 0) },
            -1
        );

        // Exact fit (5 bytes + NUL = 6) vs too small (5).
        let mut exact = [0xAAu8; 6];
        assert_eq!(
            unsafe { yasvara_vold_build_data_path(ptr::null(), 0, exact.as_mut_ptr(), 6) },
            5
        );
        assert_eq!(&exact, b"/data\0");

        let mut small = [0xAAu8; 5];
        assert_eq!(
            unsafe { yasvara_vold_build_data_path(ptr::null(), 0, small.as_mut_ptr(), 5) },
            -1
        );
        assert_eq!(small[0], 0);
    }

    #[test]
    fn test_build_user_path_internal_all_kinds_user0_and_user10() {
        let cases = [
            (PATH_KIND_USER_CE, "/data/user/0", "/data/user/10"),
            (PATH_KIND_USER_DE, "/data/user_de/0", "/data/user_de/10"),
            (PATH_KIND_MEDIA_CE, "/data/media/0", "/data/media/10"),
            (PATH_KIND_MISC_CE, "/data/misc_ce/0", "/data/misc_ce/10"),
            (PATH_KIND_MISC_DE, "/data/misc_de/0", "/data/misc_de/10"),
            (PATH_KIND_SYSTEM_CE, "/data/system_ce/0", "/data/system_ce/10"),
            (PATH_KIND_SYSTEM_DE, "/data/system_de/0", "/data/system_de/10"),
            (PATH_KIND_VENDOR_CE, "/data/vendor_ce/0", "/data/vendor_ce/10"),
            (PATH_KIND_VENDOR_DE, "/data/vendor_de/0", "/data/vendor_de/10"),
            (
                PATH_KIND_PROFILES_DE,
                "/data/misc/profiles/cur/0",
                "/data/misc/profiles/cur/10",
            ),
            (
                PATH_KIND_SYSTEM_LEGACY,
                "/data/system/users/0",
                "/data/system/users/10",
            ),
        ];

        for &(kind, exp0, exp10) in &cases {
            assert_eq!(call_build_user_path(kind, "", 0).unwrap(), exp0);
            assert_eq!(call_build_user_path(kind, "", 10).unwrap(), exp10);
        }
    }

    #[test]
    fn test_build_user_path_adoptable_uuid_parity() {
        let uuid = "dead-beef";
        // Kinds 0..=4 honor adoptable volume UUID -> /mnt/expand/<uuid>/...
        let adoptable_cases = [
            (
                PATH_KIND_USER_CE,
                "/mnt/expand/dead-beef/user/0",
                "/mnt/expand/dead-beef/user/10",
            ),
            (
                PATH_KIND_USER_DE,
                "/mnt/expand/dead-beef/user_de/0",
                "/mnt/expand/dead-beef/user_de/10",
            ),
            (
                PATH_KIND_MEDIA_CE,
                "/mnt/expand/dead-beef/media/0",
                "/mnt/expand/dead-beef/media/10",
            ),
            (
                PATH_KIND_MISC_CE,
                "/mnt/expand/dead-beef/misc_ce/0",
                "/mnt/expand/dead-beef/misc_ce/10",
            ),
            (
                PATH_KIND_MISC_DE,
                "/mnt/expand/dead-beef/misc_de/0",
                "/mnt/expand/dead-beef/misc_de/10",
            ),
        ];
        for &(kind, exp0, exp10) in &adoptable_cases {
            assert_eq!(call_build_user_path(kind, uuid, 0).unwrap(), exp0);
            assert_eq!(call_build_user_path(kind, uuid, 10).unwrap(), exp10);
        }

        // Kinds 5..=10 always root at /data per AOSP Utils.cpp (BuildDataPath("")).
        let internal_only_cases = [
            (PATH_KIND_SYSTEM_CE, "/data/system_ce/0", "/data/system_ce/10"),
            (PATH_KIND_SYSTEM_DE, "/data/system_de/0", "/data/system_de/10"),
            (PATH_KIND_VENDOR_CE, "/data/vendor_ce/0", "/data/vendor_ce/10"),
            (PATH_KIND_VENDOR_DE, "/data/vendor_de/0", "/data/vendor_de/10"),
            (
                PATH_KIND_PROFILES_DE,
                "/data/misc/profiles/cur/0",
                "/data/misc/profiles/cur/10",
            ),
            (
                PATH_KIND_SYSTEM_LEGACY,
                "/data/system/users/0",
                "/data/system/users/10",
            ),
        ];
        for &(kind, exp0, exp10) in &internal_only_cases {
            assert_eq!(call_build_user_path(kind, uuid, 0).unwrap(), exp0);
            assert_eq!(call_build_user_path(kind, uuid, 10).unwrap(), exp10);
        }
    }

    #[test]
    fn test_build_user_path_errors_and_u32_max() {
        assert_eq!(call_build_user_path(-1, "", 0), Err(-1));
        assert_eq!(call_build_user_path(11, "", 0), Err(-1));
        assert_eq!(call_build_user_path(i32::MAX, "", 0), Err(-1));
        assert_eq!(call_build_user_path(PATH_KIND_USER_CE, "../escape", 0), Err(-1));
        assert_eq!(call_build_user_path(PATH_KIND_MEDIA_CE, "..", 10), Err(-1));

        assert_eq!(
            call_build_user_path(PATH_KIND_USER_CE, "", u32::MAX).unwrap(),
            "/data/user/4294967295"
        );

        let mut buf = [0u8; 8];
        assert_eq!(
            unsafe {
                yasvara_vold_build_user_path(
                    PATH_KIND_USER_CE,
                    ptr::null(),
                    0,
                    0,
                    buf.as_mut_ptr(),
                    buf.len(),
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                yasvara_vold_build_user_path(
                    PATH_KIND_USER_CE,
                    ptr::null(),
                    3,
                    0,
                    buf.as_mut_ptr(),
                    64,
                )
            },
            -1
        );
    }

    #[test]
    fn test_build_fuse_mount_path() {
        assert_eq!(
            call_build_fuse_path(0, "emulated").unwrap(),
            "/mnt/user/0/emulated"
        );
        assert_eq!(
            call_build_fuse_path(10, "emulated").unwrap(),
            "/mnt/user/10/emulated"
        );
        assert_eq!(
            call_build_fuse_path(10, "1234-5678").unwrap(),
            "/mnt/user/10/1234-5678"
        );
        assert_eq!(call_build_fuse_path(0, "").unwrap(), "/mnt/user/0/");

        // Null rel with zero len is valid empty string.
        let mut buf = [0u8; 32];
        let n = unsafe {
            yasvara_vold_build_fuse_mount_path(0, ptr::null(), 0, buf.as_mut_ptr(), buf.len())
        };
        assert_eq!(n, 12);
        assert_eq!(&buf[..12], b"/mnt/user/0/");
        assert_eq!(buf[12], 0);

        // Reject embedded NUL and null-with-nonzero-len and insufficient capacity.
        assert_eq!(call_build_fuse_path(0, "emulated\0bad"), Err(-1));
        assert_eq!(
            unsafe {
                yasvara_vold_build_fuse_mount_path(0, ptr::null(), 5, buf.as_mut_ptr(), buf.len())
            },
            -1
        );
        assert_eq!(
            unsafe {
                yasvara_vold_build_fuse_mount_path(
                    0,
                    b"emulated".as_ptr(),
                    8,
                    buf.as_mut_ptr(),
                    20, // needs 20 + 1 = 21
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                yasvara_vold_build_fuse_mount_path(
                    0,
                    b"emulated".as_ptr(),
                    8,
                    buf.as_mut_ptr(),
                    21,
                )
            },
            20
        );
    }

    #[test]
    fn test_vm_epoch_counter_lock_free_and_threaded() {
        let start = yasvara_vold_vm_current_epoch();
        let next = yasvara_vold_vm_bump_epoch();
        assert_eq!(next, start + 1);
        assert_eq!(yasvara_vold_vm_current_epoch(), next);

        let before_threads = yasvara_vold_vm_current_epoch();
        let threads: Vec<_> = (0..4)
            .map(|_| {
                thread::spawn(|| {
                    let mut prev = 0u64;
                    for _ in 0..1000 {
                        let v = yasvara_vold_vm_bump_epoch();
                        assert!(v > prev);
                        prev = v;
                    }
                })
            })
            .collect();

        for t in threads {
            t.join().unwrap();
        }

        assert_eq!(yasvara_vold_vm_current_epoch(), before_threads + 4000);
    }
}
