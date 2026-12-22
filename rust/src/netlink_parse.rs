//! Zero-copy Linux kernel kobject uevent (`NETLINK_KOBJECT_UEVENT`) parser for Yasvara OS `vold`.
//!
//! Designed for Poco F7 (`onyx` / SM8735 / Cortex-A720 ARMv9.2) with a handwritten AArch64 NEON
//! (`vceqq_u8`) NUL-byte scanner and a portable SWAR/scalar fallback for host testing.
//! Pure `std` + `core::arch::aarch64` with zero external crates and panic-free C ABI exports.

#![allow(clippy::missing_safety_doc)]

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
extern crate core;

use std::slice;

/// Action codes for [`VoldUeventInfo::action`].
/// Values 0..=3 match AOSP `NetlinkEvent::Action` (`kUnknown`, `kAdd`, `kRemove`, `kChange`).
pub const VOLD_UEVENT_ACTION_UNKNOWN: i32 = 0;
pub const VOLD_UEVENT_ACTION_ADD: i32 = 1;
pub const VOLD_UEVENT_ACTION_REMOVE: i32 = 2;
pub const VOLD_UEVENT_ACTION_CHANGE: i32 = 3;
pub const VOLD_UEVENT_ACTION_MOVE: i32 = 4;
pub const VOLD_UEVENT_ACTION_ONLINE: i32 = 5;
pub const VOLD_UEVENT_ACTION_OFFLINE: i32 = 6;
pub const VOLD_UEVENT_ACTION_BIND: i32 = 7;
pub const VOLD_UEVENT_ACTION_UNBIND: i32 = 8;

/// Sentinel value for absent or unparseable signed integer fields (`major`, `minor`, `partn`).
pub const VOLD_UEVENT_FIELD_NONE: i32 = -1;

/// Zero-copy parsed representation of a kernel uevent message.
///
/// String fields (`devpath`, `subsystem`, `devtype`) are stored as `(offset, len)` byte slices
/// relative to the original input buffer `buf`. A length of `0` indicates the field was absent
/// or empty.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoldUeventInfo {
    pub action: i32,
    pub major: i32,
    pub minor: i32,
    pub partn: i32,
    pub devpath_off: u32,
    pub devpath_len: u32,
    pub subsystem_off: u32,
    pub subsystem_len: u32,
    pub devtype_off: u32,
    pub devtype_len: u32,
    pub diskseq: u64,
}

impl VoldUeventInfo {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            action: VOLD_UEVENT_ACTION_UNKNOWN,
            major: VOLD_UEVENT_FIELD_NONE,
            minor: VOLD_UEVENT_FIELD_NONE,
            partn: VOLD_UEVENT_FIELD_NONE,
            devpath_off: 0,
            devpath_len: 0,
            subsystem_off: 0,
            subsystem_len: 0,
            devtype_off: 0,
            devtype_len: 0,
            diskseq: 0,
        }
    }
}

/// Handwritten AArch64 NEON NUL-byte scanner using `vceqq_u8`.
///
/// Scans 16 bytes per iteration and uses `vshrn_n_u16::<4>` nibble compression to locate the first
/// matching lane in O(1) without branch mispredictions.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn find_nul_neon(bytes: &[u8]) -> Option<usize> {
    use core::arch::aarch64::{
        vceqq_u8, vdupq_n_u8, vget_lane_u64, vld1q_u8, vmaxvq_u8, vreinterpret_u64_u8,
        vreinterpretq_u16_u8, vshrn_n_u16,
    };

    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;

    // SAFETY: `i + 16 <= len` guarantees `ptr.add(i)` is valid for a 16-byte unaligned NEON load.
    // NEON is architecturally mandatory on AArch64 (ARMv8-A / ARMv9.2 Cortex-A720).
    unsafe {
        let zero = vdupq_n_u8(0);
        while i + 16 <= len {
            let chunk = vld1q_u8(ptr.add(i));
            let cmp = vceqq_u8(chunk, zero);
            if vmaxvq_u8(cmp) != 0 {
                // Compress each 8-bit lane (0xFF or 0x00) into a 4-bit nibble (0xF or 0x0)
                // in a 64-bit register, then count trailing zeros divided by 4.
                let narrowed = vshrn_n_u16::<4>(vreinterpretq_u16_u8(cmp));
                let mask = vget_lane_u64::<0>(vreinterpret_u64_u8(narrowed));
                let lane = (mask.trailing_zeros() as usize) >> 2;
                return Some(i + lane);
            }
            i += 16;
        }
    }

    find_nul_scalar(&bytes[i..]).map(|off| i + off)
}

/// Portable SWAR + byte-tail NUL-byte scanner (used on non-AArch64 hosts and AArch64 tails).
#[inline]
fn find_nul_scalar(bytes: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;

    let mut i = 0usize;
    let len = bytes.len();

    while i + 8 <= len {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let has_zero = word.wrapping_sub(LO) & !word & HI;
        if has_zero != 0 {
            let lane = (has_zero.trailing_zeros() as usize) >> 3;
            return Some(i + lane);
        }
        i += 8;
    }

    while i < len {
        if bytes[i] == 0 {
            return Some(i);
        }
        i += 1;
    }

    None
}

/// Finds the first NUL byte (`0x00`) in `bytes` using NEON on AArch64 or SWAR scalar fallback.
#[inline]
fn find_nul(bytes: &[u8]) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        find_nul_neon(bytes)
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        find_nul_scalar(bytes)
    }
}

/// Finds the first occurrence of `needle` in `bytes`.
#[inline]
fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Maps a Linux kernel uevent action string slice to a `VOLD_UEVENT_ACTION_*` code.
#[inline]
fn parse_action(bytes: &[u8]) -> i32 {
    match bytes {
        b"add" => VOLD_UEVENT_ACTION_ADD,
        b"remove" => VOLD_UEVENT_ACTION_REMOVE,
        b"change" => VOLD_UEVENT_ACTION_CHANGE,
        b"move" => VOLD_UEVENT_ACTION_MOVE,
        b"online" => VOLD_UEVENT_ACTION_ONLINE,
        b"offline" => VOLD_UEVENT_ACTION_OFFLINE,
        b"bind" => VOLD_UEVENT_ACTION_BIND,
        b"unbind" => VOLD_UEVENT_ACTION_UNBIND,
        _ => VOLD_UEVENT_ACTION_UNKNOWN,
    }
}

/// Zero-allocation unsigned ASCII decimal parser into `i32` (non-negative kernel device numbers).
#[inline]
fn parse_nonneg_i32(bytes: &[u8]) -> Option<i32> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc: i32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as i32)?;
    }
    Some(acc)
}

/// Zero-allocation unsigned ASCII decimal parser into `u64` (e.g. `DISKSEQ`).
#[inline]
fn parse_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(acc)
}

/// Safe zero-copy Rust parser for a NUL-delimited kernel uevent buffer.
///
/// Returns `Some(VoldUeventInfo)` if the buffer contains at least a valid `<action>@<devpath>`
/// header or at least one `KEY=VALUE` pair. Truncated buffers without a trailing NUL are parsed
/// cleanly up to `buf.len()`.
pub fn parse_uevent(buf: &[u8]) -> Option<VoldUeventInfo> {
    if buf.is_empty() || buf.len() > u32::MAX as usize {
        return None;
    }

    let mut info = VoldUeventInfo::empty();
    let mut pos = 0usize;
    let mut saw_header = false;
    let mut saw_kv = false;
    let mut is_first_non_empty = true;

    while pos < buf.len() {
        let rest = &buf[pos..];
        let token_len = match find_nul(rest) {
            Some(nul_rel) => nul_rel,
            None => rest.len(), // Truncated final entry without trailing NUL
        };

        let token = &rest[..token_len];
        let token_start = pos;

        // Advance past token and optional NUL terminator without overflow.
        pos = pos.saturating_add(token_len);
        if pos < buf.len() {
            pos += 1;
        }

        if token.is_empty() {
            continue;
        }

        if is_first_non_empty {
            is_first_non_empty = false;
            // Standard kernel uevent header format: `<action>@<devpath>\0`.
            // If it contains `@` and does NOT have `=` before `@`, parse it as the header.
            if let Some(at_pos) = find_byte(token, b'@') {
                let eq_before_at = find_byte(&token[..at_pos], b'=').is_some();
                if !eq_before_at {
                    saw_header = true;
                    let act = parse_action(&token[..at_pos]);
                    if act != VOLD_UEVENT_ACTION_UNKNOWN {
                        info.action = act;
                    }
                    let devpath_rel = at_pos + 1;
                    if devpath_rel < token.len() {
                        info.devpath_off = (token_start + devpath_rel) as u32;
                        info.devpath_len = (token.len() - devpath_rel) as u32;
                    }
                    continue;
                }
            }
        }

        if let Some(eq_pos) = find_byte(token, b'=') {
            if eq_pos == 0 {
                continue;
            }
            saw_kv = true;
            let key = &token[..eq_pos];
            let val_rel = eq_pos + 1;
            let val = &token[val_rel..];
            let val_off = (token_start + val_rel) as u32;
            let val_len = val.len() as u32;

            match key {
                b"ACTION" => {
                    info.action = parse_action(val);
                }
                b"DEVPATH" => {
                    info.devpath_off = val_off;
                    info.devpath_len = val_len;
                }
                b"SUBSYSTEM" => {
                    info.subsystem_off = val_off;
                    info.subsystem_len = val_len;
                }
                b"DEVTYPE" => {
                    info.devtype_off = val_off;
                    info.devtype_len = val_len;
                }
                b"MAJOR" => {
                    if let Some(v) = parse_nonneg_i32(val) {
                        info.major = v;
                    }
                }
                b"MINOR" => {
                    if let Some(v) = parse_nonneg_i32(val) {
                        info.minor = v;
                    }
                }
                b"PARTN" => {
                    if let Some(v) = parse_nonneg_i32(val) {
                        info.partn = v;
                    }
                }
                b"DISKSEQ" => {
                    if let Some(v) = parse_u64(val) {
                        info.diskseq = v;
                    }
                }
                _ => {}
            }
        }
    }

    if saw_header || saw_kv {
        Some(info)
    } else {
        None
    }
}

/// Safe zero-copy lookup for an arbitrary `KEY=VALUE` parameter in a NUL-delimited uevent buffer.
///
/// Returns `Some((value_offset, value_len))` relative to `buf` on the first exact key match.
pub fn find_uevent_param(buf: &[u8], key: &[u8]) -> Option<(usize, usize)> {
    if buf.is_empty() || key.is_empty() {
        return None;
    }

    let mut pos = 0usize;
    let mut is_first_non_empty = true;

    while pos < buf.len() {
        let rest = &buf[pos..];
        let token_len = match find_nul(rest) {
            Some(nul_rel) => nul_rel,
            None => rest.len(),
        };

        let token = &rest[..token_len];
        let token_start = pos;

        pos = pos.saturating_add(token_len);
        if pos < buf.len() {
            pos += 1;
        }

        if token.is_empty() {
            continue;
        }

        if is_first_non_empty {
            is_first_non_empty = false;
            // Skip `<action>@<devpath>` header if it has no `=` before `@`.
            if let Some(at_pos) = find_byte(token, b'@') {
                if find_byte(&token[..at_pos], b'=').is_none() {
                    continue;
                }
            }
        }

        if let Some(eq_pos) = find_byte(token, b'=') {
            if eq_pos == key.len() && &token[..eq_pos] == key {
                let val_off = token_start + eq_pos + 1;
                let val_len = token_len - (eq_pos + 1);
                return Some((val_off, val_len));
            }
        }
    }

    None
}

/// Parses a NUL-delimited Linux kernel uevent buffer into `out` without allocating.
///
/// Returns `true` if a valid uevent header or at least one `KEY=VALUE` entry was parsed.
/// On failure (including null pointers or empty/malformed buffers), zeroes/resets `*out`
/// if non-null and returns `false`. Never panics across FFI.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_parse_uevent(
    buf: *const u8,
    len: usize,
    out: *mut VoldUeventInfo,
) -> bool {
    if out.is_null() {
        return false;
    }

    // Always initialize `out` so C++ callers never observe uninitialized memory on error.
    out.write(VoldUeventInfo::empty());

    if buf.is_null() || len == 0 || len > u32::MAX as usize {
        return false;
    }

    let slice = slice::from_raw_parts(buf, len);
    match parse_uevent(slice) {
        Some(info) => {
            out.write(info);
            true
        }
        None => false,
    }
}

/// Finds a `KEY=VALUE` parameter in a NUL-delimited kernel uevent buffer without allocating.
///
/// On match, writes the byte offset and length of `VALUE` (relative to `buf`) into `out_off`
/// and `out_len` and returns `true`. On miss or invalid arguments, writes `0` to any non-null
/// output pointers and returns `false`. Never panics across FFI.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_find_uevent_param(
    buf: *const u8,
    len: usize,
    key: *const u8,
    key_len: usize,
    out_off: *mut usize,
    out_len: *mut usize,
) -> bool {
    if !out_off.is_null() {
        out_off.write(0);
    }
    if !out_len.is_null() {
        out_len.write(0);
    }

    if buf.is_null() || len == 0 || key.is_null() || key_len == 0 || out_off.is_null() || out_len.is_null() {
        return false;
    }

    let buf_slice = slice::from_raw_parts(buf, len);
    let key_slice = slice::from_raw_parts(key, key_len);

    match find_uevent_param(buf_slice, key_slice) {
        Some((off, vlen)) => {
            out_off.write(off);
            out_len.write(vlen);
            true
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice_field(buf: &[u8], off: u32, len: u32) -> &[u8] {
        let start = off as usize;
        let end = start + len as usize;
        &buf[start..end]
    }

    #[test]
    fn test_real_world_ufs_disk_add() {
        let buf = concat!(
            "add@/devices/platform/soc/1d84000.ufshc/host0/target0:0:0/0:0:0:0/block/sda\0",
            "ACTION=add\0",
            "DEVPATH=/devices/platform/soc/1d84000.ufshc/host0/target0:0:0/0:0:0:0/block/sda\0",
            "SUBSYSTEM=block\0",
            "MAJOR=8\0",
            "MINOR=0\0",
            "DEVNAME=sda\0",
            "DEVTYPE=disk\0",
            "DISKSEQ=9\0",
            "SEQNUM=4120\0",
        )
        .as_bytes();

        let mut info = VoldUeventInfo::empty();
        let ok = unsafe { yasvara_vold_parse_uevent(buf.as_ptr(), buf.len(), &mut info) };
        assert!(ok);
        assert_eq!(info.action, VOLD_UEVENT_ACTION_ADD);
        assert_eq!(info.major, 8);
        assert_eq!(info.minor, 0);
        assert_eq!(info.partn, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(info.diskseq, 9);
        assert_eq!(
            slice_field(buf, info.devpath_off, info.devpath_len),
            b"/devices/platform/soc/1d84000.ufshc/host0/target0:0:0/0:0:0:0/block/sda"
        );
        assert_eq!(slice_field(buf, info.subsystem_off, info.subsystem_len), b"block");
        assert_eq!(slice_field(buf, info.devtype_off, info.devtype_len), b"disk");

        // Verify param lookup for extra fields like DEVNAME and SEQNUM.
        let mut off = 0usize;
        let mut len = 0usize;
        let found = unsafe {
            yasvara_vold_find_uevent_param(
                buf.as_ptr(),
                buf.len(),
                b"DEVNAME".as_ptr(),
                7,
                &mut off,
                &mut len,
            )
        };
        assert!(found);
        assert_eq!(&buf[off..off + len], b"sda");

        let found_seq = unsafe {
            yasvara_vold_find_uevent_param(
                buf.as_ptr(),
                buf.len(),
                b"SEQNUM".as_ptr(),
                6,
                &mut off,
                &mut len,
            )
        };
        assert!(found_seq);
        assert_eq!(&buf[off..off + len], b"4120");
    }

    #[test]
    fn test_real_world_usb_partition_add_and_remove() {
        let add_buf = concat!(
            "add@/devices/platform/soc/a600000.ssusb/a600000.dwc3/xhci-hcd.1.auto/usb2/2-1/2-1:1.0/host1/target1:0:0/1:0:0:0/block/sdg/sdg1\0",
            "ACTION=add\0",
            "DEVPATH=/devices/platform/soc/a600000.ssusb/a600000.dwc3/xhci-hcd.1.auto/usb2/2-1/2-1:1.0/host1/target1:0:0/1:0:0:0/block/sdg/sdg1\0",
            "SUBSYSTEM=block\0",
            "MAJOR=8\0",
            "MINOR=97\0",
            "DEVNAME=sdg1\0",
            "DEVTYPE=partition\0",
            "DISKSEQ=42\0",
            "PARTN=1\0",
            "PARTNAME=AndroidData\0",
        )
        .as_bytes();

        let info = parse_uevent(add_buf).expect("should parse partition add");
        assert_eq!(info.action, VOLD_UEVENT_ACTION_ADD);
        assert_eq!(info.major, 8);
        assert_eq!(info.minor, 97);
        assert_eq!(info.partn, 1);
        assert_eq!(info.diskseq, 42);
        assert_eq!(slice_field(add_buf, info.devtype_off, info.devtype_len), b"partition");
        assert_eq!(slice_field(add_buf, info.subsystem_off, info.subsystem_len), b"block");

        let (pn_off, pn_len) = find_uevent_param(add_buf, b"PARTNAME").expect("PARTNAME");
        assert_eq!(&add_buf[pn_off..pn_off + pn_len], b"AndroidData");

        let remove_buf = concat!(
            "remove@/devices/platform/soc/a600000.ssusb/block/sdg/sdg1\0",
            "ACTION=remove\0",
            "DEVPATH=/devices/platform/soc/a600000.ssusb/block/sdg/sdg1\0",
            "SUBSYSTEM=block\0",
            "MAJOR=8\0",
            "MINOR=97\0",
            "DEVTYPE=partition\0",
            "PARTN=1\0",
            "DISKSEQ=42\0",
        )
        .as_bytes();

        let rem = parse_uevent(remove_buf).expect("should parse partition remove");
        assert_eq!(rem.action, VOLD_UEVENT_ACTION_REMOVE);
        assert_eq!(rem.major, 8);
        assert_eq!(rem.minor, 97);
        assert_eq!(rem.partn, 1);
        assert_eq!(rem.diskseq, 42);
    }

    #[test]
    fn test_change_bind_unbind_actions() {
        let change_buf = concat!(
            "change@/devices/virtual/block/dm-5\0",
            "ACTION=change\0",
            "DEVPATH=/devices/virtual/block/dm-5\0",
            "SUBSYSTEM=block\0",
            "MAJOR=253\0",
            "MINOR=5\0",
            "DEVTYPE=disk\0",
            "DISKSEQ=108\0",
            "DM_COOKIE=0\0",
        )
        .as_bytes();

        let chg = parse_uevent(change_buf).expect("change");
        assert_eq!(chg.action, VOLD_UEVENT_ACTION_CHANGE);
        assert_eq!(chg.major, 253);
        assert_eq!(chg.minor, 5);
        assert_eq!(chg.diskseq, 108);
        assert_eq!(slice_field(change_buf, chg.devtype_off, chg.devtype_len), b"disk");

        let bind_buf = concat!(
            "bind@/devices/platform/soc/1d84000.ufshc\0",
            "ACTION=bind\0",
            "DEVPATH=/devices/platform/soc/1d84000.ufshc\0",
            "SUBSYSTEM=platform\0",
            "DRIVER=ufshcd-qcom\0",
        )
        .as_bytes();

        let bnd = parse_uevent(bind_buf).expect("bind");
        assert_eq!(bnd.action, VOLD_UEVENT_ACTION_BIND);
        assert_eq!(bnd.major, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(bnd.minor, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(bnd.partn, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(bnd.diskseq, 0);
        assert_eq!(slice_field(bind_buf, bnd.subsystem_off, bnd.subsystem_len), b"platform");

        let unbind_buf = concat!(
            "unbind@/devices/platform/soc/1d84000.ufshc\0",
            "ACTION=unbind\0",
            "DEVPATH=/devices/platform/soc/1d84000.ufshc\0",
            "SUBSYSTEM=platform\0",
        )
        .as_bytes();

        let unb = parse_uevent(unbind_buf).expect("unbind");
        assert_eq!(unb.action, VOLD_UEVENT_ACTION_UNBIND);
        assert_eq!(
            slice_field(unbind_buf, unb.devpath_off, unb.devpath_len),
            b"/devices/platform/soc/1d84000.ufshc"
        );
    }

    #[test]
    fn test_missing_fields_and_header_fallback() {
        // Header supplies action + devpath; no ACTION= or DEVPATH= KV pairs, no MAJOR/MINOR/PARTN/DISKSEQ.
        let buf = concat!(
            "add@/devices/virtual/block/loop12\0",
            "SUBSYSTEM=block\0",
        )
        .as_bytes();

        let info = parse_uevent(buf).expect("header fallback");
        assert_eq!(info.action, VOLD_UEVENT_ACTION_ADD);
        assert_eq!(slice_field(buf, info.devpath_off, info.devpath_len), b"/devices/virtual/block/loop12");
        assert_eq!(slice_field(buf, info.subsystem_off, info.subsystem_len), b"block");
        assert_eq!(info.devtype_len, 0);
        assert_eq!(info.major, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(info.minor, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(info.partn, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(info.diskseq, 0);
    }

    #[test]
    fn test_truncated_without_trailing_nul() {
        // Missing final NUL terminator after DISKSEQ=777 and PARTN=3.
        let buf = concat!(
            "change@/devices/platform/soc/mmc0/block/mmcblk0/mmcblk0p3\0",
            "ACTION=change\0",
            "SUBSYSTEM=block\0",
            "MAJOR=179\0",
            "MINOR=3\0",
            "DEVTYPE=partition\0",
            "PARTN=3\0",
            "DISKSEQ=777",
        )
        .as_bytes();

        let info = parse_uevent(buf).expect("truncated final NUL");
        assert_eq!(info.action, VOLD_UEVENT_ACTION_CHANGE);
        assert_eq!(info.major, 179);
        assert_eq!(info.minor, 3);
        assert_eq!(info.partn, 3);
        assert_eq!(info.diskseq, 777);

        let (off, len) = find_uevent_param(buf, b"DISKSEQ").expect("truncated DISKSEQ");
        assert_eq!(&buf[off..off + len], b"777");
    }

    #[test]
    fn test_malformed_and_ffi_null_safety() {
        // Null pointers and empty slices must never panic and must return false.
        let mut info = VoldUeventInfo {
            action: 99,
            major: 99,
            minor: 99,
            partn: 99,
            devpath_off: 1,
            devpath_len: 1,
            subsystem_off: 1,
            subsystem_len: 1,
            devtype_off: 1,
            devtype_len: 1,
            diskseq: 99,
        };

        assert!(!unsafe { yasvara_vold_parse_uevent(std::ptr::null(), 16, &mut info) });
        assert_eq!(info, VoldUeventInfo::empty());

        assert!(!unsafe { yasvara_vold_parse_uevent(b"add@/x\0".as_ptr(), 0, &mut info) });
        assert!(!unsafe { yasvara_vold_parse_uevent(b"add@/x\0".as_ptr(), 7, std::ptr::null_mut()) });

        // All NULs or garbage without `@` or `=` must return false.
        let all_nuls = [0u8; 32];
        assert!(!unsafe { yasvara_vold_parse_uevent(all_nuls.as_ptr(), all_nuls.len(), &mut info) });

        let garbage = b"not_a_valid_uevent_payload_at_all";
        assert!(!unsafe { yasvara_vold_parse_uevent(garbage.as_ptr(), garbage.len(), &mut info) });

        // Overflowing/non-numeric integers should not panic and should leave defaults.
        let bad_nums = concat!(
            "add@/devices/block/sda\0",
            "MAJOR=999999999999999999999\0",
            "MINOR=-5\0",
            "PARTN=abc\0",
            "DISKSEQ=99999999999999999999999999\0",
        )
        .as_bytes();
        let parsed = parse_uevent(bad_nums).expect("bad nums still valid uevent");
        assert_eq!(parsed.major, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(parsed.minor, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(parsed.partn, VOLD_UEVENT_FIELD_NONE);
        assert_eq!(parsed.diskseq, 0);

        // Param lookup FFI null/missing safety and exact key prefix non-collision.
        let mut off = 123usize;
        let mut len = 456usize;
        assert!(!unsafe {
            yasvara_vold_find_uevent_param(
                std::ptr::null(),
                10,
                b"DEV".as_ptr(),
                3,
                &mut off,
                &mut len,
            )
        });
        assert_eq!(off, 0);
        assert_eq!(len, 0);

        let kv = b"add@/x\0DEVPATH=/dev/sda\0DEV=\0";
        // "DEV" must not match "DEVPATH"; it should match "DEV=" with empty value len 0.
        assert!(unsafe {
            yasvara_vold_find_uevent_param(kv.as_ptr(), kv.len(), b"DEV".as_ptr(), 3, &mut off, &mut len)
        });
        assert_eq!(len, 0);
        assert_eq!(&kv[off..off + len], b"");

        // Non-existent key returns false and zeroes outputs.
        assert!(!unsafe {
            yasvara_vold_find_uevent_param(
                kv.as_ptr(),
                kv.len(),
                b"MISSING".as_ptr(),
                7,
                &mut off,
                &mut len,
            )
        });
        assert_eq!(off, 0);
        assert_eq!(len, 0);
    }

    #[test]
    fn test_nul_scanner_alignment_boundaries() {
        // Exercise lengths 0..=40 to cover SWAR 8-byte / NEON 16-byte chunk boundaries and tails.
        for total_len in 1..=40 {
            for nul_pos in 0..total_len {
                let mut buf = vec![b'A'; total_len];
                buf[nul_pos] = 0;
                assert_eq!(find_nul(&buf), Some(nul_pos), "len={total_len}, nul_pos={nul_pos}");
                assert_eq!(find_nul_scalar(&buf), Some(nul_pos));
            }
            let no_nul = vec![b'Z'; total_len];
            assert_eq!(find_nul(&no_nul), None);
        }
    }
}
