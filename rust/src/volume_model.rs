// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Hardware-optimized Rust volume model core for AOSP `vold` targeting
//! Poco F7 (`onyx` / SM8735, Cortex-A720 ARMv9.2).
//!
//! Pure `std` + `core::arch::aarch64` implementation (zero external crates) covering:
//! - `VolumeBase` 9-state FSM validator (`Unmounted = 0 ..= BadRemoval = 8`)
//! - `Disk` ID / path / nickname / UUID formatters and handwritten AArch64 NEON
//!   ASCII label sanitizer (with portable scalar fallback)
//! - GPT partition type GUID & MBR partition type code classifiers
//! - `DiskPartition` minor/max-minors helpers & `VolumeEncryption` method selector
//! - Panic-free `extern "C"` FFI exports for C++ `vold` model integration

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::slice;

// ============================================================================
// 1. VolumeBase State Machine (AOSP system/vold/model/VolumeBase.{h,cpp})
// ============================================================================

/// AOSP `VolumeBase::State` values (0..=8).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VolumeState {
    Unmounted = 0,
    Checking = 1,
    Mounted = 2,
    MountedReadOnly = 3,
    Formatting = 4,
    Ejecting = 5,
    Unmountable = 6,
    Removed = 7,
    BadRemoval = 8,
}

impl VolumeState {
    pub const COUNT: usize = 9;

    #[inline(always)]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Unmounted),
            1 => Some(Self::Checking),
            2 => Some(Self::Mounted),
            3 => Some(Self::MountedReadOnly),
            4 => Some(Self::Formatting),
            5 => Some(Self::Ejecting),
            6 => Some(Self::Unmountable),
            7 => Some(Self::Removed),
            8 => Some(Self::BadRemoval),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// True if `VolumeBase::setMountFlags` / `setMountUserId` / `mount` / `format`
    /// are permitted in this state (per `VolumeBase.cpp`).
    #[inline(always)]
    pub const fn allows_mount_or_format(self) -> bool {
        matches!(self, Self::Unmounted | Self::Unmountable)
    }

    /// True if `VolumeBase::setPath` / `setInternalPath` are permitted.
    #[inline(always)]
    pub const fn allows_path_update(self) -> bool {
        matches!(self, Self::Checking)
    }

    /// True if the volume is currently mounted (read-write or read-only).
    #[inline(always)]
    pub const fn is_mounted(self) -> bool {
        matches!(self, Self::Mounted | Self::MountedReadOnly)
    }

    /// True if this is a terminal destroyed state (`Removed` or `BadRemoval`).
    #[inline(always)]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Removed | Self::BadRemoval)
    }
}

/// AOSP `VolumeBase::Type`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VolumeType {
    Public = 0,
    Private = 1,
    Emulated = 2,
    Asec = 3,
    Obb = 4,
    Stub = 5,
}

/// AOSP `VolumeBase::MountFlags`.
pub mod mount_flags {
    pub const PRIMARY: i32 = 1 << 0;
    pub const VISIBLE_FOR_READ: i32 = 1 << 1;
    pub const VISIBLE_FOR_WRITE: i32 = 1 << 2;
}

/// Bitmask helper for `VolumeState`.
#[inline(always)]
const fn bit(s: VolumeState) -> u16 {
    1u16 << (s as u32)
}

/// Legal AOSP `VolumeBase` state transition bitmask table.
///
/// Derived directly from `VolumeBase.cpp`:
/// - `create()` -> `Unmounted` (idempotent from initial `Unmounted`)
/// - `mount()`: `Unmounted | Unmountable` -> `Checking` -> `Mounted | MountedReadOnly | Unmountable`
/// - `unmount()`: `Mounted | MountedReadOnly` -> `Ejecting` -> `Unmounted`
/// - `format()`: `Unmounted | Unmountable` -> `Formatting` -> `Unmounted` (or `Unmountable` on failure)
/// - `destroy()`:
///   - from `Mounted`: calls `unmount()` (`Mounted -> Ejecting -> Unmounted`) then `BadRemoval`
///     (direct `Mounted -> BadRemoval` is also legal for hot-unplug reporting)
///   - from any other non-terminal state: `Removed` (or `BadRemoval` on abrupt media pull)
/// - `Removed` and `BadRemoval` are terminal states with no outgoing transitions.
const VOLUME_TRANSITION_MASK: [u16; VolumeState::COUNT] = [
    // 0: Unmounted
    bit(VolumeState::Unmounted)
        | bit(VolumeState::Checking)
        | bit(VolumeState::Formatting)
        | bit(VolumeState::Removed)
        | bit(VolumeState::BadRemoval),
    // 1: Checking
    bit(VolumeState::Unmounted)
        | bit(VolumeState::Mounted)
        | bit(VolumeState::MountedReadOnly)
        | bit(VolumeState::Unmountable)
        | bit(VolumeState::Removed)
        | bit(VolumeState::BadRemoval),
    // 2: Mounted
    bit(VolumeState::Ejecting) | bit(VolumeState::BadRemoval),
    // 3: MountedReadOnly
    bit(VolumeState::Ejecting) | bit(VolumeState::Removed) | bit(VolumeState::BadRemoval),
    // 4: Formatting
    bit(VolumeState::Unmounted)
        | bit(VolumeState::Unmountable)
        | bit(VolumeState::Removed)
        | bit(VolumeState::BadRemoval),
    // 5: Ejecting
    bit(VolumeState::Unmounted) | bit(VolumeState::Removed) | bit(VolumeState::BadRemoval),
    // 6: Unmountable
    bit(VolumeState::Checking)
        | bit(VolumeState::Formatting)
        | bit(VolumeState::Removed)
        | bit(VolumeState::BadRemoval),
    // 7: Removed (terminal)
    0,
    // 8: BadRemoval (terminal)
    0,
];

/// Returns `true` iff `from -> to` is a legal AOSP `VolumeBase` state transition.
#[inline(always)]
pub const fn is_valid_volume_transition(from: VolumeState, to: VolumeState) -> bool {
    (VOLUME_TRANSITION_MASK[from as usize] & bit(to)) != 0
}

/// Validates raw `i32` state transition without panicking.
#[inline(always)]
pub const fn is_valid_volume_transition_raw(from_state: i32, to_state: i32) -> bool {
    match (VolumeState::from_i32(from_state), VolumeState::from_i32(to_state)) {
        (Some(f), Some(t)) => is_valid_volume_transition(f, t),
        _ => false,
    }
}

/// Stateful `VolumeBase` FSM tracker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumeStateMachine {
    state: VolumeState,
    created: bool,
}

impl VolumeStateMachine {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: VolumeState::Unmounted,
            created: false,
        }
    }

    #[inline]
    pub const fn state(&self) -> VolumeState {
        self.state
    }

    #[inline]
    pub const fn is_created(&self) -> bool {
        self.created
    }

    #[inline]
    pub fn mark_created(&mut self) -> Result<(), VolumeState> {
        if self.created {
            return Err(self.state);
        }
        self.created = true;
        self.state = VolumeState::Unmounted;
        Ok(())
    }

    #[inline]
    pub fn transition(&mut self, next: VolumeState) -> Result<VolumeState, VolumeState> {
        if is_valid_volume_transition(self.state, next) {
            let prev = self.state;
            self.state = next;
            if next.is_terminal() {
                self.created = false;
            }
            Ok(prev)
        } else {
            Err(self.state)
        }
    }
}

impl Default for VolumeStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 2. Disk ID / Path / Nickname / UUID Formatter & NEON ASCII Sanitizer
// ============================================================================

/// AOSP `Disk::Flags` from `Disk.h`.
pub mod disk_flags {
    pub const ADOPTABLE: i32 = 1 << 0;
    pub const DEFAULT_PRIMARY: i32 = 1 << 1;
    pub const SD: i32 = 1 << 2;
    pub const USB: i32 = 1 << 3;
    pub const EMMC: i32 = 1 << 4;
    pub const STUB_INVISIBLE: i32 = 1 << 5;
    pub const STUB_VISIBLE: i32 = 1 << 6;
    pub const NON_REMOVABLE: i32 = 1 << 7;
    pub const CDROM: i32 = 1 << 8;
}

/// Block device major constants from `Disk.cpp`.
pub mod block_major {
    pub const LOOP: u32 = 7;
    pub const SCSI_A: u32 = 8;
    pub const CDROM: u32 = 11;
    pub const SCSI_B: u32 = 65;
    pub const SCSI_H: u32 = 71;
    pub const SCSI_I: u32 = 128;
    pub const SCSI_P: u32 = 135;
    pub const MMC: u32 = 179;
    pub const DYNAMIC_MIN: u32 = 234;
    pub const DYNAMIC_MAX: u32 = 512;

    #[inline(always)]
    pub const fn is_scsi(major: u32) -> bool {
        major == SCSI_A
            || (major >= SCSI_B && major <= SCSI_H)
            || (major >= SCSI_I && major <= SCSI_P)
    }

    #[inline(always)]
    pub const fn is_dynamic(major: u32) -> bool {
        major >= DYNAMIC_MIN && major <= DYNAMIC_MAX
    }
}

/// Maximum length of `"disk:4294967295,4294967295"` (26 bytes, excluding NUL).
pub const MAX_DISK_ID_LEN: usize = 26;

/// Zero-allocation `u32` decimal writer into a slice; returns bytes written.
#[inline]
fn write_u32_decimal(mut val: u32, dst: &mut [u8]) -> usize {
    let mut tmp = [0u8; 10];
    let mut n = 0usize;
    loop {
        tmp[n] = b'0' + (val % 10) as u8;
        val /= 10;
        n += 1;
        if val == 0 {
            break;
        }
    }
    let count = n.min(dst.len());
    let mut i = 0usize;
    while i < count {
        dst[i] = tmp[n - 1 - i];
        i += 1;
    }
    count
}

/// Formats `"disk:{major},{minor}"` into `buf` without heap allocation.
/// Returns `Some(len)` (excluding NUL) if `buf` has space for `len` bytes.
#[inline]
pub fn format_disk_id_into(major: u32, minor: u32, buf: &mut [u8]) -> Option<usize> {
    let mut tmp = [0u8; MAX_DISK_ID_LEN];
    tmp[..5].copy_from_slice(b"disk:");
    let mut pos = 5usize;
    pos += write_u32_decimal(major, &mut tmp[pos..]);
    tmp[pos] = b',';
    pos += 1;
    pos += write_u32_decimal(minor, &mut tmp[pos..]);

    if buf.len() < pos {
        return None;
    }
    buf[..pos].copy_from_slice(&tmp[..pos]);
    Some(pos)
}

/// Formats `"disk:{major},{minor}"` as an owned `String`.
pub fn format_disk_id(major: u32, minor: u32) -> String {
    let mut buf = [0u8; MAX_DISK_ID_LEN];
    let len = format_disk_id_into(major, minor, &mut buf).unwrap_or(0);
    // SAFETY: `format_disk_id_into` only writes ASCII bytes (`disk:`, digits, `,`).
    unsafe { String::from_utf8_unchecked(buf[..len].to_vec()) }
}

/// Formats `"/dev/block/vold/disk:{major},{minor}"` matching `Disk::Disk`.
pub fn format_disk_dev_path(major: u32, minor: u32) -> String {
    let mut out = String::with_capacity(16 + MAX_DISK_ID_LEN);
    out.push_str("/dev/block/vold/");
    let mut buf = [0u8; MAX_DISK_ID_LEN];
    let len = format_disk_id_into(major, minor, &mut buf).unwrap_or(0);
    // SAFETY: ASCII only.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[..len]) });
    out
}

/// Maps MMC `manfid` to user-visible manufacturer label per `Disk::readMetadata()`.
#[inline]
pub const fn mmc_manfid_label(manfid: u32) -> Option<&'static str> {
    match manfid {
        0x000003 => Some("SanDisk"),
        0x00001b => Some("Samsung"),
        0x000028 => Some("Lexar"),
        0x000074 => Some("Transcend"),
        _ => None,
    }
}

/// Resolves disk label/nickname per `Disk::readMetadata()`, sanitizing untrusted strings.
pub fn resolve_disk_nickname(
    major: u32,
    manfid: Option<u32>,
    is_virtio: bool,
    raw_vendor_or_model: Option<&[u8]>,
) -> String {
    if major == block_major::LOOP || is_virtio {
        return String::from("Virtual");
    }
    if major == block_major::MMC {
        if let Some(id) = manfid {
            if let Some(name) = mmc_manfid_label(id) {
                return String::from(name);
            }
        }
        return String::new();
    }
    if let Some(raw) = raw_vendor_or_model {
        return sanitize_label_to_string(raw);
    }
    String::new()
}

/// Formats a 16-byte raw UUID into canonical uppercase `8-4-4-4-12` ASCII (36 bytes).
pub fn format_uuid_bytes(uuid: &[u8; 16]) -> [u8; 36] {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = [0u8; 36];
    let mut o = 0usize;
    let mut i = 0usize;
    while i < 16 {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            out[o] = b'-';
            o += 1;
        }
        let b = uuid[i];
        out[o] = HEX[(b >> 4) as usize];
        out[o + 1] = HEX[(b & 0x0F) as usize];
        o += 2;
        i += 1;
    }
    out
}

/// Normalizes a hex UUID string (32 hex chars or 36 hyphenated chars) to lowercase 32-char hex
/// matching `NormalizeHex` used in `Disk::createPrivateVolume`.
pub fn normalize_uuid_hex(input: &[u8]) -> Option<[u8; 32]> {
    let trimmed = trim_ascii_whitespace(input);
    let mut out = [0u8; 32];
    let mut o = 0usize;

    match trimmed.len() {
        32 => {
            for &b in trimmed {
                out[o] = to_lower_hex(b)?;
                o += 1;
            }
            Some(out)
        }
        36 => {
            for (idx, &b) in trimmed.iter().enumerate() {
                if idx == 8 || idx == 13 || idx == 18 || idx == 23 {
                    if b != b'-' {
                        return None;
                    }
                } else {
                    out[o] = to_lower_hex(b)?;
                    o += 1;
                }
            }
            if o == 32 {
                Some(out)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline(always)]
const fn to_lower_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' | b'a'..=b'f' => Some(b),
        b'A'..=b'F' => Some(b + 32),
        _ => None,
    }
}

#[inline(always)]
const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

#[inline]
pub fn trim_ascii_whitespace(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if is_ascii_ws(first) {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if is_ascii_ws(last) {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

/// Scalar ASCII sanitizer: preserves printable ASCII `0x20..=0x7E`, replaces all
/// control bytes (`< 0x20`), DEL (`0x7F`), and non-ASCII bytes (`>= 0x80`) with `'_'`.
#[inline]
pub fn sanitize_ascii_scalar(src: &[u8], dst: &mut [u8]) -> usize {
    let len = src.len().min(dst.len());
    let mut i = 0usize;
    while i < len {
        let b = src[i];
        dst[i] = if (0x20..=0x7E).contains(&b) { b } else { b'_' };
        i += 1;
    }
    len
}

/// Handwritten AArch64 NEON SIMD ASCII sanitizer (16 bytes/iteration, branchless `vbslq_u8`).
/// Produces bit-identical output to `sanitize_ascii_scalar`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sanitize_ascii_neon(src: &[u8], dst: &mut [u8]) -> usize {
    use core::arch::aarch64::*;

    let len = src.len().min(dst.len());
    let mut i = 0usize;

    let lo = vdupq_n_u8(0x20);
    let hi = vdupq_n_u8(0x7E);
    let repl = vdupq_n_u8(b'_');

    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    while i + 16 <= len {
        let v = vld1q_u8(src_ptr.add(i));
        let ge_lo = vcgeq_u8(v, lo);
        let le_hi = vcleq_u8(v, hi);
        let mask = vandq_u8(ge_lo, le_hi);
        let out = vbslq_u8(mask, v, repl);
        vst1q_u8(dst_ptr.add(i), out);
        i += 16;
    }

    while i < len {
        let b = *src_ptr.add(i);
        *dst_ptr.add(i) = if (0x20..=0x7E).contains(&b) { b } else { b'_' };
        i += 1;
    }

    len
}

/// Sanitizes `src` by trimming leading/trailing ASCII whitespace and replacing
/// non-printable/non-ASCII bytes with `'_'`, writing into `dst`.
/// Uses handwritten NEON on AArch64 and scalar fallback elsewhere.
#[inline]
pub fn sanitize_disk_label(src: &[u8], dst: &mut [u8]) -> usize {
    let trimmed = trim_ascii_whitespace(src);
    let n = trimmed.len().min(dst.len());
    if n == 0 {
        return 0;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all AArch64 targets (ARMv9.2 Cortex-A720).
        unsafe { sanitize_ascii_neon(&trimmed[..n], &mut dst[..n]) }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        sanitize_ascii_scalar(&trimmed[..n], &mut dst[..n])
    }
}

/// Convenience wrapper returning a sanitized `String`.
pub fn sanitize_label_to_string(src: &[u8]) -> String {
    let trimmed = trim_ascii_whitespace(src);
    let mut buf = vec![0u8; trimmed.len()];
    let n = sanitize_disk_label(trimmed, &mut buf);
    buf.truncate(n);
    // SAFETY: `sanitize_disk_label` guarantees every byte is in `0x20..=0x7E`.
    unsafe { String::from_utf8_unchecked(buf) }
}

// ============================================================================
// 3. GPT / MBR Partition Type GUID Classifier (AOSP Disk.cpp)
// ============================================================================

/// Canonical GPT partition type GUIDs from `src/system/vold/model/Disk.cpp`.
pub const GPT_ANDROID_META_GUID: &[u8; 36] = b"19A710A2-B3CA-11E4-B026-10604B889DCF";
pub const GPT_ANDROID_EXPAND_GUID: &[u8; 36] = b"193D1EA4-B3CA-11E4-B075-10604B889DCF";
pub const GPT_MS_BASIC_DATA_GUID: &[u8; 36] = b"EBD0A0A2-B9E5-4433-87C0-68B6B72699C7";
pub const GPT_LINUX_FILESYSTEM_GUID: &[u8; 36] = b"0FC63DAF-8483-4772-8E79-3D69D8477DE4";

const GPT_ANDROID_META_COMPACT: &[u8; 32] = b"19A710A2B3CA11E4B02610604B889DCF";
const GPT_ANDROID_EXPAND_COMPACT: &[u8; 32] = b"193D1EA4B3CA11E4B07510604B889DCF";
const GPT_MS_BASIC_DATA_COMPACT: &[u8; 32] = b"EBD0A0A2B9E5443387C068B6B72699C7";
const GPT_LINUX_FILESYSTEM_COMPACT: &[u8; 32] = b"0FC63DAF848347728E793D69D8477DE4";

/// GPT partition type classification codes matching the C FFI contract.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GptPartitionType {
    Unknown = 0,
    AndroidMeta = 1,
    AndroidExpand = 2,
    MsBasicData = 3,
    LinuxFilesystem = 4,
}

impl GptPartitionType {
    #[inline(always)]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// True if `Disk::readPartitions()` mounts this GPT type as a `PublicVolume`.
    #[inline(always)]
    pub const fn is_public_volume(self) -> bool {
        matches!(self, Self::MsBasicData | Self::LinuxFilesystem)
    }

    /// True if `Disk::readPartitions()` mounts this GPT type as a `PrivateVolume`.
    #[inline(always)]
    pub const fn is_private_volume(self) -> bool {
        matches!(self, Self::AndroidExpand)
    }
}

/// MBR partition type classification from `Disk::readPartitions()`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MbrPartitionType {
    Unknown = 0,
    Fat16 = 1,
    NtfsExfat = 2,
    Fat32 = 3,
    LinuxFilesystem = 4,
}

/// Classifies an MBR 1-byte partition type code per `Disk.cpp`.
#[inline(always)]
pub const fn classify_mbr_type(code: u8) -> MbrPartitionType {
    match code {
        0x06 | 0x0e => MbrPartitionType::Fat16,
        0x07 => MbrPartitionType::NtfsExfat,
        0x0b | 0x0c => MbrPartitionType::Fat32,
        0x83 => MbrPartitionType::LinuxFilesystem,
        _ => MbrPartitionType::Unknown,
    }
}

/// Returns `true` if `Disk::readPartitions()` creates a `PublicVolume` for this MBR code.
#[inline(always)]
pub const fn is_supported_mbr_public_type(code: u8) -> bool {
    !matches!(classify_mbr_type(code), MbrPartitionType::Unknown)
}

/// ASCII case-insensitive equality against an uppercase reference slice (scalar).
#[inline]
fn eq_ignore_ascii_case_upper_scalar(input: &[u8], upper_ref: &[u8]) -> bool {
    if input.len() != upper_ref.len() {
        return false;
    }
    let mut i = 0usize;
    while i < input.len() {
        let mut b = input[i];
        if b >= b'a' && b <= b'z' {
            b -= 32;
        }
        if b != upper_ref[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Handwritten AArch64 NEON case-insensitive equality for 32-byte or 36-byte GUIDs
/// against an uppercase canonical reference.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eq_ignore_ascii_case_upper_neon(input: &[u8], upper_ref: &[u8]) -> bool {
    use core::arch::aarch64::*;

    let len = input.len();
    if len != upper_ref.len() {
        return false;
    }

    let lower_a = vdupq_n_u8(b'a');
    let lower_z = vdupq_n_u8(b'z');
    let case_bit = vdupq_n_u8(0x20);

    let in_ptr = input.as_ptr();
    let ref_ptr = upper_ref.as_ptr();
    let mut i = 0usize;

    while i + 16 <= len {
        let v = vld1q_u8(in_ptr.add(i));
        let r = vld1q_u8(ref_ptr.add(i));
        let is_lower = vandq_u8(vcgeq_u8(v, lower_a), vcleq_u8(v, lower_z));
        let upper = vsubq_u8(v, vandq_u8(is_lower, case_bit));
        let diff = veorq_u8(upper, r);
        if vmaxvq_u8(diff) != 0 {
            return false;
        }
        i += 16;
    }

    while i < len {
        let mut b = *in_ptr.add(i);
        if b >= b'a' && b <= b'z' {
            b -= 32;
        }
        if b != *ref_ptr.add(i) {
            return false;
        }
        i += 1;
    }

    true
}

#[inline]
fn eq_ignore_ascii_case_upper(input: &[u8], upper_ref: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { eq_ignore_ascii_case_upper_neon(input, upper_ref) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eq_ignore_ascii_case_upper_scalar(input, upper_ref)
    }
}

/// Classifies an ASCII GPT partition type GUID (case-insensitive; supports canonical
/// 36-char hyphenated, optional `{...}` braces, or compact 32-char hex).
pub fn classify_gpt_type_guid(guid_ascii: &[u8]) -> GptPartitionType {
    let mut s = trim_ascii_whitespace(guid_ascii);
    if s.len() >= 2 && s[0] == b'{' && s[s.len() - 1] == b'}' {
        s = &s[1..s.len() - 1];
    }

    match s.len() {
        36 => {
            if eq_ignore_ascii_case_upper(s, GPT_ANDROID_META_GUID) {
                GptPartitionType::AndroidMeta
            } else if eq_ignore_ascii_case_upper(s, GPT_ANDROID_EXPAND_GUID) {
                GptPartitionType::AndroidExpand
            } else if eq_ignore_ascii_case_upper(s, GPT_MS_BASIC_DATA_GUID) {
                GptPartitionType::MsBasicData
            } else if eq_ignore_ascii_case_upper(s, GPT_LINUX_FILESYSTEM_GUID) {
                GptPartitionType::LinuxFilesystem
            } else {
                GptPartitionType::Unknown
            }
        }
        32 => {
            if eq_ignore_ascii_case_upper(s, GPT_ANDROID_META_COMPACT) {
                GptPartitionType::AndroidMeta
            } else if eq_ignore_ascii_case_upper(s, GPT_ANDROID_EXPAND_COMPACT) {
                GptPartitionType::AndroidExpand
            } else if eq_ignore_ascii_case_upper(s, GPT_MS_BASIC_DATA_COMPACT) {
                GptPartitionType::MsBasicData
            } else if eq_ignore_ascii_case_upper(s, GPT_LINUX_FILESYSTEM_COMPACT) {
                GptPartitionType::LinuxFilesystem
            } else {
                GptPartitionType::Unknown
            }
        }
        _ => GptPartitionType::Unknown,
    }
}

// ============================================================================
// 4. DiskPartition & VolumeEncryption Helpers
// ============================================================================

/// Computes partition minor number matching `DiskPartition::create()` (`minor + partnum`).
#[inline(always)]
pub const fn partition_minor(disk_minor: u32, part_num: u32) -> Option<u32> {
    disk_minor.checked_add(part_num)
}

/// Static max-minors lookup matching `Disk::getMaxMinors()` for non-sysfs device types.
#[inline(always)]
pub const fn static_max_minors(major: u32, is_virtio: bool, is_nvme: bool) -> Option<i32> {
    if block_major::is_scsi(major) || is_virtio {
        Some(15)
    } else if major == block_major::CDROM {
        Some(0)
    } else if is_nvme && block_major::is_dynamic(major) {
        Some(127)
    } else {
        None
    }
}

/// Android Q API level (`__ANDROID_API_Q__`) used in `VolumeEncryption.cpp`.
pub const ANDROID_API_Q: u64 = 29;

/// Volume encryption method selection matching `VolumeEncryption.cpp`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VolumeEncryptionMethod {
    Failed = 0,
    Crypt = 1,
    DefaultKey = 2,
}

/// Pure-Rust equivalent of `lookup_volume_method()` in `VolumeEncryption.cpp`.
pub fn select_volume_encryption_method(
    first_api_level: u64,
    method_prop: &str,
) -> VolumeEncryptionMethod {
    match method_prop {
        "default" => {
            if first_api_level > ANDROID_API_Q {
                VolumeEncryptionMethod::DefaultKey
            } else {
                VolumeEncryptionMethod::Crypt
            }
        }
        "dm-default-key" => VolumeEncryptionMethod::DefaultKey,
        "dm-crypt" => {
            if first_api_level > ANDROID_API_Q {
                VolumeEncryptionMethod::Failed
            } else {
                VolumeEncryptionMethod::Crypt
            }
        }
        _ => VolumeEncryptionMethod::Failed,
    }
}

// ============================================================================
// 5. Panic-Free C FFI Exports
// ============================================================================

/// Validates a `VolumeBase::State` transition (`from_state -> to_state`).
/// Returns `false` for invalid transitions or out-of-range states. Never panics.
#[no_mangle]
pub extern "C" fn yasvara_vold_vol_transition_valid(from_state: i32, to_state: i32) -> bool {
    is_valid_volume_transition_raw(from_state, to_state)
}

/// Formats `"disk:{major},{minor}"` as a NUL-terminated ASCII string into `out[..cap]`.
///
/// Returns the number of bytes written (excluding NUL), or `-1` if `out` is null or
/// `cap` is too small to hold the formatted string plus its NUL terminator. Never panics.
#[no_mangle]
pub extern "C" fn yasvara_vold_disk_format_id(
    major: u32,
    minor: u32,
    out: *mut u8,
    cap: usize,
) -> isize {
    if out.is_null() || cap == 0 || cap > isize::MAX as usize {
        return -1;
    }

    let mut tmp = [0u8; MAX_DISK_ID_LEN];
    let len = match format_disk_id_into(major, minor, &mut tmp) {
        Some(n) => n,
        None => return -1,
    };

    if len + 1 > cap {
        // SAFETY: `out` is non-null and `cap >= 1`.
        unsafe { *out = 0 };
        return -1;
    }

    // SAFETY: `out` is valid for `cap >= len + 1` bytes and non-overlapping with stack `tmp`.
    unsafe {
        core::ptr::copy_nonoverlapping(tmp.as_ptr(), out, len);
        *out.add(len) = 0;
    }
    len as isize
}

/// Sanitizes a disk label (`src[..src_len]`) into NUL-terminated printable ASCII in
/// `dst[..dst_cap]` using NEON SIMD on AArch64 (scalar fallback on other targets).
///
/// Trims leading/trailing ASCII whitespace, replaces control/non-ASCII bytes with `'_'`,
/// truncates cleanly to `dst_cap - 1` bytes if needed, and always writes a trailing NUL.
///
/// Returns the number of bytes written (excluding NUL), or `-1` on invalid arguments
/// (`dst` null, `dst_cap == 0`, or `src` null when `src_len > 0`). Never panics.
#[no_mangle]
pub extern "C" fn yasvara_vold_disk_sanitize_label(
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
) -> isize {
    if dst.is_null() || dst_cap == 0 || dst_cap > isize::MAX as usize {
        return -1;
    }
    if src_len > isize::MAX as usize {
        return -1;
    }
    if src.is_null() {
        if src_len > 0 {
            return -1;
        }
        // Empty input with valid dst: write NUL and return 0.
        unsafe { *dst = 0 };
        return 0;
    }

    // SAFETY: `src` is non-null and `src_len <= isize::MAX`; `dst` is non-null and `dst_cap >= 1`.
    let src_slice = unsafe { slice::from_raw_parts(src, src_len) };
    let dst_slice = unsafe { slice::from_raw_parts_mut(dst, dst_cap - 1) };

    let written = sanitize_disk_label(src_slice, dst_slice);
    // SAFETY: `written <= dst_cap - 1`, so `dst.add(written)` is in bounds.
    unsafe { *dst.add(written) = 0 };
    written as isize
}

/// Classifies an ASCII GPT partition type GUID (`guid_ascii[..len]`).
///
/// Returns:
/// - `0`: unknown / invalid
/// - `1`: `android_meta` (`19A710A2-B3CA-11E4-B026-10604B889DCF`)
/// - `2`: `android_expand` (`193D1EA4-B3CA-11E4-B075-10604B889DCF`)
/// - `3`: `ms_basic` (`EBD0A0A2-B9E5-4433-87C0-68B6B72699C7`)
/// - `4`: `linux_fs` (`0FC63DAF-8483-4772-8E79-3D69D8477DE4`)
///
/// Never panics.
#[no_mangle]
pub extern "C" fn yasvara_vold_gpt_classify_type_guid(
    guid_ascii: *const u8,
    len: usize,
) -> i32 {
    if guid_ascii.is_null() || len == 0 || len > isize::MAX as usize {
        return GptPartitionType::Unknown.as_i32();
    }
    // SAFETY: `guid_ascii` is non-null and `len <= isize::MAX`.
    let input = unsafe { slice::from_raw_parts(guid_ascii, len) };
    classify_gpt_type_guid(input).as_i32()
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_volume_state_legal_lifecycle_transitions() {
        // Normal mount -> unmount -> format -> remove
        assert!(yasvara_vold_vol_transition_valid(0, 0)); // Unmounted -> Unmounted (create)
        assert!(yasvara_vold_vol_transition_valid(0, 1)); // Unmounted -> Checking
        assert!(yasvara_vold_vol_transition_valid(1, 2)); // Checking -> Mounted
        assert!(yasvara_vold_vol_transition_valid(1, 3)); // Checking -> MountedReadOnly
        assert!(yasvara_vold_vol_transition_valid(1, 6)); // Checking -> Unmountable
        assert!(yasvara_vold_vol_transition_valid(2, 5)); // Mounted -> Ejecting
        assert!(yasvara_vold_vol_transition_valid(3, 5)); // MountedReadOnly -> Ejecting
        assert!(yasvara_vold_vol_transition_valid(5, 0)); // Ejecting -> Unmounted
        assert!(yasvara_vold_vol_transition_valid(0, 4)); // Unmounted -> Formatting
        assert!(yasvara_vold_vol_transition_valid(4, 0)); // Formatting -> Unmounted
        assert!(yasvara_vold_vol_transition_valid(6, 4)); // Unmountable -> Formatting
        assert!(yasvara_vold_vol_transition_valid(6, 1)); // Unmountable -> Checking
        assert!(yasvara_vold_vol_transition_valid(0, 7)); // Unmounted -> Removed
        assert!(yasvara_vold_vol_transition_valid(2, 8)); // Mounted -> BadRemoval
        assert!(yasvara_vold_vol_transition_valid(0, 8)); // Unmounted -> BadRemoval (post-unmount in destroy)
    }

    #[test]
    fn test_volume_state_illegal_and_out_of_range_transitions() {
        // Skip Checking or Ejecting
        assert!(!yasvara_vold_vol_transition_valid(0, 2)); // Unmounted -> Mounted
        assert!(!yasvara_vold_vol_transition_valid(0, 3)); // Unmounted -> MountedReadOnly
        assert!(!yasvara_vold_vol_transition_valid(0, 5)); // Unmounted -> Ejecting
        assert!(!yasvara_vold_vol_transition_valid(2, 0)); // Mounted -> Unmounted
        assert!(!yasvara_vold_vol_transition_valid(2, 4)); // Mounted -> Formatting
        assert!(!yasvara_vold_vol_transition_valid(2, 1)); // Mounted -> Checking
        assert!(!yasvara_vold_vol_transition_valid(2, 7)); // Mounted -> Removed (must be BadRemoval or Eject first)

        // Terminal states have zero outgoing transitions
        for to in 0..=8 {
            assert!(!yasvara_vold_vol_transition_valid(7, to));
            assert!(!yasvara_vold_vol_transition_valid(8, to));
        }

        // Out-of-range states
        assert!(!yasvara_vold_vol_transition_valid(-1, 0));
        assert!(!yasvara_vold_vol_transition_valid(0, -1));
        assert!(!yasvara_vold_vol_transition_valid(9, 0));
        assert!(!yasvara_vold_vol_transition_valid(0, 9));
        assert!(!yasvara_vold_vol_transition_valid(i32::MIN, i32::MAX));
    }

    #[test]
    fn test_volume_state_machine_struct() {
        let mut fsm = VolumeStateMachine::new();
        assert!(!fsm.is_created());
        assert_eq!(fsm.state(), VolumeState::Unmounted);
        assert!(fsm.mark_created().is_ok());
        assert!(fsm.is_created());
        assert!(fsm.mark_created().is_err());

        assert_eq!(fsm.transition(VolumeState::Checking), Ok(VolumeState::Unmounted));
        assert!(fsm.state().allows_path_update());
        assert_eq!(fsm.transition(VolumeState::Mounted), Ok(VolumeState::Checking));
        assert!(fsm.state().is_mounted());
        assert!(fsm.transition(VolumeState::Formatting).is_err());
        assert_eq!(fsm.transition(VolumeState::Ejecting), Ok(VolumeState::Mounted));
        assert_eq!(fsm.transition(VolumeState::Unmounted), Ok(VolumeState::Ejecting));
        assert_eq!(fsm.transition(VolumeState::Removed), Ok(VolumeState::Unmounted));
        assert!(!fsm.is_created());
        assert!(fsm.state().is_terminal());
    }

    #[test]
    fn test_disk_format_id_ffi_and_edge_cases() {
        let mut buf = [0xAAu8; 64];
        let n = yasvara_vold_disk_format_id(179, 64, buf.as_mut_ptr(), buf.len());
        assert_eq!(n, 11);
        assert_eq!(&buf[..11], b"disk:179,64");
        assert_eq!(buf[11], 0);

        // Zero values
        let n0 = yasvara_vold_disk_format_id(0, 0, buf.as_mut_ptr(), buf.len());
        assert_eq!(n0, 8);
        assert_eq!(&buf[..8], b"disk:0,0");
        assert_eq!(buf[8], 0);

        // Max u32 values: "disk:4294967295,4294967295" (26 bytes + NUL = 27)
        let mut exact = [0u8; 27];
        let nmax = yasvara_vold_disk_format_id(u32::MAX, u32::MAX, exact.as_mut_ptr(), exact.len());
        assert_eq!(nmax, 26);
        assert_eq!(&exact[..26], b"disk:4294967295,4294967295");
        assert_eq!(exact[26], 0);

        // Insufficient buffer (26 bytes without room for NUL)
        let mut too_small = [0xFFu8; 26];
        assert_eq!(
            yasvara_vold_disk_format_id(u32::MAX, u32::MAX, too_small.as_mut_ptr(), too_small.len()),
            -1
        );
        assert_eq!(too_small[0], 0);

        // Null pointer / zero cap
        assert_eq!(yasvara_vold_disk_format_id(8, 0, std::ptr::null_mut(), 32), -1);
        assert_eq!(yasvara_vold_disk_format_id(8, 0, buf.as_mut_ptr(), 0), -1);

        // Rust helpers
        assert_eq!(format_disk_id(8, 16), "disk:8,16");
        assert_eq!(format_disk_dev_path(8, 16), "/dev/block/vold/disk:8,16");
    }

    #[test]
    fn test_disk_sanitize_label_ffi_and_simd_boundaries() {
        // Long string crossing multiple 16-byte NEON lanes + control + non-ASCII + whitespace
        let input = b"  \t\r\nSanDisk\x00Ultra\x1FPro\x7F\x80\xFF-256GB-Extreme-NVMe-0123456789  \n";
        let mut out = [0xAAu8; 128];
        let n = yasvara_vold_disk_sanitize_label(
            input.as_ptr(),
            input.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        let expected = b"SanDisk_Ultra_Pro___-256GB-Extreme-NVMe-0123456789";
        assert_eq!(n, expected.len() as isize);
        assert_eq!(&out[..expected.len()], expected);
        assert_eq!(out[expected.len()], 0);

        // Truncation when dst_cap is smaller than sanitized length
        let mut small = [0xAAu8; 8];
        let nt = yasvara_vold_disk_sanitize_label(
            b"  Samsung EVO  ".as_ptr(),
            15,
            small.as_mut_ptr(),
            small.len(),
        );
        assert_eq!(nt, 7);
        assert_eq!(&small[..7], b"Samsung");
        assert_eq!(small[7], 0);

        // All whitespace -> empty string
        let n_ws = yasvara_vold_disk_sanitize_label(
            b" \t\r\n ".as_ptr(),
            5,
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(n_ws, 0);
        assert_eq!(out[0], 0);

        // Null src with len 0 -> empty string; null src with len > 0 -> -1
        assert_eq!(yasvara_vold_disk_sanitize_label(std::ptr::null(), 0, out.as_mut_ptr(), out.len()), 0);
        assert_eq!(yasvara_vold_disk_sanitize_label(std::ptr::null(), 4, out.as_mut_ptr(), out.len()), -1);
        assert_eq!(yasvara_vold_disk_sanitize_label(b"abc".as_ptr(), 3, std::ptr::null_mut(), 16), -1);
        assert_eq!(yasvara_vold_disk_sanitize_label(b"abc".as_ptr(), 3, out.as_mut_ptr(), 0), -1);
    }

    #[test]
    fn test_sanitize_all_256_bytes_exhaustive() {
        let mut all_bytes = [0u8; 256];
        for i in 0..256 {
            all_bytes[i] = i as u8;
        }
        let mut scalar_out = [0u8; 256];
        let mut dispatch_out = [0u8; 256];

        assert_eq!(sanitize_ascii_scalar(&all_bytes, &mut scalar_out), 256);
        // Directly test without trimming by wrapping with non-whitespace sentinels
        let mut wrapped = [0u8; 258];
        wrapped[0] = b'A';
        wrapped[1..257].copy_from_slice(&all_bytes);
        wrapped[257] = b'Z';
        let mut wrapped_out = [0u8; 258];
        assert_eq!(sanitize_disk_label(&wrapped, &mut wrapped_out), 258);
        dispatch_out.copy_from_slice(&wrapped_out[1..257]);

        assert_eq!(scalar_out, dispatch_out);
        for i in 0..256 {
            let expected = if (0x20..=0x7E).contains(&(i as u8)) {
                i as u8
            } else {
                b'_'
            };
            assert_eq!(dispatch_out[i], expected, "mismatch at byte 0x{:02x}", i);
        }
    }

    #[test]
    fn test_gpt_classify_type_guid_ffi() {
        // Canonical uppercase
        assert_eq!(
            yasvara_vold_gpt_classify_type_guid(GPT_ANDROID_META_GUID.as_ptr(), 36),
            1
        );
        assert_eq!(
            yasvara_vold_gpt_classify_type_guid(GPT_ANDROID_EXPAND_GUID.as_ptr(), 36),
            2
        );
        assert_eq!(
            yasvara_vold_gpt_classify_type_guid(GPT_MS_BASIC_DATA_GUID.as_ptr(), 36),
            3
        );
        assert_eq!(
            yasvara_vold_gpt_classify_type_guid(GPT_LINUX_FILESYSTEM_GUID.as_ptr(), 36),
            4
        );

        // Lowercase, mixed case, braces, whitespace, compact 32-hex
        let lower_meta = b"19a710a2-b3ca-11e4-b026-10604b889dcf";
        assert_eq!(yasvara_vold_gpt_classify_type_guid(lower_meta.as_ptr(), lower_meta.len()), 1);

        let braced_expand = b"  {193d1EA4-b3ca-11e4-B075-10604b889dcf}\n";
        assert_eq!(yasvara_vold_gpt_classify_type_guid(braced_expand.as_ptr(), braced_expand.len()), 2);

        let compact_basic = b"ebd0a0a2b9e5443387c068b6b72699c7";
        assert_eq!(yasvara_vold_gpt_classify_type_guid(compact_basic.as_ptr(), compact_basic.len()), 3);

        let lower_linux = b"0fc63daf-8483-4772-8e79-3d69d8477de4";
        assert_eq!(yasvara_vold_gpt_classify_type_guid(lower_linux.as_ptr(), lower_linux.len()), 4);

        // Unknown / malformed / null / empty
        let unknown = b"00000000-0000-0000-0000-000000000000";
        assert_eq!(yasvara_vold_gpt_classify_type_guid(unknown.as_ptr(), unknown.len()), 0);
        let short = b"19A710A2-B3CA";
        assert_eq!(yasvara_vold_gpt_classify_type_guid(short.as_ptr(), short.len()), 0);
        assert_eq!(yasvara_vold_gpt_classify_type_guid(std::ptr::null(), 36), 0);
        assert_eq!(yasvara_vold_gpt_classify_type_guid(GPT_ANDROID_META_GUID.as_ptr(), 0), 0);
    }

    #[test]
    fn test_mbr_nickname_uuid_partition_and_encryption_helpers() {
        // MBR types from Disk.cpp
        assert_eq!(classify_mbr_type(0x06), MbrPartitionType::Fat16);
        assert_eq!(classify_mbr_type(0x0e), MbrPartitionType::Fat16);
        assert_eq!(classify_mbr_type(0x07), MbrPartitionType::NtfsExfat);
        assert_eq!(classify_mbr_type(0x0b), MbrPartitionType::Fat32);
        assert_eq!(classify_mbr_type(0x0c), MbrPartitionType::Fat32);
        assert_eq!(classify_mbr_type(0x83), MbrPartitionType::LinuxFilesystem);
        assert_eq!(classify_mbr_type(0x82), MbrPartitionType::Unknown);
        assert!(is_supported_mbr_public_type(0x0c));
        assert!(!is_supported_mbr_public_type(0xee));

        // Nickname & manfid resolution
        assert_eq!(resolve_disk_nickname(block_major::LOOP, None, false, None), "Virtual");
        assert_eq!(resolve_disk_nickname(block_major::MMC, Some(0x00001b), false, None), "Samsung");
        assert_eq!(resolve_disk_nickname(block_major::MMC, Some(0x000003), false, None), "SanDisk");
        assert_eq!(
            resolve_disk_nickname(block_major::SCSI_A, None, false, Some(b"  WD\x07Black  \n")),
            "WD_Black"
        );

        // UUID formatting & normalization
        let raw_uuid: [u8; 16] = [
            0x19, 0xA7, 0x10, 0xA2, 0xB3, 0xCA, 0x11, 0xE4, 0xB0, 0x26, 0x10, 0x60, 0x4B, 0x88,
            0x9D, 0xCF,
        ];
        assert_eq!(&format_uuid_bytes(&raw_uuid), GPT_ANDROID_META_GUID);
        assert_eq!(
            normalize_uuid_hex(GPT_ANDROID_META_GUID),
            Some(*b"19a710a2b3ca11e4b02610604b889dcf")
        );
        assert_eq!(normalize_uuid_hex(b"not-a-uuid"), None);

        // DiskPartition & max minors
        assert_eq!(partition_minor(64, 1), Some(65));
        assert_eq!(partition_minor(u32::MAX, 1), None);
        assert_eq!(static_max_minors(block_major::SCSI_A, false, false), Some(15));
        assert_eq!(static_max_minors(block_major::CDROM, false, false), Some(0));
        assert_eq!(static_max_minors(259, false, true), Some(127));

        // VolumeEncryption method selection
        assert_eq!(
            select_volume_encryption_method(35, "default"),
            VolumeEncryptionMethod::DefaultKey
        );
        assert_eq!(
            select_volume_encryption_method(29, "default"),
            VolumeEncryptionMethod::Crypt
        );
        assert_eq!(
            select_volume_encryption_method(35, "dm-crypt"),
            VolumeEncryptionMethod::Failed
        );
        assert_eq!(
            select_volume_encryption_method(29, "dm-crypt"),
            VolumeEncryptionMethod::Crypt
        );
        assert_eq!(
            select_volume_encryption_method(35, "dm-default-key"),
            VolumeEncryptionMethod::DefaultKey
        );
        assert_eq!(
            select_volume_encryption_method(35, "unknown"),
            VolumeEncryptionMethod::Failed
        );
    }
}
