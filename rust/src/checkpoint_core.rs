// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// Pure Rust std (zero external crates, panic-free FFI) core logic for
// `system/vold/Checkpoint.cpp` targeting Poco F7 (`onyx` / SM8735, Cortex-A720 ARMv9.2):
//   - Checkpoint retry-counter parser, formatter, rollback check, and decrementer
//   - Fstab `fs_mgr_flags` checkpoint mode classifier (none=0, file=1, block=2)
//   - `dm-bow` log sector header validator & IEEE 802.3 CRC32 (with AArch64 HW CRC32)
//   - Safe checkpoint commit / reset / cancel state machine and F2FS remount option builder

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::mem::size_of;
use std::slice;

// ============================================================================
// Constants (matching system/vold/Checkpoint.cpp & Linux dm-bow)
// ============================================================================

/// Standard 512-byte sector size (`kSectorSize` in `Checkpoint.cpp`).
pub const BOW_SECTOR_SIZE: u32 = 512;

/// Upper bound on valid `dm-bow` log sector / block size (64 KiB).
pub const BOW_MAX_SECTOR_SIZE: u32 = 65_536;

/// `dm-bow` active log sector magic: `"BOW\0"` in little-endian (`kMagic`).
pub const BOW_MAGIC: u32 = 0x0057_4f42;

/// `dm-bow` partially restored log sector magic: `"WOB\0"` in little-endian (`kPartialRestoreMagic`).
pub const BOW_PARTIAL_RESTORE_MAGIC: u32 = 0x0042_4f57;

/// `dm-bow` log sector v1.0 header version (kernel `BOW_VERSION = 1`).
pub const BOW_HEADER_VERSION_1: u16 = 1;

/// `dm-bow` log sector v1.0 packed major.minor header version (`0x0100`).
pub const BOW_HEADER_VERSION_1_0: u16 = 0x0100;

/// Packed byte size of `struct log_sector_v1_0` (28 bytes).
pub const BOW_LOG_SECTOR_HEADER_SIZE: u32 = size_of::<BowLogSectorHeader>() as u32;

/// Packed byte size of `struct log_entry` (24 bytes).
pub const BOW_LOG_ENTRY_SIZE: u32 = size_of::<BowLogEntry>() as u32;

/// Checkpoint mode: none.
pub const CHECKPOINT_MODE_NONE: i32 = 0;

/// Checkpoint mode: file-level checkpointing (`checkpoint=fs`, e.g. F2FS).
pub const CHECKPOINT_MODE_FILE: i32 = 1;

/// Checkpoint mode: block-level checkpointing (`checkpoint=block`, e.g. `dm-bow`).
pub const CHECKPOINT_MODE_BLOCK: i32 = 2;

/// Sysfs path suffix under the `dm-bow` device for state transitions.
pub const BOW_SYSFS_STATE_SUFFIX: &str = "/bow/state";

/// Sysfs path suffix under the `dm-bow` device for free-space polling.
pub const BOW_SYSFS_FREE_SUFFIX: &str = "/bow/free";

/// F2FS remount option suffix appended on checkpoint commit.
pub const F2FS_COMMIT_OPTIONS: &str = "discard,checkpoint=enable";

// ============================================================================
// 1. Checkpoint Retry-Counter Parser, Decrementer & Rollback Evaluator
// ============================================================================

/// Parses a checkpoint retry counter from raw `/metadata/vold/checkpoint` bytes.
///
/// Mirrors `Checkpoint.cpp`'s `oldContent.substr(0, oldContent.find_first_of(" "))`
/// followed by `android::base::ParseInt`, while also tolerating trailing ASCII
/// whitespace (`\r`, `\n`, `\t`, `' '`).
///
/// Examples:
/// - `b"3"` -> `Some(3)`
/// - `b"0\n"` -> `Some(0)`
/// - `b"-1 _a"` -> `Some(-1)`
/// - `b"-1 _b\n"` -> `Some(-1)`
/// - `b""` or `b"abc"` or `b"12x"` -> `None`
#[inline]
pub fn parse_retry_count(buf: &[u8]) -> Option<i32> {
    let trimmed = trim_ascii_whitespace(buf);
    if trimmed.is_empty() {
        return None;
    }

    // Extract the first whitespace-delimited token (e.g. "-1" from "-1 _a").
    let token_end = trimmed
        .iter()
        .position(|&b| b.is_ascii_whitespace())
        .unwrap_or(trimmed.len());
    let token = &trimmed[..token_end];
    if token.is_empty() {
        return None;
    }

    parse_ascii_i32(token)
}

/// Parses both the retry counter and optional A/B slot suffix from
/// `/metadata/vold/checkpoint` content (e.g., `"-1 _a"` -> `(-1, Some("_a"))`).
#[inline]
pub fn parse_retry_with_slot(buf: &[u8]) -> Option<(i32, Option<&str>)> {
    let trimmed = trim_ascii_whitespace(buf);
    if trimmed.is_empty() {
        return None;
    }

    let token_end = trimmed
        .iter()
        .position(|&b| b.is_ascii_whitespace())
        .unwrap_or(trimmed.len());
    let count = parse_ascii_i32(&trimmed[..token_end])?;

    let rest = trim_ascii_whitespace(&trimmed[token_end..]);
    if rest.is_empty() {
        Some((count, None))
    } else {
        let suffix = std::str::from_utf8(rest).ok()?;
        Some((count, Some(suffix)))
    }
}

/// Computes the next retry count on boot attempt (`cp_markBootAttempt`).
///
/// - Positive counts decrement by 1 (`3 -> 2`, `1 -> 0`).
/// - `0` remains `0` (rollback threshold reached).
/// - `-1` remains `-1` (slot-based A/B checkpointing).
/// - Any negative value `<= 0` is returned unchanged without underflow.
#[inline]
pub const fn next_retry_count(current: i32) -> i32 {
    if current > 0 {
        current - 1
    } else {
        current
    }
}

/// Computes the retry count written by `abort_metadata_file()` when aborting
/// without retry (`retry > 0` becomes `0`; `<= 0` is left unchanged).
#[inline]
pub const fn abort_retry_count(current: i32) -> i32 {
    if current > 0 {
        0
    } else {
        current
    }
}

/// Formats the initial content for `/metadata/vold/checkpoint` as in `cp_startCheckpoint(retry)`.
///
/// - `retry < -1` -> `None` (invalid)
/// - `retry == -1` -> `Some("-1")` or `Some("-1 <suffix>")` when `slot_suffix` is non-empty
/// - `retry >= 0` -> `Some((retry + 1).to_string())` (checked against `i32::MAX` overflow)
pub fn format_start_checkpoint_content(
    retry: i32,
    slot_suffix: Option<&str>,
) -> Option<String> {
    if retry < -1 {
        return None;
    }
    if retry == -1 {
        if let Some(suffix) = slot_suffix {
            if !suffix.is_empty() {
                return Some(format!("-1 {}", suffix));
            }
        }
        return Some(String::from("-1"));
    }
    let stored = retry.checked_add(1)?;
    Some(stored.to_string())
}

/// Evaluates whether a checkpoint rollback is required (`cp_needsRollback`).
///
/// Returns `true` if:
/// - `/metadata/vold/checkpoint` contains `"0"`, OR
/// - It starts with `"-1 "` and the stored slot suffix matches `current_slot_suffix`.
#[inline]
pub fn needs_rollback(metadata_content: &[u8], current_slot_suffix: Option<&str>) -> bool {
    let trimmed = trim_ascii_whitespace(metadata_content);
    if trimmed == b"0" {
        return true;
    }
    if let Some(rest) = trimmed.strip_prefix(b"-1 ") {
        if let Some(current_suffix) = current_slot_suffix {
            if rest == current_suffix.as_bytes() {
                return true;
            }
        }
    }
    false
}

#[inline]
fn trim_ascii_whitespace(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if first.is_ascii_whitespace() {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = bytes.last() {
        if last.is_ascii_whitespace() {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

/// Zero-allocation, panic-free strict base-10 ASCII `i32` parser.
#[inline]
fn parse_ascii_i32(bytes: &[u8]) -> Option<i32> {
    if bytes.is_empty() {
        return None;
    }

    let (neg, digits) = match bytes[0] {
        b'-' => (true, &bytes[1..]),
        b'+' => (false, &bytes[1..]),
        _ => (false, bytes),
    };

    if digits.is_empty() {
        return None;
    }

    // Accumulate as negative to handle `i32::MIN` (-2147483648) cleanly without overflow.
    let mut acc: i32 = 0;
    for &b in digits {
        if !b.is_ascii_digit() {
            return None;
        }
        let d = (b - b'0') as i32;
        acc = acc.checked_mul(10)?.checked_sub(d)?;
    }

    if neg {
        Some(acc)
    } else {
        acc.checked_neg()
    }
}

// ============================================================================
// 2. Fstab `fs_mgr_flags` Checkpoint Mode Classifier
// ============================================================================

/// Checkpoint mode derived from fstab `fs_mgr_flags`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointMode {
    None = CHECKPOINT_MODE_NONE,
    File = CHECKPOINT_MODE_FILE,
    Block = CHECKPOINT_MODE_BLOCK,
}

impl CheckpointMode {
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    #[inline]
    pub const fn from_i32(val: i32) -> Option<Self> {
        match val {
            CHECKPOINT_MODE_NONE => Some(Self::None),
            CHECKPOINT_MODE_FILE => Some(Self::File),
            CHECKPOINT_MODE_BLOCK => Some(Self::Block),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_supported(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Classifies the checkpoint mode from a comma-separated fstab `fs_mgr_flags` byte slice.
///
/// Recognizes exact option tokens (after trimming ASCII whitespace around commas):
/// - `checkpoint=fs` -> `CheckpointMode::File` (`1`)
/// - `checkpoint=block` -> `CheckpointMode::Block` (`2`)
/// - Anything else (including F2FS mount flags like `checkpoint=enable` / `checkpoint=disable`)
///   is ignored, returning `CheckpointMode::None` (`0`) if no valid mode token is present.
///
/// Zero heap allocations; if multiple valid tokens appear, the last one wins.
#[inline]
pub fn detect_mode_from_opts(opts: &[u8]) -> CheckpointMode {
    let mut mode = CheckpointMode::None;
    for raw_tok in opts.split(|&b| b == b',') {
        let tok = trim_ascii_whitespace(raw_tok);
        if tok == b"checkpoint=fs" {
            mode = CheckpointMode::File;
        } else if tok == b"checkpoint=block" {
            mode = CheckpointMode::Block;
        }
    }
    mode
}

/// Builds the F2FS remount options string used during `cp_commitChanges()`.
#[inline]
pub fn build_f2fs_commit_options(existing_opts: &str) -> String {
    let trimmed = existing_opts.trim();
    if trimmed.is_empty() {
        String::from(F2FS_COMMIT_OPTIONS)
    } else {
        format!("{},{}", trimmed, F2FS_COMMIT_OPTIONS)
    }
}

// ============================================================================
// 3. `dm-bow` Log Sector Header, Entry Validation & Hardware-Accelerated CRC32
// ============================================================================

/// On-disk `dm-bow` log entry (`struct log_entry` in `Checkpoint.cpp`).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BowLogEntry {
    /// Original sector offset (in 512-byte sectors).
    pub source: u64,
    /// Backup sector offset (in 512-byte sectors).
    pub dest: u64,
    /// Byte length of the relocated region.
    pub size: u32,
    /// CRC32 checksum seeded with `source / (block_size / 512)`.
    pub checksum: u32,
}

/// On-disk `dm-bow` v1.0 log sector header (`struct log_sector_v1_0` in `Checkpoint.cpp`).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BowLogSectorHeader {
    pub magic: u32,
    pub header_version: u16,
    pub header_size: u16,
    pub block_size: u32,
    pub count: u32,
    pub sequence: u32,
    pub sector0: u64,
}

/// Validates a `dm-bow` log sector header's core invariants:
/// - `magic` is `BOW_MAGIC` (`0x00574f42`) or `BOW_PARTIAL_RESTORE_MAGIC` (`0x00424f57`)
/// - `header_version` is `1` (`BOW_HEADER_VERSION_1`) or `0x0100` (`BOW_HEADER_VERSION_1_0`)
/// - `sector_size` is a power of two in `[512, 65536]`
/// - `count` is in `[1, (sector_size - 28) / 24]`
#[inline]
pub const fn validate_bow_header(
    magic: u32,
    header_version: u16,
    sector_size: u32,
    count: u32,
) -> bool {
    if magic != BOW_MAGIC && magic != BOW_PARTIAL_RESTORE_MAGIC {
        return false;
    }
    if header_version != BOW_HEADER_VERSION_1 && header_version != BOW_HEADER_VERSION_1_0 {
        return false;
    }
    if sector_size < BOW_SECTOR_SIZE
        || sector_size > BOW_MAX_SECTOR_SIZE
        || !sector_size.is_power_of_two()
    {
        return false;
    }
    if sector_size < BOW_LOG_SECTOR_HEADER_SIZE {
        return false;
    }
    let max_entries = (sector_size - BOW_LOG_SECTOR_HEADER_SIZE) / BOW_LOG_ENTRY_SIZE;
    count >= 1 && count <= max_entries
}

/// Full structural validation of a `BowLogSectorHeader` against expected sequence,
/// block size, and validation phase (`Checkpoint.cpp` lines 802–822).
#[inline]
pub fn validate_bow_sector_struct(
    hdr: &BowLogSectorHeader,
    expected_block_size: u32,
    expected_sequence: u32,
    validating: bool,
) -> bool {
    let magic = { hdr.magic };
    let header_version = { hdr.header_version };
    let header_size = { hdr.header_size } as u32;
    let block_size = { hdr.block_size };
    let count = { hdr.count };
    let sequence = { hdr.sequence };

    // During the initial validation pass, partial restore magic is not allowed
    // unless recovery started from a partial-restore header (validating == false).
    if magic != BOW_MAGIC && (magic != BOW_PARTIAL_RESTORE_MAGIC || validating) {
        return false;
    }
    if header_version != BOW_HEADER_VERSION_1 && header_version != BOW_HEADER_VERSION_1_0 {
        return false;
    }
    if block_size != expected_block_size
        || block_size < BOW_SECTOR_SIZE
        || block_size > BOW_MAX_SECTOR_SIZE
        || !block_size.is_power_of_two()
    {
        return false;
    }
    if sequence != expected_sequence {
        return false;
    }
    if header_size < BOW_LOG_SECTOR_HEADER_SIZE || header_size > block_size {
        return false;
    }
    let max_entries = (block_size - header_size) / BOW_LOG_ENTRY_SIZE;
    count >= 1 && count <= max_entries
}

/// Validates a `BowLogEntry`'s byte size against `block_size` without integer overflow
/// (`Checkpoint.cpp` line 831).
#[inline]
pub const fn validate_bow_entry_size(entry_size: u32, block_size: u32) -> bool {
    if block_size < BOW_SECTOR_SIZE || !block_size.is_power_of_two() {
        return false;
    }
    if entry_size < block_size {
        return false;
    }
    if block_size > u32::MAX - entry_size {
        return false;
    }
    entry_size % block_size == 0
}

/// Compile-time IEEE 802.3 CRC32 lookup table (polynomial `0xEDB88320`),
/// bit-exact with `Checkpoint.cpp`'s `crc32()` table.
const BOW_CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Updates a running `dm-bow` CRC32 accumulator (IEEE 802.3 reflected polynomial
/// `0xEDB88320`, without pre/post bitwise inversion) matching `Checkpoint.cpp::crc32`.
///
/// Uses AArch64 ARMv8 hardware `crc32x`/`crc32b` instructions on Cortex-A720 when
/// compiled with `+crc`, with a portable table-driven fallback for host tests.
#[inline]
pub fn bow_crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        use std::arch::aarch64::{__crc32b, __crc32d};
        let mut chunks = data.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            // SAFETY: target_feature = "crc" is enabled at compile time on Cortex-A720.
            crc = unsafe { __crc32d(crc, word) };
        }
        for &b in chunks.remainder() {
            crc = unsafe { __crc32b(crc, b) };
        }
        return crc;
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
    {
        for &b in data {
            crc ^= b as u32;
            crc = BOW_CRC32_TABLE[(crc & 0xff) as usize] ^ (crc >> 8);
        }
        crc
    }
}

/// Computes the `dm-bow` log entry checksum for `data` given `source` sector and `block_size`,
/// matching `Checkpoint.cpp` lines 841–845.
///
/// Returns `None` if `block_size` is invalid or `data.len()` is not a positive multiple of `block_size`.
#[inline]
pub fn compute_bow_entry_checksum(source_sector: u64, block_size: u32, data: &[u8]) -> Option<u32> {
    if block_size < BOW_SECTOR_SIZE || !block_size.is_power_of_two() {
        return None;
    }
    let bs = block_size as usize;
    if data.is_empty() || data.len() % bs != 0 {
        return None;
    }
    let sectors_per_block = (block_size / BOW_SECTOR_SIZE) as u64;
    let mut checksum = (source_sector / sectors_per_block) as u32;
    for block in data.chunks_exact(bs) {
        checksum = bow_crc32_update(checksum, block);
    }
    Some(checksum)
}

/// Verifies a `dm-bow` log entry checksum (`expected_checksum == 0` disables verification,
/// matching `if (le->checksum && checksum != le->checksum)` in `Checkpoint.cpp`).
#[inline]
pub fn verify_bow_entry_checksum(
    source_sector: u64,
    block_size: u32,
    data: &[u8],
    expected_checksum: u32,
) -> bool {
    let Some(computed) = compute_bow_entry_checksum(source_sector, block_size, data) else {
        return false;
    };
    expected_checksum == 0 || computed == expected_checksum
}

// ============================================================================
// 4. Safe Checkpoint Commit & `dm-bow` State Transitions
// ============================================================================

/// `dm-bow` kernel sysfs state (`/bow/state`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BowSysfsState {
    /// Initial / inactive (`"0"`).
    Init = 0,
    /// Checkpointing active after `FITRIM` (`"1"`).
    Checkpointing = 1,
    /// Checkpoint committed (`"2"`).
    Committed = 2,
}

impl BowSysfsState {
    #[inline]
    pub const fn as_sysfs_str(self) -> &'static str {
        match self {
            Self::Init => "0",
            Self::Checkpointing => "1",
            Self::Committed => "2",
        }
    }

    /// Enforces monotonic forward-only `dm-bow` sysfs state transitions.
    #[inline]
    pub const fn can_transition_to(self, next: Self) -> bool {
        match (self, next) {
            (Self::Init, Self::Checkpointing) => true,
            (Self::Init, Self::Committed) => true,
            (Self::Checkpointing, Self::Committed) => true,
            _ => false,
        }
    }
}

/// Lifecycle state of `vold`'s checkpoint subsystem.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointPhase {
    /// `needsCheckpoint` / `prepareCheckpoint` has not been called yet.
    Uninitialized = 0,
    /// Boot evaluated: no checkpoint is needed.
    NotNeeded = 1,
    /// Boot evaluated: checkpoint is active and uncommitted.
    Active = 2,
    /// Checkpoint has been committed (`vold.checkpoint_committed = 1`).
    Committed = 3,
    /// Checkpoint was cancelled or aborted.
    Cancelled = 4,
}

/// Decision returned when evaluating `cp_commitChanges()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitDecision {
    /// `persist.vold.dont_commit_checkpoint == 1`: skip commit, return OK.
    SkippedByProperty,
    /// `needsCheckpoint` was never called: return `EINVAL`.
    ErrorNotInitialized,
    /// Checkpoint is not active: no-op, return OK.
    NoOpNotActive,
    /// Proceed with F2FS remount / `dm-bow` commit, then mark committed.
    Proceed,
}

/// Safe state machine mirroring `isCheckpointing`, `isBow`, and `needsCheckpointWasCalled`
/// in `Checkpoint.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointStateMachine {
    phase: CheckpointPhase,
    is_bow: bool,
}

impl Default for CheckpointStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointStateMachine {
    #[inline]
    pub const fn new() -> Self {
        Self {
            phase: CheckpointPhase::Uninitialized,
            is_bow: true,
        }
    }

    #[inline]
    pub const fn phase(&self) -> CheckpointPhase {
        self.phase
    }

    #[inline]
    pub const fn is_bow(&self) -> bool {
        self.is_bow
    }

    #[inline]
    pub const fn is_checkpointing(&self) -> bool {
        matches!(self.phase, CheckpointPhase::Active)
    }

    #[inline]
    pub const fn needs_checkpoint_was_called(&self) -> bool {
        !matches!(self.phase, CheckpointPhase::Uninitialized)
    }

    /// Mirrors `NeedsCheckpoint()` in `Checkpoint.cpp`.
    /// Idempotent after the first call during boot.
    pub fn evaluate_needs_checkpoint(
        &mut self,
        slot_marked_successful: Option<bool>,
        metadata_content: Option<&[u8]>,
    ) -> bool {
        if self.needs_checkpoint_was_called() {
            return self.is_checkpointing();
        }

        if slot_marked_successful == Some(false) {
            self.phase = CheckpointPhase::Active;
            return true;
        }

        if let Some(content) = metadata_content {
            if trim_ascii_whitespace(content) != b"0" {
                self.phase = CheckpointPhase::Active;
                return true;
            }
        }

        self.phase = CheckpointPhase::NotNeeded;
        false
    }

    /// Evaluates whether `cp_commitChanges()` should proceed, no-op, or fail.
    #[inline]
    pub const fn begin_commit(&self, dont_commit_prop: bool) -> CommitDecision {
        if dont_commit_prop {
            return CommitDecision::SkippedByProperty;
        }
        if !self.needs_checkpoint_was_called() {
            return CommitDecision::ErrorNotInitialized;
        }
        if !self.is_checkpointing() {
            return CommitDecision::NoOpNotActive;
        }
        CommitDecision::Proceed
    }

    /// Completes the commit transition (`Active -> Committed`).
    /// Returns `true` if the transition was valid and applied.
    #[inline]
    pub fn finish_commit(&mut self) -> bool {
        if matches!(self.phase, CheckpointPhase::Active) {
            self.phase = CheckpointPhase::Committed;
            true
        } else {
            false
        }
    }

    /// Records a `dm-bow` prepare failure (e.g. `open`/`FITRIM`/`setBowState` failed).
    #[inline]
    pub fn disable_bow(&mut self) {
        self.is_bow = false;
    }

    /// Mirrors `cp_resetCheckpoint()`: fails (`false`) if currently checkpointing.
    #[inline]
    pub fn reset(&mut self) -> bool {
        if self.is_checkpointing() {
            return false;
        }
        self.phase = CheckpointPhase::Uninitialized;
        self.is_bow = true;
        true
    }

    /// Mirrors `cp_cancelCheckpoint()`.
    #[inline]
    pub fn cancel(&mut self) {
        self.phase = CheckpointPhase::Cancelled;
        self.is_bow = false;
    }

    /// Mirrors `cp_registerCheckpointListener()`:
    /// returns `false` if checkpointing is already known to be unneeded/finished.
    #[inline]
    pub const fn should_register_listener(&self) -> bool {
        !(self.needs_checkpoint_was_called() && !self.is_checkpointing())
    }
}

// ============================================================================
// 5. C FFI Exports (Never Panic Across FFI)
// ============================================================================

/// Parses a checkpoint retry counter from `buf[..len]` into `*out_count`.
///
/// Returns `true` on success, `false` if any pointer is null, `len == 0`,
/// or the buffer does not start with a valid base-10 signed 32-bit integer.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_cp_parse_retry_count(
    buf: *const u8,
    len: usize,
    out_count: *mut i32,
) -> bool {
    if buf.is_null() || len == 0 || out_count.is_null() {
        return false;
    }
    let bytes = slice::from_raw_parts(buf, len);
    match parse_retry_count(bytes) {
        Some(val) => {
            *out_count = val;
            true
        }
        None => false,
    }
}

/// Decrements a positive checkpoint retry counter by 1; leaves `0` and negative
/// values (including `-1`) unchanged without overflow.
#[no_mangle]
pub extern "C" fn yasvara_vold_cp_next_retry_count(current: i32) -> i32 {
    next_retry_count(current)
}

/// Detects the fstab `fs_mgr_flags` checkpoint mode from `opts[..len]`.
///
/// Returns:
/// - `0`: none (or null/empty input)
/// - `1`: `checkpoint=fs` (file-level)
/// - `2`: `checkpoint=block` (block-level / `dm-bow`)
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_cp_detect_mode_from_opts(
    opts: *const u8,
    len: usize,
) -> i32 {
    if opts.is_null() || len == 0 {
        return CHECKPOINT_MODE_NONE;
    }
    let bytes = slice::from_raw_parts(opts, len);
    detect_mode_from_opts(bytes).as_i32()
}

/// Validates a `dm-bow` log sector header's magic, version, sector/block size,
/// and entry count bounds.
#[no_mangle]
pub extern "C" fn yasvara_vold_cp_validate_bow_header(
    magic: u32,
    header_version: u16,
    sector_size: u32,
    count: u32,
) -> bool {
    validate_bow_header(magic, header_version, sector_size, count)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn test_struct_sizes_match_cpp() {
        assert_eq!(size_of::<BowLogSectorHeader>(), 28);
        assert_eq!(size_of::<BowLogEntry>(), 24);
        assert_eq!(BOW_LOG_SECTOR_HEADER_SIZE, 28);
        assert_eq!(BOW_LOG_ENTRY_SIZE, 24);
    }

    #[test]
    fn test_parse_retry_count_valid_cases() {
        assert_eq!(parse_retry_count(b"0"), Some(0));
        assert_eq!(parse_retry_count(b"3"), Some(3));
        assert_eq!(parse_retry_count(b"42\n"), Some(42));
        assert_eq!(parse_retry_count(b"  7 \r\n"), Some(7));
        assert_eq!(parse_retry_count(b"-1"), Some(-1));
        assert_eq!(parse_retry_count(b"-1 _a"), Some(-1));
        assert_eq!(parse_retry_count(b"-1 _b\n"), Some(-1));
        assert_eq!(parse_retry_count(b"+5"), Some(5));
        assert_eq!(parse_retry_count(b"2147483647"), Some(i32::MAX));
        assert_eq!(parse_retry_count(b"-2147483648"), Some(i32::MIN));
    }

    #[test]
    fn test_parse_retry_count_invalid_cases() {
        assert_eq!(parse_retry_count(b""), None);
        assert_eq!(parse_retry_count(b"   \t\n"), None);
        assert_eq!(parse_retry_count(b"-"), None);
        assert_eq!(parse_retry_count(b"+"), None);
        assert_eq!(parse_retry_count(b"abc"), None);
        assert_eq!(parse_retry_count(b"12abc"), None);
        assert_eq!(parse_retry_count(b"2147483648"), None); // i32::MAX + 1
        assert_eq!(parse_retry_count(b"-2147483649"), None); // i32::MIN - 1
        assert_eq!(parse_retry_count(b"99999999999999999"), None);
    }

    #[test]
    fn test_parse_retry_with_slot_and_rollback() {
        assert_eq!(parse_retry_with_slot(b"-1 _a\n"), Some((-1, Some("_a"))));
        assert_eq!(parse_retry_with_slot(b"2"), Some((2, None)));

        assert!(needs_rollback(b"0", Some("_a")));
        assert!(needs_rollback(b"0\n", None));
        assert!(needs_rollback(b"-1 _a", Some("_a")));
        assert!(!needs_rollback(b"-1 _a", Some("_b")));
        assert!(!needs_rollback(b"-1 _a", None));
        assert!(!needs_rollback(b"1", Some("_a")));
        assert!(!needs_rollback(b"-1", Some("_a")));
    }

    #[test]
    fn test_next_retry_count_and_abort() {
        assert_eq!(next_retry_count(3), 2);
        assert_eq!(next_retry_count(1), 0);
        assert_eq!(next_retry_count(0), 0);
        assert_eq!(next_retry_count(-1), -1);
        assert_eq!(next_retry_count(i32::MIN), i32::MIN);

        assert_eq!(abort_retry_count(3), 0);
        assert_eq!(abort_retry_count(0), 0);
        assert_eq!(abort_retry_count(-1), -1);
    }

    #[test]
    fn test_format_start_checkpoint_content() {
        assert_eq!(format_start_checkpoint_content(-2, None), None);
        assert_eq!(format_start_checkpoint_content(-1, None), Some("-1".into()));
        assert_eq!(
            format_start_checkpoint_content(-1, Some("")),
            Some("-1".into())
        );
        assert_eq!(
            format_start_checkpoint_content(-1, Some("_b")),
            Some("-1 _b".into())
        );
        assert_eq!(format_start_checkpoint_content(0, None), Some("1".into()));
        assert_eq!(format_start_checkpoint_content(2, None), Some("3".into()));
        assert_eq!(format_start_checkpoint_content(i32::MAX, None), None);
    }

    #[test]
    fn test_detect_mode_from_opts() {
        assert_eq!(
            detect_mode_from_opts(b"wait,quota,reservedsize=128M,checkpoint=fs,fileencryption=aes-256-xts"),
            CheckpointMode::File
        );
        assert_eq!(
            detect_mode_from_opts(b"wait,checkpoint=block,latemount"),
            CheckpointMode::Block
        );
        assert_eq!(
            detect_mode_from_opts(b"wait, check , checkpoint=fs "),
            CheckpointMode::File
        );
        assert_eq!(
            detect_mode_from_opts(b"wait,checkpoint=enable,checkpoint=disable,discard"),
            CheckpointMode::None
        );
        assert_eq!(
            detect_mode_from_opts(b"wait,mycheckpoint=fs,checkpoint=fs2,checkpoint=blk"),
            CheckpointMode::None
        );
        assert_eq!(detect_mode_from_opts(b""), CheckpointMode::None);
        // Last valid option wins if repeated.
        assert_eq!(
            detect_mode_from_opts(b"checkpoint=fs,checkpoint=block"),
            CheckpointMode::Block
        );
    }

    #[test]
    fn test_build_f2fs_commit_options() {
        assert_eq!(
            build_f2fs_commit_options("rw,seclabel,noatime"),
            "rw,seclabel,noatime,discard,checkpoint=enable"
        );
        assert_eq!(build_f2fs_commit_options(""), "discard,checkpoint=enable");
    }

    #[test]
    fn test_validate_bow_header() {
        // Valid 4 KiB sector: max entries = (4096 - 28) / 24 = 169
        assert!(validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1, 4096, 1));
        assert!(validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1_0, 4096, 169));
        assert!(validate_bow_header(
            BOW_PARTIAL_RESTORE_MAGIC,
            BOW_HEADER_VERSION_1,
            512,
            20
        ));

        // Exceeding max entries
        assert!(!validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1, 4096, 170));
        assert!(!validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1, 512, 21));
        // Zero count
        assert!(!validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1, 4096, 0));
        // Bad magic
        assert!(!validate_bow_header(0xdead_beef, BOW_HEADER_VERSION_1, 4096, 1));
        // Bad version
        assert!(!validate_bow_header(BOW_MAGIC, 0, 4096, 1));
        assert!(!validate_bow_header(BOW_MAGIC, 2, 4096, 1));
        // Bad sector size (not power of 2, too small, too large)
        assert!(!validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1, 0, 1));
        assert!(!validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1, 256, 1));
        assert!(!validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1, 3000, 1));
        assert!(!validate_bow_header(BOW_MAGIC, BOW_HEADER_VERSION_1, 131_072, 1));
    }

    #[test]
    fn test_validate_bow_sector_struct_and_entry_size() {
        let hdr = BowLogSectorHeader {
            magic: BOW_MAGIC,
            header_version: BOW_HEADER_VERSION_1,
            header_size: BOW_LOG_SECTOR_HEADER_SIZE as u16,
            block_size: 4096,
            count: 10,
            sequence: 3,
            sector0: 8192,
        };
        assert!(validate_bow_sector_struct(&hdr, 4096, 3, true));
        assert!(!validate_bow_sector_struct(&hdr, 4096, 2, true));
        assert!(!validate_bow_sector_struct(&hdr, 512, 3, true));

        let partial = BowLogSectorHeader {
            magic: BOW_PARTIAL_RESTORE_MAGIC,
            ..hdr
        };
        // Partial restore magic rejected during validation pass, accepted during restore pass.
        assert!(!validate_bow_sector_struct(&partial, 4096, 3, true));
        assert!(validate_bow_sector_struct(&partial, 4096, 3, false));

        assert!(validate_bow_entry_size(4096, 4096));
        assert!(validate_bow_entry_size(8192, 4096));
        assert!(!validate_bow_entry_size(2048, 4096));
        assert!(!validate_bow_entry_size(5000, 4096));
        assert!(!validate_bow_entry_size(u32::MAX, 4096));
    }

    #[test]
    fn test_bow_crc32_matches_cpp_table_and_entry_checksum() {
        // Spot-check table entries against Checkpoint.cpp lines 566-615.
        assert_eq!(BOW_CRC32_TABLE[0], 0x0000_0000);
        assert_eq!(BOW_CRC32_TABLE[1], 0x7707_3096);
        assert_eq!(BOW_CRC32_TABLE[128], 0xedb8_8320);
        assert_eq!(BOW_CRC32_TABLE[255], 0x2d02_ef8d);

        // Standard IEEE CRC32 of "123456789" with pre/post ~0 inversion is 0xCBF43926.
        let std_crc = !bow_crc32_update(!0u32, b"123456789");
        assert_eq!(std_crc, 0xcbf4_3926);

        // Verify dm-bow entry checksum calculation (2 blocks of 4096 bytes).
        let mut payload = vec![0x5Au8; 8192];
        payload[0] = 0x11;
        payload[4096] = 0x22;
        let expected = compute_bow_entry_checksum(64, 4096, &payload).unwrap();
        assert!(verify_bow_entry_checksum(64, 4096, &payload, expected));
        // Zero expected checksum disables verification (matching Checkpoint.cpp).
        assert!(verify_bow_entry_checksum(64, 4096, &payload, 0));
        // Corrupted payload fails verification.
        payload[100] ^= 0xff;
        assert!(!verify_bow_entry_checksum(64, 4096, &payload, expected));
    }

    #[test]
    fn test_checkpoint_state_machine_transitions() {
        let mut sm = CheckpointStateMachine::new();
        assert_eq!(sm.phase(), CheckpointPhase::Uninitialized);
        assert_eq!(sm.begin_commit(false), CommitDecision::ErrorNotInitialized);
        assert_eq!(sm.begin_commit(true), CommitDecision::SkippedByProperty);
        assert!(sm.should_register_listener());
        assert!(sm.reset());

        // Evaluate with active retry file -> Active.
        assert!(sm.evaluate_needs_checkpoint(Some(true), Some(b"2")));
        assert_eq!(sm.phase(), CheckpointPhase::Active);
        assert!(sm.should_register_listener());
        // Cannot reset while active.
        assert!(!sm.reset());
        // Commit proceeds cleanly.
        assert_eq!(sm.begin_commit(false), CommitDecision::Proceed);
        assert!(sm.finish_commit());
        assert_eq!(sm.phase(), CheckpointPhase::Committed);
        assert!(!sm.should_register_listener());
        assert_eq!(sm.begin_commit(false), CommitDecision::NoOpNotActive);
        // Reset allowed after commit.
        assert!(sm.reset());
        assert_eq!(sm.phase(), CheckpointPhase::Uninitialized);

        // Evaluate with unbooted A/B slot -> Active, then cancel.
        assert!(sm.evaluate_needs_checkpoint(Some(false), None));
        sm.cancel();
        assert_eq!(sm.phase(), CheckpointPhase::Cancelled);
        assert!(!sm.is_bow());
        assert!(!sm.should_register_listener());

        // Bow sysfs monotonic transitions.
        assert!(BowSysfsState::Init.can_transition_to(BowSysfsState::Checkpointing));
        assert!(BowSysfsState::Checkpointing.can_transition_to(BowSysfsState::Committed));
        assert!(!BowSysfsState::Committed.can_transition_to(BowSysfsState::Checkpointing));
        assert_eq!(BowSysfsState::Checkpointing.as_sysfs_str(), "1");
        assert_eq!(BowSysfsState::Committed.as_sysfs_str(), "2");
    }

    #[test]
    fn test_ffi_exports_and_null_safety() {
        unsafe {
            // yasvara_vold_cp_parse_retry_count
            let mut out: i32 = 999;
            assert!(!yasvara_vold_cp_parse_retry_count(ptr::null(), 5, &mut out));
            assert!(!yasvara_vold_cp_parse_retry_count(b"3".as_ptr(), 0, &mut out));
            assert!(!yasvara_vold_cp_parse_retry_count(b"3".as_ptr(), 1, ptr::null_mut()));
            assert_eq!(out, 999);

            let s = b"-1 _a\n";
            assert!(yasvara_vold_cp_parse_retry_count(s.as_ptr(), s.len(), &mut out));
            assert_eq!(out, -1);

            let bad = b"notanint";
            assert!(!yasvara_vold_cp_parse_retry_count(bad.as_ptr(), bad.len(), &mut out));
            assert_eq!(out, -1); // untouched on failure

            // yasvara_vold_cp_next_retry_count
            assert_eq!(yasvara_vold_cp_next_retry_count(3), 2);
            assert_eq!(yasvara_vold_cp_next_retry_count(1), 0);
            assert_eq!(yasvara_vold_cp_next_retry_count(0), 0);
            assert_eq!(yasvara_vold_cp_next_retry_count(-1), -1);

            // yasvara_vold_cp_detect_mode_from_opts
            assert_eq!(yasvara_vold_cp_detect_mode_from_opts(ptr::null(), 10), 0);
            assert_eq!(yasvara_vold_cp_detect_mode_from_opts(b"checkpoint=fs".as_ptr(), 0), 0);
            let fs_opts = b"wait,quota,checkpoint=fs,latemount";
            assert_eq!(yasvara_vold_cp_detect_mode_from_opts(fs_opts.as_ptr(), fs_opts.len()), 1);
            let blk_opts = b"wait,checkpoint=block";
            assert_eq!(yasvara_vold_cp_detect_mode_from_opts(blk_opts.as_ptr(), blk_opts.len()), 2);

            // yasvara_vold_cp_validate_bow_header
            assert!(yasvara_vold_cp_validate_bow_header(BOW_MAGIC, 1, 4096, 16));
            assert!(yasvara_vold_cp_validate_bow_header(BOW_PARTIAL_RESTORE_MAGIC, 0x0100, 512, 20));
            assert!(!yasvara_vold_cp_validate_bow_header(BOW_MAGIC, 1, 512, 21));
            assert!(!yasvara_vold_cp_validate_bow_header(0, 1, 4096, 1));
        }
    }
}
