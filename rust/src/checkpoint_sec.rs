// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0
//
// Pure Rust std (zero external crates, zero heap allocation, panic-free FFI)
// overflow-safe helpers for system/vold:
//   - secdiscard.cpp:     FIEMAP extent alignment & safe discard range trimming
//   - EncryptInplace.cpp: 64-bit safe (>4TB) progress & aligned I/O chunking
//   - Checkpoint.cpp:     dm-bow sector-range overlap check & in-place coalescing

#![allow(clippy::missing_safety_doc)]

use std::mem::size_of;
use std::slice;

/// Standard 512-byte sector size used by dm-bow / vold checkpoint logs.
pub const VOLD_SECTOR_SIZE: u64 = 512;

/// Default aligned I/O buffer size used by `InPlaceEncrypter` (32 KiB).
pub const ENCRYPT_IO_BUFFER_SIZE: u64 = 32_768;

// ============================================================================
// 1. secdiscard.cpp — FIEMAP extent alignment & safe discard range trimming
// ============================================================================

/// Aligns a FIEMAP physical byte extent `[phys, phys + len)` inward to
/// `block_size` boundaries for safe `BLKSECDISCARD` / zero-overwrite:
/// - `aligned_start` is rounded **up** to the next multiple of `block_size`
/// - `aligned_end` is rounded **down** to the previous multiple of `block_size`
///
/// Returns `None` if `block_size == 0`, `len == 0`, `phys + len` overflows `u64`,
/// rounding up overflows `u64`, or the trimmed range is empty (`aligned_end <= aligned_start`).
#[inline]
pub fn secdiscard_align_extent(phys: u64, len: u64, block_size: u64) -> Option<(u64, u64)> {
    if block_size == 0 || len == 0 {
        return None;
    }

    let end = phys.checked_add(len)?;

    let rem = phys % block_size;
    let aligned_start = if rem == 0 {
        phys
    } else {
        phys.checked_add(block_size - rem)?
    };

    let aligned_end = end - (end % block_size);
    if aligned_end <= aligned_start {
        return None;
    }

    Some((aligned_start, aligned_end - aligned_start))
}

// ============================================================================
// 2. EncryptInplace.cpp — 64-bit safe progress & aligned I/O chunking (>4TB)
// ============================================================================

/// Overflow-safe round-up of `val` to the next multiple of `align`.
/// Returns `None` if `align == 0` or if rounding up would overflow `u64`.
#[inline]
pub fn encrypt_round_up(val: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return None;
    }
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Computes the aligned I/O buffer size for `InPlaceEncrypter::InitFs`
/// (rounds `target_bytes` up to a multiple of `block_size`).
#[inline]
pub fn encrypt_io_buffer_size(target_bytes: u64, block_size: u64) -> Option<u64> {
    if target_bytes == 0 || block_size == 0 {
        return None;
    }
    encrypt_round_up(target_bytes, block_size)
}

/// Computes the number of contiguous blocks to include in the next aligned I/O
/// chunk starting at `start_block` with `remaining_blocks` left, matching
/// `InPlaceEncrypter::ProcessUsedBlock`'s buffer-alignment flush rule without
/// overflowing 64-bit byte offsets on >4TB devices.
///
/// Returns `0` if `remaining_blocks == 0`, `block_size == 0`, or `io_buf_bytes < block_size`.
#[inline]
pub fn encrypt_next_chunk_blocks(
    start_block: u64,
    remaining_blocks: u64,
    block_size: u64,
    io_buf_bytes: u64,
) -> u64 {
    if remaining_blocks == 0 || block_size == 0 || io_buf_bytes < block_size {
        return 0;
    }
    let max_blocks = io_buf_bytes / block_size;
    if max_blocks == 0 {
        return 0;
    }

    let start_byte = (start_block as u128) * (block_size as u128);
    let buf_u128 = io_buf_bytes as u128;
    let offset_in_buf = start_byte % buf_u128;
    let bytes_to_boundary = buf_u128 - offset_in_buf;
    let blocks_to_boundary = (bytes_to_boundary / (block_size as u128)) as u64;

    let chunk = if blocks_to_boundary == 0 {
        1
    } else {
        blocks_to_boundary.min(max_blocks)
    };
    chunk.min(remaining_blocks)
}

/// Computes integer progress percentage in `[0, 100]` using `u128` intermediate
/// arithmetic so arbitrarily large (>4TB / `u64::MAX`) sector counts never overflow.
///
/// - Returns `0` if `total_sectors == 0`.
/// - Returns `100` if `done_sectors >= total_sectors`.
/// - Otherwise floors `(done_sectors * 100) / total_sectors` into `0..=99`
///   so `100` is never reported before completion.
#[inline]
pub fn encrypt_progress_pct(done_sectors: u64, total_sectors: u64) -> i32 {
    if total_sectors == 0 {
        return 0;
    }
    if done_sectors >= total_sectors {
        return 100;
    }
    let pct = ((done_sectors as u128) * 100u128) / (total_sectors as u128);
    (pct.min(99)) as i32
}

/// Overflow-safe conversion of `(blocks * block_size) / 1_000_000` (decimal MB)
/// for `InPlaceEncrypter::InitFs` logging on >4TB devices.
#[inline]
pub fn encrypt_blocks_to_mb(blocks: u64, block_size: u64) -> u64 {
    let mb = ((blocks as u128) * (block_size as u128)) / 1_000_000u128;
    mb.min(u64::MAX as u128) as u64
}

// ============================================================================
// 3. Checkpoint.cpp — dm-bow sector-range overlap & in-place range coalescing
// ============================================================================

/// Overflow-safe conversion of a `log_entry::size` (bytes) to 512-byte sectors.
/// Safely returns `0` when `size_bytes == 0` (avoiding C++ `le->size - 1` underflow).
#[inline]
pub fn checkpoint_bytes_to_sectors(size_bytes: u32) -> u64 {
    if size_bytes == 0 {
        return 0;
    }
    ((size_bytes as u64) - 1) / VOLD_SECTOR_SIZE + 1
}

/// Returns `true` iff two half-open sector ranges `[a_start, a_start + a_len)`
/// and `[b_start, b_start + b_len)` have at least one sector in common.
///
/// - Empty ranges (`a_len == 0 || b_len == 0`) never overlap.
/// - Adjacent ranges (`a_start + a_len == b_start`) do not overlap.
/// - Uses `u128` endpoints so ranges touching `u64::MAX` never overflow.
#[inline]
pub fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_s = a_start as u128;
    let a_e = a_s + (a_len as u128);
    let b_s = b_start as u128;
    let b_e = b_s + (b_len as u128);
    a_s < b_e && b_s < a_e
}

/// Checks whether `[start, start + len)` overlaps any range in a coalesced,
/// start-sorted pair of slices `(sorted_starts, sorted_lens)` in O(log n) time
/// with zero heap allocation.
#[inline]
pub fn sorted_ranges_overlap(
    sorted_starts: &[u64],
    sorted_lens: &[u64],
    start: u64,
    len: u64,
) -> bool {
    let n = sorted_starts.len().min(sorted_lens.len());
    if n == 0 || len == 0 {
        return false;
    }

    // Find first index where sorted_starts[idx] > start (upper_bound).
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if sorted_starts[mid] <= start {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    // Check predecessor (starts <= start)
    if lo > 0 && ranges_overlap(sorted_starts[lo - 1], sorted_lens[lo - 1], start, len) {
        return true;
    }
    // Check successor (starts > start)
    if lo < n && ranges_overlap(sorted_starts[lo], sorted_lens[lo], start, len) {
        return true;
    }
    false
}

/// Sifts down index `root` in a max-heap of length `heap_len` over paired
/// `(starts, lens)` arrays ordered by `(start, len)`.
#[inline]
fn sift_down_paired(starts: &mut [u64], lens: &mut [u64], mut root: usize, heap_len: usize) {
    loop {
        let left = match root.checked_mul(2).and_then(|v| v.checked_add(1)) {
            Some(l) if l < heap_len => l,
            _ => break,
        };
        let mut largest = root;
        if (starts[left], lens[left]) > (starts[largest], lens[largest]) {
            largest = left;
        }
        let right = left + 1;
        if right < heap_len && (starts[right], lens[right]) > (starts[largest], lens[largest]) {
            largest = right;
        }
        if largest == root {
            break;
        }
        starts.swap(root, largest);
        lens.swap(root, largest);
        root = largest;
    }
}

/// Zero-allocation, O(n log n) worst-case in-place heapsort of paired
/// `(starts, lens)` arrays by `(start, len)` ascending.
fn heapsort_paired(starts: &mut [u64], lens: &mut [u64], n: usize) {
    if n < 2 {
        return;
    }
    let mut i = n / 2;
    while i > 0 {
        i -= 1;
        sift_down_paired(starts, lens, i, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        starts.swap(0, end);
        lens.swap(0, end);
        sift_down_paired(starts, lens, 0, end);
    }
}

/// In-place, zero-allocation sort and merge of adjacent or overlapping
/// `[start, start + len)` sector ranges.
///
/// - Drops empty (`len == 0`) ranges.
/// - Sorts remaining ranges in-place by `(start, len)` ascending.
/// - Merges any overlapping (`next_start < cur_end`) or adjacent
///   (`next_start == cur_end`) ranges, unless the merged length would exceed
///   `u64::MAX` (in which case the ranges are kept separate to avoid truncation).
/// - Returns the new count of coalesced ranges written to `starts[..out]` / `lens[..out]`.
pub fn coalesce_ranges(starts: &mut [u64], lens: &mut [u64]) -> usize {
    let count = starts.len().min(lens.len());
    if count == 0 {
        return 0;
    }

    // 1. Compact out empty ranges (len == 0) in-place.
    let mut n = 0usize;
    for i in 0..count {
        if lens[i] != 0 {
            starts[n] = starts[i];
            lens[n] = lens[i];
            n += 1;
        }
    }
    if n <= 1 {
        return n;
    }

    // 2. In-place O(n log n) heapsort with zero heap allocation.
    heapsort_paired(starts, lens, n);

    // 3. Single-pass in-place coalesce using u128 endpoints.
    let mut write_idx = 0usize;
    let mut cur_start = starts[0];
    let mut cur_end = (cur_start as u128) + (lens[0] as u128);

    for i in 1..n {
        let next_start = starts[i];
        let next_end = (next_start as u128) + (lens[i] as u128);

        if (next_start as u128) <= cur_end {
            let candidate_end = cur_end.max(next_end);
            let candidate_len = candidate_end - (cur_start as u128);
            if candidate_len <= (u64::MAX as u128) {
                cur_end = candidate_end;
                continue;
            }
        }

        // Flush current merged range and start a new one.
        starts[write_idx] = cur_start;
        lens[write_idx] = (cur_end - (cur_start as u128)) as u64;
        write_idx += 1;

        cur_start = next_start;
        cur_end = next_end;
    }

    starts[write_idx] = cur_start;
    lens[write_idx] = (cur_end - (cur_start as u128)) as u64;
    write_idx + 1
}

// ============================================================================
// C FFI Exports (panic-free across FFI boundary)
// ============================================================================

/// Aligns a FIEMAP extent `[phys, phys + len)` inward to `block_size`.
/// Returns `true` and writes `*out_start` / `*out_len` on success, or returns
/// `false` (zeroing non-null outputs) on null pointers, zero `block_size`/`len`,
/// overflow, or empty trimmed extent.
#[no_mangle]
pub extern "C" fn yasvara_vold_secdiscard_align_extent(
    phys: u64,
    len: u64,
    block_size: u64,
    out_start: *mut u64,
    out_len: *mut u64,
) -> bool {
    if out_start.is_null() || out_len.is_null() {
        return false;
    }
    match secdiscard_align_extent(phys, len, block_size) {
        Some((aligned_start, aligned_len)) => {
            // SAFETY: Caller-provided non-null writable pointers; single u64 stores.
            unsafe {
                out_start.write(aligned_start);
                out_len.write(aligned_len);
            }
            true
        }
        None => {
            // SAFETY: Caller-provided non-null writable pointers; single u64 stores.
            unsafe {
                out_start.write(0);
                out_len.write(0);
            }
            false
        }
    }
}

/// Computes overflow-safe encryption progress percentage in `[0, 100]`.
#[no_mangle]
pub extern "C" fn yasvara_vold_encrypt_progress_pct(
    done_sectors: u64,
    total_sectors: u64,
) -> i32 {
    encrypt_progress_pct(done_sectors, total_sectors)
}

/// Returns `true` iff half-open sector ranges `[a_start, a_start + a_len)` and
/// `[b_start, b_start + b_len)` overlap.
#[no_mangle]
pub extern "C" fn yasvara_vold_ranges_overlap(
    a_start: u64,
    a_len: u64,
    b_start: u64,
    b_len: u64,
) -> bool {
    ranges_overlap(a_start, a_len, b_start, b_len)
}

/// Sorts and merges adjacent/overlapping `[starts[i], starts[i] + lens[i])`
/// sector ranges in-place with zero heap allocation.
///
/// Returns `0` if `count == 0`, either pointer is null, `count` exceeds
/// `isize::MAX / sizeof(u64)`, or the `starts` and `lens` buffers alias.
#[no_mangle]
pub extern "C" fn yasvara_vold_coalesce_ranges(
    starts: *mut u64,
    lens: *mut u64,
    count: usize,
) -> usize {
    if count == 0 || starts.is_null() || lens.is_null() {
        return 0;
    }

    let max_elems = (isize::MAX as usize) / size_of::<u64>();
    if count > max_elems {
        return 0;
    }

    // Reject aliased/overlapping buffers to uphold Rust `&mut` slice soundness.
    let byte_len = count * size_of::<u64>();
    let s_addr = starts as usize;
    let l_addr = lens as usize;
    let s_end = s_addr.saturating_add(byte_len);
    let l_end = l_addr.saturating_add(byte_len);
    if s_addr < l_end && l_addr < s_end {
        return 0;
    }

    // SAFETY: Both pointers are non-null, non-aliasing, and `count * size_of::<u64>() <= isize::MAX`.
    let (starts_slice, lens_slice) = unsafe {
        (
            slice::from_raw_parts_mut(starts, count),
            slice::from_raw_parts_mut(lens, count),
        )
    };

    coalesce_ranges(starts_slice, lens_slice)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    // --- secdiscard FIEMAP extent alignment tests ---

    #[test]
    fn test_secdiscard_exact_aligned() {
        assert_eq!(secdiscard_align_extent(0, 4096, 4096), Some((0, 4096)));
        assert_eq!(
            secdiscard_align_extent(8192, 16384, 4096),
            Some((8192, 16384))
        );
    }

    #[test]
    fn test_secdiscard_unaligned_inward_trim() {
        // [100, 8300) with 4096B blocks -> start up to 4096, end down to 8192 => [4096, 4096)
        assert_eq!(secdiscard_align_extent(100, 8200, 4096), Some((4096, 4096)));
        // [511, 2049) with 512B blocks -> [512, 2048) => len 1536
        assert_eq!(secdiscard_align_extent(511, 1538, 512), Some((512, 1536)));
        // Non-power-of-two block size (e.g. 3000B stripe)
        assert_eq!(secdiscard_align_extent(1000, 9000, 3000), Some((3000, 6000)));
    }

    #[test]
    fn test_secdiscard_sub_block_rejected() {
        // Spans no full block: [100, 4100) -> start up 4096, end down 4096 => empty
        assert_eq!(secdiscard_align_extent(100, 4000, 4096), None);
        // Entirely inside one block
        assert_eq!(secdiscard_align_extent(100, 500, 4096), None);
        // Zero length or zero block_size
        assert_eq!(secdiscard_align_extent(4096, 0, 4096), None);
        assert_eq!(secdiscard_align_extent(4096, 4096, 0), None);
    }

    #[test]
    fn test_secdiscard_overflow_rejected() {
        // phys + len overflows u64
        assert_eq!(secdiscard_align_extent(u64::MAX - 100, 200, 4096), None);
        assert_eq!(secdiscard_align_extent(u64::MAX, 1, 512), None);
        // phys + len == u64::MAX, but rounding phys UP overflows u64
        assert_eq!(secdiscard_align_extent(u64::MAX - 10, 10, 4096), None);
        // Large valid >4TB aligned extent near u64::MAX
        let block = 4096u64;
        let top_aligned = (u64::MAX / block) * block;
        let start = top_aligned - 2 * block;
        assert_eq!(
            secdiscard_align_extent(start, 2 * block, block),
            Some((start, 2 * block))
        );
    }

    #[test]
    fn test_secdiscard_ffi_null_and_ok() {
        let mut s = 99u64;
        let mut l = 99u64;
        assert!(!yasvara_vold_secdiscard_align_extent(
            0,
            4096,
            4096,
            ptr::null_mut(),
            &mut l
        ));
        assert!(!yasvara_vold_secdiscard_align_extent(
            0,
            4096,
            4096,
            &mut s,
            ptr::null_mut()
        ));
        assert!(yasvara_vold_secdiscard_align_extent(
            100, 8200, 4096, &mut s, &mut l
        ));
        assert_eq!((s, l), (4096, 4096));

        // Failure zeros outputs
        assert!(!yasvara_vold_secdiscard_align_extent(
            u64::MAX, 4096, 4096, &mut s, &mut l
        ));
        assert_eq!((s, l), (0, 0));
    }

    // --- EncryptInplace progress & chunking tests ---

    #[test]
    fn test_encrypt_progress_rounding_and_bounds() {
        assert_eq!(yasvara_vold_encrypt_progress_pct(0, 0), 0);
        assert_eq!(yasvara_vold_encrypt_progress_pct(10, 0), 0);
        assert_eq!(yasvara_vold_encrypt_progress_pct(0, 100), 0);
        assert_eq!(yasvara_vold_encrypt_progress_pct(1, 100), 1);
        assert_eq!(yasvara_vold_encrypt_progress_pct(99, 100), 99);
        assert_eq!(yasvara_vold_encrypt_progress_pct(100, 100), 100);
        // Done exceeds total -> clamped to 100
        assert_eq!(yasvara_vold_encrypt_progress_pct(150, 100), 100);
        // Almost complete must floor to 99, never prematurely 100
        assert_eq!(yasvara_vold_encrypt_progress_pct(999_999, 1_000_000), 99);
        assert_eq!(yasvara_vold_encrypt_progress_pct(1, 3), 33);
        assert_eq!(yasvara_vold_encrypt_progress_pct(2, 3), 66);
    }

    #[test]
    fn test_encrypt_progress_gt_4tb_and_u64_max() {
        // 16 TiB in 512-byte sectors = 34_359_738_368 sectors (even)
        let total_16tb: u64 = (16u64 << 40) / 512;
        assert_eq!(
            yasvara_vold_encrypt_progress_pct(total_16tb / 2, total_16tb),
            50
        );
        // u64::MAX is odd (2^64 - 1), so u64::MAX / 2 is strictly < 50% (49.999...%)
        assert_eq!(
            yasvara_vold_encrypt_progress_pct(u64::MAX / 2, u64::MAX),
            49
        );
        assert_eq!(
            yasvara_vold_encrypt_progress_pct((u64::MAX / 2) + 1, u64::MAX),
            50
        );
        assert_eq!(
            yasvara_vold_encrypt_progress_pct(u64::MAX - 1, u64::MAX),
            99
        );
        assert_eq!(yasvara_vold_encrypt_progress_pct(u64::MAX, u64::MAX), 100);
    }

    #[test]
    fn test_encrypt_aligned_chunking_and_round_up() {
        assert_eq!(encrypt_round_up(0, 4096), Some(0));
        assert_eq!(encrypt_round_up(1, 4096), Some(4096));
        assert_eq!(encrypt_round_up(32768, 4096), Some(32768));
        assert_eq!(encrypt_round_up(32768, 0), None);
        assert_eq!(encrypt_round_up(u64::MAX, 4096), None);

        assert_eq!(encrypt_io_buffer_size(32768, 4096), Some(32768));
        assert_eq!(encrypt_io_buffer_size(32768, 65536), Some(65536));

        // 4K blocks with 32K IO buffer (8 blocks per buffer).
        // Starting at block 3 -> 5 blocks until next 32K boundary (block 8).
        assert_eq!(encrypt_next_chunk_blocks(3, 100, 4096, 32768), 5);
        // Starting at aligned block 8 -> full 8 blocks.
        assert_eq!(encrypt_next_chunk_blocks(8, 100, 4096, 32768), 8);
        // Capped by remaining_blocks.
        assert_eq!(encrypt_next_chunk_blocks(8, 3, 4096, 32768), 3);
        // >4TB block index (block 2^32 = 16 TiB at 4K block size): no overflow.
        let high_block: u64 = (1u64 << 32) + 5;
        assert_eq!(encrypt_next_chunk_blocks(high_block, 100, 4096, 32768), 3);
        // >4TB decimal MB calculation.
        assert_eq!(encrypt_blocks_to_mb(1u64 << 32, 4096), 17_592_186);
    }

    // --- Checkpoint range overlap & coalescing tests ---

    #[test]
    fn test_ranges_overlap_cases() {
        // Empty ranges never overlap
        assert!(!yasvara_vold_ranges_overlap(10, 0, 10, 5));
        assert!(!yasvara_vold_ranges_overlap(10, 5, 10, 0));
        assert!(!yasvara_vold_ranges_overlap(0, 0, 0, 0));

        // Adjacent ranges do not overlap
        assert!(!yasvara_vold_ranges_overlap(0, 10, 10, 10));
        assert!(!yasvara_vold_ranges_overlap(10, 10, 0, 10));

        // Disjoint
        assert!(!yasvara_vold_ranges_overlap(0, 5, 10, 5));

        // Partial overlap, containment, identical
        assert!(yasvara_vold_ranges_overlap(0, 10, 9, 5));
        assert!(yasvara_vold_ranges_overlap(9, 5, 0, 10));
        assert!(yasvara_vold_ranges_overlap(0, 20, 5, 3));
        assert!(yasvara_vold_ranges_overlap(5, 3, 0, 20));
        assert!(yasvara_vold_ranges_overlap(7, 1, 7, 1));

        // u64::MAX boundary overflow safety
        assert!(!yasvara_vold_ranges_overlap(0, u64::MAX, u64::MAX, 1));
        assert!(yasvara_vold_ranges_overlap(u64::MAX, 1, u64::MAX, 1));
        assert!(yasvara_vold_ranges_overlap(u64::MAX - 5, 10, u64::MAX, 1));
        assert!(yasvara_vold_ranges_overlap(u64::MAX, u64::MAX, u64::MAX, 1));
    }

    #[test]
    fn test_coalesce_empty_and_single() {
        let mut s: [u64; 0] = [];
        let mut l: [u64; 0] = [];
        assert_eq!(coalesce_ranges(&mut s, &mut l), 0);

        let mut s1 = [42u64];
        let mut l1 = [10u64];
        assert_eq!(coalesce_ranges(&mut s1, &mut l1), 1);
        assert_eq!((s1[0], l1[0]), (42, 10));

        // Single empty range dropped
        let mut s_zero = [42u64, 100u64];
        let mut l_zero = [0u64, 0u64];
        assert_eq!(coalesce_ranges(&mut s_zero, &mut l_zero), 0);
    }

    #[test]
    fn test_coalesce_unsorted_overlapping_and_adjacent() {
        // Unsorted mix of overlapping, adjacent, contained, duplicate, and zero-len ranges
        let mut starts = [100, 10, 20, 50, 15, 0, 25, 105, 50];
        let mut lens = [10, 10, 5, 0, 8, 5, 5, 5, 10];
        // Non-empty ranges:
        // [0, 5)
        // [10, 20), [15, 23), [20, 25), [25, 30) -> [10, 30) (len 20)
        // [50, 60) (len 10)
        // [100, 110), [105, 110) -> [100, 110) (len 10)
        let n = yasvara_vold_coalesce_ranges(starts.as_mut_ptr(), lens.as_mut_ptr(), starts.len());
        assert_eq!(n, 4);
        assert_eq!(&starts[..n], &[0, 10, 50, 100]);
        assert_eq!(&lens[..n], &[5, 20, 10, 10]);

        // Verify O(log n) sorted_ranges_overlap against coalesced result
        assert!(sorted_ranges_overlap(&starts[..n], &lens[..n], 29, 1));
        assert!(!sorted_ranges_overlap(&starts[..n], &lens[..n], 30, 20));
        assert!(sorted_ranges_overlap(&starts[..n], &lens[..n], 45, 10));
        assert!(!sorted_ranges_overlap(&starts[..n], &lens[..n], 110, 5));
    }

    #[test]
    fn test_coalesce_u64_max_no_truncation() {
        // [0, u64::MAX) and [u64::MAX, 1) are adjacent, but merged len = 2^64 > u64::MAX.
        // Must NOT truncate to 0; must keep both exact ranges.
        let mut starts = [u64::MAX, 0];
        let mut lens = [1, u64::MAX];
        let n = yasvara_vold_coalesce_ranges(starts.as_mut_ptr(), lens.as_mut_ptr(), 2);
        assert_eq!(n, 2);
        assert_eq!(&starts[..n], &[0, u64::MAX]);
        assert_eq!(&lens[..n], &[u64::MAX, 1]);

        // Adjacent near u64::MAX whose merged length fits in u64:
        let mut s2 = [u64::MAX - 5, u64::MAX - 10];
        let mut l2 = [5, 5];
        let n2 = yasvara_vold_coalesce_ranges(s2.as_mut_ptr(), l2.as_mut_ptr(), 2);
        assert_eq!(n2, 1);
        assert_eq!((s2[0], l2[0]), (u64::MAX - 10, 10));
    }

    #[test]
    fn test_coalesce_ffi_safety_guards() {
        let mut buf = [10u64, 20u64];
        // Null pointers
        assert_eq!(
            yasvara_vold_coalesce_ranges(ptr::null_mut(), buf.as_mut_ptr(), 2),
            0
        );
        assert_eq!(
            yasvara_vold_coalesce_ranges(buf.as_mut_ptr(), ptr::null_mut(), 2),
            0
        );
        // Zero count
        assert_eq!(
            yasvara_vold_coalesce_ranges(buf.as_mut_ptr(), buf.as_mut_ptr(), 0),
            0
        );
        // Aliased buffers rejected safely
        assert_eq!(
            yasvara_vold_coalesce_ranges(buf.as_mut_ptr(), buf.as_mut_ptr(), 2),
            0
        );
        // Oversized count rejected safely
        assert_eq!(
            yasvara_vold_coalesce_ranges(buf.as_mut_ptr(), buf.as_mut_ptr(), usize::MAX),
            0
        );
    }

    #[test]
    fn test_checkpoint_bytes_to_sectors() {
        assert_eq!(checkpoint_bytes_to_sectors(0), 0);
        assert_eq!(checkpoint_bytes_to_sectors(1), 1);
        assert_eq!(checkpoint_bytes_to_sectors(512), 1);
        assert_eq!(checkpoint_bytes_to_sectors(513), 2);
        assert_eq!(checkpoint_bytes_to_sectors(4096), 8);
        assert_eq!(checkpoint_bytes_to_sectors(u32::MAX), 8_388_608);
    }
}
