#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

//! Yasvara OS 17 — `vold` storage benchmark acceleration module.
//!
//! Provides handwritten AArch64 NEON 64-byte unrolled deterministic pattern
//! generation (`vst1q_u8` x4) and verification (`vceqq_u8` + `vminvq_u8`)
//! with a bit-identical portable scalar fallback, plus nanosecond timing
//! and overflow-safe fixed-point throughput/IOPS statistics.

use std::time::Instant;

/// Odd step added per 16-byte block (coprime to 256 -> 4 KiB full period per lane).
const PATTERN_BLOCK_STEP: u8 = 0x1D;

/// SplitMix64 mixing function for deriving high-entropy 16-byte lane seeds.
#[inline(always)]
const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Derive the 16-byte base pattern block from a 64-bit seed.
#[inline(always)]
const fn derive_base_block(seed: u64) -> [u8; 16] {
    let lo = mix64(seed).to_le_bytes();
    let hi = mix64(seed ^ 0xA076_1D64_78BD_642F).to_le_bytes();
    [
        lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
        hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
    ]
}

/// Compute the deterministic byte value at `offset` given the 16-byte `base` block.
#[inline(always)]
const fn pattern_byte(base: &[u8; 16], offset: usize) -> u8 {
    let block_delta = ((offset >> 4) as u8).wrapping_mul(PATTERN_BLOCK_STEP);
    base[offset & 15].wrapping_add(block_delta)
}

/// Portable scalar deterministic pattern fill.
#[inline]
unsafe fn fill_pattern_scalar(ptr: *mut u8, len: usize, base: &[u8; 16]) {
    let mut offset = 0usize;
    let mut block_delta = 0u8;

    let chunks16 = len & !15usize;
    while offset < chunks16 {
        let mut i = 0usize;
        while i < 16 {
            *ptr.add(offset + i) = base[i].wrapping_add(block_delta);
            i += 1;
        }
        block_delta = block_delta.wrapping_add(PATTERN_BLOCK_STEP);
        offset += 16;
    }

    while offset < len {
        *ptr.add(offset) = pattern_byte(base, offset);
        offset += 1;
    }
}

/// Portable scalar deterministic pattern verification.
#[inline]
unsafe fn verify_pattern_scalar(ptr: *const u8, len: usize, base: &[u8; 16]) -> bool {
    let mut offset = 0usize;
    let mut block_delta = 0u8;

    let chunks16 = len & !15usize;
    while offset < chunks16 {
        let mut i = 0usize;
        while i < 16 {
            if *ptr.add(offset + i) != base[i].wrapping_add(block_delta) {
                return false;
            }
            i += 1;
        }
        block_delta = block_delta.wrapping_add(PATTERN_BLOCK_STEP);
        offset += 16;
    }

    while offset < len {
        if *ptr.add(offset) != pattern_byte(base, offset) {
            return false;
        }
        offset += 1;
    }

    true
}

/// Handwritten AArch64 NEON 64-byte unrolled pattern fill (`vst1q_u8` x4).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fill_pattern_neon(ptr: *mut u8, len: usize, base: &[u8; 16]) {
    use core::arch::aarch64::{vaddq_u8, vdupq_n_u8, vld1q_u8, vst1q_u8};

    let step1 = vdupq_n_u8(PATTERN_BLOCK_STEP);
    let step4 = vdupq_n_u8(PATTERN_BLOCK_STEP.wrapping_mul(4));

    let mut v0 = vld1q_u8(base.as_ptr());
    let mut v1 = vaddq_u8(v0, step1);
    let mut v2 = vaddq_u8(v1, step1);
    let mut v3 = vaddq_u8(v2, step1);

    let mut offset = 0usize;
    let chunks64 = len & !63usize;
    while offset < chunks64 {
        vst1q_u8(ptr.add(offset), v0);
        vst1q_u8(ptr.add(offset + 16), v1);
        vst1q_u8(ptr.add(offset + 32), v2);
        vst1q_u8(ptr.add(offset + 48), v3);

        v0 = vaddq_u8(v0, step4);
        v1 = vaddq_u8(v1, step4);
        v2 = vaddq_u8(v2, step4);
        v3 = vaddq_u8(v3, step4);
        offset += 64;
    }

    let chunks16 = len & !15usize;
    while offset < chunks16 {
        vst1q_u8(ptr.add(offset), v0);
        v0 = vaddq_u8(v0, step1);
        offset += 16;
    }

    while offset < len {
        *ptr.add(offset) = pattern_byte(base, offset);
        offset += 1;
    }
}

/// Handwritten AArch64 NEON 64-byte unrolled pattern verification (`vceqq_u8` + `vminvq_u8`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn verify_pattern_neon(ptr: *const u8, len: usize, base: &[u8; 16]) -> bool {
    use core::arch::aarch64::{vaddq_u8, vandq_u8, vceqq_u8, vdupq_n_u8, vld1q_u8, vminvq_u8};

    let step1 = vdupq_n_u8(PATTERN_BLOCK_STEP);
    let step4 = vdupq_n_u8(PATTERN_BLOCK_STEP.wrapping_mul(4));

    let mut v0 = vld1q_u8(base.as_ptr());
    let mut v1 = vaddq_u8(v0, step1);
    let mut v2 = vaddq_u8(v1, step1);
    let mut v3 = vaddq_u8(v2, step1);

    let mut offset = 0usize;
    let chunks64 = len & !63usize;
    while offset < chunks64 {
        let d0 = vld1q_u8(ptr.add(offset));
        let d1 = vld1q_u8(ptr.add(offset + 16));
        let d2 = vld1q_u8(ptr.add(offset + 32));
        let d3 = vld1q_u8(ptr.add(offset + 48));

        let c0 = vceqq_u8(d0, v0);
        let c1 = vceqq_u8(d1, v1);
        let c2 = vceqq_u8(d2, v2);
        let c3 = vceqq_u8(d3, v3);

        let all = vandq_u8(vandq_u8(c0, c1), vandq_u8(c2, c3));
        if vminvq_u8(all) != 0xFF {
            return false;
        }

        v0 = vaddq_u8(v0, step4);
        v1 = vaddq_u8(v1, step4);
        v2 = vaddq_u8(v2, step4);
        v3 = vaddq_u8(v3, step4);
        offset += 64;
    }

    let chunks16 = len & !15usize;
    while offset < chunks16 {
        let d0 = vld1q_u8(ptr.add(offset));
        let c0 = vceqq_u8(d0, v0);
        if vminvq_u8(c0) != 0xFF {
            return false;
        }
        v0 = vaddq_u8(v0, step1);
        offset += 16;
    }

    while offset < len {
        if *ptr.add(offset) != pattern_byte(base, offset) {
            return false;
        }
        offset += 1;
    }

    true
}

/// Monotonic nanosecond timer for storage benchmark phases.
#[derive(Debug, Clone, Copy)]
pub struct BenchTimer {
    start: Instant,
}

impl BenchTimer {
    /// Start a new monotonic benchmark timer.
    #[inline]
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    /// Elapsed time in nanoseconds since `start` (saturating at `u64::MAX`).
    #[inline]
    pub fn elapsed_ns(&self) -> u64 {
        let nanos = self.start.elapsed().as_nanos();
        if nanos > u64::MAX as u128 {
            u64::MAX
        } else {
            nanos as u64
        }
    }

    /// Reset the timer and return the elapsed nanoseconds prior to reset.
    #[inline]
    pub fn reset(&mut self) -> u64 {
        let elapsed = self.elapsed_ns();
        self.start = Instant::now();
        elapsed
    }
}

/// Fixed-point storage benchmark summary metrics (zero floating-point).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BenchStats {
    pub bytes: u64,
    pub ops: u64,
    pub elapsed_ns: u64,
    /// Throughput in KiB/s (`1024` bytes per KB).
    pub kbps: u64,
    /// Throughput in MiB/s scaled by 100 (e.g., `12345` == `123.45 MiB/s`).
    pub mibps_x100: u64,
    /// Operations per second.
    pub iops: u64,
    /// Mean latency per operation in nanoseconds.
    pub avg_latency_ns: u64,
}

impl BenchStats {
    /// Compute fixed-point throughput, IOPS, and average latency from raw counters.
    #[inline]
    pub const fn compute(bytes: u64, ops: u64, elapsed_ns: u64) -> Self {
        let kbps = calc_kbps_u64(bytes, elapsed_ns);
        let iops = calc_iops_u64(ops, elapsed_ns);
        let mibps_x100 = if bytes == 0 || elapsed_ns == 0 {
            0
        } else {
            let num = (bytes as u128) * 100_000_000_000u128;
            let den = (elapsed_ns as u128) * (1024u128 * 1024u128);
            let val = num / den;
            if val > u64::MAX as u128 {
                u64::MAX
            } else {
                val as u64
            }
        };
        let avg_latency_ns = if ops == 0 { 0 } else { elapsed_ns / ops };

        Self {
            bytes,
            ops,
            elapsed_ns,
            kbps,
            mibps_x100,
            iops,
            avg_latency_ns,
        }
    }
}

/// Internal overflow-safe fixed-point KiB/s calculation:
/// `(bytes * 1_000_000_000) / (elapsed_ns * 1024)`, saturating at `u64::MAX`.
#[inline(always)]
const fn calc_kbps_u64(bytes: u64, elapsed_ns: u64) -> u64 {
    if bytes == 0 || elapsed_ns == 0 {
        return 0;
    }
    let num = (bytes as u128) * 1_000_000_000u128;
    let den = (elapsed_ns as u128) * 1024u128;
    let res = num / den;
    if res > u64::MAX as u128 {
        u64::MAX
    } else {
        res as u64
    }
}

/// Internal overflow-safe fixed-point IOPS calculation:
/// `(ops * 1_000_000_000) / elapsed_ns`, saturating at `u64::MAX`.
#[inline(always)]
const fn calc_iops_u64(ops: u64, elapsed_ns: u64) -> u64 {
    if ops == 0 || elapsed_ns == 0 {
        return 0;
    }
    let num = (ops as u128) * 1_000_000_000u128;
    let res = num / (elapsed_ns as u128);
    if res > u64::MAX as u128 {
        u64::MAX
    } else {
        res as u64
    }
}

/// Fill `buf[..len]` with a deterministic seed-derived storage benchmark pattern.
///
/// Safe against null pointers, zero lengths, and unaligned buffers; never panics.
#[no_mangle]
pub extern "C" fn yasvara_vold_bench_fill_pattern(buf: *mut u8, len: usize, seed: u64) {
    if buf.is_null() || len == 0 || len > isize::MAX as usize {
        return;
    }
    let base = derive_base_block(seed);
    unsafe {
        #[cfg(target_arch = "aarch64")]
        {
            fill_pattern_neon(buf, len, &base);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            fill_pattern_scalar(buf, len, &base);
        }
    }
}

/// Verify that `buf[..len]` matches the deterministic pattern generated for `seed`.
///
/// Returns `true` for `len == 0`, `false` if `buf` is null (with `len > 0`) or any
/// byte differs from the expected pattern. Never panics.
#[no_mangle]
pub extern "C" fn yasvara_vold_bench_verify_pattern(
    buf: *const u8,
    len: usize,
    seed: u64,
) -> bool {
    if len == 0 {
        return true;
    }
    if buf.is_null() || len > isize::MAX as usize {
        return false;
    }
    let base = derive_base_block(seed);
    unsafe {
        #[cfg(target_arch = "aarch64")]
        {
            verify_pattern_neon(buf, len, &base)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            verify_pattern_scalar(buf, len, &base)
        }
    }
}

/// Compute storage throughput in KiB/s (`1024` bytes/KB) using fixed-point `u128` math.
///
/// Returns `0` when `bytes == 0` or `elapsed_ns == 0`, and saturates at `u64::MAX`.
#[no_mangle]
pub extern "C" fn yasvara_vold_bench_calc_kbps(bytes: u64, elapsed_ns: u64) -> u64 {
    calc_kbps_u64(bytes, elapsed_ns)
}

/// Compute storage IOPS (operations per second) using fixed-point `u128` math.
///
/// Returns `0` when `ops == 0` or `elapsed_ns == 0`, and saturates at `u64::MAX`.
#[no_mangle]
pub extern "C" fn yasvara_vold_bench_calc_iops(ops: u64, elapsed_ns: u64) -> u64 {
    calc_iops_u64(ops, elapsed_ns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sizes_0_to_513_fill_and_verify() {
        let seeds = [0u64, 1, 0xDEAD_BEEF_CAFE_BABE, u64::MAX];
        let mut buf = vec![0xA5u8; 520];
        let mut scalar_ref = vec![0u8; 520];

        for &seed in &seeds {
            let base = derive_base_block(seed);
            for len in 0..=513 {
                // Sentinel bytes immediately after `len` must remain untouched.
                let sentinel = 0x5Au8;
                buf[..len + 2].fill(sentinel);

                yasvara_vold_bench_fill_pattern(buf.as_mut_ptr(), len, seed);

                // Verify sentinel is intact.
                assert_eq!(buf[len], sentinel, "overwrote past len={len}");
                assert_eq!(buf[len + 1], sentinel, "overwrote past len+1={len}");

                // Verify via FFI verify function.
                assert!(
                    yasvara_vold_bench_verify_pattern(buf.as_ptr(), len, seed),
                    "verify failed for len={len}, seed={seed:#x}"
                );

                // Cross-check bit-for-bit against scalar reference.
                unsafe {
                    fill_pattern_scalar(scalar_ref.as_mut_ptr(), len, &base);
                    assert_eq!(
                        &buf[..len],
                        &scalar_ref[..len],
                        "scalar mismatch at len={len}, seed={seed:#x}"
                    );
                    assert!(verify_pattern_scalar(buf.as_ptr(), len, &base));
                }

                // Wrong seed must fail for non-empty buffers.
                if len > 0 {
                    assert!(
                        !yasvara_vold_bench_verify_pattern(
                            buf.as_ptr(),
                            len,
                            seed.wrapping_add(1)
                        ),
                        "wrong seed unexpectedly verified for len={len}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_unaligned_buffers() {
        let mut backing = vec![0xCCu8; 600];
        let seed = 0x1234_5678_9ABC_DEF0u64;
        let test_lens = [0usize, 1, 7, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 255, 513];

        for align_offset in 0..16usize {
            for &len in &test_lens {
                backing.fill(0xCC);
                let ptr = unsafe { backing.as_mut_ptr().add(align_offset) };
                yasvara_vold_bench_fill_pattern(ptr, len, seed);

                // Leading and trailing guard bytes untouched.
                for i in 0..align_offset {
                    assert_eq!(backing[i], 0xCC);
                }
                assert_eq!(backing[align_offset + len], 0xCC);

                assert!(
                    yasvara_vold_bench_verify_pattern(ptr, len, seed),
                    "unaligned verify failed at align_offset={align_offset}, len={len}"
                );

                if len > 0 {
                    // Corrupt last byte and ensure detection.
                    backing[align_offset + len - 1] ^= 0x01;
                    assert!(
                        !yasvara_vold_bench_verify_pattern(ptr, len, seed),
                        "failed to detect corruption at tail (align_offset={align_offset}, len={len})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_single_byte_corruption_every_position() {
        let seed = 0x0F1E_2D3C_4B5A_6978u64;
        for &len in &[1usize, 15, 16, 17, 63, 64, 65, 129, 257, 513] {
            let mut buf = vec![0u8; len];
            yasvara_vold_bench_fill_pattern(buf.as_mut_ptr(), len, seed);
            assert!(yasvara_vold_bench_verify_pattern(buf.as_ptr(), len, seed));

            for pos in 0..len {
                // Flip a single bit at `pos`.
                buf[pos] ^= 0x80;
                assert!(
                    !yasvara_vold_bench_verify_pattern(buf.as_ptr(), len, seed),
                    "missed single-bit flip at pos={pos} in len={len}"
                );
                // Restore byte and verify recovery.
                buf[pos] ^= 0x80;
                assert!(
                    yasvara_vold_bench_verify_pattern(buf.as_ptr(), len, seed),
                    "verify failed after restoring pos={pos} in len={len}"
                );
            }
        }
    }

    #[test]
    fn test_null_and_zero_len_ffi_safety() {
        // Must not panic or dereference null.
        yasvara_vold_bench_fill_pattern(core::ptr::null_mut(), 0, 42);
        yasvara_vold_bench_fill_pattern(core::ptr::null_mut(), 64, 42);
        assert!(yasvara_vold_bench_verify_pattern(core::ptr::null(), 0, 42));
        assert!(!yasvara_vold_bench_verify_pattern(core::ptr::null(), 1, 42));
        assert!(!yasvara_vold_bench_verify_pattern(core::ptr::null(), 128, 42));
    }

    #[test]
    fn test_large_buffer_period_and_uniqueness() {
        // 8 KiB buffer spans two full 4 KiB block-step periods; verify 64-byte unroll.
        let len = 8192usize;
        let seed = 0x55AA_33CC_77EE_1199u64;
        let mut buf = vec![0u8; len];
        yasvara_vold_bench_fill_pattern(buf.as_mut_ptr(), len, seed);
        assert!(yasvara_vold_bench_verify_pattern(buf.as_ptr(), len, seed));

        // Adjacent 16-byte blocks must differ.
        assert_ne!(&buf[0..16], &buf[16..32]);
        assert_ne!(&buf[0..64], &buf[64..128]);

        // Corrupt a single byte deep in the buffer.
        buf[5003] ^= 0x04;
        assert!(!yasvara_vold_bench_verify_pattern(buf.as_ptr(), len, seed));
    }

    #[test]
    fn test_throughput_kbps_and_iops_math() {
        // Zero guards.
        assert_eq!(yasvara_vold_bench_calc_kbps(0, 1_000_000_000), 0);
        assert_eq!(yasvara_vold_bench_calc_kbps(1024, 0), 0);
        assert_eq!(yasvara_vold_bench_calc_kbps(0, 0), 0);
        assert_eq!(yasvara_vold_bench_calc_iops(0, 1_000_000_000), 0);
        assert_eq!(yasvara_vold_bench_calc_iops(1000, 0), 0);
        assert_eq!(yasvara_vold_bench_calc_iops(0, 0), 0);

        // 1 MiB in 1 second == 1024 KiB/s.
        assert_eq!(yasvara_vold_bench_calc_kbps(1024 * 1024, 1_000_000_000), 1024);

        // 4 GiB in 1 second == 4,194,304 KiB/s (UFS 4.0 sequential speed range).
        assert_eq!(
            yasvara_vold_bench_calc_kbps(4u64 * 1024 * 1024 * 1024, 1_000_000_000),
            4 * 1024 * 1024
        );

        // 512 KiB in 500 us == 1,024,000 KiB/s (1 GiB/s).
        assert_eq!(yasvara_vold_bench_calc_kbps(512 * 1024, 500_000), 1_024_000);

        // IOPS exact checks.
        assert_eq!(yasvara_vold_bench_calc_iops(1000, 1_000_000_000), 1000);
        assert_eq!(yasvara_vold_bench_calc_iops(1, 1_000_000), 1000);
        assert_eq!(yasvara_vold_bench_calc_iops(4096, 10_000_000), 409_600);

        // Saturation checks without overflow/panic.
        assert_eq!(yasvara_vold_bench_calc_kbps(u64::MAX, 1), u64::MAX);
        assert_eq!(yasvara_vold_bench_calc_iops(u64::MAX, 1), u64::MAX);

        // BenchStats fixed-point consistency.
        let stats = BenchStats::compute(256 * 1024 * 1024, 65_536, 500_000_000);
        assert_eq!(stats.kbps, 512 * 1024);
        assert_eq!(stats.mibps_x100, 51_200); // 512.00 MiB/s
        assert_eq!(stats.iops, 131_072);
        assert_eq!(stats.avg_latency_ns, 500_000_000 / 65_536);

        // BenchTimer monotonicity check.
        let mut timer = BenchTimer::start();
        let t1 = timer.elapsed_ns();
        let t2 = timer.reset();
        assert!(t2 >= t1);
    }
}
