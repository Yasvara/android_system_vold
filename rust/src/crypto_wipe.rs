/*
 * Copyright (C) 2026 Yasvara OS
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Hardware-accelerated cryptographic memory hygiene and CSPRNG primitives for
//! `vold` on Yasvara OS 17 (Poco F7 / `onyx` / SM8735 / Cortex-A720 ARMv9.2).
//!
//! Pure Rust `std` + `std::arch::aarch64` (`core::arch::aarch64`) + raw
//! `extern "C"` libc calls with zero external crate dependencies. All exported
//! FFI entry points are guaranteed never to panic across the C ABI boundary.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_int, c_long, c_uint, c_void};
use std::hint::black_box;
use std::ptr;
use std::sync::atomic::{compiler_fence, Ordering};

// Linux errno constants (consistent across aarch64 and x86_64 Linux/Bionic).
const EPERM: i32 = 1;
const EINTR: i32 = 4;
const EIO: i32 = 5;
const EINVAL: i32 = 22;
const ENOSYS: i32 = 38;

// Linux open(2) flags (consistent across aarch64 and x86_64 Linux/Bionic).
const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0x80000;

// Linux getrandom(2) syscall numbers.
#[cfg(target_arch = "aarch64")]
const SYS_GETRANDOM: c_long = 278;
#[cfg(target_arch = "x86_64")]
const SYS_GETRANDOM: c_long = 318;
#[cfg(target_arch = "arm")]
const SYS_GETRANDOM: c_long = 384;
#[cfg(target_arch = "x86")]
const SYS_GETRANDOM: c_long = 355;
#[cfg(target_arch = "riscv64")]
const SYS_GETRANDOM: c_long = 278;

extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn close(fd: c_int) -> c_int;
}

#[inline(always)]
fn last_errno() -> i32 {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(EIO)
}

// =============================================================================
// AArch64 NEON implementations (Cortex-A720 / ARMv9.2)
// =============================================================================

#[cfg(target_arch = "aarch64")]
mod arch_impl {
    use super::*;
    use std::arch::aarch64::{
        vdupq_n_u8, veorq_u8, vld1q_u8, vmaxvq_u8, vorrq_u8, vst1q_u8,
    };
    use std::arch::asm;

    /// 64-byte unrolled NEON zeroize (4x `vst1q_u8`) + volatile byte tail +
    /// `compiler_fence(SeqCst)` + `dmb ish`.
    ///
    /// # Safety
    /// `ptr` must be valid for writes of `len` bytes.
    #[inline(never)]
    pub unsafe fn secure_zeroize(ptr: *mut u8, len: usize) {
        let zero = vdupq_n_u8(0);
        let mut offset: usize = 0;

        // 64-byte unrolled NEON path (4 x 16-byte stores per cache line).
        while len.wrapping_sub(offset) >= 64 {
            let p = ptr.add(offset);
            vst1q_u8(p, zero);
            vst1q_u8(p.add(16), zero);
            vst1q_u8(p.add(32), zero);
            vst1q_u8(p.add(48), zero);
            offset += 64;
        }

        // Volatile byte tail for remaining 0..63 bytes.
        while offset < len {
            ptr::write_volatile(ptr.add(offset), 0u8);
            offset += 1;
        }

        // Prevent dead-store elimination of the NEON stores and enforce
        // inner-shareable memory visibility before returning.
        black_box(ptr);
        compiler_fence(Ordering::SeqCst);
        asm!("dmb ish", options(nostack, preserves_flags));
    }

    /// Constant-time NEON equality comparison using `veorq_u8` + `vorrq_u8` +
    /// `vmaxvq_u8` with zero secret-dependent branches.
    ///
    /// # Safety
    /// `a` and `b` must each be valid for reads of `len` bytes.
    #[inline(never)]
    pub unsafe fn ct_eq(a: *const u8, b: *const u8, len: usize) -> bool {
        let mut acc0 = vdupq_n_u8(0);
        let mut acc1 = vdupq_n_u8(0);
        let mut acc2 = vdupq_n_u8(0);
        let mut acc3 = vdupq_n_u8(0);
        let mut offset: usize = 0;

        // 64-byte unrolled NEON path (4 independent accumulators for A720 ILP).
        while len.wrapping_sub(offset) >= 64 {
            let pa = a.add(offset);
            let pb = b.add(offset);
            acc0 = vorrq_u8(acc0, veorq_u8(vld1q_u8(pa), vld1q_u8(pb)));
            acc1 = vorrq_u8(acc1, veorq_u8(vld1q_u8(pa.add(16)), vld1q_u8(pb.add(16))));
            acc2 = vorrq_u8(acc2, veorq_u8(vld1q_u8(pa.add(32)), vld1q_u8(pb.add(32))));
            acc3 = vorrq_u8(acc3, veorq_u8(vld1q_u8(pa.add(48)), vld1q_u8(pb.add(48))));
            offset += 64;
        }

        let mut acc = vorrq_u8(vorrq_u8(acc0, acc1), vorrq_u8(acc2, acc3));

        // 16-byte NEON tail.
        while len.wrapping_sub(offset) >= 16 {
            let va = vld1q_u8(a.add(offset));
            let vb = vld1q_u8(b.add(offset));
            acc = vorrq_u8(acc, veorq_u8(va, vb));
            offset += 16;
        }

        // Horizontal max-byte reduction: 0 iff every lane is 0.
        let mut diff: u8 = vmaxvq_u8(acc);

        // Constant-time scalar tail (volatile reads defeat early-exit opts).
        while offset < len {
            let ba = ptr::read_volatile(a.add(offset));
            let bb = ptr::read_volatile(b.add(offset));
            diff |= ba ^ bb;
            offset += 1;
        }

        black_box(diff) == 0
    }

    /// Constant-time NEON all-zero check using `vorrq_u8` + `vmaxvq_u8`
    /// OR-reduction with zero secret-dependent branches.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len` bytes.
    #[inline(never)]
    pub unsafe fn is_all_zero(ptr: *const u8, len: usize) -> bool {
        let mut acc0 = vdupq_n_u8(0);
        let mut acc1 = vdupq_n_u8(0);
        let mut acc2 = vdupq_n_u8(0);
        let mut acc3 = vdupq_n_u8(0);
        let mut offset: usize = 0;

        while len.wrapping_sub(offset) >= 64 {
            let p = ptr.add(offset);
            acc0 = vorrq_u8(acc0, vld1q_u8(p));
            acc1 = vorrq_u8(acc1, vld1q_u8(p.add(16)));
            acc2 = vorrq_u8(acc2, vld1q_u8(p.add(32)));
            acc3 = vorrq_u8(acc3, vld1q_u8(p.add(48)));
            offset += 64;
        }

        let mut acc = vorrq_u8(vorrq_u8(acc0, acc1), vorrq_u8(acc2, acc3));

        while len.wrapping_sub(offset) >= 16 {
            acc = vorrq_u8(acc, vld1q_u8(ptr.add(offset)));
            offset += 16;
        }

        let mut any: u8 = vmaxvq_u8(acc);

        while offset < len {
            any |= ptr::read_volatile(ptr.add(offset));
            offset += 1;
        }

        black_box(any) == 0
    }
}

// =============================================================================
// Portable scalar fallback (host tests / non-AArch64 targets)
// =============================================================================

#[cfg(not(target_arch = "aarch64"))]
mod arch_impl {
    use super::*;

    /// Portable constant-time-safe volatile zeroize with compiler barrier.
    ///
    /// # Safety
    /// `ptr` must be valid for writes of `len` bytes.
    #[inline(never)]
    pub unsafe fn secure_zeroize(ptr: *mut u8, len: usize) {
        let mut offset: usize = 0;
        while offset < len {
            ptr::write_volatile(ptr.add(offset), 0u8);
            offset += 1;
        }
        black_box(ptr);
        compiler_fence(Ordering::SeqCst);
    }

    /// Portable constant-time equality comparison without secret-dependent
    /// branches.
    ///
    /// # Safety
    /// `a` and `b` must each be valid for reads of `len` bytes.
    #[inline(never)]
    pub unsafe fn ct_eq(a: *const u8, b: *const u8, len: usize) -> bool {
        let mut diff: u8 = 0;
        let mut offset: usize = 0;
        while offset < len {
            let ba = ptr::read_volatile(a.add(offset));
            let bb = ptr::read_volatile(b.add(offset));
            diff |= ba ^ bb;
            offset += 1;
        }
        black_box(diff) == 0
    }

    /// Portable constant-time all-zero check via OR-reduction.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len` bytes.
    #[inline(never)]
    pub unsafe fn is_all_zero(ptr: *const u8, len: usize) -> bool {
        let mut any: u8 = 0;
        let mut offset: usize = 0;
        while offset < len {
            any |= ptr::read_volatile(ptr.add(offset));
            offset += 1;
        }
        black_box(any) == 0
    }
}

// =============================================================================
// CSPRNG implementation (Linux getrandom(2) + /dev/urandom fallback)
// =============================================================================

/// Fallback reader from `/dev/urandom` using raw POSIX `open`/`read`/`close`.
///
/// # Safety
/// `dst` must be non-null and valid for writes of `len` bytes.
unsafe fn read_urandom_fallback(dst: *mut u8, len: usize) -> i32 {
    const URANDOM_PATH: &[u8] = b"/dev/urandom\0";

    let fd = loop {
        let res = open(URANDOM_PATH.as_ptr() as *const c_char, O_RDONLY | O_CLOEXEC);
        if res >= 0 {
            break res;
        }
        let err = last_errno();
        if err == EINTR {
            continue;
        }
        return if err > 0 { -err } else { -EIO };
    };

    let mut filled: usize = 0;
    let mut rc: i32 = 0;

    while filled < len {
        let n = read(
            fd,
            dst.add(filled) as *mut c_void,
            len.wrapping_sub(filled),
        );
        if n > 0 {
            filled = filled.wrapping_add(n as usize);
        } else if n == 0 {
            rc = -EIO;
            break;
        } else {
            let err = last_errno();
            if err == EINTR {
                continue;
            }
            rc = if err > 0 { -err } else { -EIO };
            break;
        }
    }

    let _ = close(fd);
    rc
}

/// Fills `dst[..len]` from Linux `getrandom(2)`, falling back to `/dev/urandom`
/// if the syscall returns `ENOSYS` or `EPERM`.
///
/// # Safety
/// `dst` must be non-null and valid for writes of `len` bytes.
unsafe fn read_random_bytes_impl(dst: *mut u8, len: usize) -> i32 {
    let mut filled: usize = 0;

    while filled < len {
        let ret = syscall(
            SYS_GETRANDOM,
            dst.add(filled) as *mut c_void,
            len.wrapping_sub(filled),
            0 as c_uint,
        );
        if ret > 0 {
            filled = filled.wrapping_add(ret as usize);
        } else if ret == 0 {
            arch_impl::secure_zeroize(dst, len);
            return -EIO;
        } else {
            let err = last_errno();
            if err == EINTR {
                continue;
            }
            if err == ENOSYS || err == EPERM {
                let rem_rc = read_urandom_fallback(dst.add(filled), len.wrapping_sub(filled));
                if rem_rc != 0 {
                    arch_impl::secure_zeroize(dst, len);
                }
                return rem_rc;
            }
            arch_impl::secure_zeroize(dst, len);
            return if err > 0 { -err } else { -EIO };
        }
    }

    0
}

// =============================================================================
// Exported C ABI FFI entry points (never panic across FFI)
// =============================================================================

/// Securely zeroes `len` bytes starting at `ptr`.
///
/// Safe no-op if `ptr` is null or `len == 0`.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_secure_zeroize(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    arch_impl::secure_zeroize(ptr, len);
}

/// Constant-time equality comparison of `len` bytes at `a` and `b`.
///
/// Returns `true` if `len == 0`, `false` if either pointer is null when
/// `len > 0`, and otherwise returns `true` iff every byte matches.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_ct_eq(a: *const u8, b: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if a.is_null() || b.is_null() {
        return false;
    }
    arch_impl::ct_eq(a, b, len)
}

/// Fills `dst` with `len` cryptographically secure random bytes using Linux
/// `getrandom(2)` with `/dev/urandom` fallback.
///
/// Returns `0` on success, or `-errno` on failure (e.g., `-EINVAL` if `dst` is
/// null when `len > 0`). On partial failure, `dst[..len]` is securely zeroized.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_read_random_bytes(dst: *mut u8, len: usize) -> i32 {
    if len == 0 {
        return 0;
    }
    if dst.is_null() {
        return -EINVAL;
    }
    read_random_bytes_impl(dst, len)
}

/// Constant-time check for whether all `len` bytes starting at `ptr` are zero.
///
/// Returns `true` if `len == 0`, `false` if `ptr` is null when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn yasvara_vold_is_all_zero(ptr: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if ptr.is_null() {
        return false;
    }
    arch_impl::is_all_zero(ptr, len)
}

// =============================================================================
// Unit tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_null_and_zero_length_safety() {
        unsafe {
            // Must not panic or crash on null / zero-len inputs.
            yasvara_vold_secure_zeroize(ptr::null_mut(), 0);
            yasvara_vold_secure_zeroize(ptr::null_mut(), 64);

            assert!(yasvara_vold_ct_eq(ptr::null(), ptr::null(), 0));
            assert!(!yasvara_vold_ct_eq(ptr::null(), ptr::null(), 1));
            let buf = [0u8; 16];
            assert!(!yasvara_vold_ct_eq(ptr::null(), buf.as_ptr(), 16));
            assert!(!yasvara_vold_ct_eq(buf.as_ptr(), ptr::null(), 16));

            assert!(yasvara_vold_is_all_zero(ptr::null(), 0));
            assert!(!yasvara_vold_is_all_zero(ptr::null(), 1));
            assert!(!yasvara_vold_is_all_zero(ptr::null(), 64));

            assert_eq!(yasvara_vold_read_random_bytes(ptr::null_mut(), 0), 0);
            assert_eq!(yasvara_vold_read_random_bytes(ptr::null_mut(), 32), -EINVAL);
        }
    }

    #[test]
    fn test_zeroize_all_sizes_0_to_257_with_guards() {
        const GUARD_PRE: usize = 32;
        const GUARD_POST: usize = 32;
        const CANARY: u8 = 0xA5;

        for len in 0..=257 {
            let mut backing = vec![CANARY; GUARD_PRE + len + GUARD_POST];
            for i in 0..len {
                backing[GUARD_PRE + i] = ((i % 251) as u8).wrapping_add(1);
            }

            let target = unsafe { backing.as_mut_ptr().add(GUARD_PRE) };
            unsafe {
                if len > 0 {
                    assert!(
                        !yasvara_vold_is_all_zero(target, len),
                        "expected non-zero before wipe for len={}",
                        len
                    );
                } else {
                    assert!(yasvara_vold_is_all_zero(target, 0));
                }

                yasvara_vold_secure_zeroize(target, len);

                assert!(
                    yasvara_vold_is_all_zero(target, len),
                    "expected all-zero after wipe for len={}",
                    len
                );
            }

            // Verify every wiped byte is 0 and guard canaries are untouched.
            assert!(backing[..GUARD_PRE].iter().all(|&b| b == CANARY));
            assert!(backing[GUARD_PRE..GUARD_PRE + len].iter().all(|&b| b == 0));
            assert!(backing[GUARD_PRE + len..].iter().all(|&b| b == CANARY));
        }
    }

    #[test]
    fn test_unaligned_pointers_zeroize_ct_eq_and_is_all_zero() {
        let alignments = [1usize, 2, 3, 5, 7, 9, 13, 15, 17, 31, 33, 63];
        let sizes = [0usize, 1, 7, 15, 16, 17, 31, 32, 48, 63, 64, 65, 127, 128, 129, 257];

        for &align_off in &alignments {
            for &len in &sizes {
                let mut a = vec![0x5Au8; align_off + len + 16];
                let mut b = vec![0xC3u8; align_off + len + 16];

                for i in 0..len {
                    let v = ((i * 37 + align_off) as u8) | 1;
                    a[align_off + i] = v;
                    b[align_off + i] = v;
                }

                unsafe {
                    let pa = a.as_mut_ptr().add(align_off);
                    let pb = b.as_mut_ptr().add(align_off);

                    assert!(
                        yasvara_vold_ct_eq(pa, pb, len),
                        "equal unaligned buffers failed: align={}, len={}",
                        align_off,
                        len
                    );

                    if len > 0 {
                        // Flip last byte and verify inequality.
                        *pb.add(len - 1) ^= 0x01;
                        assert!(
                            !yasvara_vold_ct_eq(pa, pb, len),
                            "unequal unaligned buffers matched: align={}, len={}",
                            align_off,
                            len
                        );
                        *pb.add(len - 1) ^= 0x01;
                    }

                    yasvara_vold_secure_zeroize(pa, len);
                    assert!(yasvara_vold_is_all_zero(pa, len));
                    // Guard bytes around unaligned slice must stay intact.
                    assert!(a[..align_off].iter().all(|&x| x == 0x5A));
                    assert!(a[align_off + len..].iter().all(|&x| x == 0x5A));
                }
            }
        }
    }

    #[test]
    fn test_ct_eq_single_bit_diff_at_every_offset() {
        // Test sizes 1..=257 with single-bit flip at every byte offset.
        for len in 1..=257 {
            let mut a = vec![0u8; len];
            for (i, byte) in a.iter_mut().enumerate() {
                *byte = (i as u8).wrapping_mul(73).wrapping_add(19);
            }
            let mut b = a.clone();

            unsafe {
                assert!(yasvara_vold_ct_eq(a.as_ptr(), b.as_ptr(), len));
            }

            for pos in 0..len {
                // Rotate through all 8 bit masks across positions; for key
                // boundary sizes, test all 8 bits at every position.
                let full_bit_sweep = matches!(len, 1 | 15 | 16 | 17 | 32 | 63 | 64 | 65 | 128 | 257);
                if full_bit_sweep {
                    for bit in 0..8u8 {
                        b[pos] ^= 1u8 << bit;
                        unsafe {
                            assert!(
                                !yasvara_vold_ct_eq(a.as_ptr(), b.as_ptr(), len),
                                "ct_eq missed bit {} at pos={}, len={}",
                                bit,
                                pos,
                                len
                            );
                        }
                        b[pos] ^= 1u8 << bit;
                    }
                } else {
                    let mask = 1u8 << (pos % 8);
                    b[pos] ^= mask;
                    unsafe {
                        assert!(
                            !yasvara_vold_ct_eq(a.as_ptr(), b.as_ptr(), len),
                            "ct_eq missed diff at pos={}, len={}",
                            pos,
                            len
                        );
                    }
                    b[pos] ^= mask;
                }
            }

            unsafe {
                assert!(yasvara_vold_ct_eq(a.as_ptr(), b.as_ptr(), len));
            }
        }
    }

    #[test]
    fn test_is_all_zero_single_bit_at_every_offset() {
        for len in 1..=257 {
            let mut buf = vec![0u8; len];
            unsafe {
                assert!(yasvara_vold_is_all_zero(buf.as_ptr(), len));
            }
            for pos in 0..len {
                buf[pos] = 1u8 << (pos % 8);
                unsafe {
                    assert!(
                        !yasvara_vold_is_all_zero(buf.as_ptr(), len),
                        "is_all_zero missed non-zero byte at pos={}, len={}",
                        pos,
                        len
                    );
                }
                buf[pos] = 0;
            }
            unsafe {
                assert!(yasvara_vold_is_all_zero(buf.as_ptr(), len));
            }
        }
    }

    #[test]
    fn test_read_random_bytes_entropy_sanity() {
        // Test small, medium, and large fills.
        for &len in &[16usize, 32, 64, 128, 257, 4096] {
            let mut buf1 = vec![0u8; len];
            let mut buf2 = vec![0u8; len];

            unsafe {
                assert_eq!(yasvara_vold_read_random_bytes(buf1.as_mut_ptr(), len), 0);
                assert_eq!(yasvara_vold_read_random_bytes(buf2.as_mut_ptr(), len), 0);
                assert!(!yasvara_vold_is_all_zero(buf1.as_ptr(), len));
                assert!(!yasvara_vold_is_all_zero(buf2.as_ptr(), len));
                assert!(
                    !yasvara_vold_ct_eq(buf1.as_ptr(), buf2.as_ptr(), len),
                    "two CSPRNG fills of len={} collided",
                    len
                );
            }
        }

        // Statistical sanity check on 4096 random bytes:
        // - Must see at least 240 distinct byte values out of 256.
        // - Shannon entropy must exceed 7.8 bits/byte (ideal = 8.0).
        let mut sample = vec![0u8; 4096];
        unsafe {
            assert_eq!(yasvara_vold_read_random_bytes(sample.as_mut_ptr(), sample.len()), 0);
        }
        let mut counts = [0u32; 256];
        for &b in &sample {
            counts[b as usize] += 1;
        }
        let distinct = counts.iter().filter(|&&c| c > 0).count();
        assert!(
            distinct >= 240,
            "unexpectedly low distinct byte count: {}/256",
            distinct
        );

        let n = sample.len() as f64;
        let entropy: f64 = counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = (c as f64) / n;
                -p * p.log2()
            })
            .sum();
        assert!(
            entropy > 7.8,
            "unexpectedly low Shannon entropy: {:.4} bits/byte",
            entropy
        );
    }

    #[test]
    fn test_urandom_fallback_directly() {
        let mut buf1 = [0u8; 64];
        let mut buf2 = [0u8; 64];
        unsafe {
            assert_eq!(read_urandom_fallback(buf1.as_mut_ptr(), buf1.len()), 0);
            assert_eq!(read_urandom_fallback(buf2.as_mut_ptr(), buf2.len()), 0);
            assert!(!yasvara_vold_is_all_zero(buf1.as_ptr(), buf1.len()));
            assert!(!yasvara_vold_ct_eq(buf1.as_ptr(), buf2.as_ptr(), buf1.len()));
        }
    }
}
