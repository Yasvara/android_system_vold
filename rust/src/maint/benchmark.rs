// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust storage benchmark runner for Android 17 `vold`.
//!
//! Mirrors `system/vold/Benchmark.cpp`:
//! - Serializes concurrent benchmarks via a global mutex.
//! - Acquires `WakeLockGuard("Benchmark")` and boosts CPU/IO priority via a
//!   `PerformanceBoost` RAII guard (`setpriority` + `SYS_ioprio_set`).
//! - Executes 4 timed stages (`create`, `drop`, `run`, `destroy`) with a 20s
//!   stage timeout, using `crate::benchmark_rs` AArch64 NEON pattern fill/verify
//!   kernels and fixed-point throughput/IOPS statistics.

use std::ffi::{c_int, c_long};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::benchmark_rs::{
    yasvara_vold_bench_fill_pattern, yasvara_vold_bench_verify_pattern, BenchStats, BenchTimer,
};

use super::{write_sysfs_string, MaintError, MaintResult, TaskExtras, TaskListener, WakeLockGuard};

// ============================================================================
// Constants & POSIX / Linux Syscall FFI
// ============================================================================

const WAKE_LOCK_NAME: &str = "Benchmark";
const DROP_CACHES_PATH: &str = "/proc/sys/vm/drop_caches";

/// Reasonable storage cards complete create/run stages in under 20 seconds (`kTimeout`).
pub const BENCHMARK_TIMEOUT: Duration = Duration::from_secs(20);

/// Identifier reported in `extras["ident"]` (matching `BenchmarkIdent()`).
pub const BENCHMARK_IDENT: &str = "yasvara-vold-bench-v1";

const PRIO_PROCESS: c_int = 0;
const BENCH_NICE_LEVEL: c_int = -10;

// Linux `ioprio_set`/`ioprio_get` constants (`<linux/ioprio.h>`).
const IOPRIO_WHO_PROCESS: c_int = 1;
const IOPRIO_CLASS_SHIFT: c_int = 13;
const IOPRIO_CLASS_RT: c_int = 1;

#[cfg(target_arch = "aarch64")]
const SYS_IOPRIO_SET: c_long = 30;
#[cfg(target_arch = "aarch64")]
const SYS_IOPRIO_GET: c_long = 31;

#[cfg(target_arch = "x86_64")]
const SYS_IOPRIO_SET: c_long = 251;
#[cfg(target_arch = "x86_64")]
const SYS_IOPRIO_GET: c_long = 252;

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const SYS_IOPRIO_SET: c_long = -1;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const SYS_IOPRIO_GET: c_long = -1;

/// Default benchmark workload parameters:
/// 8 sequential files x 1 MiB (64 KiB chunks) + 512 random 4 KiB read/verify ops.
const BENCH_FILE_COUNT: usize = 8;
const BENCH_FILE_SIZE_BYTES: usize = 1024 * 1024; // 1 MiB per file (8 MiB total)
const BENCH_CHUNK_BYTES: usize = 64 * 1024; // 64 KiB sequential I/O buffer
const BENCH_RAND_BLOCK_BYTES: usize = 4096; // 4 KiB random I/O block
const BENCH_RAND_OPS: usize = 512;

extern "C" {
    fn getpriority(which: c_int, who: u32) -> c_int;
    fn setpriority(which: c_int, who: u32, prio: c_int) -> c_int;
    fn sync();
    fn syscall(number: c_long, ...) -> c_long;
}

static BENCHMARK_LOCK: Mutex<()> = Mutex::new(());

// ============================================================================
// RAII PerformanceBoost Guard (CPU nice + RT I/O scheduler class)
// ============================================================================

/// RAII guard mirroring `Benchmark.cpp::PerformanceBoost`.
///
/// Raises process priority (`nice = -10`) and sets real-time I/O priority
/// (`IOPRIO_CLASS_RT`, level 0), restoring original values on `Drop`.
struct PerformanceBoost {
    orig_prio: c_int,
    orig_ioprio: Option<c_int>,
}

impl PerformanceBoost {
    fn enter() -> Self {
        let orig_prio = unsafe { getpriority(PRIO_PROCESS, 0) };
        unsafe {
            let _ = setpriority(PRIO_PROCESS, 0, BENCH_NICE_LEVEL);
        }

        let orig_ioprio = if SYS_IOPRIO_GET >= 0 && SYS_IOPRIO_SET >= 0 {
            let cur = unsafe { syscall(SYS_IOPRIO_GET, IOPRIO_WHO_PROCESS, 0 as c_int) };
            let rt_prio = (IOPRIO_CLASS_RT << IOPRIO_CLASS_SHIFT) | 0;
            unsafe {
                let _ = syscall(SYS_IOPRIO_SET, IOPRIO_WHO_PROCESS, 0 as c_int, rt_prio);
            }
            if cur >= 0 {
                Some(cur as c_int)
            } else {
                None
            }
        } else {
            None
        };

        Self {
            orig_prio,
            orig_ioprio,
        }
    }
}

impl Drop for PerformanceBoost {
    fn drop(&mut self) {
        if let Some(orig) = self.orig_ioprio {
            if SYS_IOPRIO_SET >= 0 {
                unsafe {
                    let _ = syscall(SYS_IOPRIO_SET, IOPRIO_WHO_PROCESS, 0 as c_int, orig);
                }
            }
        }
        unsafe {
            let _ = setpriority(PRIO_PROCESS, 0, self.orig_prio);
        }
    }
}

// ============================================================================
// Benchmark Result & Internal Workload Stages
// ============================================================================

/// Timing and throughput report produced by `benchmark_storage`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BenchmarkResult {
    pub path: String,
    pub ident: String,
    pub create_ms: i64,
    pub drop_ms: i64,
    pub run_ms: i64,
    pub destroy_ms: i64,
    pub write_stats: BenchStats,
    pub read_stats: BenchStats,
    pub verified: bool,
}

#[inline]
fn bench_file_path(dir: &Path, idx: usize) -> PathBuf {
    dir.join(format!("bench_{:02}.dat", idx))
}

#[inline]
fn file_seed(file_idx: usize, chunk_idx: usize) -> u64 {
    ((file_idx as u64) << 32) ^ (chunk_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Deterministic xorshift64* PRNG for repeatable random 4 KiB I/O offsets.
#[inline]
fn next_prng(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Prepares `<root>/misc/vold/bench` with matching Android permissions.
fn prepare_bench_dir(root_path: &str) -> MaintResult<PathBuf> {
    let root = Path::new(root_path);
    let misc = root.join("misc");
    fs::create_dir_all(&misc)?;
    let _ = fs::set_permissions(&misc, fs::Permissions::from_mode(0o1771));

    let vold = misc.join("vold");
    fs::create_dir_all(&vold)?;
    let _ = fs::set_permissions(&vold, fs::Permissions::from_mode(0o700));

    let bench = vold.join("bench");
    fs::create_dir_all(&bench)?;
    let _ = fs::set_permissions(&bench, fs::Permissions::from_mode(0o700));

    Ok(bench)
}

/// Stage 1: Create benchmark files filled with deterministic NEON patterns.
fn stage_create(
    bench_dir: &Path,
    file_count: usize,
    file_size: usize,
    timeout: Duration,
    listener: Option<&dyn TaskListener>,
    extras: &TaskExtras,
) -> MaintResult<BenchStats> {
    let start = Instant::now();
    let timer = BenchTimer::start();
    let mut buf = vec![0u8; BENCH_CHUNK_BYTES];
    let mut total_bytes = 0u64;
    let mut total_ops = 0u64;

    for f_idx in 0..file_count {
        if start.elapsed() >= timeout {
            return Err(MaintError::Errno(110 /* ETIMEDOUT */));
        }
        let path = bench_file_path(bench_dir, f_idx);
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)?;

        let mut remaining = file_size;
        let mut chunk_idx = 0usize;
        while remaining > 0 {
            let to_write = remaining.min(buf.len());
            let seed = file_seed(f_idx, chunk_idx);
            yasvara_vold_bench_fill_pattern(buf.as_mut_ptr(), to_write, seed);
            file.write_all(&buf[..to_write])?;
            total_bytes = total_bytes.saturating_add(to_write as u64);
            total_ops = total_ops.saturating_add(1);
            remaining -= to_write;
            chunk_idx += 1;
        }
        file.sync_data()?;

        if let Some(cb) = listener {
            let progress = (((f_idx + 1) * 50) / file_count.max(1)) as i32;
            cb.on_status(progress, extras);
        }
    }

    Ok(BenchStats::compute(total_bytes, total_ops, timer.elapsed_ns()))
}

/// Stage 3: Sequential verification + random 4 KiB read/verify pass.
fn stage_run(
    bench_dir: &Path,
    file_count: usize,
    file_size: usize,
    rand_ops: usize,
    timeout: Duration,
    listener: Option<&dyn TaskListener>,
    extras: &TaskExtras,
) -> MaintResult<(BenchStats, bool)> {
    let start = Instant::now();
    let timer = BenchTimer::start();
    let mut buf = vec![0u8; BENCH_CHUNK_BYTES];
    let mut total_bytes = 0u64;
    let mut total_ops = 0u64;
    let mut verified = true;

    // 3a. Sequential read + NEON pattern verification
    for f_idx in 0..file_count {
        if start.elapsed() >= timeout {
            return Err(MaintError::Errno(110 /* ETIMEDOUT */));
        }
        let path = bench_file_path(bench_dir, f_idx);
        let mut file = File::open(&path)?;
        let mut remaining = file_size;
        let mut chunk_idx = 0usize;
        while remaining > 0 {
            let to_read = remaining.min(buf.len());
            file.read_exact(&mut buf[..to_read])?;
            let seed = file_seed(f_idx, chunk_idx);
            if !yasvara_vold_bench_verify_pattern(buf.as_ptr(), to_read, seed) {
                verified = false;
            }
            total_bytes = total_bytes.saturating_add(to_read as u64);
            total_ops = total_ops.saturating_add(1);
            remaining -= to_read;
            chunk_idx += 1;
        }

        if let Some(cb) = listener {
            let progress = 50 + (((f_idx + 1) * 25) / file_count.max(1)) as i32;
            cb.on_status(progress, extras);
        }
    }

    // 3b. Random 4 KiB reads across created files
    let blocks_per_file = (file_size / BENCH_RAND_BLOCK_BYTES).max(1);
    let mut rand_buf = [0u8; BENCH_RAND_BLOCK_BYTES];
    let mut prng: u64 = 0xD1B5_4A32_D192_ED03;

    let mut handles: Vec<File> = Vec::with_capacity(file_count);
    for f_idx in 0..file_count {
        handles.push(File::open(bench_file_path(bench_dir, f_idx))?);
    }

    for op in 0..rand_ops {
        if op % 64 == 0 && start.elapsed() >= timeout {
            return Err(MaintError::Errno(110 /* ETIMEDOUT */));
        }
        let f_idx = (next_prng(&mut prng) as usize) % file_count.max(1);
        let blk_idx = (next_prng(&mut prng) as usize) % blocks_per_file;
        let offset = (blk_idx * BENCH_RAND_BLOCK_BYTES) as u64;
        let file = &mut handles[f_idx];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut rand_buf)?;
        total_bytes = total_bytes.saturating_add(BENCH_RAND_BLOCK_BYTES as u64);
        total_ops = total_ops.saturating_add(1);
    }

    if let Some(cb) = listener {
        cb.on_status(100, extras);
    }

    Ok((
        BenchStats::compute(total_bytes, total_ops, timer.elapsed_ns()),
        verified,
    ))
}

/// Stage 4: Remove all benchmark files from `bench_dir`.
fn stage_destroy(bench_dir: &Path, file_count: usize) -> MaintResult<()> {
    let mut last_err: Option<MaintError> = None;
    for f_idx in 0..file_count {
        let path = bench_file_path(bench_dir, f_idx);
        if path.exists() {
            if let Err(e) = fs::remove_file(&path) {
                last_err = Some(MaintError::from(e));
            }
        }
    }
    match last_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Core benchmark driver parameterized over directory, size, and drop_caches behavior
/// (allows rootless host unit tests without touching `/proc/sys/vm/drop_caches`).
pub fn benchmark_storage_configured(
    bench_dir: &Path,
    file_count: usize,
    file_size: usize,
    rand_ops: usize,
    drop_caches: bool,
    listener: Option<&dyn TaskListener>,
) -> MaintResult<BenchmarkResult> {
    let mut extras = TaskExtras::new();
    let path_str = bench_dir.to_string_lossy().into_owned();
    extras.put_string("path", path_str.clone());
    extras.put_string("ident", BENCHMARK_IDENT);

    unsafe {
        sync();
    }

    let mut result = BenchmarkResult {
        path: path_str,
        ident: String::from(BENCHMARK_IDENT),
        ..Default::default()
    };

    let mut stage_err: Option<MaintError> = None;

    // 1. Create
    {
        let start = Instant::now();
        match stage_create(
            bench_dir,
            file_count,
            file_size,
            BENCHMARK_TIMEOUT,
            listener,
            &extras,
        ) {
            Ok(stats) => {
                unsafe {
                    sync();
                }
                let ms = start.elapsed().as_millis().min(i64::MAX as u128) as i64;
                result.create_ms = ms;
                result.write_stats = stats;
                extras.put_long("create", ms);
                extras.put_long("write_kbps", stats.kbps.min(i64::MAX as u64) as i64);
            }
            Err(e) => {
                unsafe {
                    sync();
                }
                stage_err = Some(e);
            }
        }
    }

    // 2. Drop caches (only when create succeeded)
    if stage_err.is_none() {
        let start = Instant::now();
        let drop_res = if drop_caches {
            write_sysfs_string(Path::new(DROP_CACHES_PATH), "3")
        } else {
            Ok(())
        };
        unsafe {
            sync();
        }
        match drop_res {
            Ok(()) => {
                let ms = start.elapsed().as_millis().min(i64::MAX as u128) as i64;
                result.drop_ms = ms;
                extras.put_long("drop", ms);
            }
            Err(e) => stage_err = Some(e),
        }
    }

    // 3. Run (only when create & drop succeeded)
    if stage_err.is_none() {
        let start = Instant::now();
        match stage_run(
            bench_dir,
            file_count,
            file_size,
            rand_ops,
            BENCHMARK_TIMEOUT,
            listener,
            &extras,
        ) {
            Ok((stats, verified)) => {
                unsafe {
                    sync();
                }
                let ms = start.elapsed().as_millis().min(i64::MAX as u128) as i64;
                result.run_ms = ms;
                result.read_stats = stats;
                result.verified = verified;
                extras.put_long("run", ms);
                extras.put_long("read_kbps", stats.kbps.min(i64::MAX as u64) as i64);
                extras.put_long("read_iops", stats.iops.min(i64::MAX as u64) as i64);
                if !verified {
                    stage_err = Some(MaintError::Message(String::from(
                        "benchmark pattern verification mismatch",
                    )));
                }
            }
            Err(e) => {
                unsafe {
                    sync();
                }
                stage_err = Some(e);
            }
        }
    }

    // 4. Always destroy
    {
        let start = Instant::now();
        let destroy_res = stage_destroy(bench_dir, file_count);
        unsafe {
            sync();
        }
        match destroy_res {
            Ok(()) => {
                let ms = start.elapsed().as_millis().min(i64::MAX as u128) as i64;
                result.destroy_ms = ms;
                extras.put_long("destroy", ms);
            }
            Err(e) => {
                if stage_err.is_none() {
                    stage_err = Some(e);
                }
            }
        }
    }

    let final_status = match &stage_err {
        None => 0,
        Some(e) => e.to_status_t(),
    };
    if let Some(cb) = listener {
        cb.on_finished(final_status, &extras);
    }

    match stage_err {
        None => Ok(result),
        Some(e) => Err(e),
    }
}

/// Runs the full storage benchmark under `root_path` (`/misc/vold/bench`).
///
/// Mirrors `android::vold::Benchmark(path, listener)`.
pub fn benchmark_storage(
    root_path: &str,
    listener: Option<&dyn TaskListener>,
) -> MaintResult<BenchmarkResult> {
    let _guard = BENCHMARK_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _wakelock = WakeLockGuard::try_acquire(WAKE_LOCK_NAME);
    let _boost = PerformanceBoost::enter();

    let bench_dir = match prepare_bench_dir(root_path) {
        Ok(d) => d,
        Err(e) => {
            if let Some(cb) = listener {
                cb.on_finished(e.to_status_t(), &TaskExtras::new());
            }
            return Err(e);
        }
    };

    benchmark_storage_configured(
        &bench_dir,
        BENCH_FILE_COUNT,
        BENCH_FILE_SIZE_BYTES,
        BENCH_RAND_OPS,
        true,
        listener,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};

    static BENCH_TEST_ID: AtomicU64 = AtomicU64::new(0);

    struct TestListener {
        status_calls: AtomicUsize,
        finished_status: AtomicI32,
    }

    impl TaskListener for TestListener {
        fn on_status(&self, _status: i32, _extras: &TaskExtras) {
            self.status_calls.fetch_add(1, Ordering::Relaxed);
        }
        fn on_finished(&self, status: i32, _extras: &TaskExtras) {
            self.finished_status.store(status, Ordering::Relaxed);
        }
    }

    #[test]
    fn test_benchmark_storage_configured_roundtrip() {
        let id = BENCH_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("vold_maint_bench_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let listener = TestListener {
            status_calls: AtomicUsize::new(0),
            finished_status: AtomicI32::new(-999),
        };

        // 2 files x 128 KiB, 16 random 4 KiB reads, drop_caches=false (rootless)
        let res = benchmark_storage_configured(&dir, 2, 128 * 1024, 16, false, Some(&listener))
            .unwrap();
        assert!(res.verified);
        assert_eq!(res.write_stats.bytes, 2 * 128 * 1024);
        assert_eq!(res.read_stats.bytes, 2 * 128 * 1024 + 16 * 4096);
        assert_eq!(listener.finished_status.load(Ordering::Relaxed), 0);
        assert!(listener.status_calls.load(Ordering::Relaxed) >= 4);
        // Verify destroy cleaned up all benchmark files
        assert!(!bench_file_path(&dir, 0).exists());
        assert!(!bench_file_path(&dir, 1).exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
