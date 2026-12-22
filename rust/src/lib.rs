// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Hardware-optimized full Rust core for AOSP `vold` targeting Poco F7 (`onyx` / SM8735, ARMv9.2).
//!
//! 20 zero-dependency Rust modules providing handwritten AArch64 NEON SIMD, hardware CRC32C,
//! LSE lock-free atomics, constant-time memory zeroization, and zero-allocation kernel/sysfs/
//! procfs/netlink/fscrypt/checkpoint/volume/fs engines with portable scalar fallbacks for
//! host unit tests.

#![allow(clippy::all)]
#![allow(clippy::undocumented_unsafe_blocks)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

pub mod appfuse_move;
pub mod benchmark_rs;
pub mod block_io;
pub mod checkpoint_core;
pub mod checkpoint_sec;
pub mod crypto_wipe;
pub mod fs_ops;
pub mod fs_walk;
pub mod fscrypt_core;
pub mod idle_maint;
pub mod key_storage_rs;
pub mod loop_dm;
pub mod neon_hex;
pub mod neon_validate;
pub mod netlink_parse;
pub mod proc_scan;
pub mod ufs_wb;
pub mod vold_daemon_rs;
pub mod volume_mgr_rs;
pub mod volume_model;

// Full Pure Rust Android 17 vold subsystems
pub mod crypto;
pub mod maint;
pub mod service;
pub mod sys;
pub mod volume;
