// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust system foundation (`sys`) for Android 17 `vold`.
//!
//! Zero external crates: uses only Rust `std`, raw `extern "C"` POSIX/Linux libc,
//! direct `libselinux.so` FFI, and the narrow `vold_sys_shim` C++ seam for C++-only
//! AOSP libraries (`libfs_mgr`, `libdm`, `libboot_control_client`, `libgsi`,
//! `libincfs`, `libcasefoldingremover`).

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

pub mod exec;
pub mod fs_drivers;
pub mod loop_dev;
pub mod process;
pub mod selinux;
pub mod utils;

use std::fmt;
use std::io;

/// Unified error type for Pure Rust `vold` system operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoldError {
    /// Raw POSIX errno (always stored as positive errno value, e.g. `libc::EINVAL`).
    Errno(i32),
    /// Child process exited with a non-zero exit code.
    ExitStatus(i32),
    /// Operation timed out (maps to `ETIMEDOUT`).
    Timeout,
    /// Invalid input or NUL byte in path/argument.
    InvalidInput(String),
    /// SELinux label lookup or context transition failure.
    Selinux(String),
    /// Filesystem or storage operation failure with diagnostic message.
    Message(String),
}

/// Convenience result alias for `vold` system operations.
pub type VoldResult<T> = Result<T, VoldError>;

impl VoldError {
    /// Captures `std::io::Error::last_os_error()` as a `VoldError::Errno`.
    #[inline]
    pub fn last_errno() -> Self {
        let code = io::Error::last_os_error().raw_os_error().unwrap_or(5 /* EIO */);
        Self::Errno(if code > 0 { code } else { 5 })
    }

    /// Converts a negative errno or positive status into `VoldError`.
    #[inline]
    pub fn from_raw_errno(err: i32) -> Self {
        let pos = if err < 0 { err.saturating_neg() } else { err };
        Self::Errno(if pos > 0 { pos } else { 5 })
    }

    /// Returns the Android `status_t` equivalent (negative errno, or positive exit code).
    #[inline]
    pub fn to_status_t(&self) -> i32 {
        match self {
            Self::Errno(e) => -(*e),
            Self::ExitStatus(code) => *code,
            Self::Timeout => -110, // -ETIMEDOUT
            Self::InvalidInput(_) => -22, // -EINVAL
            Self::Selinux(_) => -13, // -EACCES
            Self::Message(_) => -5, // -EIO
        }
    }

    /// Returns the raw positive errno if this is `VoldError::Errno`.
    #[inline]
    pub fn raw_errno(&self) -> Option<i32> {
        match self {
            Self::Errno(e) => Some(*e),
            Self::Timeout => Some(110),
            _ => None,
        }
    }
}

impl fmt::Display for VoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Errno(e) => write!(f, "OS error (errno={})", e),
            Self::ExitStatus(code) => write!(f, "process exited with status {}", code),
            Self::Timeout => write!(f, "operation timed out"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {}", msg),
            Self::Selinux(msg) => write!(f, "SELinux error: {}", msg),
            Self::Message(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for VoldError {}

impl From<io::Error> for VoldError {
    fn from(err: io::Error) -> Self {
        match err.raw_os_error() {
            Some(code) if code > 0 => Self::Errno(code),
            _ => Self::Message(err.to_string()),
        }
    }
}

/// Re-exports of commonly used primitives across `vold` modules.
pub use exec::{fork_execvp, fork_execvp_async, fork_execvp_timeout, fork_timeout};
pub use loop_dev::{LoopDevice, LoopInfo64};
pub use process::{
    kill_processes_using_path, kill_processes_with_open_files,
    kill_processes_with_tmpfs_mount_prefix, kill_processes_with_tmpfs_mounts,
};
pub use selinux::{
    blkid_context, blkid_untrusted_context, fsck_context, fsck_untrusted_context,
    init_file_contexts, set_exec_contexts, FsCreateConGuard,
};
pub use utils::{
    bind_mount, create_device_node, destroy_device_node, force_unmount, is_filesystem_supported,
    prepare_dir, read_metadata, read_metadata_untrusted, read_random_bytes, wipe_block_device,
    FsMetadata,
};
