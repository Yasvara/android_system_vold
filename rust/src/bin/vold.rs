// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `vold` daemon entry point (`bin/vold.rs`).
//!
//! Preserves exact AOSP `main.cpp` startup ordering (CRITICAL b/34278978 deadlock
//! prevention) and never panics on recoverable paths (`vold.rc` carries
//! `reboot_on_failure reboot,vold-failed`):
//!
//! 1. Early-boot `VoldLogger` (`/dev/kmsg` mirroring for WARN/ERROR until
//!    `/data/misc/vold` exists AND `crypto::fscrypt::is_init_user0_done()`)
//! 2. `umask(0)` and supported filesystem probe logging
//! 3. `parse_args` (`--blkid_context`, `--blkid_untrusted_context`,
//!    `--fsck_context`, `--fsck_untrusted_context`)
//! 4. SELinux file-contexts handle initialization (`sys::selinux::init_file_contexts`)
//! 5. `mkdir("/dev/block/vold", 0o755)` + kernel log level 6 (`klog_set_level(6)`)
//! 6. `VolumeManager::instance()` + `NetlinkManager::instance()`, `vold.debug` check
//! 7. `VolumeManager::start()`
//! 8. `process_config(vm)` via `vold_sys_shim` (`libfs_mgr` default fstab)
//! 9. `VoldNativeService::start()` (`"vold"` + NDK Binder threadpool)
//! 10. `VendorVoldNativeService::try_start()` (`"android.system.vold.IVold/default"`)
//! 11. `NetlinkManager::start()`
//! 12. **AFTER listeners are running** (b/34278978): set `vold.has_adoptable`,
//!     `vold.has_quota`, `vold.has_reserved`, `vold.has_compress`
//! 13. `coldboot("/sys/block")` via iterative Rust sysfs uevent walker
//! 14. `ABinderProcess_joinThreadPool()`

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::env;
use std::ffi::{c_char, c_int, c_uint, CStr};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use vold_rs::service::native_service::VoldNativeService;
use vold_rs::service::vendor_service::VendorVoldNativeService;
use vold_rs::sys::selinux::{init_file_contexts, set_exec_contexts};
use vold_rs::sys::utils::{get_bool_property, is_filesystem_supported, set_property};
use vold_rs::vold_daemon_rs::coldboot_trigger_iterative;

// ============================================================================
// Raw POSIX / Android liblog / vold_sys_shim FFI
// ============================================================================

const F_OK: c_int = 0;
const ANDROID_LOG_DEBUG: c_int = 3;
const ANDROID_LOG_INFO: c_int = 4;
const ANDROID_LOG_WARN: c_int = 5;
const ANDROID_LOG_ERROR: c_int = 6;

const VOLD_SHIM_MAX_STR: usize = 256;
const VOLD_FSTAB_FLAG_VOLD_MANAGED: u32 = 1 << 0;
const VOLD_FSTAB_FLAG_NONREMOVABLE: u32 = 1 << 1;
const VOLD_FSTAB_FLAG_NO_EMULATED_SD: u32 = 1 << 2;
const VOLD_FSTAB_FLAG_ENCRYPTABLE: u32 = 1 << 3;
const VOLD_FSTAB_FLAG_QUOTA: u32 = 1 << 4;
const VOLD_FSTAB_FLAG_FS_COMPRESS: u32 = 1 << 5;
const VOLD_FSTAB_FLAG_LOGICAL: u32 = 1 << 6;
const VOLD_FSTAB_FLAG_NO_FAIL: u32 = 1 << 7;

// Disk::Flags parity with model/Disk.h
const DISK_FLAG_ADOPTABLE: i32 = 1 << 0;
const DISK_FLAG_DEFAULT_PRIMARY: i32 = 1 << 1;
const DISK_FLAG_NON_REMOVABLE: i32 = 1 << 4;

#[repr(C)]
#[derive(Clone)]
struct VoldFstabEntry {
    blk_device: [c_char; VOLD_SHIM_MAX_STR],
    mount_point: [c_char; VOLD_SHIM_MAX_STR],
    fs_type: [c_char; 64],
    fs_options: [c_char; VOLD_SHIM_MAX_STR],
    label: [c_char; 128],
    metadata_key_dir: [c_char; VOLD_SHIM_MAX_STR],
    metadata_encryption: [c_char; 128],
    mount_flags: u64,
    length: i64,
    reserved_size: i64,
    partnum: i32,
    fs_mgr_flags_mask: u32,
    user_device_count: u32,
}

impl Default for VoldFstabEntry {
    fn default() -> Self {
        Self {
            blk_device: [0; VOLD_SHIM_MAX_STR],
            mount_point: [0; VOLD_SHIM_MAX_STR],
            fs_type: [0; 64],
            fs_options: [0; VOLD_SHIM_MAX_STR],
            label: [0; 128],
            metadata_key_dir: [0; VOLD_SHIM_MAX_STR],
            metadata_encryption: [0; 128],
            mount_flags: 0,
            length: 0,
            reserved_size: 0,
            partnum: 0,
            fs_mgr_flags_mask: 0,
            user_device_count: 0,
        }
    }
}

extern "C" {
    fn umask(mask: c_uint) -> c_uint;
    fn mkdir(pathname: *const c_char, mode: c_uint) -> c_int;
    fn access(pathname: *const c_char, mode: c_int) -> c_int;
    fn klogctl(type_: c_int, bufp: *mut c_char, len: c_int) -> c_int;

    #[cfg(target_os = "android")]
    fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;

    #[cfg(target_os = "android")]
    fn vold_shim_fstab_read_default() -> i32;
    #[cfg(target_os = "android")]
    fn vold_shim_fstab_count() -> usize;
    #[cfg(target_os = "android")]
    fn vold_shim_fstab_get_entry(index: usize, out_entry: *mut VoldFstabEntry) -> i32;
    #[cfg(target_os = "android")]
    fn vold_shim_fstab_update_logical_partition(index: usize) -> i32;
}

// ============================================================================
// VoldLogger (logd + early-boot /dev/kmsg mirroring)
// ============================================================================

static EARLY_BOOT_DONE: AtomicBool = AtomicBool::new(false);

fn c_str_from_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
}

fn vold_log(prio: c_int, msg: &str) {
    #[cfg(target_os = "android")]
    {
        if let Ok(c_msg) = std::ffi::CString::new(msg) {
            unsafe {
                let _ = __android_log_write(prio, b"vold\0".as_ptr() as *const c_char, c_msg.as_ptr());
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = eprintln!("vold[{}]: {}", prio, msg);
    }

    if prio >= ANDROID_LOG_WARN && !EARLY_BOOT_DONE.load(Ordering::Relaxed) {
        let data_misc_ready =
            unsafe { access(b"/data/misc/vold\0".as_ptr() as *const c_char, F_OK) == 0 };
        if data_misc_ready
            && vold_rs::crypto::fscrypt::FSCRYPT_INIT_USER0_DONE.load(Ordering::Acquire)
        {
            EARLY_BOOT_DONE.store(true, Ordering::Relaxed);
            return;
        }
        let kmsg_lvl = if prio >= ANDROID_LOG_ERROR { 3 } else { 4 };
        if let Ok(mut f) = OpenOptions::new().write(true).open("/dev/kmsg") {
            let _ = writeln!(f, "<{}>vold: {}", kmsg_lvl, msg);
        }
    }
}

#[inline]
fn log_debug(msg: &str) {
    vold_log(ANDROID_LOG_DEBUG, msg);
}

#[inline]
fn log_info(msg: &str) {
    vold_log(ANDROID_LOG_INFO, msg);
}

#[inline]
fn log_error(msg: &str) {
    vold_log(ANDROID_LOG_ERROR, msg);
}

// ============================================================================
// CLI Argument Parsing (mirrors main.cpp::parse_args)
// ============================================================================

#[derive(Default)]
struct CliContexts {
    blkid: Option<String>,
    blkid_untrusted: Option<String>,
    fsck: Option<String>,
    fsck_untrusted: Option<String>,
}

fn parse_args() -> Result<CliContexts, String> {
    let mut ctx = CliContexts::default();
    let mut iter = env::args().skip(1);

    while let Some(arg) = iter.next() {
        let (key, val) = if let Some((k, v)) = arg.split_once('=') {
            (k.to_string(), Some(v.to_string()))
        } else {
            (arg, None)
        };
        let next_val = |v: Option<String>, it: &mut std::iter::Skip<env::Args>| {
            v.or_else(|| it.next())
        };
        match key.as_str() {
            "--blkid_context" => ctx.blkid = next_val(val, &mut iter),
            "--blkid_untrusted_context" => ctx.blkid_untrusted = next_val(val, &mut iter),
            "--fsck_context" => ctx.fsck = next_val(val, &mut iter),
            "--fsck_untrusted_context" => ctx.fsck_untrusted = next_val(val, &mut iter),
            _ => {}
        }
    }

    if ctx.blkid.is_none()
        || ctx.blkid_untrusted.is_none()
        || ctx.fsck.is_none()
        || ctx.fsck_untrusted.is_none()
    {
        return Err("Missing required SELinux context arguments (--blkid_context, --blkid_untrusted_context, --fsck_context, --fsck_untrusted_context)".to_string());
    }
    Ok(ctx)
}

// ============================================================================
// Fstab Configuration Processing (mirrors main.cpp::process_config)
// ============================================================================

#[derive(Default)]
struct VoldConfigs {
    has_adoptable: bool,
    has_quota: bool,
    has_reserved: bool,
    has_compress: bool,
}

fn process_config(configs: &mut VoldConfigs) -> Result<(), i32> {
    #[cfg(target_os = "android")]
    unsafe {
        let rc = vold_shim_fstab_read_default();
        if rc != 0 {
            log_error("Failed to open default fstab");
            return Err(rc);
        }

        let count = vold_shim_fstab_count();
        let vm = vold_rs::volume::VolumeManager::instance();
        let default_primary_debug = get_bool_property("vold.debug.default_primary", false);

        for i in 0..count {
            let mut entry = VoldFstabEntry::default();
            if vold_shim_fstab_get_entry(i, &mut entry) != 0 {
                continue;
            }

            let mask = entry.fs_mgr_flags_mask;
            if (mask & VOLD_FSTAB_FLAG_QUOTA) != 0 {
                configs.has_quota = true;
            }
            if entry.reserved_size > 0 {
                configs.has_reserved = true;
            }
            if (mask & VOLD_FSTAB_FLAG_FS_COMPRESS) != 0 {
                configs.has_compress = true;
            }

            if (mask & VOLD_FSTAB_FLAG_LOGICAL) != 0 {
                let upd = vold_shim_fstab_update_logical_partition(i);
                if upd != 0 && (mask & VOLD_FSTAB_FLAG_NO_FAIL) == 0 {
                    let blk = c_str_from_buf(&entry.blk_device);
                    log_error(&format!("Could not find logical partition {}", blk));
                    return Err(upd);
                }
                let _ = vold_shim_fstab_get_entry(i, &mut entry);
            }

            let mount_point = c_str_from_buf(&entry.mount_point);
            let metadata_key_dir = c_str_from_buf(&entry.metadata_key_dir);
            if mount_point == "/data" && !metadata_key_dir.is_empty() {
                // Pre-populate userdata dm-devices since uevents are asynchronous (b/198405417).
                let _ = vold_rs::crypto::metadata_crypt::defaultkey_precreate_dm_device();
            }

            if (mask & VOLD_FSTAB_FLAG_VOLD_MANAGED) != 0 {
                let sys_pattern = c_str_from_buf(&entry.blk_device);
                let fstype = c_str_from_buf(&entry.fs_type);
                let mntopts = c_str_from_buf(&entry.fs_options);
                let nickname = c_str_from_buf(&entry.label);
                let partnum = entry.partnum;
                let mut flags = 0i32;

                if (mask & VOLD_FSTAB_FLAG_ENCRYPTABLE) != 0 {
                    flags |= DISK_FLAG_ADOPTABLE;
                    configs.has_adoptable = true;
                }
                if (mask & VOLD_FSTAB_FLAG_NO_EMULATED_SD) != 0 || default_primary_debug {
                    flags |= DISK_FLAG_DEFAULT_PRIMARY;
                }
                if (mask & VOLD_FSTAB_FLAG_NONREMOVABLE) != 0 {
                    flags |= DISK_FLAG_NON_REMOVABLE;
                }

                vm.add_disk_source(std::sync::Arc::new(vold_rs::volume::manager::DiskSource::new(
                    sys_pattern,
                    nickname,
                    partnum,
                    flags,
                    fstype,
                    mntopts,
                )));
            }
        }
        Ok(())
    }

    #[cfg(not(target_os = "android"))]
    {
        let _ = configs;
        Ok(())
    }
}

// ============================================================================
// Daemon Entry Point
// ============================================================================

fn main() -> ExitCode {
    // Install panic hook that logs to /dev/kmsg instead of silently aborting.
    std::panic::set_hook(Box::new(|info| {
        log_error(&format!("FATAL panic in vold: {}", info));
    }));

    // Standard daemon umask(0) before creating device nodes / directories.
    unsafe {
        let _ = umask(0);
    }

    log_info("Vold 3.0 (the awakening - Pure Rust) firing up");

    let mut supported = String::from("Detected support for:");
    for fs in ["exfat", "ext4", "f2fs", "iso9660", "ntfs", "udf", "vfat"] {
        if is_filesystem_supported(fs) {
            supported.push(' ');
            supported.push_str(fs);
        }
    }
    log_debug(&supported);

    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            log_error(&e);
            return ExitCode::from(1);
        }
    };
    set_exec_contexts(
        cli.blkid,
        cli.blkid_untrusted,
        cli.fsck,
        cli.fsck_untrusted,
    );

    if let Err(e) = init_file_contexts() {
        log_error(&format!("Failed to get SELinux file contexts handle: {}", e));
        return ExitCode::from(1);
    }

    unsafe {
        let _ = mkdir(b"/dev/block/vold\0".as_ptr() as *const c_char, 0o755);
        // klog_set_level(6): SYSLOG_ACTION_CONSOLE_LEVEL = 8
        let _ = klogctl(8, std::ptr::null_mut(), 6);
    }

    let vm = vold_rs::volume::VolumeManager::instance();
    let nm = vold_rs::volume::NetlinkManager::instance();

    // Wire cross-subsystem CheckpointCryptoHook (deferred Keystore + CE key fixation).
    struct VoldCheckpointCryptoHook;
    impl vold_rs::maint::CheckpointCryptoHook for VoldCheckpointCryptoHook {
        fn deferred_commit_keystore_keys(&self) {
            vold_rs::crypto::key_storage::deferred_commit_keystore_keys();
        }
        fn deferred_fixate_ce_keys(&self) {
            vold_rs::crypto::fscrypt::fscrypt_deferred_fixate_ce_keys();
        }
        fn with_crypt_lock(&self, f: &mut dyn FnMut()) {
            let _guard = vold_rs::volume::VolumeManager::instance().crypt_lock();
            f();
        }
    }
    vold_rs::maint::register_checkpoint_crypto_hook(std::sync::Arc::new(VoldCheckpointCryptoHook));

    if get_bool_property("vold.debug", false) {
        vm.set_debug(true);
    }

    if let Err(e) = vm.start() {
        log_error(&format!("Unable to start VolumeManager: {}", e));
        return ExitCode::from(1);
    }

    let mut configs = VoldConfigs::default();
    if let Err(e) = process_config(&mut configs) {
        log_error(&format!(
            "Error reading configuration (rc={})... continuing anyways",
            e
        ));
    }

    if let Err(e) = VoldNativeService::start() {
        log_error(&format!("Unable to start VoldNativeService (rc={})", e));
        return ExitCode::from(1);
    }
    log_debug("VoldNativeService::start() completed OK");

    if let Err(e) = VendorVoldNativeService::try_start() {
        log_error(&format!("Unable to start VendorVoldNativeService (rc={})", e));
        return ExitCode::from(1);
    }
    log_debug("VendorVoldNativeService::try_start() completed OK");

    {
        struct StaticVmSink;
        impl vold_rs::volume::BlockEventSink for StaticVmSink {
            fn handle_block_event(&self, evt: &vold_rs::volume::NetlinkEvent) {
                vold_rs::volume::VolumeManager::instance().handle_block_event(evt);
            }
        }
        let mut nm_guard = nm.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = nm_guard.start(std::sync::Arc::new(StaticVmSink)) {
            log_error(&format!("Unable to start NetlinkManager: {}", e));
            return ExitCode::from(1);
        }
    }

    // CRITICAL (b/34278978): These properties MUST be set AFTER binder & netlink
    // listeners are started to avoid a deadlock between init and vold.
    let _ = set_property("vold.has_adoptable", if configs.has_adoptable { "1" } else { "0" });
    let _ = set_property("vold.has_quota", if configs.has_quota { "1" } else { "0" });
    let _ = set_property("vold.has_reserved", if configs.has_reserved { "1" } else { "0" });
    let _ = set_property("vold.has_compress", if configs.has_compress { "1" } else { "0" });

    // Coldboot /sys/block so flash drives connected before vold launched are discovered.
    if let Err(errno) = coldboot_trigger_iterative(Path::new("/sys/block")) {
        log_error(&format!("coldboot(/sys/block) failed: errno={}", errno));
    }

    #[cfg(target_os = "android")]
    unsafe {
        vold_rs::service::ABinderProcess_joinThreadPool();
    }

    log_info("vold shutting down");
    ExitCode::SUCCESS
}
