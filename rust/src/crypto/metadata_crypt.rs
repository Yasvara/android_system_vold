// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `MetadataCrypt` (`dm-default-key`, zRAM writeback, DSU, external volumes)
//! and `vold_sys_shim` C FFI bridge for `libdm`, `fs_mgr`, `libgsi`, and `libselinux`.
//!
//! Mirrors `system/vold/MetadataCrypt.cpp/.h` and preserves SM8735 UFS ICE invariants:
//! - `set_dun = true` (non-legacy `options_format_version = 2`)
//! - `wrappedkey_v0` target flag for both `KeyType::HwWrappedV0` and `KeyType::HwWrapped`
//! - `aes-xts-plain64` (64-byte key) default cipher and `xchacha12,aes-adiantum-plain64` (32-byte)
//! - Logical `/dev/block/mapper/<dm_name>` paths for userdata multi-partition F2FS stability
//! - DSU-safe `Keystore::delete_all_keys()` guard (`ro.gsid.image_running`)

use std::ffi::{c_char, c_int, CStr, CString};
use std::fs::{self, File};
use std::path::Path;
use std::ptr;

use super::key_storage::{
    destroy_key, fsync_parent_directory, KeyAuthentication,
};
use super::key_util::{
    generate_storage_key, prepare_key_for_use, retrieve_or_generate_key, KeyGeneration,
};
use super::keystore2::Keystore;
use super::{
    CryptoError, CryptoResult, CryptoType, KeyBuffer, KeyType, ANDROID_API_Q,
    INVALID_CRYPTO_TYPE, LEGACY_AES_256_XTS, SUPPORTED_METADATA_CRYPTO_TYPES,
};

const DM_NAME_USERDATA: &str = "userdata";
const DM_NAME_ZRAM_WB: &str = "zram_wb";
const PATH_BUF_SIZE: usize = 512;

// DmDeviceState discriminants matching `android::dm::DmDeviceState`
const DM_STATE_INVALID: c_int = 0;
const DM_STATE_SUSPENDED: c_int = 1;

// ============================================================================
// `vold_sys_shim` C FFI Declarations (Android Target)
// ============================================================================

/// C-ABI representation of an `fs_mgr` fstab entry matching `VoldFstabEntry` in `vold_sys_shim.h`.
#[repr(C)]
pub struct VoldSysFstabEntry {
    pub blk_device: [c_char; 256],
    pub mount_point: [c_char; 256],
    pub fs_type: [c_char; 64],
    pub fs_options: [c_char; 256],
    pub label: [c_char; 128],
    pub metadata_key_dir: [c_char; 256],
    pub metadata_encryption: [c_char; 128],
    pub mount_flags: u64,
    pub length: i64,
    pub reserved_size: i64,
    pub partnum: i32,
    pub fs_mgr_flags_mask: u32,
    pub user_device_count: u32,
}

const VOLD_FSTAB_FLAG_WRAPPED_KEY: u32 = 1 << 9;
const VOLD_FSTAB_FLAG_CHECKPOINT_BLK: u32 = 1 << 10;

impl Default for VoldSysFstabEntry {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

/// Safe Rust view of an `fs_mgr` fstab entry.
#[derive(Debug, Clone, Default)]
pub struct FstabEntryInfo {
    pub blk_device: String,
    pub encryption_options: String,
    pub metadata_encryption_options: String,
    pub metadata_key_dir: String,
    pub wrapped_key: bool,
    pub checkpoint_blk: bool,
}

#[cfg(target_os = "android")]
extern "C" {
    fn vold_shim_dm_get_state(dm_name: *const c_char) -> i32;
    fn vold_shim_dm_create_placeholder(dm_name: *const c_char) -> i32;
    fn vold_shim_dm_create_default_key(
        dm_name: *const c_char,
        blk_device: *const c_char,
        nr_sectors: u64,
        cipher_kernel_name: *const c_char,
        hex_key: *const c_char,
        set_dun: bool,
        use_legacy_options_format: bool,
        wrapped_key_v0: bool,
        is_userdata: bool,
        timeout_ms: u64,
        out_path: *mut c_char,
        out_cap: usize,
    ) -> i32;

    fn vold_shim_fstab_get_entry_for_mount_point(
        mount_point: *const c_char,
        fs_type: *const c_char,
        out_entry: *mut VoldSysFstabEntry,
    ) -> i32;
    fn vold_shim_get_userdata_blk_device(out_buf: *mut c_char, out_cap: usize) -> i32;
    fn vold_shim_fs_mgr_do_mount(
        mount_point: *const c_char,
        blk_device: *const c_char,
        needs_checkpoint: bool,
        needs_encrypt: bool,
        fsck_context: *const c_char,
    ) -> i32;
    fn vold_shim_fs_mgr_metadata_encryption_in_progress_file(
        mount_point: *const c_char,
        out_path: *mut c_char,
        out_cap: usize,
    ) -> i32;
    fn vold_shim_fs_mgr_is_f2fs(blk_device: *const c_char) -> bool;
    fn vold_shim_gsi_get_dsu_metadata_key_dir(
        dsu_slot: *const c_char,
        out_dir: *mut c_char,
        out_cap: usize,
    ) -> i32;
}

extern "C" {
    fn unlink(pathname: *const c_char) -> c_int;
    fn chown(pathname: *const c_char, owner: u32, group: u32) -> c_int;
    fn chmod(pathname: *const c_char, mode: u32) -> c_int;
}

fn cbuf_to_string(buf: &[c_char]) -> String {
    unsafe {
        CStr::from_ptr(buf.as_ptr())
            .to_string_lossy()
            .into_owned()
    }
}

// ============================================================================
// Safe Wrappers Over `crate::sys` & `vold_sys_shim` (Shared with `fscrypt.rs` / `key_util.rs`)
// ============================================================================

pub fn get_property(key: &str, default_val: &str) -> String {
    #[cfg(target_os = "android")]
    {
        crate::sys::utils::get_property(key, default_val)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = key;
        default_val.to_string()
    }
}

pub fn get_bool_property(key: &str, default_val: bool) -> bool {
    let val = get_property(key, if default_val { "true" } else { "false" });
    matches!(val.as_str(), "1" | "true" | "y" | "yes" | "on")
}

pub fn get_uint_property(key: &str, default_val: u32) -> u32 {
    let val = get_property(key, "");
    val.parse::<u32>().unwrap_or(default_val)
}

pub fn set_property(key: &str, val: &str) -> CryptoResult<()> {
    #[cfg(target_os = "android")]
    {
        crate::sys::utils::set_property(key, val)
            .map_err(|e| CryptoError::SystemShim(format!("set_property({}={}) failed: {}", key, val, e)))
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (key, val);
        Ok(())
    }
}

pub fn is_fbe_enabled() -> bool {
    get_property("ro.crypto.type", "none") == "file"
}

pub fn get_first_api_level() -> u32 {
    #[cfg(target_os = "android")]
    {
        let board = get_uint_property("ro.board.first_api_level", 0);
        if board != 0 {
            return board;
        }
        let product = get_uint_property("ro.product.first_api_level", 0);
        if product != 0 {
            return product;
        }
        get_uint_property("ro.build.version.sdk", 35)
    }
    #[cfg(not(target_os = "android"))]
    {
        35
    }
}

pub fn cp_needs_checkpoint() -> bool {
    #[cfg(target_os = "android")]
    {
        crate::maint::cp_needs_checkpoint()
    }
    #[cfg(not(target_os = "android"))]
    {
        false
    }
}

pub fn get_userdata_block_device_path() -> CryptoResult<String> {
    #[cfg(target_os = "android")]
    {
        let mut buf = [0 as c_char; PATH_BUF_SIZE];
        if unsafe { vold_shim_get_userdata_blk_device(buf.as_mut_ptr(), buf.len()) } < 0 {
            return Err(CryptoError::SystemShim(
                "failed to get userdata block device path".into(),
            ));
        }
        let s = cbuf_to_string(&buf);
        if s.is_empty() {
            return Err(CryptoError::SystemShim(
                "empty userdata block device path".into(),
            ));
        }
        Ok(s)
    }
    #[cfg(not(target_os = "android"))]
    {
        Err(CryptoError::SystemShim(
            "vold_sys_shim unavailable on host".into(),
        ))
    }
}

pub fn fstab_get_entry(mount_point: &str) -> CryptoResult<FstabEntryInfo> {
    #[cfg(target_os = "android")]
    {
        let cmp = CString::new(mount_point)
            .map_err(|_| CryptoError::invalid("invalid mount_point"))?;
        let mut raw = VoldSysFstabEntry::default();
        if unsafe {
            vold_shim_fstab_get_entry_for_mount_point(cmp.as_ptr(), ptr::null(), &mut raw)
        } != 0
        {
            return Err(CryptoError::SystemShim(format!(
                "no fstab entry for {}",
                mount_point
            )));
        }
        Ok(FstabEntryInfo {
            blk_device: cbuf_to_string(&raw.blk_device),
            encryption_options: cbuf_to_string(&raw.fs_options),
            metadata_encryption_options: cbuf_to_string(&raw.metadata_encryption),
            metadata_key_dir: cbuf_to_string(&raw.metadata_key_dir),
            wrapped_key: (raw.fs_mgr_flags_mask & VOLD_FSTAB_FLAG_WRAPPED_KEY) != 0,
            checkpoint_blk: (raw.fs_mgr_flags_mask & VOLD_FSTAB_FLAG_CHECKPOINT_BLK) != 0,
        })
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = mount_point;
        Err(CryptoError::SystemShim(
            "vold_sys_shim unavailable on host".into(),
        ))
    }
}

pub fn prepare_dir_sys(path: &str, mode: u32, uid: u32, gid: u32) -> CryptoResult<()> {
    #[cfg(target_os = "android")]
    {
        crate::sys::utils::prepare_dir(path, mode, uid, gid, 0)
            .map_err(|e| CryptoError::SystemShim(format!("prepare_dir({}) failed: {}", path, e)))
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (path, mode, uid, gid);
        Ok(())
    }
}

pub fn mkdirs_sync(path: &str, mode: u32) -> CryptoResult<()> {
    #[cfg(target_os = "android")]
    {
        crate::sys::utils::mkdirs_sync(path, mode)
            .map_err(|e| CryptoError::SystemShim(format!("mkdirs_sync({}) failed: {}", path, e)))
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (path, mode);
        Ok(())
    }
}

pub fn delete_dir_contents_and_dir(path: &str) -> CryptoResult<()> {
    if !Path::new(path).exists() {
        return Ok(());
    }
    fs::remove_dir_all(path).map_err(|_| CryptoError::last_os("remove_dir_all"))
}

pub fn bind_mount(source: &str, target: &str) -> CryptoResult<()> {
    #[cfg(target_os = "android")]
    {
        crate::sys::utils::bind_mount(source, target).map_err(|e| {
            CryptoError::SystemShim(format!("bind_mount({} -> {}) failed: {}", source, target, e))
        })
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (source, target);
        Ok(())
    }
}

pub fn set_default_acl_media_rw(path: &str, mode: u32, uid: u32, gid: u32) -> CryptoResult<()> {
    #[cfg(target_os = "android")]
    {
        let cp = CString::new(path).map_err(|_| CryptoError::invalid("invalid path"))?;
        unsafe {
            if chown(cp.as_ptr(), uid, gid) != 0 {
                return Err(CryptoError::last_os(format!("chown({})", path)));
            }
            if chmod(cp.as_ptr(), mode) != 0 {
                return Err(CryptoError::last_os(format!("chmod({})", path)));
            }
        }
        Ok(())
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (path, mode, uid, gid);
        Ok(())
    }
}

pub fn restorecon_recursive(path: &str) -> CryptoResult<()> {
    #[cfg(target_os = "android")]
    {
        // SELINUX_ANDROID_RESTORECON_RECURSE = 4
        crate::sys::selinux::restorecon(path, 4).map_err(|e| {
            CryptoError::SystemShim(format!("restorecon_recursive({}) failed: {}", path, e))
        })
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = path;
        Ok(())
    }
}

// ============================================================================
// Metadata CryptoOptions Parsing (mirrors MetadataCrypt.cpp)
// ============================================================================

/// Parsed `dm-default-key` metadata encryption options (`MetadataCrypt.cpp::CryptoOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetadataCryptoOptions {
    pub cipher: CryptoType,
    pub use_legacy_options_format: bool,
    pub set_dun: bool,
    pub key_type: KeyType,
}

impl Default for MetadataCryptoOptions {
    fn default() -> Self {
        Self {
            cipher: INVALID_CRYPTO_TYPE,
            use_legacy_options_format: false,
            set_dun: true, // Non-legacy driver always sets DUN (SM8735 UFS ICE)
            key_type: KeyType::Raw,
        }
    }
}

impl MetadataCryptoOptions {
    pub fn make_gen(&self) -> KeyGeneration {
        KeyGeneration::new(self.cipher.get_keysize(), true, self.key_type)
    }
}

fn lookup_metadata_cipher(cipher_name: &str) -> Option<CryptoType> {
    if cipher_name.is_empty() {
        return Some(SUPPORTED_METADATA_CRYPTO_TYPES[0]);
    }
    for &c in SUPPORTED_METADATA_CRYPTO_TYPES {
        if c.get_config_name() == Some(cipher_name) {
            return Some(c);
        }
    }
    None
}

/// Parses `[cipher][:wrappedkey_v0|wrappedkey]` (`MetadataCrypt.cpp::parse_options`).
pub fn parse_metadata_options(options_string: &str) -> CryptoResult<MetadataCryptoOptions> {
    let parts: Vec<&str> = options_string.split(':').collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err(CryptoError::invalid(format!(
            "invalid metadata encryption option: {}",
            options_string
        )));
    }
    let cipher = lookup_metadata_cipher(parts[0]).ok_or_else(|| {
        CryptoError::invalid(format!("no metadata cipher named '{}' found", parts[0]))
    })?;
    let mut opts = MetadataCryptoOptions {
        cipher,
        use_legacy_options_format: false,
        set_dun: true,
        key_type: KeyType::Raw,
    };
    if parts.len() == 2 {
        match parts[1] {
            "wrappedkey_v0" => opts.key_type = KeyType::HwWrappedV0,
            "wrappedkey" => opts.key_type = KeyType::HwWrapped,
            other => {
                return Err(CryptoError::invalid(format!(
                    "invalid metadata encryption flag: {}",
                    other
                )));
            }
        }
    }
    Ok(opts)
}

fn get_metadata_crypto_options(data_rec: &FstabEntryInfo) -> CryptoResult<MetadataCryptoOptions> {
    let default_ver = if get_first_api_level() <= ANDROID_API_Q {
        1
    } else {
        2
    };
    let ver = get_uint_property(
        "ro.crypto.dm_default_key.options_format.version",
        default_ver,
    );
    match ver {
        1 => {
            if !data_rec.metadata_encryption_options.is_empty() {
                return Err(CryptoError::invalid(
                    "metadata_encryption options cannot be set in legacy mode",
                ));
            }
            let set_dun = get_bool_property("ro.crypto.set_dun", false);
            if !set_dun && data_rec.checkpoint_blk {
                return Err(CryptoError::invalid(
                    "block checkpoints and metadata encryption require ro.crypto.set_dun",
                ));
            }
            Ok(MetadataCryptoOptions {
                cipher: LEGACY_AES_256_XTS,
                use_legacy_options_format: true,
                set_dun,
                key_type: KeyType::Raw,
            })
        }
        2 => parse_metadata_options(&data_rec.metadata_encryption_options),
        other => Err(CryptoError::invalid(format!(
            "unknown dm_default_key options_format.version: {}",
            other
        ))),
    }
}

// ============================================================================
// RAII EncryptionInProgress Marker
// ============================================================================

struct EncryptionInProgress {
    file_path: String,
    need_cleanup: bool,
}

impl EncryptionInProgress {
    fn new(mount_point: &str) -> CryptoResult<Self> {
        #[cfg(target_os = "android")]
        let file_path = {
            let cmp = CString::new(mount_point)
                .map_err(|_| CryptoError::invalid("invalid mount_point"))?;
            let mut buf = [0 as c_char; PATH_BUF_SIZE];
            if unsafe {
                vold_shim_fs_mgr_metadata_encryption_in_progress_file(
                    cmp.as_ptr(),
                    buf.as_mut_ptr(),
                    buf.len(),
                )
            } < 0
            {
                return Err(CryptoError::SystemShim(
                    "failed to resolve metadata_encryption_in_progress file path".into(),
                ));
            }
            cbuf_to_string(&buf)
        };
        #[cfg(not(target_os = "android"))]
        let file_path = format!("/metadata/vold/encryption_in_progress_{}", mount_point.trim_start_matches('/'));

        Ok(Self {
            file_path,
            need_cleanup: false,
        })
    }

    fn mark(&mut self) -> CryptoResult<()> {
        let _ = File::create(&self.file_path)
            .map_err(|_| CryptoError::last_os(format!("create({})", self.file_path)))?;
        self.need_cleanup = true;
        fsync_parent_directory(&self.file_path)?;
        Ok(())
    }

    fn remove(&mut self) -> CryptoResult<()> {
        self.need_cleanup = false;
        let cp = CString::new(self.file_path.as_str())
            .map_err(|_| CryptoError::invalid("invalid marker path"))?;
        if unsafe { unlink(cp.as_ptr()) } != 0 {
            return Err(CryptoError::last_os(format!("unlink({})", self.file_path)));
        }
        fsync_parent_directory(&self.file_path)?;
        Ok(())
    }
}

impl Drop for EncryptionInProgress {
    fn drop(&mut self) {
        if self.need_cleanup {
            let _ = self.remove();
        }
    }
}

// ============================================================================
// Internal Helpers: read_key, create_crypto_blk_dev
// ============================================================================

fn read_metadata_key(
    metadata_key_dir: &str,
    gen: KeyGeneration,
    first_key: bool,
) -> CryptoResult<KeyBuffer> {
    if metadata_key_dir.is_empty() {
        return Err(CryptoError::invalid("empty metadata_key_dir"));
    }
    let dir = format!("{}/key", metadata_key_dir);
    mkdirs_sync(&dir, 0o700)?;

    let in_dsu = get_bool_property("ro.gsid.image_running", false);
    if !Path::new(&dir).exists() && !in_dsu && first_key {
        let delete_all =
            get_bool_property("ro.crypto.metadata_init_delete_all_keys.enabled", false);
        if delete_all {
            let _ = Keystore::delete_all_keys();
        }
    }

    let tmp = format!("{}/tmp", metadata_key_dir);
    retrieve_or_generate_key(&dir, &tmp, &KeyAuthentication::empty(), gen)
}

fn create_crypto_blk_dev(
    dm_name: &str,
    blk_device: &str,
    key: &KeyBuffer,
    options: &MetadataCryptoOptions,
    is_userdata: bool,
) -> CryptoResult<(String, u64)> {
    #[cfg(target_os = "android")]
    {
        let c_blk = CString::new(blk_device)
            .map_err(|_| CryptoError::invalid("invalid blk_device"))?;
        let mut nr_sec = crate::sys::utils::get_block_dev_512_sectors(blk_device)
            .map_err(|e| CryptoError::SystemShim(format!("unable to measure size of {}: {}", blk_device, e)))?;
        // Align to 4096-byte sectors (8 * 512)
        nr_sec &= !7u64;

        let module_key = prepare_key_for_use(key, options.key_type)?;
        let mut hex_key_buf = module_key.to_hex_key_buffer();
        hex_key_buf.extend_from_slice(&[0u8]); // NUL-terminate inside zeroizing KeyBuffer

        let kernel_cipher = options
            .cipher
            .get_kernel_name()
            .ok_or_else(|| CryptoError::invalid("invalid metadata cipher"))?;
        let c_cipher = CString::new(kernel_cipher)
            .map_err(|_| CryptoError::invalid("invalid cipher kernel_name"))?;
        let c_dm = CString::new(dm_name).map_err(|_| CryptoError::invalid("invalid dm_name"))?;

        // Both HwWrappedV0 and HwWrapped pass "wrappedkey_v0" to dm-default-key (MetadataCrypt.cpp)
        let wrapped_key_v0 = matches!(options.key_type, KeyType::HwWrappedV0 | KeyType::HwWrapped);

        let state = unsafe { vold_shim_dm_get_state(c_dm.as_ptr()) };
        let load_into_suspended = dm_name == DM_NAME_USERDATA && state == DM_STATE_SUSPENDED;
        let timeout_ms: u64 = if load_into_suspended { 20_000 } else { 5_000 };

        let mut out_path = [0 as c_char; PATH_BUF_SIZE];
        let rc = unsafe {
            vold_shim_dm_create_default_key(
                c_dm.as_ptr(),
                c_blk.as_ptr(),
                nr_sec,
                c_cipher.as_ptr(),
                hex_key_buf.as_ptr() as *const c_char,
                options.set_dun,
                options.use_legacy_options_format,
                wrapped_key_v0,
                is_userdata,
                timeout_ms,
                out_path.as_mut_ptr(),
                out_path.len(),
            )
        };
        hex_key_buf.clear();
        if rc != 0 {
            return Err(CryptoError::SystemShim(format!(
                "dm-default-key setup failed for {} (rc={})",
                dm_name, rc
            )));
        }

        let crypto_blkdev = if is_userdata {
            format!("/dev/block/mapper/{}", dm_name)
        } else {
            cbuf_to_string(&out_path)
        };
        Ok((crypto_blkdev, nr_sec))
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (dm_name, blk_device, key, options, is_userdata);
        Err(CryptoError::SystemShim(
            "vold_sys_shim unavailable on host".into(),
        ))
    }
}

// ============================================================================
// Public MetadataCrypt API (Exact Parity with MetadataCrypt.h / MetadataCrypt.cpp)
// ============================================================================

/// Pre-creates a suspended placeholder dm device `"userdata"` during early boot.
pub fn defaultkey_precreate_dm_device() {
    #[cfg(target_os = "android")]
    {
        if let Ok(c_name) = CString::new(DM_NAME_USERDATA) {
            unsafe {
                if vold_shim_dm_get_state(c_name.as_ptr()) == DM_STATE_INVALID {
                    let _ = vold_shim_dm_create_placeholder(c_name.as_ptr());
                }
            }
        }
    }
}

/// Configures an ephemeral `dm-default-key` mapping at `/dev/block/mapper/zram_wb`
/// over the partition named by `mmd.zram.writeback.partition_name`, inheriting `/data`'s
/// metadata encryption options (cipher, `set_dun`, `wrappedkey_v0`).
pub fn setup_zram_writeback_dm_device() {
    let partition_name = get_property("mmd.zram.writeback.partition_name", "");
    if partition_name.is_empty() {
        return;
    }
    let symlink = format!("/dev/block/by-name/{}", partition_name);
    let Ok(real) = fs::canonicalize(&symlink) else {
        return;
    };
    let blk_device = real.to_string_lossy().into_owned();
    let Ok(data_rec) = fstab_get_entry("/data") else {
        return;
    };
    let Ok(options) = get_metadata_crypto_options(&data_rec) else {
        return;
    };
    let Ok(key) = generate_storage_key(options.make_gen()) else {
        return;
    };
    let _ = create_crypto_blk_dev(DM_NAME_ZRAM_WB, &blk_device, &key, &options, false);
}

/// Mounts a metadata-encrypted filesystem (typically `/data`), optionally formatting
/// or encrypting in-place (`MetadataCrypt.cpp::fscrypt_mount_metadata_encrypted`).
#[allow(clippy::too_many_arguments)]
pub fn fscrypt_mount_metadata_encrypted(
    blk_device: &str,
    mount_point: &str,
    needs_encrypt: bool,
    should_format: bool,
    fs_type: &str,
    is_zoned: bool,
    user_devices: &[String],
    device_aliased: &[bool],
    length: i64,
) -> CryptoResult<()> {
    let encrypted_state = get_property("ro.crypto.state", "");
    if !encrypted_state.is_empty() && encrypted_state != "encrypted" {
        return Err(CryptoError::InvalidArgument(format!(
            "unexpected ro.crypto.state: {}",
            encrypted_state
        )));
    }

    let data_rec = fstab_get_entry(mount_point)?;
    let options = get_metadata_crypto_options(&data_rec)?;

    let mut default_metadata_key_dir = data_rec.metadata_key_dir.clone();
    let mut use_subdirs = false;
    if !user_devices.is_empty()
        && (should_format || Path::new(&format!("{}/default", default_metadata_key_dir)).exists())
    {
        default_metadata_key_dir = format!("{}/default", default_metadata_key_dir);
        use_subdirs = true;
    }

    let gen = if needs_encrypt {
        options.make_gen()
    } else {
        KeyGeneration::never_gen()
    };

    let key = read_metadata_key(&default_metadata_key_dir, gen, true)?;
    let (crypto_blkdev, nr_sec) =
        create_crypto_blk_dev(DM_NAME_USERDATA, blk_device, &key, &options, true)?;

    let mut crypto_user_blkdevs = Vec::new();
    if use_subdirs {
        for dev in user_devices {
            let name = Path::new(dev)
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| CryptoError::invalid(format!("invalid user device: {}", dev)))?;
            let sub_key_dir = format!("{}/{}", data_rec.metadata_key_dir, name);
            let sub_key = read_metadata_key(&sub_key_dir, gen, false)?;
            let (sub_crypto, _) = create_crypto_blk_dev(name, dev, &sub_key, &options, true)?;
            crypto_user_blkdevs.push(sub_crypto);
        }
    }

    if needs_encrypt {
        let mut marker = EncryptionInProgress::new(mount_point)?;
        marker.mark()?;

        #[cfg(target_os = "android")]
        {
            if should_format {
                crate::maint::checkpoint::cp_cancel_checkpoint();
                let res = match fs_type {
                    "ext4" => crate::sys::fs_drivers::ext4::format(
                        &crypto_blkdev,
                        0,
                        mount_point,
                        is_fbe_enabled(),
                    ),
                    "f2fs" => crate::sys::fs_drivers::f2fs::format(
                        &crypto_blkdev,
                        is_zoned,
                        &crypto_user_blkdevs,
                        device_aliased,
                        length,
                    ),
                    other => {
                        return Err(CryptoError::invalid(format!(
                            "unknown filesystem type: {}",
                            other
                        )));
                    }
                };
                if let Err(e) = res {
                    return Err(CryptoError::SystemShim(format!(
                        "format of {} ({}) failed: {}",
                        crypto_blkdev, fs_type, e
                    )));
                }
            } else {
                let c_real = CString::new(blk_device)
                    .map_err(|_| CryptoError::invalid("invalid blk_device"))?;
                if !user_devices.is_empty() && unsafe { vold_shim_fs_mgr_is_f2fs(c_real.as_ptr()) } {
                    return Err(CryptoError::invalid(
                        "encrypt_inplace cannot support zoned or userdata_exp f2fs device",
                    ));
                }
                encrypt_inplace_rust(&crypto_blkdev, blk_device, nr_sec)?;
            }
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = (should_format, fs_type, is_zoned, device_aliased, length, nr_sec);
        }

        marker.remove()?;
    }

    // Mount via fs_mgr (shim handles setexeccon(sFsckContext) / setexeccon(nullptr))
    #[cfg(target_os = "android")]
    {
        let c_mp = CString::new(mount_point)
            .map_err(|_| CryptoError::invalid("invalid mount_point"))?;
        let c_crypto = CString::new(crypto_blkdev.as_str())
            .map_err(|_| CryptoError::invalid("invalid crypto_blkdev"))?;
        let c_fsck_ctx = crate::sys::selinux::fsck_context()
            .and_then(|s| CString::new(s).ok());
        let fsck_ptr = c_fsck_ctx
            .as_ref()
            .map(|c| c.as_ptr())
            .unwrap_or(ptr::null());
        let mount_rc = unsafe {
            vold_shim_fs_mgr_do_mount(
                c_mp.as_ptr(),
                c_crypto.as_ptr(),
                cp_needs_checkpoint(),
                needs_encrypt,
                fsck_ptr,
            )
        };
        if mount_rc != 0 {
            return Err(CryptoError::SystemShim(format!(
                "fs_mgr_do_mount({}) failed with rc={}",
                mount_point, mount_rc
            )));
        }
    }

    let _ = set_property("ro.crypto.metadata.enabled", "true");
    Ok(())
}

#[cfg(target_os = "android")]
fn encrypt_inplace_rust(crypto_blkdev: &str, real_blkdev: &str, nr_sec: u64) -> CryptoResult<()> {
    use std::io::{Read, Write};
    let mut src = std::fs::OpenOptions::new()
        .read(true)
        .open(real_blkdev)
        .map_err(|_| CryptoError::last_os(format!("open({})", real_blkdev)))?;
    let mut dst = std::fs::OpenOptions::new()
        .write(true)
        .open(crypto_blkdev)
        .map_err(|_| CryptoError::last_os(format!("open({})", crypto_blkdev)))?;

    let mut remaining = nr_sec.saturating_mul(512);
    let mut buf = vec![0u8; 256 * 1024];
    while remaining > 0 {
        let chunk = (remaining as usize).min(buf.len());
        src.read_exact(&mut buf[..chunk])
            .map_err(|_| CryptoError::last_os("encrypt_inplace read"))?;
        dst.write_all(&buf[..chunk])
            .map_err(|_| CryptoError::last_os("encrypt_inplace write"))?;
        remaining -= chunk as u64;
    }
    dst.sync_all()
        .map_err(|_| CryptoError::last_os("encrypt_inplace fsync"))?;
    Ok(())
}

/// Returns `KeyGeneration` for adoptable external volume metadata encryption.
pub fn defaultkey_volume_keygen() -> CryptoResult<KeyGeneration> {
    let raw = get_property("ro.crypto.volume.metadata.encryption", "");
    let opts = parse_metadata_options(&raw)?;
    Ok(opts.make_gen())
}

/// Sets up a `dm-default-key` device for an adoptable external storage volume.
pub fn defaultkey_setup_ext_volume(
    label: &str,
    blk_device: &str,
    key: &KeyBuffer,
) -> CryptoResult<String> {
    let raw = get_property("ro.crypto.volume.metadata.encryption", "");
    let opts = parse_metadata_options(&raw)?;
    let (crypto_blkdev, _) = create_crypto_blk_dev(label, blk_device, key, &opts, false)?;
    Ok(crypto_blkdev)
}

/// Destroys the metadata encryption key directory for a DSU slot (`libgsi`).
pub fn destroy_dsu_metadata_key(dsu_slot: &str) -> CryptoResult<()> {
    #[cfg(target_os = "android")]
    let dsu_dir = {
        let c_slot = CString::new(dsu_slot)
            .map_err(|_| CryptoError::invalid("invalid dsu_slot"))?;
        let mut buf = [0 as c_char; PATH_BUF_SIZE];
        if unsafe {
            vold_shim_gsi_get_dsu_metadata_key_dir(c_slot.as_ptr(), buf.as_mut_ptr(), buf.len())
        } < 0
        {
            return Err(CryptoError::SystemShim(format!(
                "failed to get DSU metadata key dir for slot {}",
                dsu_slot
            )));
        }
        cbuf_to_string(&buf)
    };
    #[cfg(not(target_os = "android"))]
    let dsu_dir = format!("/metadata/gsi/dsu/{}/metadata_encryption", dsu_slot);

    if !Path::new(&dsu_dir).exists() {
        return Ok(());
    }

    // Guard: never destroy host OS /data metadata key directory
    if let Ok(data_rec) = fstab_get_entry("/data") {
        if dsu_dir == data_rec.metadata_key_dir {
            return Err(CryptoError::InvalidArgument(format!(
                "refusing to destroy DSU metadata_key_dir identical to host OS: {}",
                dsu_dir
            )));
        }
    }

    let mut first_err: Option<CryptoError> = None;
    for suffix in ["/key", "/tmp"] {
        let key_path = format!("{}{}", dsu_dir, suffix);
        if Path::new(&key_path).exists() {
            if let Err(e) = destroy_key(&key_path) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if let Some(e) = first_err {
        return Err(e);
    }

    delete_dir_contents_and_dir(&dsu_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm8735_metadata_options_preserve_set_dun_and_wrappedkey_v0() {
        let opts = parse_metadata_options("aes-256-xts:wrappedkey_v0").unwrap();
        assert_eq!(opts.cipher.get_kernel_name(), Some("aes-xts-plain64"));
        assert_eq!(opts.cipher.get_keysize(), 64);
        assert_eq!(opts.key_type, KeyType::HwWrappedV0);
        assert!(opts.set_dun);
        assert!(!opts.use_legacy_options_format);

        let default_opts = parse_metadata_options("").unwrap();
        assert_eq!(default_opts.cipher.get_kernel_name(), Some("aes-xts-plain64"));
        assert_eq!(default_opts.key_type, KeyType::Raw);
        assert!(default_opts.set_dun);

        let adiantum_opts = parse_metadata_options("adiantum").unwrap();
        assert_eq!(
            adiantum_opts.cipher.get_kernel_name(),
            Some("xchacha12,aes-adiantum-plain64")
        );
        assert_eq!(adiantum_opts.cipher.get_keysize(), 32);
    }
}
