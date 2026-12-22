// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `FsCrypt` user0 / CE / DE key and storage lifecycle engine for Android 17 `vold`
//! (`FsCrypt.cpp/.h`).
//!
//! Preserves all SM8735 UFS ICE and dirty-flash invariants:
//! - `wrappedkey_v0` + `inlinecrypt_optimized` (`FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64`) + `v2`
//! - Exact on-disk paths: `/data/unencrypted/{key,temp,mode,ref,per_boot_ref}`,
//!   `/data/misc/vold/user_keys/{de/<uid>,ce/<uid>/current|cx%010u,temp}`,
//!   `/data/misc/vold/volume_keys/<uuid>/secdiscardable`
//! - Atomic `.new` directory creation + casefold workaround (`tmp_dir + "/subdir"` lookup)
//! - Checkpoint-aware deferred CE key fixation (`fscrypt_deferred_fixate_ce_keys`)
//! - `setup_zram_writeback_dm_device()` invoked right after `fscrypt_init_user0` completes

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, CString};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::fscrypt_ioctl::{
    ensure_policy, FSCRYPT_MAX_KEY_SIZE, FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32,
};
use super::key_storage::{
    create_secdiscardable, destroy_key, fsync_directory, read_secdiscardable, rename_key_dir,
    run_secdiscard_single, store_key_atomically, write_bytes_to_file, KeyAuthentication,
};
use super::key_util::{
    evict_key, generate_storage_key, install_key, prepare_key_for_use, retrieve_key,
    retrieve_or_generate_key, KeyGeneration,
};
use super::metadata_crypt::{
    bind_mount, cp_needs_checkpoint, delete_dir_contents_and_dir, fstab_get_entry,
    get_first_api_level, get_property, is_fbe_enabled, mkdirs_sync, prepare_dir_sys,
    restorecon_recursive, set_default_acl_media_rw, setup_zram_writeback_dm_device,
};
use super::{
    CryptoError, CryptoResult, EncryptionOptions, EncryptionPolicy, KeyBuffer, KeyType,
    ANDROID_API_Q, ANDROID_API_V, DATA_MNT_POINT, FSCRYPT_KEY_MODE, FSCRYPT_KEY_PER_BOOT_REF,
    FSCRYPT_KEY_REF, FSCRYPT_UNENCRYPTED_FOLDER, METADATA_MNT_POINT,
};

// ============================================================================
// Android Storage Constants & UIDs/GIDs
// ============================================================================

pub type UserId = u32;

pub const STORAGE_FLAG_DE: i32 = 1 << 0;
pub const STORAGE_FLAG_CE: i32 = 1 << 1;

const AID_ROOT: u32 = 0;
const AID_SYSTEM: u32 = 1000;
const AID_MEDIA_RW: u32 = 1023;
const AID_MISC: u32 = 9998;

const DEVICE_KEY_DIR: &str = "/data/unencrypted";
const DEVICE_KEY_PATH: &str = "/data/unencrypted/key";
const DEVICE_KEY_TEMP: &str = "/data/unencrypted/temp";

const USER_KEY_DIR: &str = "/data/misc/vold/user_keys";
const USER_KEY_TEMP: &str = "/data/misc/vold/user_keys/temp";
const SYSTEMWIDE_VOLUME_KEY_DIR: &str = "/data/misc/vold/volume_keys";
const PREPARE_SUBDIRS_PATH: &str = "/system/bin/vold_prepare_subdirs";

const DATA_DATA_DIR: &str = "/data/data";
const DATA_USER_0_DIR: &str = "/data/user/0";
const MEDIA_OBB_DIR: &str = "/data/media/obb";

const ENOENT: i32 = 2;

extern "C" {
    fn rmdir(pathname: *const c_char) -> c_int;
    fn rename(oldpath: *const c_char, newpath: *const c_char) -> c_int;
    fn unlink(pathname: *const c_char) -> c_int;
}

// ============================================================================
// Global FsCrypt State (Protected by Mutex)
// ============================================================================

#[derive(Default, Clone)]
struct UserPolicies {
    internal: EncryptionPolicy,
    adoptable: BTreeMap<String, EncryptionPolicy>,
}

#[derive(Default)]
struct FsCryptState {
    data_options: EncryptionOptions,
    device_policy: EncryptionPolicy,
    ephemeral_users: BTreeSet<UserId>,
    new_ce_keys: BTreeMap<UserId, KeyBuffer>,
    deferred_fixations: BTreeMap<String, String>,
    ce_policies: BTreeMap<UserId, UserPolicies>,
    de_policies: BTreeMap<UserId, UserPolicies>,
}

static STATE: Mutex<Option<FsCryptState>> = Mutex::new(None);
pub static FSCRYPT_INIT_USER0_DONE: AtomicBool = AtomicBool::new(false);

fn with_state<T>(f: impl FnOnce(&mut FsCryptState) -> CryptoResult<T>) -> CryptoResult<T> {
    let mut guard = STATE
        .lock()
        .map_err(|_| CryptoError::Internal("fscrypt global state lock poisoned".into()))?;
    let st = guard.get_or_insert_with(FsCryptState::default);
    f(st)
}

// ============================================================================
// Path Builders (Exact Parity with vold/Utils.cpp)
// ============================================================================

#[inline]
fn build_data_path(volume_uuid: &str) -> String {
    if volume_uuid.is_empty() {
        "/data".to_string()
    } else {
        format!("/mnt/expand/{}", volume_uuid)
    }
}

#[inline]
fn build_data_system_legacy_path(user_id: UserId) -> String {
    format!("/data/system/users/{}", user_id)
}

#[inline]
fn build_data_profiles_de_path(user_id: UserId) -> String {
    format!("/data/misc/profiles/cur/{}", user_id)
}

#[inline]
fn build_data_system_de_path(user_id: UserId) -> String {
    format!("/data/system_de/{}", user_id)
}

#[inline]
fn build_data_system_ce_path(user_id: UserId) -> String {
    format!("/data/system_ce/{}", user_id)
}

#[inline]
fn build_data_vendor_de_path(user_id: UserId) -> String {
    format!("/data/vendor_de/{}", user_id)
}

#[inline]
fn build_data_vendor_ce_path(user_id: UserId) -> String {
    format!("/data/vendor_ce/{}", user_id)
}

#[inline]
fn build_data_misc_de_path(volume_uuid: &str, user_id: UserId) -> String {
    format!("{}/misc_de/{}", build_data_path(volume_uuid), user_id)
}

#[inline]
fn build_data_misc_ce_path(volume_uuid: &str, user_id: UserId) -> String {
    format!("{}/misc_ce/{}", build_data_path(volume_uuid), user_id)
}

#[inline]
fn build_data_media_ce_path(volume_uuid: &str, user_id: UserId) -> String {
    format!("{}/media/{}", build_data_path(volume_uuid), user_id)
}

#[inline]
fn build_data_user_de_path(volume_uuid: &str, user_id: UserId) -> String {
    format!("{}/user_de/{}", build_data_path(volume_uuid), user_id)
}

#[inline]
fn build_data_user_ce_path(volume_uuid: &str, user_id: UserId) -> String {
    if volume_uuid.is_empty() && user_id == 0 {
        DATA_DATA_DIR.to_string()
    } else {
        format!("{}/user/{}", build_data_path(volume_uuid), user_id)
    }
}

#[inline]
fn get_de_key_path(user_id: UserId) -> String {
    format!("{}/de/{}", USER_KEY_DIR, user_id)
}

#[inline]
fn get_ce_key_directory_path(user_id: UserId) -> String {
    format!("{}/ce/{}", USER_KEY_DIR, user_id)
}

#[inline]
fn get_ce_key_current_path(directory_path: &str) -> String {
    format!("{}/current", directory_path)
}

#[inline]
fn volkey_path(misc_path: &str, volume_uuid: &str) -> String {
    format!("{}/vold/volume_keys/{}/default", misc_path, volume_uuid)
}

#[inline]
fn volume_secdiscardable_path(volume_uuid: &str) -> String {
    format!(
        "{}/{}/secdiscardable",
        SYSTEMWIDE_VOLUME_KEY_DIR, volume_uuid
    )
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn make_gen(options: &EncryptionOptions) -> KeyGeneration {
    if options.version == 0 {
        return KeyGeneration::never_gen();
    }
    KeyGeneration::new(FSCRYPT_MAX_KEY_SIZE, true, options.key_type)
}

/// Lists CE key subdirectories (`c*`), sorted newest-first (`reverse` lexicographical).
fn get_ce_key_paths(directory_path: &str) -> Vec<String> {
    let Ok(entries) = fs::read_dir(directory_path) else {
        return Vec::new();
    };
    let mut result = Vec::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if !ft.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with('c') {
            continue;
        }
        result.push(format!("{}/{}", directory_path, name_str));
    }
    result.sort();
    result.reverse();
    result
}

fn get_ce_key_new_path(directory_path: &str, paths: &[String]) -> CryptoResult<String> {
    if paths.is_empty() {
        return Ok(get_ce_key_current_path(directory_path));
    }
    for i in 0u32..u32::MAX {
        let candidate = format!("{}/cx{:010}", directory_path, i);
        if paths[0] < candidate {
            return Ok(candidate);
        }
    }
    Err(CryptoError::KeyStorage(
        "exhausted CE key candidate names".into(),
    ))
}

fn fixate_user_ce_key(
    directory_path: &str,
    to_fix: &str,
    paths: &[String],
) -> CryptoResult<()> {
    let mut need_sync = false;
    for other in paths {
        if other != to_fix {
            let _ = destroy_key(other);
            need_sync = true;
        }
    }
    let current_path = get_ce_key_current_path(directory_path);
    if to_fix != current_path {
        rename_key_dir(to_fix, &current_path)?;
        need_sync = true;
    }
    if need_sync {
        fsync_directory(directory_path)?;
    }
    Ok(())
}

fn read_and_fixate_user_ce_key(
    st: &mut FsCryptState,
    user_id: UserId,
    auth: &KeyAuthentication,
) -> CryptoResult<KeyBuffer> {
    let dir_path = get_ce_key_directory_path(user_id);
    let paths = get_ce_key_paths(&dir_path);
    for ce_key_path in &paths {
        if let Ok(key) = retrieve_key(ce_key_path, auth) {
            st.deferred_fixations.remove(&dir_path);
            let _ = fixate_user_ce_key(&dir_path, ce_key_path, &paths);
            return Ok(key);
        }
    }
    Err(CryptoError::KeyStorage(format!(
        "failed to find working CE key for user {}",
        user_id
    )))
}

/// Checks whether storage hardware is limited to 32-bit DUN (`emmc_optimized` gate).
/// On SM8735 UFS ICE, `max_dun_bits` is 64 (or 256), so `emmc_optimized` is rejected.
fn does_hardware_support_only_32_dun_bits(blk_device: &str) -> bool {
    let real_path = fs::canonicalize(blk_device)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| blk_device.to_string());
    let name = Path::new(&real_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    if get_first_api_level() >= ANDROID_API_V {
        let mut sysfs = format!("/sys/class/block/{}/queue/crypto/max_dun_bits", name);
        if !Path::new(&sysfs).exists() {
            sysfs = format!("/sys/class/block/{}/../queue/crypto/max_dun_bits", name);
        }
        if Path::new(&sysfs).exists() {
            if let Ok(val) = fs::read_to_string(&sysfs) {
                return val.trim() == "32";
            }
            return false;
        }
        return false;
    }

    name.starts_with("mmcblk") || name.starts_with("vd")
}

fn init_data_file_encryption_options(st: &mut FsCryptState) -> CryptoResult<()> {
    let entry = fstab_get_entry(DATA_MNT_POINT)?;
    let first_api = get_first_api_level();
    let mut opts = EncryptionOptions::parse_for_api_level(first_api, &entry.encryption_options)?;

    if (opts.flags & FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32) != 0
        && !does_hardware_support_only_32_dun_bits(&entry.blk_device)
    {
        return Err(CryptoError::InvalidArgument(
            "emmc_optimized (IV_INO_LBLK_32) is only allowed on 32-bit DUN hardware".into(),
        ));
    }

    if opts.version == 1 {
        opts.key_type = if entry.wrapped_key {
            KeyType::HwWrappedV0
        } else {
            KeyType::Raw
        };
    }

    st.data_options = opts;
    Ok(())
}

fn install_storage_key(
    mountpoint: &str,
    options: &EncryptionOptions,
    lt_key: &KeyBuffer,
) -> CryptoResult<EncryptionPolicy> {
    if options.version == 0 {
        return Err(CryptoError::InvalidArgument(
            "EncryptionOptions not initialized".into(),
        ));
    }
    let kernel_key = prepare_key_for_use(lt_key, options.key_type)?;
    install_key(mountpoint, options, &kernel_key)
}

fn get_volume_file_encryption_options() -> CryptoResult<EncryptionOptions> {
    let first_api = get_first_api_level();
    let contents_mode = get_property("ro.crypto.volume.contents_mode", "");
    let default_fn = if first_api > ANDROID_API_Q {
        ""
    } else {
        "aes-256-heh"
    };
    let filenames_mode = get_property("ro.crypto.volume.filenames_mode", default_fn);
    let default_opts = format!("{}:{}", contents_mode, filenames_mode);
    let options_string = get_property("ro.crypto.volume.options", &default_opts);
    let opts = EncryptionOptions::parse_for_api_level(first_api, &options_string)?;
    if (opts.flags & FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32) != 0 {
        return Err(CryptoError::InvalidArgument(
            "emmc_optimized is not allowed in ro.crypto.volume.options".into(),
        ));
    }
    Ok(opts)
}

fn prepare_dir(dir: &str, mode: u32, uid: u32, gid: u32) -> CryptoResult<()> {
    prepare_dir_sys(dir, mode, uid, gid)
}

/// Prepares `dir` and sets or verifies its fscrypt `policy`.
/// When creating a new directory, stages under `dir + ".new"` and atomically renames
/// after `ensure_policy` + casefold key-load workaround (`tmp_dir + "/subdir"`).
fn prepare_dir_with_policy(
    dir: &str,
    mode: u32,
    uid: u32,
    gid: u32,
    policy: &EncryptionPolicy,
) -> CryptoResult<()> {
    if Path::new(dir).exists() {
        prepare_dir(dir, mode, uid, gid)?;
        if is_fbe_enabled() {
            ensure_policy(policy, dir)?;
        }
    } else {
        let tmp_dir = format!("{}.new", dir);
        if Path::new(&tmp_dir).exists() {
            let _ = delete_dir_contents_and_dir(&tmp_dir);
        }
        prepare_dir(&tmp_dir, mode, uid, gid)?;
        if is_fbe_enabled() {
            ensure_policy(policy, &tmp_dir)?;
        }
        // Kernel casefold+fscrypt rename workaround: force key load before rename.
        let _ = Path::new(&format!("{}/subdir", tmp_dir)).exists();

        let c_tmp = CString::new(tmp_dir.as_str())
            .map_err(|_| CryptoError::invalid("invalid tmp_dir path"))?;
        let c_dir =
            CString::new(dir).map_err(|_| CryptoError::invalid("invalid target dir path"))?;
        if unsafe { rename(c_tmp.as_ptr(), c_dir.as_ptr()) } != 0 {
            return Err(CryptoError::last_os(format!(
                "rename {} -> {}",
                tmp_dir, dir
            )));
        }
    }
    Ok(())
}

fn destroy_dir(dir: &str) -> CryptoResult<()> {
    let cdir = CString::new(dir).map_err(|_| CryptoError::invalid("invalid dir path"))?;
    if unsafe { rmdir(cdir.as_ptr()) } != 0 {
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(5);
        if err != ENOENT {
            return Err(CryptoError::os(err, format!("rmdir({})", dir)));
        }
    }
    Ok(())
}

fn de_key_exists(user_id: UserId) -> bool {
    Path::new(&get_de_key_path(user_id)).exists()
}

fn ce_key_exists(user_id: UserId) -> bool {
    let dir = get_ce_key_directory_path(user_id);
    if Path::new(&get_ce_key_current_path(&dir)).exists() {
        return true;
    }
    Path::new(&dir).exists() && !get_ce_key_paths(&dir).is_empty()
}

fn create_de_key(st: &mut FsCryptState, user_id: UserId, ephemeral: bool) -> CryptoResult<()> {
    let de_key = generate_storage_key(make_gen(&st.data_options))?;
    if !ephemeral {
        store_key_atomically(
            &get_de_key_path(user_id),
            USER_KEY_TEMP,
            &KeyAuthentication::empty(),
            &de_key,
        )?;
    }
    let de_policy = install_storage_key(DATA_MNT_POINT, &st.data_options, &de_key)?;
    st.de_policies.entry(user_id).or_default().internal = de_policy;
    Ok(())
}

fn create_ce_key(st: &mut FsCryptState, user_id: UserId, ephemeral: bool) -> CryptoResult<()> {
    let ce_key = generate_storage_key(make_gen(&st.data_options))?;
    if !ephemeral {
        prepare_dir(&get_ce_key_directory_path(user_id), 0o700, AID_ROOT, AID_ROOT)?;
        st.new_ce_keys.insert(user_id, ce_key.clone());
    }
    let ce_policy = install_storage_key(DATA_MNT_POINT, &st.data_options, &ce_key)?;
    st.ce_policies.entry(user_id).or_default().internal = ce_policy;
    Ok(())
}

fn load_all_de_keys(st: &mut FsCryptState) -> CryptoResult<()> {
    let de_dir = format!("{}/de", USER_KEY_DIR);
    let entries = fs::read_dir(&de_dir)
        .map_err(|_| CryptoError::last_os(format!("opendir({})", de_dir)))?;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if !ft.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.is_empty() || !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(user_id) = name_str.parse::<UserId>() else {
            continue;
        };
        let key_path = format!("{}/{}", de_dir, name_str);
        let de_key = match retrieve_key(&key_path, &KeyAuthentication::empty()) {
            Ok(k) => k,
            Err(e) => {
                if user_id != 0 {
                    continue;
                }
                return Err(e);
            }
        };
        let de_policy = install_storage_key(DATA_MNT_POINT, &st.data_options, &de_key)?;
        if let Some(existing) = st.de_policies.get(&user_id) {
            if existing.internal != de_policy {
                return Err(CryptoError::KeyStorage(format!(
                    "DE policy for user {} changed unexpectedly",
                    user_id
                )));
            }
        } else {
            st.de_policies.insert(
                user_id,
                UserPolicies {
                    internal: de_policy,
                    adoptable: BTreeMap::new(),
                },
            );
        }
    }
    Ok(())
}

fn prepare_special_dirs(st: &FsCryptState) -> CryptoResult<()> {
    if let Ok(meta) = fs::symlink_metadata(DATA_USER_0_DIR) {
        if meta.file_type().is_symlink() {
            let cpath = CString::new(DATA_USER_0_DIR)
                .map_err(|_| CryptoError::invalid("invalid DATA_USER_0_DIR"))?;
            if unsafe { unlink(cpath.as_ptr()) } != 0 {
                return Err(CryptoError::last_os("unlink(/data/user/0)"));
            }
        }
    }

    if let Some(u0_ce) = st.ce_policies.get(&0) {
        if prepare_dir_with_policy(
            DATA_DATA_DIR,
            0o771,
            AID_SYSTEM,
            AID_SYSTEM,
            &u0_ce.internal,
        )
        .is_err()
        {
            let _ = destroy_dir(DATA_DATA_DIR);
            prepare_dir_with_policy(
                DATA_DATA_DIR,
                0o771,
                AID_SYSTEM,
                AID_SYSTEM,
                &u0_ce.internal,
            )?;
        }
    } else {
        prepare_dir(DATA_DATA_DIR, 0o771, AID_SYSTEM, AID_SYSTEM)?;
    }

    prepare_dir(DATA_USER_0_DIR, 0o700, AID_SYSTEM, AID_SYSTEM)?;
    bind_mount(DATA_DATA_DIR, DATA_USER_0_DIR)?;

    if Path::new(MEDIA_OBB_DIR).exists() {
        prepare_dir(MEDIA_OBB_DIR, 0o770, AID_MEDIA_RW, AID_MEDIA_RW)?;
    } else {
        prepare_dir_with_policy(
            MEDIA_OBB_DIR,
            0o770,
            AID_MEDIA_RW,
            AID_MEDIA_RW,
            &st.device_policy,
        )?;
    }
    Ok(())
}

fn evict_user_keys(
    policy_map: &mut BTreeMap<UserId, UserPolicies>,
    user_id: UserId,
) -> CryptoResult<()> {
    let mut first_err = None;
    if let Some(policies) = policy_map.remove(&user_id) {
        if let Err(e) = evict_key(&build_data_path(""), &policies.internal) {
            first_err = Some(e);
        }
        for (volume_uuid, pol) in &policies.adoptable {
            if let Err(e) = evict_key(&build_data_path(volume_uuid), pol) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn read_or_create_volkey(
    misc_path: &str,
    volume_uuid: &str,
    user_policies: &mut UserPolicies,
) -> CryptoResult<EncryptionPolicy> {
    let sec_path = volume_secdiscardable_path(volume_uuid);
    let sec_hash = if Path::new(&sec_path).exists() {
        read_secdiscardable(&sec_path)?
    } else {
        mkdirs_sync(&sec_path, 0o700)?;
        create_secdiscardable(&sec_path)?.to_vec()
    };

    let key_path = volkey_path(misc_path, volume_uuid);
    mkdirs_sync(&key_path, 0o700)?;
    let auth = KeyAuthentication::from_secret(&sec_hash);

    let options = get_volume_file_encryption_options()?;
    let tmp_path = format!("{}_tmp", key_path);
    let key = retrieve_or_generate_key(&key_path, &tmp_path, &auth, make_gen(&options))?;
    let policy = install_storage_key(&build_data_path(volume_uuid), &options, &key)?;
    user_policies
        .adoptable
        .insert(volume_uuid.to_string(), policy.clone());
    Ok(policy)
}

fn destroy_volkey(misc_path: &str, volume_uuid: &str) -> CryptoResult<()> {
    let path = volkey_path(misc_path, volume_uuid);
    if !Path::new(&path).exists() {
        return Ok(());
    }
    destroy_key(&path)
}

fn prepare_subdirs(
    action: &str,
    volume_uuid: &str,
    user_id: UserId,
    flags: i32,
) -> CryptoResult<()> {
    let status = Command::new(PREPARE_SUBDIRS_PATH)
        .arg(action)
        .arg(volume_uuid)
        .arg(user_id.to_string())
        .arg(flags.to_string())
        .status()
        .map_err(|_| CryptoError::last_os("exec vold_prepare_subdirs"))?;
    if !status.success() {
        return Err(CryptoError::SystemShim(format!(
            "vold_prepare_subdirs {} failed (code={:?})",
            action,
            status.code()
        )));
    }
    Ok(())
}

// ============================================================================
// Public FsCrypt API (Exact Parity with FsCrypt.h / FsCrypt.cpp)
// ============================================================================

/// Initializes systemwide DE and per-boot keys (`fscrypt_initialize_systemwide_keys`).
pub fn fscrypt_initialize_global_de() -> CryptoResult<()> {
    fscrypt_initialize_systemwide_keys()
}

pub fn fscrypt_initialize_systemwide_keys() -> CryptoResult<()> {
    with_state(|st| {
        init_data_file_encryption_options(st)?;

        let device_key = retrieve_or_generate_key(
            DEVICE_KEY_PATH,
            DEVICE_KEY_TEMP,
            &KeyAuthentication::empty(),
            make_gen(&st.data_options),
        )?;

        let device_policy = install_storage_key(DATA_MNT_POINT, &st.data_options, &device_key)?;
        let options_string = device_policy
            .options
            .to_string_for_api_level(get_first_api_level())?;

        let options_filename = format!("{}{}", DATA_MNT_POINT, FSCRYPT_KEY_MODE);
        write_bytes_to_file(options_string.as_bytes(), &options_filename)?;

        let ref_filename = format!("{}{}", DATA_MNT_POINT, FSCRYPT_KEY_REF);
        write_bytes_to_file(&device_policy.key_raw_ref, &ref_filename)?;
        st.device_policy = device_policy;

        let per_boot_key = generate_storage_key(make_gen(&st.data_options))?;
        let per_boot_policy =
            install_storage_key(DATA_MNT_POINT, &st.data_options, &per_boot_key)?;
        let per_boot_ref_filename = format!("{}{}", DATA_MNT_POINT, FSCRYPT_KEY_PER_BOOT_REF);
        write_bytes_to_file(&per_boot_policy.key_raw_ref, &per_boot_ref_filename)?;
        let _ = FSCRYPT_UNENCRYPTED_FOLDER;
        let _ = DEVICE_KEY_DIR;
        Ok(())
    })
}

/// Initializes user 0 keys, special directories, DE storage, and zRAM writeback DM device.
pub fn fscrypt_init_user0() -> CryptoResult<()> {
    with_state(|st| {
        if is_fbe_enabled() {
            prepare_dir(USER_KEY_DIR, 0o700, AID_ROOT, AID_ROOT)?;
            prepare_dir(&format!("{}/ce", USER_KEY_DIR), 0o700, AID_ROOT, AID_ROOT)?;
            prepare_dir(&format!("{}/de", USER_KEY_DIR), 0o700, AID_ROOT, AID_ROOT)?;

            if !de_key_exists(0) {
                create_de_key(st, 0, false)?;
            }
            if !ce_key_exists(0) {
                create_ce_key(st, 0, false)?;
            }
            load_all_de_keys(st)?;
        }
        prepare_special_dirs(st)?;
        Ok(())
    })?;

    fscrypt_prepare_user_storage("", 0, STORAGE_FLAG_DE)?;
    FSCRYPT_INIT_USER0_DONE.store(true, Ordering::SeqCst);

    // Match FsCrypt.cpp: configure zRAM writeback DM device immediately after user 0 init.
    setup_zram_writeback_dm_device();
    Ok(())
}

/// Creates CE and DE keys for a new user.
pub fn fscrypt_create_user_keys(user_id: UserId, ephemeral: bool) -> CryptoResult<()> {
    if !is_fbe_enabled() {
        return Ok(());
    }
    with_state(|st| {
        if st.ce_policies.contains_key(&user_id) {
            return Ok(());
        }
        create_de_key(st, user_id, ephemeral)?;
        create_ce_key(st, user_id, ephemeral)?;
        if ephemeral {
            st.ephemeral_users.insert(user_id);
        }
        Ok(())
    })
}

/// Evicts and permanently destroys all CE and DE keys for `user_id`.
pub fn fscrypt_destroy_user_keys(user_id: UserId) -> CryptoResult<()> {
    if !is_fbe_enabled() {
        return Ok(());
    }
    with_state(|st| {
        let mut first_err: Option<CryptoError> = None;
        if let Err(e) = evict_user_keys(&mut st.ce_policies, user_id) {
            first_err = Some(e);
        }
        if let Err(e) = evict_user_keys(&mut st.de_policies, user_id) {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }

        if !st.ephemeral_users.remove(&user_id) {
            let ce_path = get_ce_key_directory_path(user_id);
            if st.new_ce_keys.remove(&user_id).is_none() {
                for p in get_ce_key_paths(&ce_path) {
                    if let Err(e) = destroy_key(&p) {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
            }
            st.deferred_fixations.remove(&ce_path);
            if let Err(e) = destroy_dir(&ce_path) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }

            let de_path = get_de_key_path(user_id);
            if Path::new(&de_path).exists() {
                if let Err(e) = destroy_key(&de_path) {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

/// (Re-)encrypts a user's CE key with `secret` (synthetic password secret).
pub fn fscrypt_set_ce_key_protection(user_id: UserId, secret: &[u8]) -> CryptoResult<()> {
    if !is_fbe_enabled() {
        return Ok(());
    }
    if secret.is_empty() {
        return Err(CryptoError::invalid(
            "fscrypt_set_ce_key_protection: secret must be nonempty",
        ));
    }
    let auth = KeyAuthentication::from_secret(secret);

    with_state(|st| {
        if st.ephemeral_users.contains(&user_id) {
            return Ok(());
        }

        let ce_key = if let Some(k) = st.new_ce_keys.get(&user_id) {
            k.clone()
        } else if ce_key_exists(user_id) {
            match read_and_fixate_user_ce_key(st, user_id, &KeyAuthentication::empty()) {
                Ok(k) => k,
                Err(_) => {
                    // Check if already protected by `auth`
                    if read_and_fixate_user_ce_key(st, user_id, &auth).is_ok() {
                        return Ok(());
                    }
                    return Err(CryptoError::KeyStorage(format!(
                        "failed to retrieve CE key for user {}",
                        user_id
                    )));
                }
            }
        } else {
            create_ce_key(st, user_id, false)?;
            st.new_ce_keys
                .get(&user_id)
                .cloned()
                .ok_or_else(|| CryptoError::Internal("regenerated CE key missing".into()))?
        };

        let dir_path = get_ce_key_directory_path(user_id);
        let paths = get_ce_key_paths(&dir_path);
        let ce_key_path = get_ce_key_new_path(&dir_path, &paths)?;
        store_key_atomically(&ce_key_path, USER_KEY_TEMP, &auth, &ce_key)?;

        if cp_needs_checkpoint() {
            st.deferred_fixations.insert(dir_path, ce_key_path);
        } else {
            st.deferred_fixations.remove(&dir_path);
            fixate_user_ce_key(&dir_path, &ce_key_path, &paths)?;
        }

        st.new_ce_keys.remove(&user_id);
        Ok(())
    })
}

/// Runs all deferred CE key fixations once the userdata checkpoint has been committed.
pub fn fscrypt_deferred_fixate_ce_keys() {
    let _ = with_state(|st| {
        let pending = std::mem::take(&mut st.deferred_fixations);
        for (dir_path, to_fix) in pending {
            let paths = get_ce_key_paths(&dir_path);
            let _ = fixate_user_ce_key(&dir_path, &to_fix, &paths);
        }
        Ok(())
    });
}

/// Returns the list of users whose CE keys are currently installed.
pub fn fscrypt_get_unlocked_users() -> Vec<UserId> {
    with_state(|st| Ok(st.ce_policies.keys().copied().collect())).unwrap_or_default()
}

/// Unlocks internal CE storage for `user_id` (`fscrypt_unlock_ce_storage`).
pub fn fscrypt_unlock_ce_key(user_id: UserId, secret: &[u8]) -> CryptoResult<()> {
    if !is_fbe_enabled() {
        return Ok(());
    }
    let auth = if secret.is_empty() {
        KeyAuthentication::empty()
    } else {
        KeyAuthentication::from_secret(secret)
    };
    with_state(|st| {
        if st.ce_policies.contains_key(&user_id) {
            return Ok(());
        }
        let ce_key = read_and_fixate_user_ce_key(st, user_id, &auth)?;
        let ce_policy = install_storage_key(DATA_MNT_POINT, &st.data_options, &ce_key)?;
        st.ce_policies.entry(user_id).or_default().internal = ce_policy;
        Ok(())
    })
}

/// Locks CE storage (internal + adoptable) for `user_id` (`fscrypt_lock_ce_storage`).
pub fn fscrypt_lock_ce_key(user_id: UserId) -> CryptoResult<()> {
    if !is_fbe_enabled() {
        return Ok(());
    }
    with_state(|st| evict_user_keys(&mut st.ce_policies, user_id))
}

/// Prepares DE and/or CE storage directories for `(volume_uuid, user_id, flags)`.
pub fn fscrypt_prepare_user_storage(
    volume_uuid: &str,
    user_id: UserId,
    flags: i32,
) -> CryptoResult<()> {
    if !volume_uuid.is_empty() {
        if (flags & STORAGE_FLAG_DE) != 0
            && !Path::new(&build_data_misc_de_path("", user_id)).exists()
        {
            return Err(CryptoError::InvalidArgument(format!(
                "cannot prepare DE storage for user {} on {} before internal storage",
                user_id, volume_uuid
            )));
        }
        if (flags & STORAGE_FLAG_CE) != 0
            && !Path::new(&build_data_misc_ce_path("", user_id)).exists()
        {
            return Err(CryptoError::InvalidArgument(format!(
                "cannot prepare CE storage for user {} on {} before internal storage",
                user_id, volume_uuid
            )));
        }
    }

    if (flags & STORAGE_FLAG_DE) != 0 {
        let de_policy = if is_fbe_enabled() {
            with_state(|st| {
                let user_de = st.de_policies.get_mut(&user_id).ok_or_else(|| {
                    CryptoError::KeyStorage(format!("cannot find DE policy for user {}", user_id))
                })?;
                if volume_uuid.is_empty() {
                    Ok(user_de.internal.clone())
                } else {
                    let misc_de_internal = build_data_misc_de_path("", user_id);
                    read_or_create_volkey(&misc_de_internal, volume_uuid, user_de)
                }
            })?
        } else {
            EncryptionPolicy::default()
        };

        if volume_uuid.is_empty() {
            prepare_dir(
                &build_data_system_legacy_path(user_id),
                0o700,
                AID_SYSTEM,
                AID_SYSTEM,
            )?;
            prepare_dir(
                &build_data_profiles_de_path(user_id),
                0o771,
                AID_SYSTEM,
                AID_SYSTEM,
            )?;
            prepare_dir_with_policy(
                &build_data_system_de_path(user_id),
                0o770,
                AID_SYSTEM,
                AID_SYSTEM,
                &de_policy,
            )?;
            prepare_dir_with_policy(
                &build_data_vendor_de_path(user_id),
                0o771,
                AID_ROOT,
                AID_ROOT,
                &de_policy,
            )?;
        }
        prepare_dir_with_policy(
            &build_data_misc_de_path(volume_uuid, user_id),
            0o1771,
            AID_SYSTEM,
            AID_MISC,
            &de_policy,
        )?;
        prepare_dir_with_policy(
            &build_data_user_de_path(volume_uuid, user_id),
            0o771,
            AID_SYSTEM,
            AID_SYSTEM,
            &de_policy,
        )?;
    }

    if (flags & STORAGE_FLAG_CE) != 0 {
        let ce_policy = if is_fbe_enabled() {
            with_state(|st| {
                let user_ce = st.ce_policies.get_mut(&user_id).ok_or_else(|| {
                    CryptoError::KeyStorage(format!("cannot find CE policy for user {}", user_id))
                })?;
                if volume_uuid.is_empty() {
                    Ok(user_ce.internal.clone())
                } else {
                    let misc_ce_internal = build_data_misc_ce_path("", user_id);
                    read_or_create_volkey(&misc_ce_internal, volume_uuid, user_ce)
                }
            })?
        } else {
            EncryptionPolicy::default()
        };

        let system_ce = build_data_system_ce_path(user_id);
        let vendor_ce = build_data_vendor_ce_path(user_id);
        let media_ce = build_data_media_ce_path(volume_uuid, user_id);
        let misc_ce = build_data_misc_ce_path(volume_uuid, user_id);
        let user_ce = build_data_user_ce_path(volume_uuid, user_id);

        if volume_uuid.is_empty() {
            prepare_dir_with_policy(&system_ce, 0o770, AID_SYSTEM, AID_SYSTEM, &ce_policy)?;
            prepare_dir_with_policy(&vendor_ce, 0o771, AID_ROOT, AID_ROOT, &ce_policy)?;
        }
        prepare_dir_with_policy(&media_ce, 0o2770, AID_MEDIA_RW, AID_MEDIA_RW, &ce_policy)?;
        set_default_acl_media_rw(&media_ce, 0o2770, AID_MEDIA_RW, AID_MEDIA_RW)?;
        prepare_dir_with_policy(&misc_ce, 0o1771, AID_SYSTEM, AID_MISC, &ce_policy)?;
        prepare_dir_with_policy(&user_ce, 0o771, AID_SYSTEM, AID_SYSTEM, &ce_policy)?;

        if volume_uuid.is_empty() {
            let _ = restorecon_recursive(&system_ce);
            let _ = restorecon_recursive(&vendor_ce);
            let _ = restorecon_recursive(&misc_ce);
        }
    }

    prepare_subdirs("prepare", volume_uuid, user_id, flags)?;
    Ok(())
}

/// Destroys DE and/or CE user storage directories and adoptable volume keys.
pub fn fscrypt_destroy_user_storage(
    volume_uuid: &str,
    user_id: UserId,
    flags: i32,
) -> CryptoResult<()> {
    let mut first_err: Option<CryptoError> = None;
    let mut record = |res: CryptoResult<()>| {
        if let Err(e) = res {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
    };

    record(prepare_subdirs("destroy", volume_uuid, user_id, flags));

    if (flags & STORAGE_FLAG_CE) != 0 {
        record(destroy_dir(&build_data_media_ce_path(volume_uuid, user_id)));
        record(destroy_dir(&build_data_misc_ce_path(volume_uuid, user_id)));
        record(destroy_dir(&build_data_user_ce_path(volume_uuid, user_id)));
        if volume_uuid.is_empty() {
            record(destroy_dir(&build_data_system_ce_path(user_id)));
            record(destroy_dir(&build_data_vendor_ce_path(user_id)));
        } else if is_fbe_enabled() {
            let misc_ce_internal = build_data_misc_ce_path("", user_id);
            record(destroy_volkey(&misc_ce_internal, volume_uuid));
        }
    }

    if (flags & STORAGE_FLAG_DE) != 0 {
        record(destroy_dir(&build_data_user_de_path(volume_uuid, user_id)));
        record(destroy_dir(&build_data_misc_de_path(volume_uuid, user_id)));
        if volume_uuid.is_empty() {
            record(destroy_dir(&build_data_system_legacy_path(user_id)));
            record(destroy_dir(&build_data_profiles_de_path(user_id)));
            record(destroy_dir(&build_data_system_de_path(user_id)));
            record(destroy_dir(&build_data_vendor_de_path(user_id)));
        } else if is_fbe_enabled() {
            let misc_de_internal = build_data_misc_de_path("", user_id);
            record(destroy_volkey(&misc_de_internal, volume_uuid));
        }
    }

    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Destroys all CE and DE volume keys for an adoptable storage volume.
pub fn fscrypt_destroy_volume_keys(volume_uuid: &str) -> CryptoResult<()> {
    if !is_fbe_enabled() {
        return Ok(());
    }
    let mut first_err: Option<CryptoError> = None;
    let sec_path = volume_secdiscardable_path(volume_uuid);
    if let Err(e) = run_secdiscard_single(&sec_path) {
        first_err = Some(e);
    }

    for base in ["/data/misc_ce", "/data/misc_de"] {
        if let Ok(entries) = fs::read_dir(base) {
            for entry in entries.flatten() {
                let Ok(ft) = entry.file_type() else { continue };
                if !ft.is_dir() {
                    continue;
                }
                let name = entry.file_name();
                let Some(s) = name.to_str() else { continue };
                if s.starts_with('.') {
                    continue;
                }
                let user_misc = format!("{}/{}", base, s);
                if let Err(e) = destroy_volkey(&user_misc, volume_uuid) {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
    }

    let _ = with_state(|st| {
        for pol in st.ce_policies.values_mut() {
            pol.adoptable.remove(volume_uuid);
        }
        for pol in st.de_policies.values_mut() {
            pol.adoptable.remove(volume_uuid);
        }
        Ok(())
    });

    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Returns whether `/metadata` fstab entry advertises `wrappedkey` support.
pub fn is_metadata_wrapped_key_supported() -> bool {
    fstab_get_entry(METADATA_MNT_POINT)
        .map(|e| e.wrapped_key)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user0_and_ce_key_paths_match_aosp() {
        assert_eq!(get_de_key_path(0), "/data/misc/vold/user_keys/de/0");
        assert_eq!(
            get_ce_key_directory_path(0),
            "/data/misc/vold/user_keys/ce/0"
        );
        assert_eq!(
            get_ce_key_current_path("/data/misc/vold/user_keys/ce/0"),
            "/data/misc/vold/user_keys/ce/0/current"
        );
        assert_eq!(build_data_user_ce_path("", 0), "/data/data");
        assert_eq!(build_data_user_ce_path("", 10), "/data/user/10");
        assert_eq!(
            get_ce_key_new_path("/data/misc/vold/user_keys/ce/0", &[]).unwrap(),
            "/data/misc/vold/user_keys/ce/0/current"
        );
        let existing = vec!["/data/misc/vold/user_keys/ce/0/current".to_string()];
        assert_eq!(
            get_ce_key_new_path("/data/misc/vold/user_keys/ce/0", &existing).unwrap(),
            "/data/misc/vold/user_keys/ce/0/cx0000000000"
        );
    }
}
