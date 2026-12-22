// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Concrete Android 17 `vold` volume models and volume encryption helper:
//! - [`PublicVolume`] (`model/PublicVolume.{h,cpp}`)
//! - [`PrivateVolume`] (`model/PrivateVolume.{h,cpp}`)
//! - [`EmulatedVolume`] (`model/EmulatedVolume.{h,cpp}`)
//! - [`ObbVolume`] (`model/ObbVolume.{h,cpp}`)
//! - [`StubVolume`] (`model/StubVolume.{h,cpp}`)
//! - [`VolumeEncryption`] (`model/VolumeEncryption.{h,cpp}`)
//! - [`VolumeObject`] polymorphic dispatch wrapper.

#![allow(clippy::all)]

use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::volume_model::{
    block_major, mount_flags, select_volume_encryption_method, VolumeEncryptionMethod, VolumeState,
    VolumeType,
};

use super::volume_base::{VolumeBase, VolumeContext, VolumeLifecycle};
use super::{
    dev_major, dev_minor, CryptoBackend, VolumeError, VolumeResult, AID_EXTERNAL_STORAGE,
    AID_MEDIA_RW, AID_ROOT, AID_SHELL, AID_SYSTEM, EBUSY, FS_CASEFOLD_FL, MNT_DETACH,
    USER_UNKNOWN,
};

const K_ASEC_PATH: &str = "/mnt/secure/asec";
const SDXC_THRESHOLD_BYTES: u64 = 32_896u64 * 1024 * 1024;
const RETRY_MOUNT_ATTEMPTS: usize = 10;
const RETRY_MOUNT_DELAY: Duration = Duration::from_secs(1);
const DM_DELETE_RETRIES: usize = 10;
const DM_DELETE_DELAY: Duration = Duration::from_millis(100);

// ============================================================================
// KeyBuffer & VolumeEncryption
// ============================================================================

/// Secret key material buffer that securely zeroizes memory on drop.
#[derive(Clone, PartialEq, Eq)]
pub struct KeyBuffer {
    bytes: Vec<u8>,
}

impl KeyBuffer {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl std::fmt::Debug for KeyBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KeyBuffer([REDACTED; {} bytes])", self.bytes.len())
    }
}

impl Drop for KeyBuffer {
    fn drop(&mut self) {
        for byte in &mut self.bytes {
            unsafe {
                ptr::write_volatile(byte as *mut u8, 0);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Pure Rust equivalent of `model/VolumeEncryption.{h,cpp}`.
pub struct VolumeEncryption;

impl VolumeEncryption {
    /// Determines whether external adoptable volumes use `dm-default-key` or `dm-crypt`.
    pub fn lookup_method(crypto: &dyn CryptoBackend) -> VolumeEncryptionMethod {
        let first_api_level = crypto.get_uint_property("ro.product.first_api_level", 0);
        let method = crypto.get_property("ro.crypto.volume.metadata.method", "default");
        select_volume_encryption_method(first_api_level, &method)
    }

    /// Generates a new external volume encryption key via the configured [`CryptoBackend`].
    pub fn generate_volume_key(crypto: &dyn CryptoBackend) -> VolumeResult<KeyBuffer> {
        match Self::lookup_method(crypto) {
            VolumeEncryptionMethod::Failed => Err(VolumeError::Crypto(
                "volume encryption method lookup failed".into(),
            )),
            VolumeEncryptionMethod::Crypt | VolumeEncryptionMethod::DefaultKey => {
                crypto.generate_volume_key()
            }
        }
    }

    /// Maps an external adoptable block device (`dm-default-key` or `dm-crypt`).
    pub fn setup_ext_volume(
        crypto: &dyn CryptoBackend,
        label: &str,
        blk_device: &str,
        key: &KeyBuffer,
    ) -> VolumeResult<String> {
        match Self::lookup_method(crypto) {
            VolumeEncryptionMethod::Failed => Err(VolumeError::Crypto(
                "volume encryption setup failed".into(),
            )),
            VolumeEncryptionMethod::Crypt | VolumeEncryptionMethod::DefaultKey => {
                crypto.setup_ext_volume(label, blk_device, key)
            }
        }
    }
}

// ============================================================================
// Helper: FUSE Mount Path Formatter
// ============================================================================

/// Builds `/mnt/user/<user_id>/<rel>` matching `Utils.cpp::GetFuseMountPathForUser`.
#[inline]
pub fn get_fuse_mount_path_for_user(user_id: i32, rel: &str) -> String {
    format!("/mnt/user/{}/{}", user_id, rel)
}

// ============================================================================
// PublicVolume (model/PublicVolume.{h,cpp})
// ============================================================================

/// Shared removable/external volume (`exfat`, `vfat`, `ntfs`, `iso9660`, `udf`, `ext4`, `f2fs`).
pub struct PublicVolume {
    base: VolumeBase,
    device: u64,
    dev_path: String,
    raw_path: String,
    sdcardfs_default: String,
    sdcardfs_read: String,
    sdcardfs_write: String,
    sdcardfs_full: String,
    fuse_mounted: bool,
    use_sdcardfs: bool,
    fs_type: String,
    fs_uuid: String,
    fs_label: String,
    mnt_opts: String,
}

impl PublicVolume {
    pub fn new(device: u64, fs_type: impl Into<String>, mnt_opts: impl Into<String>, use_sdcardfs: bool) -> Self {
        let mut base = VolumeBase::new(VolumeType::Public);
        let id = format!("public:{},{}", dev_major(device), dev_minor(device));
        let dev_path = format!("/dev/block/vold/{}", id);
        let _ = base.set_id(id);
        Self {
            base,
            device,
            dev_path,
            raw_path: String::new(),
            sdcardfs_default: String::new(),
            sdcardfs_read: String::new(),
            sdcardfs_write: String::new(),
            sdcardfs_full: String::new(),
            fuse_mounted: false,
            use_sdcardfs,
            fs_type: fs_type.into(),
            fs_uuid: String::new(),
            fs_label: String::new(),
            mnt_opts: mnt_opts.into(),
        }
    }

    pub fn get_stable_name(&self) -> String {
        if !self.fs_uuid.is_empty() {
            self.fs_uuid.clone()
        } else {
            self.base.id().to_string()
        }
    }

    pub fn fs_type(&self) -> &str {
        &self.fs_type
    }

    pub fn fs_uuid(&self) -> &str {
        &self.fs_uuid
    }

    pub fn fs_label(&self) -> &str {
        &self.fs_label
    }

    pub fn read_metadata(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let meta = ctx.sys.read_metadata(&self.dev_path, true)?;
        if !meta.fs_type.is_empty() {
            self.fs_type = meta.fs_type;
        }
        self.fs_uuid = meta.fs_uuid;
        self.fs_label = meta.fs_label;

        // iso9660/udf have no UUID; synthesize from label with spaces replaced by '_'.
        if (self.fs_type == "iso9660" || self.fs_type == "udf")
            && self.fs_uuid.is_empty()
            && !self.fs_label.is_empty()
        {
            self.fs_label = self.fs_label.replace(' ', "_");
            self.fs_uuid = self.fs_label.clone();
        }

        if let Some(listener) = self.base.active_listener(ctx) {
            listener.on_volume_metadata_changed(
                self.base.id(),
                &self.fs_type,
                &self.fs_uuid,
                &self.fs_label,
            );
        }
        Ok(())
    }

    fn init_asec_stage(&self, ctx: &VolumeContext) -> VolumeResult<()> {
        let legacy = format!("{}/android_secure", self.raw_path);
        let secure = format!("{}/.android_secure", self.raw_path);

        if ctx.sys.path_exists(&legacy) && !ctx.sys.path_exists(&secure) {
            let _ = ctx.sys.rename_path(&legacy, &secure);
        }
        ctx.sys.prepare_dir(&secure, 0o700, AID_ROOT, AID_ROOT)?;
        let _ = ctx.sys.bind_mount(&secure, K_ASEC_PATH);
        Ok(())
    }

    /// Bind-mounts this public volume's FUSE path into another started user's `/mnt/user/<uid>`.
    pub fn bind_mount_for_user(&self, user_id: i32, ctx: &VolumeContext) -> VolumeResult<()> {
        let mount_user_id = self.base.mount_user_id();
        let stable_name = self.get_stable_name();
        let src = get_fuse_mount_path_for_user(mount_user_id, &stable_name);
        let dst = get_fuse_mount_path_for_user(user_id, &stable_name);
        let _ = ctx.sys.prepare_dir(&dst, 0o770, AID_ROOT, AID_MEDIA_RW);
        ctx.sys.bind_mount(&src, &dst)
    }
}

impl VolumeLifecycle for PublicVolume {
    fn base(&self) -> &VolumeBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut VolumeBase {
        &mut self.base
    }

    fn do_create(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        ctx.sys.create_device_node(&self.dev_path, self.device)
    }

    fn do_destroy(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        ctx.sys.destroy_device_node(&self.dev_path)
    }

    fn do_mount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let is_visible = self.base.is_visible_for_write();
        let _ = self.read_metadata(ctx);

        if !ctx.sys.is_filesystem_supported(&self.fs_type) {
            return Err(VolumeError::Io(format!(
                "{} unsupported filesystem {}",
                self.base.id(),
                self.fs_type
            )));
        }

        let stable_name = self.get_stable_name();
        self.raw_path = format!("/mnt/media_rw/{}", stable_name);
        self.sdcardfs_default = format!("/mnt/runtime/default/{}", stable_name);
        self.sdcardfs_read = format!("/mnt/runtime/read/{}", stable_name);
        self.sdcardfs_write = format!("/mnt/runtime/write/{}", stable_name);
        self.sdcardfs_full = format!("/mnt/runtime/full/{}", stable_name);

        self.base.set_internal_path(&self.raw_path, ctx)?;
        if is_visible {
            self.base
                .set_path(format!("/storage/{}", stable_name), ctx)?;
        } else {
            self.base.set_path(&self.raw_path, ctx)?;
        }

        ctx.sys
            .prepare_dir(&self.raw_path, 0o700, AID_ROOT, AID_ROOT)?;

        // Filesystem check.
        ctx.sys
            .fs_check(&self.fs_type, &self.dev_path, &self.raw_path, false)?;

        // Filesystem mount.
        let gid = if is_visible {
            AID_MEDIA_RW
        } else {
            AID_EXTERNAL_STORAGE
        };
        let (mount_uid, mount_gid, read_only) = match self.fs_type.as_str() {
            "iso9660" | "udf" => (AID_MEDIA_RW, AID_MEDIA_RW, true),
            _ => (AID_ROOT, gid, false),
        };
        ctx.sys.fs_mount(
            &self.fs_type,
            &self.dev_path,
            &self.raw_path,
            read_only,
            mount_uid,
            mount_gid,
            0o007,
            &self.mnt_opts,
            false,
        )?;

        if self.base.is_primary() {
            let _ = self.init_asec_stage(ctx);
        }

        if !is_visible {
            return Ok(());
        }

        if self.use_sdcardfs {
            ctx.sys
                .prepare_dir(&self.sdcardfs_default, 0o700, AID_ROOT, AID_ROOT)?;
            ctx.sys
                .prepare_dir(&self.sdcardfs_read, 0o700, AID_ROOT, AID_ROOT)?;
            ctx.sys
                .prepare_dir(&self.sdcardfs_write, 0o700, AID_ROOT, AID_ROOT)?;
            ctx.sys
                .prepare_dir(&self.sdcardfs_full, 0o700, AID_ROOT, AID_ROOT)?;
            ctx.sys.start_sdcardfs(
                &self.raw_path,
                &stable_name,
                self.base.mount_user_id(),
                false,
                self.base.is_primary(),
                &self.sdcardfs_full,
            )?;
        }

        let user_id = self.base.mount_user_id();
        let fuse_fd = match ctx
            .sys
            .mount_user_fuse(user_id, self.base.internal_path(), &stable_name)
        {
            Ok(fd) => fd,
            Err(e) => {
                let _ = self.do_unmount(ctx);
                return Err(e);
            }
        };

        self.fuse_mounted = true;
        if let Some(cb) = self.base.mount_callback() {
            let ready = cb
                .on_volume_checking(fuse_fd, self.base.path(), self.base.internal_path())
                .unwrap_or(false);
            if !ready {
                let _ = self.do_unmount(ctx);
                return Err(VolumeError::Io(
                    "failed to complete public volume mount callback".into(),
                ));
            }
        } else {
            ctx.sys.close_fd(fuse_fd);
        }

        let fuse_mount_path = get_fuse_mount_path_for_user(user_id, &stable_name);
        let _ = ctx
            .sys
            .configure_read_ahead_for_fuse(&fuse_mount_path, 256);
        let _ = ctx
            .sys
            .configure_max_dirty_ratio_for_fuse(&fuse_mount_path, 40);

        // Bind-mount for other started users that share storage with mount_user_id.
        for &started_user in &ctx.started_users {
            if started_user == user_id {
                continue;
            }
            if user_id != ctx.get_shared_storage_user(started_user) {
                continue;
            }
            let _ = ctx.sys.prepare_mount_dir_for_user(started_user);
            let _ = self.bind_mount_for_user(started_user, ctx);
        }

        Ok(())
    }

    fn do_unmount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let enhance = ctx.sys.is_enhance_fuse_unmount_enabled();
        if !self.fuse_mounted || !enhance {
            let _ = ctx.sys.kill_processes_using_path(self.base.path());
        }

        if self.fuse_mounted {
            let stable_name = self.get_stable_name();
            let user_id = self.base.mount_user_id();
            let mut bind_paths = Vec::new();
            for &started_user in &ctx.started_users {
                if started_user == user_id {
                    continue;
                }
                if user_id != ctx.get_shared_storage_user(started_user) {
                    continue;
                }
                let mount_path = get_fuse_mount_path_for_user(started_user, &stable_name);
                if enhance {
                    bind_paths.push(mount_path);
                } else {
                    let _ = ctx.sys.force_unmount(&mount_path);
                    let _ = ctx.sys.rmdir(&mount_path);
                }
            }

            if enhance {
                ctx.sys.unmount_user_fuse_enhanced(
                    user_id,
                    self.base.internal_path(),
                    &stable_name,
                    self.base.path(),
                    &bind_paths,
                )?;
            } else {
                ctx.sys
                    .unmount_user_fuse(user_id, self.base.internal_path(), &stable_name)?;
            }
            self.fuse_mounted = false;
        }

        let _ = ctx.sys.force_unmount(K_ASEC_PATH);

        if self.use_sdcardfs {
            for p in [
                &self.sdcardfs_default,
                &self.sdcardfs_read,
                &self.sdcardfs_write,
                &self.sdcardfs_full,
            ] {
                if !p.is_empty() {
                    let _ = ctx.sys.force_unmount(p);
                    let _ = ctx.sys.rmdir(p);
                }
            }
            self.sdcardfs_default.clear();
            self.sdcardfs_read.clear();
            self.sdcardfs_write.clear();
            self.sdcardfs_full.clear();
        }

        if !self.raw_path.is_empty() {
            if ctx.sys.force_unmount(&self.raw_path).is_err() {
                let _ = ctx.sys.raw_umount2(&self.raw_path, MNT_DETACH);
            }
            if ctx.sys.rmdir(&self.raw_path).is_err() {
                let _ = ctx.sys.kill_processes_using_path(self.base.path());
            }
            self.raw_path.clear();
        }

        Ok(())
    }

    fn do_format(&mut self, fs_type: &str, ctx: &VolumeContext) -> VolumeResult<()> {
        let is_vfat = ctx.sys.is_filesystem_supported("vfat");
        let is_exfat = ctx.sys.is_filesystem_supported("exfat");

        let chosen = match fs_type {
            "auto" if is_vfat && is_exfat => {
                let size = ctx.sys.get_block_dev_size(&self.dev_path)?;
                if size > SDXC_THRESHOLD_BYTES {
                    "exfat"
                } else {
                    "vfat"
                }
            }
            "auto" if is_exfat => "exfat",
            "auto" if is_vfat => "vfat",
            "vfat" if is_vfat => "vfat",
            "exfat" if is_exfat => "exfat",
            _ => {
                return Err(VolumeError::InvalidInput(format!(
                    "unsupported public format filesystem {}",
                    fs_type
                )));
            }
        };

        let _ = ctx.sys.wipe_block_device(&self.dev_path);
        ctx.sys.fs_format(chosen, &self.dev_path, "")
    }
}

// ============================================================================
// PrivateVolume (model/PrivateVolume.{h,cpp})
// ============================================================================

/// Encrypted adoptable volume (`dm-default-key` / `dm-crypt` + `ext4` / `f2fs`).
pub struct PrivateVolume {
    base: VolumeBase,
    raw_device: u64,
    raw_dev_path: String,
    dm_dev_path: String,
    mount_path: String,
    key_raw: KeyBuffer,
    fs_type: String,
    fs_uuid: String,
    fs_label: String,
}

impl PrivateVolume {
    pub fn new(device: u64, key_raw: KeyBuffer) -> Self {
        let mut base = VolumeBase::new(VolumeType::Private);
        let id = format!("private:{},{}", dev_major(device), dev_minor(device));
        let raw_dev_path = format!("/dev/block/vold/{}", id);
        let _ = base.set_id(id);
        Self {
            base,
            raw_device: device,
            raw_dev_path,
            dm_dev_path: String::new(),
            mount_path: String::new(),
            key_raw,
            fs_type: String::new(),
            fs_uuid: String::new(),
            fs_label: String::new(),
        }
    }

    #[inline]
    pub fn fs_type(&self) -> &str {
        &self.fs_type
    }

    #[inline]
    pub fn raw_dev_path(&self) -> &str {
        &self.raw_dev_path
    }

    #[inline]
    pub fn dm_dev_path(&self) -> &str {
        &self.dm_dev_path
    }

    #[inline]
    pub fn fs_uuid(&self) -> &str {
        &self.fs_uuid
    }

    #[inline]
    pub fn raw_device(&self) -> u64 {
        self.raw_device
    }

    pub fn read_metadata(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let meta = ctx.sys.read_metadata(&self.dm_dev_path, false)?;
        self.fs_type = meta.fs_type;
        self.fs_uuid = meta.fs_uuid;
        self.fs_label = meta.fs_label;
        if let Some(listener) = self.base.active_listener(ctx) {
            listener.on_volume_metadata_changed(
                self.base.id(),
                &self.fs_type,
                &self.fs_uuid,
                &self.fs_label,
            );
        }
        Ok(())
    }
}

impl VolumeLifecycle for PrivateVolume {
    fn base(&self) -> &VolumeBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut VolumeBase {
        &mut self.base
    }

    fn do_create(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        ctx.sys
            .create_device_node(&self.raw_dev_path, self.raw_device)?;

        // Tear down any stale dm device with EBUSY retry.
        let mut last_err = None;
        for attempt in 0..DM_DELETE_RETRIES {
            match ctx.crypto.delete_dm_device_if_exists(self.base.id()) {
                Ok(()) => {
                    last_err = None;
                    break;
                }
                Err(e) if e.raw_errno() == Some(EBUSY) && attempt + 1 < DM_DELETE_RETRIES => {
                    last_err = Some(e);
                    thread::sleep(DM_DELETE_DELAY);
                }
                Err(e) => return Err(e),
            }
        }
        if let Some(e) = last_err {
            return Err(e);
        }

        self.dm_dev_path = VolumeEncryption::setup_ext_volume(
            ctx.crypto.as_ref(),
            self.base.id(),
            &self.raw_dev_path,
            &self.key_raw,
        )?;

        // Verify crypto block device node is openable (with retry matching PrivateVolume.cpp).
        for attempt in 0..RETRY_MOUNT_ATTEMPTS {
            match ctx.sys.open_file(&self.dm_dev_path, 1 | 0o2000000 /* O_WRONLY|O_CLOEXEC */) {
                Ok(fd) => {
                    ctx.sys.close_fd(fd);
                    return Ok(());
                }
                Err(_) if attempt + 1 < RETRY_MOUNT_ATTEMPTS => {
                    thread::sleep(RETRY_MOUNT_DELAY);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn do_destroy(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let mut last_err = None;
        for attempt in 0..DM_DELETE_RETRIES {
            match ctx.crypto.delete_dm_device(self.base.id()) {
                Ok(()) => {
                    last_err = None;
                    break;
                }
                Err(e) if e.raw_errno() == Some(EBUSY) && attempt + 1 < DM_DELETE_RETRIES => {
                    last_err = Some(e);
                    thread::sleep(DM_DELETE_DELAY);
                }
                Err(e) => return Err(e),
            }
        }
        if let Some(e) = last_err {
            return Err(e);
        }
        ctx.sys.destroy_device_node(&self.raw_dev_path)
    }

    fn do_mount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        self.read_metadata(ctx)?;

        self.mount_path = format!("/mnt/expand/{}", self.fs_uuid);
        self.base.set_path(&self.mount_path, ctx)?;

        ctx.sys
            .prepare_dir(&self.mount_path, 0o700, AID_ROOT, AID_ROOT)?;

        match self.fs_type.as_str() {
            "ext4" | "f2fs" => {
                ctx.sys
                    .fs_check(&self.fs_type, &self.dm_dev_path, &self.mount_path, true)?;
                ctx.sys.fs_mount(
                    &self.fs_type,
                    &self.dm_dev_path,
                    &self.mount_path,
                    false,
                    AID_ROOT,
                    AID_ROOT,
                    0,
                    "",
                    true,
                )?;
            }
            other => {
                return Err(VolumeError::Io(format!(
                    "{} unsupported private filesystem {}",
                    self.base.id(),
                    other
                )));
            }
        }

        let _ = ctx.sys.restorecon_recursive(&self.mount_path);

        let media_attrs = if ctx.sys.is_sdcardfs_used() {
            0
        } else {
            FS_CASEFOLD_FL
        };

        ctx.sys.prepare_dir(
            &format!("{}/app", self.mount_path),
            0o771,
            AID_SYSTEM,
            AID_SYSTEM,
        )?;
        ctx.sys.prepare_dir(
            &format!("{}/user", self.mount_path),
            0o511,
            AID_SYSTEM,
            AID_SYSTEM,
        )?;
        ctx.sys.prepare_dir(
            &format!("{}/user_de", self.mount_path),
            0o511,
            AID_SYSTEM,
            AID_SYSTEM,
        )?;
        ctx.sys.prepare_dir(
            &format!("{}/misc_ce", self.mount_path),
            0o511,
            AID_SYSTEM,
            AID_SYSTEM,
        )?;
        ctx.sys.prepare_dir(
            &format!("{}/misc_de", self.mount_path),
            0o511,
            AID_SYSTEM,
            AID_SYSTEM,
        )?;
        ctx.sys.prepare_dir_with_attrs(
            &format!("{}/media", self.mount_path),
            0o550,
            AID_MEDIA_RW,
            AID_MEDIA_RW,
            media_attrs,
        )?;
        ctx.sys.prepare_dir(
            &format!("{}/media/0", self.mount_path),
            0o770,
            AID_MEDIA_RW,
            AID_MEDIA_RW,
        )?;
        ctx.sys.prepare_dir(
            &format!("{}/local", self.mount_path),
            0o751,
            AID_ROOT,
            AID_ROOT,
        )?;
        ctx.sys.prepare_dir(
            &format!("{}/local/tmp", self.mount_path),
            0o771,
            AID_SHELL,
            AID_SHELL,
        )?;

        Ok(())
    }

    fn do_post_mount(&mut self, ctx: &VolumeContext) {
        let media_path = format!("{}/media", self.mount_path);
        let use_sdcardfs = ctx.sys.is_sdcardfs_used();
        let app_data_isolation = ctx.sys.is_app_data_isolation_enabled();

        for &user in &ctx.started_users {
            let mut evol = EmulatedVolume::new_adopted(
                &media_path,
                self.raw_device,
                &self.fs_uuid,
                user,
                use_sdcardfs,
                app_data_isolation,
            );
            let _ = evol.base_mut().set_mount_user_id(user);
            let mut obj = VolumeObject::Emulated(evol);
            let _ = obj.create(ctx);
            self.base.add_volume(Arc::new(Mutex::new(obj)));
        }
    }

    fn do_unmount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let _ = ctx.sys.force_unmount(&self.mount_path);
        let _ = ctx.sys.rmdir(&self.mount_path);
        Ok(())
    }

    fn do_format(&mut self, fs_type: &str, ctx: &VolumeContext) -> VolumeResult<()> {
        let resolved = if fs_type == "auto" {
            let maj = dev_major(self.raw_device);
            let prefer_f2fs = (maj == block_major::MMC
                || maj == block_major::SCSI_A
                || maj == block_major::LOOP
                || ctx.sys.is_virtio_blk_device(maj))
                && ctx.sys.is_filesystem_supported("f2fs");
            if prefer_f2fs {
                "f2fs"
            } else {
                "ext4"
            }
        } else {
            fs_type
        };

        match resolved {
            "ext4" => ctx.sys.fs_format("ext4", &self.dm_dev_path, "/data"),
            "f2fs" => ctx.sys.fs_format("f2fs", &self.dm_dev_path, ""),
            other => Err(VolumeError::InvalidInput(format!(
                "{} unsupported private format filesystem {}",
                self.base.id(),
                other
            ))),
        }
    }
}

// ============================================================================
// EmulatedVolume (model/EmulatedVolume.{h,cpp})
// ============================================================================

/// Shared storage emulated on top of `/data/media` or an adopted `PrivateVolume`.
pub struct EmulatedVolume {
    base: VolumeBase,
    raw_path: String,
    label: String,
    sdcardfs_default: String,
    sdcardfs_read: String,
    sdcardfs_write: String,
    sdcardfs_full: String,
    fuse_mounted: bool,
    use_sdcardfs: bool,
    app_data_isolation_enabled: bool,
    shared_storage_mount_path: String,
}

impl EmulatedVolume {
    /// Internal emulated volume (`/data/media`) for `user_id`.
    pub fn new_internal(
        raw_path: impl Into<String>,
        user_id: i32,
        use_sdcardfs: bool,
        app_data_isolation_enabled: bool,
    ) -> Self {
        let mut base = VolumeBase::new(VolumeType::Emulated);
        let _ = base.set_id(format!("emulated;{}", user_id as u32));
        Self {
            base,
            raw_path: raw_path.into(),
            label: "emulated".to_string(),
            sdcardfs_default: String::new(),
            sdcardfs_read: String::new(),
            sdcardfs_write: String::new(),
            sdcardfs_full: String::new(),
            fuse_mounted: false,
            use_sdcardfs,
            app_data_isolation_enabled,
            shared_storage_mount_path: String::new(),
        }
    }

    /// Adopted emulated volume stacked above a `PrivateVolume`.
    pub fn new_adopted(
        raw_path: impl Into<String>,
        device: u64,
        fs_uuid: impl Into<String>,
        user_id: i32,
        use_sdcardfs: bool,
        app_data_isolation_enabled: bool,
    ) -> Self {
        let mut base = VolumeBase::new(VolumeType::Emulated);
        let _ = base.set_id(format!(
            "emulated:{},{};{}",
            dev_major(device),
            dev_minor(device),
            user_id as u32
        ));
        Self {
            base,
            raw_path: raw_path.into(),
            label: fs_uuid.into(),
            sdcardfs_default: String::new(),
            sdcardfs_read: String::new(),
            sdcardfs_write: String::new(),
            sdcardfs_full: String::new(),
            fuse_mounted: false,
            use_sdcardfs,
            app_data_isolation_enabled,
            shared_storage_mount_path: String::new(),
        }
    }

    #[inline]
    pub fn is_fuse_mounted(&self) -> bool {
        self.fuse_mounted
    }

    pub fn get_label(&self) -> String {
        if (self.base.mount_flags() & mount_flags::PRIMARY) != 0 {
            "emulated".to_string()
        } else {
            self.label.clone()
        }
    }

    /// Bind-mounts `other_user_id`'s emulated FUSE subtree into this volume's FUSE mount.
    pub fn bind_mount_shared_user(
        &mut self,
        other_user_id: i32,
        other_label: &str,
        ctx: &VolumeContext,
        paths_to_unmount: &mut Vec<String>,
    ) -> VolumeResult<()> {
        let my_user_id = self.base.mount_user_id();
        let src = format!(
            "{}/{}",
            get_fuse_mount_path_for_user(other_user_id, other_label),
            other_user_id
        );
        let dst = format!(
            "{}/{}",
            get_fuse_mount_path_for_user(my_user_id, other_label),
            other_user_id
        );
        ctx.sys.bind_mount(&src, &dst)?;
        paths_to_unmount.push(dst.clone());
        self.shared_storage_mount_path = dst;
        Ok(())
    }

    pub fn unbind_shared_storage_mount_path(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if !self.shared_storage_mount_path.is_empty() {
            let target = std::mem::take(&mut self.shared_storage_mount_path);
            return ctx.sys.unmount_tree(&target);
        }
        Ok(())
    }

    fn mount_fuse_bind_mounts(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let label = self.get_label();
        let user_id = self.base.mount_user_id();
        let mut mounted_paths: Vec<String> = Vec::new();

        let android_src = if self.use_sdcardfs {
            format!("/mnt/runtime/default/{}/{}/Android", label, user_id)
        } else {
            format!("{}/{}/Android", self.raw_path, user_id)
        };

        let result: VolumeResult<()> = (|| {
            let data_src = format!("{}/data", android_src);
            let data_dst = format!("/mnt/user/{}/{}/{}/Android/data", user_id, label, user_id);
            ctx.sys.bind_mount(&data_src, &data_dst)?;
            mounted_paths.push(data_dst);

            let obb_src = format!("{}/obb", android_src);
            let obb_dst = format!("/mnt/user/{}/{}/{}/Android/obb", user_id, label, user_id);
            ctx.sys.bind_mount(&obb_src, &obb_dst)?;
            mounted_paths.push(obb_dst);

            if self.use_sdcardfs {
                let inst_src = format!("/mnt/runtime/write/{}/{}/Android/obb", label, user_id);
                let inst_dst = format!(
                    "/mnt/installer/{}/{}/{}/Android/obb",
                    user_id, label, user_id
                );
                ctx.sys.bind_mount(&inst_src, &inst_dst)?;
                mounted_paths.push(inst_dst);
            }

            if let Some(shared_user) = ctx.shared_storage_user {
                if shared_user != USER_UNKNOWN && shared_user != user_id {
                    self.bind_mount_shared_user(shared_user, &label, ctx, &mut mounted_paths)?;
                    // Reciprocal bind mount so `shared_user` also sees this user's FUSE subtree
                    // (matches AOSP EmulatedVolume::MountFuseBindMounts).
                    let my_src = format!(
                        "{}/{}",
                        get_fuse_mount_path_for_user(user_id, &label),
                        user_id
                    );
                    let their_dst = format!(
                        "{}/{}",
                        get_fuse_mount_path_for_user(shared_user, &label),
                        user_id
                    );
                    ctx.sys.bind_mount(&my_src, &their_dst)?;
                    mounted_paths.push(their_dst);
                }
            }

            Ok(())
        })();

        if result.is_err() {
            for p in mounted_paths.into_iter().rev() {
                let _ = ctx.sys.unmount_tree(&p);
            }
        }
        result
    }

    fn unmount_fuse_bind_mounts(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let label = self.get_label();
        let user_id = self.base.mount_user_id();

        let _ = self.unbind_shared_storage_mount_path(ctx);

        if self.use_sdcardfs || self.app_data_isolation_enabled {
            let installer_target = format!(
                "/mnt/installer/{}/{}/{}/Android/obb",
                user_id, label, user_id
            );
            let _ = ctx.sys.unmount_tree(&installer_target);
        }

        if self.app_data_isolation_enabled {
            let obb_target = format!(
                "/mnt/androidwritable/{}/{}/{}/Android/obb",
                user_id, label, user_id
            );
            let _ = ctx.sys.unmount_tree(&obb_target);

            let data_target = format!(
                "/mnt/androidwritable/{}/{}/{}/Android/data",
                user_id, label, user_id
            );
            let _ = ctx.sys.unmount_tree(&data_target);

            let app_obb_dir = format!("{}/{}/Android/obb", self.base.path(), user_id);
            let _ = ctx.sys.kill_processes_with_tmpfs_mount_prefix(&app_obb_dir);
        }

        let data_dst = format!("/mnt/user/{}/{}/{}/Android/data", user_id, label, user_id);
        ctx.sys.unmount_tree(&data_dst)?;

        let obb_dst = format!("/mnt/user/{}/{}/{}/Android/obb", user_id, label, user_id);
        ctx.sys.unmount_tree(&obb_dst)?;
        Ok(())
    }

    fn unmount_sdcardfs(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if !self.use_sdcardfs || self.base.mount_user_id() != 0 {
            return Ok(());
        }
        for p in [
            &self.sdcardfs_default,
            &self.sdcardfs_read,
            &self.sdcardfs_write,
            &self.sdcardfs_full,
        ] {
            if !p.is_empty() {
                let _ = ctx.sys.force_unmount(p);
                let _ = ctx.sys.rmdir(p);
            }
        }
        self.sdcardfs_default.clear();
        self.sdcardfs_read.clear();
        self.sdcardfs_write.clear();
        self.sdcardfs_full.clear();
        Ok(())
    }
}

impl VolumeLifecycle for EmulatedVolume {
    fn base(&self) -> &VolumeBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut VolumeBase {
        &mut self.base
    }

    fn get_root_path(&self) -> String {
        format!("{}/{}", self.base.internal_path(), self.base.mount_user_id())
    }

    fn do_mount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let label = self.get_label();
        let is_visible = self.base.is_visible_for_write();

        self.sdcardfs_default = format!("/mnt/runtime/default/{}", label);
        self.sdcardfs_read = format!("/mnt/runtime/read/{}", label);
        self.sdcardfs_write = format!("/mnt/runtime/write/{}", label);
        self.sdcardfs_full = format!("/mnt/runtime/full/{}", label);

        self.base.set_internal_path(&self.raw_path, ctx)?;
        self.base.set_path(format!("/storage/{}", label), ctx)?;

        ctx.sys
            .prepare_dir(&self.sdcardfs_default, 0o700, AID_ROOT, AID_ROOT)?;
        ctx.sys
            .prepare_dir(&self.sdcardfs_read, 0o700, AID_ROOT, AID_ROOT)?;
        ctx.sys
            .prepare_dir(&self.sdcardfs_write, 0o700, AID_ROOT, AID_ROOT)?;
        ctx.sys
            .prepare_dir(&self.sdcardfs_full, 0o700, AID_ROOT, AID_ROOT)?;

        if self.use_sdcardfs && self.base.mount_user_id() == 0 {
            ctx.sys.start_sdcardfs(
                &self.raw_path,
                &label,
                0,
                true,
                true,
                &self.sdcardfs_full,
            )?;
        }

        if is_visible {
            let user_id = self.base.mount_user_id();
            let volume_root = self.get_root_path();

            if let Err(e) = ctx.sys.prepare_android_dirs(&volume_root) {
                let _ = self.unmount_sdcardfs(ctx);
                return Err(e);
            }

            let fuse_fd = match ctx
                .sys
                .mount_user_fuse(user_id, self.base.internal_path(), &label)
            {
                Ok(fd) => fd,
                Err(e) => {
                    let _ = self.unmount_sdcardfs(ctx);
                    return Err(e);
                }
            };

            self.fuse_mounted = true;

            let callback_res: VolumeResult<()> = (|| {
                if let Some(cb) = self.base.mount_callback() {
                    let ready = cb
                        .on_volume_checking(fuse_fd, self.base.path(), self.base.internal_path())
                        .unwrap_or(false);
                    ctx.sys.close_fd(fuse_fd);
                    if !ready {
                        return Err(VolumeError::Io(
                            "emulated FUSE mount callback returned not ready".into(),
                        ));
                    }
                } else {
                    ctx.sys.close_fd(fuse_fd);
                }

                if !ctx.sys.is_fuse_bpf_enabled() {
                    self.mount_fuse_bind_mounts(ctx)?;
                }
                Ok(())
            })();

            if let Err(e) = callback_res {
                let user_path = format!("{}/{}", self.base.path(), user_id);
                if ctx.sys.is_enhance_fuse_unmount_enabled() {
                    let _ = ctx.sys.unmount_user_fuse_enhanced(
                        user_id,
                        self.base.internal_path(),
                        &label,
                        &user_path,
                        &[],
                    );
                } else {
                    let _ = ctx
                        .sys
                        .unmount_user_fuse(user_id, self.base.internal_path(), &label);
                }
                self.fuse_mounted = false;
                let _ = self.unmount_sdcardfs(ctx);
                return Err(e);
            }

            let fuse_path = get_fuse_mount_path_for_user(user_id, &label);
            let _ = ctx.sys.configure_read_ahead_for_fuse(&fuse_path, 256);
            let _ = ctx.sys.configure_max_dirty_ratio_for_fuse(&fuse_path, 40);
        }

        Ok(())
    }

    fn do_unmount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let user_id = self.base.mount_user_id();
        if self.fuse_mounted {
            let user_path = format!("{}/{}", self.base.path(), user_id);
            let enhance = ctx.sys.is_enhance_fuse_unmount_enabled();
            if !enhance {
                let _ = ctx.sys.kill_processes_using_path(&user_path);
            }

            let label = self.get_label();
            if !ctx.sys.is_fuse_bpf_enabled() {
                let _ = self.unmount_fuse_bind_mounts(ctx);
            }

            if enhance {
                ctx.sys.unmount_user_fuse_enhanced(
                    user_id,
                    self.base.internal_path(),
                    &label,
                    &user_path,
                    &[],
                )?;
            } else {
                ctx.sys
                    .unmount_user_fuse(user_id, self.base.internal_path(), &label)?;
            }
            self.fuse_mounted = false;
        } else {
            let _ = ctx.sys.kill_processes_using_path(self.base.path());
        }

        self.unmount_sdcardfs(ctx)
    }
}

// ============================================================================
// ObbVolume (model/ObbVolume.{h,cpp})
// ============================================================================

/// Read-only loop-backed OBB container volume (`obb:<id>`).
pub struct ObbVolume {
    base: VolumeBase,
    source_path: String,
    owner_gid: u32,
    loop_path: String,
}

impl ObbVolume {
    pub fn new(id: i32, source_path: impl Into<String>, owner_gid: u32) -> Self {
        let mut base = VolumeBase::new(VolumeType::Obb);
        let _ = base.set_id(format!("obb:{}", id));
        Self {
            base,
            source_path: source_path.into(),
            owner_gid,
            loop_path: String::new(),
        }
    }

    #[inline]
    pub fn loop_path(&self) -> &str {
        &self.loop_path
    }
}

impl VolumeLifecycle for ObbVolume {
    fn base(&self) -> &VolumeBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut VolumeBase {
        &mut self.base
    }

    fn do_create(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        self.loop_path = ctx.sys.loop_create(&self.source_path)?;
        Ok(())
    }

    fn do_destroy(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if !self.loop_path.is_empty() {
            let _ = ctx.sys.loop_destroy_by_device(&self.loop_path);
            self.loop_path.clear();
        }
        Ok(())
    }

    fn do_mount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let path = format!("/mnt/obb/{}", self.base.id());
        self.base.set_path(&path, ctx)?;

        ctx.sys.prepare_dir(&path, 0o700, AID_ROOT, AID_ROOT)?;
        ctx.sys.fs_mount(
            "vfat",
            &self.loop_path,
            &path,
            true,
            0,
            self.owner_gid,
            0o227,
            "",
            false,
        )
    }

    fn do_unmount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let path = self.base.path().to_string();
        let _ = ctx.sys.kill_processes_using_path(&path);
        let _ = ctx.sys.force_unmount(&path);
        let _ = ctx.sys.rmdir(&path);
        Ok(())
    }
}

// ============================================================================
// StubVolume (model/StubVolume.{h,cpp})
// ============================================================================

/// Externally managed volume (e.g., ARC++ / ChromeOS) tracked by `vold` without
/// issuing kernel mount/unmount syscalls.
pub struct StubVolume {
    base: VolumeBase,
    source_path: String,
    mount_path: String,
    fs_type: String,
    fs_uuid: String,
    fs_label: String,
}

impl StubVolume {
    pub fn new(
        id: u64,
        source_path: impl Into<String>,
        mount_path: impl Into<String>,
        fs_type: impl Into<String>,
        fs_uuid: impl Into<String>,
        fs_label: impl Into<String>,
    ) -> Self {
        let mut base = VolumeBase::new(VolumeType::Stub);
        let _ = base.set_id(format!("stub:{}", id));
        Self {
            base,
            source_path: source_path.into(),
            mount_path: mount_path.into(),
            fs_type: fs_type.into(),
            fs_uuid: fs_uuid.into(),
            fs_label: fs_label.into(),
        }
    }
}

impl VolumeLifecycle for StubVolume {
    fn base(&self) -> &VolumeBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut VolumeBase {
        &mut self.base
    }

    fn do_mount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if let Some(listener) = self.base.active_listener(ctx) {
            listener.on_volume_metadata_changed(
                self.base.id(),
                &self.fs_type,
                &self.fs_uuid,
                &self.fs_label,
            );
        }
        self.base.set_internal_path(&self.source_path, ctx)?;
        self.base.set_path(&self.mount_path, ctx)?;
        Ok(())
    }

    fn do_unmount(&mut self, _ctx: &VolumeContext) -> VolumeResult<()> {
        Ok(())
    }

    fn do_format(&mut self, _fs_type: &str, _ctx: &VolumeContext) -> VolumeResult<()> {
        Ok(())
    }
}

// ============================================================================
// VolumeObject (Unified Enum Wrapper)
// ============================================================================

/// Polymorphic enum unifying all concrete `vold` volume implementations.
pub enum VolumeObject {
    Public(PublicVolume),
    Private(PrivateVolume),
    Emulated(EmulatedVolume),
    Obb(ObbVolume),
    Stub(StubVolume),
}

impl VolumeObject {
    pub fn base(&self) -> &VolumeBase {
        match self {
            Self::Public(v) => v.base(),
            Self::Private(v) => v.base(),
            Self::Emulated(v) => v.base(),
            Self::Obb(v) => v.base(),
            Self::Stub(v) => v.base(),
        }
    }

    pub fn base_mut(&mut self) -> &mut VolumeBase {
        match self {
            Self::Public(v) => v.base_mut(),
            Self::Private(v) => v.base_mut(),
            Self::Emulated(v) => v.base_mut(),
            Self::Obb(v) => v.base_mut(),
            Self::Stub(v) => v.base_mut(),
        }
    }

    pub fn create(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Public(v) => VolumeBase::drive_create(v, ctx),
            Self::Private(v) => VolumeBase::drive_create(v, ctx),
            Self::Emulated(v) => VolumeBase::drive_create(v, ctx),
            Self::Obb(v) => VolumeBase::drive_create(v, ctx),
            Self::Stub(v) => VolumeBase::drive_create(v, ctx),
        }
    }

    pub fn destroy(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Public(v) => VolumeBase::drive_destroy(v, ctx),
            Self::Private(v) => VolumeBase::drive_destroy(v, ctx),
            Self::Emulated(v) => VolumeBase::drive_destroy(v, ctx),
            Self::Obb(v) => VolumeBase::drive_destroy(v, ctx),
            Self::Stub(v) => VolumeBase::drive_destroy(v, ctx),
        }
    }

    pub fn mount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Public(v) => VolumeBase::drive_mount(v, ctx),
            Self::Private(v) => VolumeBase::drive_mount(v, ctx),
            Self::Emulated(v) => VolumeBase::drive_mount(v, ctx),
            Self::Obb(v) => VolumeBase::drive_mount(v, ctx),
            Self::Stub(v) => VolumeBase::drive_mount(v, ctx),
        }
    }

    pub fn unmount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Public(v) => VolumeBase::drive_unmount(v, ctx),
            Self::Private(v) => VolumeBase::drive_unmount(v, ctx),
            Self::Emulated(v) => VolumeBase::drive_unmount(v, ctx),
            Self::Obb(v) => VolumeBase::drive_unmount(v, ctx),
            Self::Stub(v) => VolumeBase::drive_unmount(v, ctx),
        }
    }

    pub fn format(&mut self, fs_type: &str, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Public(v) => VolumeBase::drive_format(v, fs_type, ctx),
            Self::Private(v) => VolumeBase::drive_format(v, fs_type, ctx),
            Self::Emulated(v) => VolumeBase::drive_format(v, fs_type, ctx),
            Self::Obb(v) => VolumeBase::drive_format(v, fs_type, ctx),
            Self::Stub(v) => VolumeBase::drive_format(v, fs_type, ctx),
        }
    }

    pub fn get_root_path(&self) -> String {
        match self {
            Self::Public(v) => v.get_root_path(),
            Self::Private(v) => v.get_root_path(),
            Self::Emulated(v) => v.get_root_path(),
            Self::Obb(v) => v.get_root_path(),
            Self::Stub(v) => v.get_root_path(),
        }
    }

    pub fn is_fuse_mounted(&self) -> bool {
        match self {
            Self::Emulated(v) => v.is_fuse_mounted(),
            Self::Public(v) => v.fuse_mounted,
            _ => false,
        }
    }

    pub fn as_public(&self) -> Option<&PublicVolume> {
        match self {
            Self::Public(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_private(&self) -> Option<&PrivateVolume> {
        match self {
            Self::Private(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_private_mut(&mut self) -> Option<&mut PrivateVolume> {
        match self {
            Self::Private(v) => Some(v),
            _ => None,
        }
    }

    pub fn state(&self) -> VolumeState {
        self.base().state()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::{DefaultCryptoBackend, LinuxSysBackend};

    #[test]
    fn test_key_buffer_redacted_debug_and_len() {
        let kb = KeyBuffer::new(vec![0xaa; 32]);
        assert_eq!(kb.len(), 32);
        assert!(!kb.is_empty());
        let dbg = format!("{:?}", kb);
        assert!(dbg.contains("REDACTED"));
        assert!(!dbg.contains("aa"));
    }

    #[test]
    fn test_volume_encryption_method_selection() {
        let modern = DefaultCryptoBackend::new(35, "default");
        assert_eq!(
            VolumeEncryption::lookup_method(&modern),
            VolumeEncryptionMethod::DefaultKey
        );
        let disallowed_crypt = DefaultCryptoBackend::new(35, "dm-crypt");
        assert_eq!(
            VolumeEncryption::lookup_method(&disallowed_crypt),
            VolumeEncryptionMethod::Failed
        );
        let legacy = DefaultCryptoBackend::new(28, "default");
        assert_eq!(
            VolumeEncryption::lookup_method(&legacy),
            VolumeEncryptionMethod::Crypt
        );
    }

    #[test]
    fn test_stub_volume_lifecycle() {
        let ctx = VolumeContext::new(
            Arc::new(LinuxSysBackend::new()),
            Arc::new(DefaultCryptoBackend::default()),
            None,
        );
        let mut obj = VolumeObject::Stub(StubVolume::new(
            1,
            "/mnt/chromeos/MyFiles",
            "/storage/stub1",
            "fuse",
            "STUB-UUID",
            "MyFiles",
        ));
        assert_eq!(obj.base().id(), "stub:1");
        obj.create(&ctx).unwrap();
        obj.mount(&ctx).unwrap();
        assert_eq!(obj.state(), VolumeState::Mounted);
        assert_eq!(obj.base().internal_path(), "/mnt/chromeos/MyFiles");
        assert_eq!(obj.base().path(), "/storage/stub1");
        obj.unmount(&ctx).unwrap();
        obj.destroy(&ctx).unwrap();
    }

    #[test]
    fn test_emulated_volume_labels_and_root_path() {
        let mut evol = EmulatedVolume::new_adopted(
            "/mnt/expand/abc/media",
            super::super::makedev(179, 65),
            "abc",
            10,
            false,
            true,
        );
        evol.base_mut().set_mount_user_id(10).unwrap();
        assert_eq!(evol.base().id(), "emulated:179,65;10");
        assert_eq!(evol.get_label(), "abc");
        evol.base_mut().set_mount_flags(mount_flags::PRIMARY).unwrap();
        assert_eq!(evol.get_label(), "emulated");
    }
}
