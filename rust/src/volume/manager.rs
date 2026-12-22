// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `VolumeManager` (`VolumeManager.{h,cpp}`) for Android 17 `vold`.
//!
//! Preserves exact AOSP `mLock` vs `mCryptLock` lock-order separation, user/profile
//! lifecycle management (including shared-storage clone profiles), secure keyguard
//! pending-disk gating, virtual disk management, OBB/Stub volume registries,
//! app storage directory setup, and `/proc/mounts` reverse-order stale unmount sweeps.

#![allow(clippy::all)]

use std::collections::{BTreeSet, HashMap};
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::os::unix::io::RawFd;
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::volume_mgr_rs::{yasvara_vold_vm_bump_epoch, yasvara_vold_vm_current_epoch};
use crate::volume_model::{block_major, disk_flags, normalize_uuid_hex, VolumeState, VolumeType};

use super::disk::{build_key_path, Disk, DiskObject, DiskPartition};
use super::move_appfuse::{
    mount_app_fuse as appfuse_mount, open_app_fuse_file as appfuse_open,
    unmount_app_fuse as appfuse_unmount, AppFuseHandle,
};
use super::netlink::{BlockEventSink, NetlinkAction, NetlinkEvent};
use super::volume_base::{VolumeContext, VolumeLifecycle};
use super::volumes::{
    get_fuse_mount_path_for_user, EmulatedVolume, ObbVolume, StubVolume, VolumeObject,
};
use super::{
    lock_unpoisoned, makedev, multiuser_get_user_id, CryptoBackend, DefaultCryptoBackend,
    LinuxSysBackend, SysBackend, VoldListener, VolumeError, VolumeResult, AID_MEDIA_RW, EINTR,
    EINVAL, ENOENT, MNT_DETACH, MS_BIND, MS_NODEV, MS_NOEXEC, MS_NOSUID, MS_REC, USER_UNKNOWN,
};

const K_PATH_VIRTUAL_DISK: &str = "/data/misc/vold/virtual_disk";
const K_SIZE_VIRTUAL_DISK_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB

// ============================================================================
// Pure-Rust POSIX fnmatch(3) (flags = 0)
// ============================================================================

/// Matches `text` against a POSIX shell glob `pattern` (`*`, `?`, `[abc]`, `[!a-z]`).
pub fn fnmatch_glob(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    fnmatch_inner(p, t)
}

fn fnmatch_inner(p: &[u8], t: &[u8]) -> bool {
    let mut pi = 0usize;
    let mut ti = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < t.len() {
        if pi < p.len() {
            match p[pi] {
                b'*' => {
                    star_pi = Some(pi);
                    pi += 1;
                    star_ti = ti;
                    continue;
                }
                b'?' => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                b'[' => {
                    if let Some((matched, next_pi)) = match_char_class(&p[pi..], t[ti]) {
                        if matched {
                            pi += next_pi;
                            ti += 1;
                            continue;
                        }
                    } else if p[pi] == t[ti] {
                        pi += 1;
                        ti += 1;
                        continue;
                    }
                }
                b'\\' if pi + 1 < p.len() => {
                    if p[pi + 1] == t[ti] {
                        pi += 2;
                        ti += 1;
                        continue;
                    }
                }
                c if c == t[ti] => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                _ => {}
            }
        }
        if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_char_class(pat: &[u8], ch: u8) -> Option<(bool, usize)> {
    if pat.len() < 2 || pat[0] != b'[' {
        return None;
    }
    let mut i = 1usize;
    let negate = if i < pat.len() && (pat[i] == b'!' || pat[i] == b'^') {
        i += 1;
        true
    } else {
        false
    };
    let mut matched = false;
    let start = i;
    while i < pat.len() {
        if pat[i] == b']' && i > start {
            return Some((if negate { !matched } else { matched }, i + 1));
        }
        if i + 2 < pat.len() && pat[i + 1] == b'-' && pat[i + 2] != b']' {
            if ch >= pat[i] && ch <= pat[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if ch == pat[i] {
                matched = true;
            }
            i += 1;
        }
    }
    None
}

// ============================================================================
// DiskSource (VolumeManager::DiskSource)
// ============================================================================

/// Configured fstab/vold disk source entry matching sysfs device paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskSource {
    sys_pattern: String,
    nickname: String,
    part_num: i32,
    flags: i32,
    fs_type: String,
    mnt_opts: String,
}

impl DiskSource {
    pub fn new(
        sys_pattern: impl Into<String>,
        nickname: impl Into<String>,
        part_num: i32,
        flags: i32,
        fs_type: impl Into<String>,
        mnt_opts: impl Into<String>,
    ) -> Self {
        Self {
            sys_pattern: sys_pattern.into(),
            nickname: nickname.into(),
            part_num,
            flags,
            fs_type: fs_type.into(),
            mnt_opts: mnt_opts.into(),
        }
    }

    #[inline]
    pub fn matches(&self, sys_path: &str) -> bool {
        fnmatch_glob(&self.sys_pattern, sys_path)
    }

    #[inline]
    pub fn nickname(&self) -> &str {
        &self.nickname
    }

    #[inline]
    pub fn part_num(&self) -> i32 {
        self.part_num
    }

    #[inline]
    pub fn flags(&self) -> i32 {
        self.flags
    }

    #[inline]
    pub fn fs_type(&self) -> &str {
        &self.fs_type
    }

    #[inline]
    pub fn mnt_opts(&self) -> &str {
        &self.mnt_opts
    }
}

// ============================================================================
// VolumeManager Internal State (Protected by `mLock`)
// ============================================================================

struct VolumeManagerState {
    debug: bool,
    listener: Option<Arc<dyn VoldListener>>,
    disk_sources: Vec<Arc<DiskSource>>,
    disks: Vec<Arc<Mutex<DiskObject>>>,
    pending_disks: Vec<Arc<Mutex<DiskObject>>>,
    obb_volumes: Vec<Arc<Mutex<VolumeObject>>>,
    internal_emulated_volumes: Vec<Arc<Mutex<VolumeObject>>>,
    added_users: HashMap<i32, i32>,
    shared_storage_user: HashMap<i32, i32>,
    /// Ordered set so user 0 is always processed first (matching `std::set<userid_t>`).
    started_users: BTreeSet<i32>,
    virtual_disk_path: String,
    virtual_disk: Option<Arc<Mutex<DiskObject>>>,
    next_obb_id: i32,
    next_stub_id: u64,
    secure_keyguard_showing: bool,
}

impl VolumeManagerState {
    fn new() -> Self {
        Self {
            debug: false,
            listener: None,
            disk_sources: Vec::new(),
            disks: Vec::new(),
            pending_disks: Vec::new(),
            obb_volumes: Vec::new(),
            internal_emulated_volumes: Vec::new(),
            added_users: HashMap::new(),
            shared_storage_user: HashMap::new(),
            started_users: BTreeSet::new(),
            virtual_disk_path: String::new(),
            virtual_disk: None,
            next_obb_id: 0,
            // Matches C++ `--mNextStubId` wrapping down from `u64::MAX` / `0` without colliding.
            next_stub_id: u64::MAX,
            // Assume secure keyguard is showing until framework tells us otherwise.
            secure_keyguard_showing: true,
        }
    }

    fn build_context(
        &self,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) -> VolumeContext {
        VolumeContext {
            sys: Arc::clone(sys),
            crypto: Arc::clone(crypto),
            listener: self.listener.clone(),
            started_users: self.started_users.iter().copied().collect(),
            shared_storage_user: None,
            shared_storage_map: self
                .shared_storage_user
                .iter()
                .map(|(&u, &p)| (u, p))
                .collect(),
        }
    }

    fn find_volume(&self, id: &str) -> Option<Arc<Mutex<VolumeObject>>> {
        for vol in &self.internal_emulated_volumes {
            if lock_unpoisoned(vol).base().id() == id {
                return Some(Arc::clone(vol));
            }
        }
        for disk in &self.disks {
            if let Some(vol) = lock_unpoisoned(disk).disk().find_volume(id) {
                return Some(vol);
            }
        }
        for vol in &self.obb_volumes {
            if lock_unpoisoned(vol).base().id() == id {
                return Some(Arc::clone(vol));
            }
        }
        None
    }

    fn find_volume_with_filter<F>(&self, mut predicate: F) -> Option<Arc<Mutex<VolumeObject>>>
    where
        F: FnMut(&VolumeObject) -> bool,
    {
        for vol in &self.internal_emulated_volumes {
            if predicate(&lock_unpoisoned(vol)) {
                return Some(Arc::clone(vol));
            }
        }
        for disk in &self.disks {
            let vols = lock_unpoisoned(disk).disk().get_volumes();
            for vol in vols {
                if predicate(&lock_unpoisoned(&vol)) {
                    return Some(vol);
                }
            }
        }
        None
    }

    fn list_volumes(&self, vol_type: VolumeType) -> Vec<String> {
        let mut out = Vec::new();
        for disk in &self.disks {
            lock_unpoisoned(disk).disk().list_volumes(vol_type, &mut out);
        }
        out
    }

    fn get_shared_storage_user(&self, user_id: i32) -> i32 {
        self.shared_storage_user
            .get(&user_id)
            .copied()
            .unwrap_or(USER_UNKNOWN)
    }

    fn handle_disk_added(
        &mut self,
        disk: Arc<Mutex<DiskObject>>,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) {
        let user_zero_started = self.started_users.contains(&0);
        if self.secure_keyguard_showing || !user_zero_started {
            self.pending_disks.push(disk);
        } else {
            let ctx = self.build_context(sys, crypto);
            let _ = lock_unpoisoned(&disk).create(&ctx);
            self.disks.push(disk);
        }
    }

    fn handle_disk_changed(
        &mut self,
        device: u64,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) {
        let ctx = self.build_context(sys, crypto);
        for disk in &self.disks {
            let mut guard = lock_unpoisoned(disk);
            if guard.disk().device() == device {
                let _ = guard.read_metadata(&ctx);
                let _ = guard.read_partitions(&ctx);
            }
        }
    }

    fn handle_disk_removed(
        &mut self,
        device: u64,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) {
        let ctx = self.build_context(sys, crypto);
        let mut remaining = Vec::with_capacity(self.disks.len());
        for disk in std::mem::take(&mut self.disks) {
            let matches = lock_unpoisoned(&disk).disk().device() == device;
            if matches {
                let mut guard = lock_unpoisoned(&disk);
                if guard.disk().is_created() {
                    let _ = guard.destroy(&ctx);
                }
            } else {
                remaining.push(disk);
            }
        }
        self.disks = remaining;

        self.pending_disks
            .retain(|d| lock_unpoisoned(d).disk().device() != device);
    }

    fn create_pending_disks_if_needed(
        &mut self,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) {
        let user_zero_started = self.started_users.contains(&0);
        if !self.secure_keyguard_showing && user_zero_started && !self.pending_disks.is_empty() {
            let ctx = self.build_context(sys, crypto);
            let pending = std::mem::take(&mut self.pending_disks);
            for disk in pending {
                let _ = lock_unpoisoned(&disk).create(&ctx);
                self.disks.push(disk);
            }
        }
    }

    fn create_emulated_volumes_for_user(
        &mut self,
        user_id: i32,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) {
        let ctx = self.build_context(sys, crypto);
        let mut evol = EmulatedVolume::new_internal(
            "/data/media",
            user_id,
            sys.is_sdcardfs_used(),
            sys.is_app_data_isolation_enabled(),
        );
        let _ = evol.base_mut().set_mount_user_id(user_id);
        let mut obj = VolumeObject::Emulated(evol);
        let _ = obj.create(&ctx);
        self.internal_emulated_volumes
            .push(Arc::new(Mutex::new(obj)));

        let private_ids = self.list_volumes(VolumeType::Private);
        for id in private_ids {
            if let Some(pvol_arc) = self.find_volume(&id) {
                let mut pvol_guard = lock_unpoisoned(&pvol_arc);
                if pvol_guard.state() == VolumeState::Mounted {
                    if let Some(pvol) = pvol_guard.as_private() {
                        let media_path = format!("{}/media", pvol.base().path());
                        let raw_dev = pvol.raw_device();
                        let fs_uuid = pvol.fs_uuid().to_string();
                        let mut stacked = EmulatedVolume::new_adopted(
                            media_path,
                            raw_dev,
                            fs_uuid,
                            user_id,
                            sys.is_sdcardfs_used(),
                            sys.is_app_data_isolation_enabled(),
                        );
                        let _ = stacked.base_mut().set_mount_user_id(user_id);
                        let mut stacked_obj = VolumeObject::Emulated(stacked);
                        let _ = stacked_obj.create(&ctx);
                        pvol_guard
                            .base_mut()
                            .add_volume(Arc::new(Mutex::new(stacked_obj)));
                    }
                }
            }
        }
    }

    fn destroy_emulated_volumes_for_user(
        &mut self,
        user_id: i32,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) {
        let ctx = self.build_context(sys, crypto);
        let mut kept = Vec::with_capacity(self.internal_emulated_volumes.len());
        for vol in std::mem::take(&mut self.internal_emulated_volumes) {
            let matches = lock_unpoisoned(&vol).base().mount_user_id() == user_id;
            if matches {
                let mut guard = lock_unpoisoned(&vol);
                if guard.base().is_created() {
                    let _ = guard.destroy(&ctx);
                }
            } else {
                kept.push(vol);
            }
        }
        self.internal_emulated_volumes = kept;

        let private_ids = self.list_volumes(VolumeType::Private);
        for id in private_ids {
            if let Some(pvol_arc) = self.find_volume(&id) {
                let mut pvol_guard = lock_unpoisoned(&pvol_arc);
                if pvol_guard.state() == VolumeState::Mounted {
                    let to_remove: Vec<String> = pvol_guard
                        .base()
                        .volumes()
                        .iter()
                        .filter_map(|v| {
                            let vg = lock_unpoisoned(v);
                            if vg.base().mount_user_id() == user_id {
                                Some(vg.base().id().to_string())
                            } else {
                                None
                            }
                        })
                        .collect();
                    for rem_id in to_remove {
                        if let Some(sv) = pvol_guard.base().find_volume(&rem_id) {
                            let mut sv_guard = lock_unpoisoned(&sv);
                            if sv_guard.base().is_created() {
                                let _ = sv_guard.destroy(&ctx);
                            }
                        }
                        pvol_guard.base_mut().remove_volume_by_id(&rem_id);
                    }
                }
            }
        }
    }

    fn for_shared_public_volumes<F>(&self, user_id: i32, mut f: F)
    where
        F: FnMut(&VolumeObject),
    {
        let shared_user = self.get_shared_storage_user(user_id);
        if shared_user == USER_UNKNOWN {
            return;
        }
        let pub_ids = self.list_volumes(VolumeType::Public);
        for id in pub_ids {
            if let Some(vol_arc) = self.find_volume(&id) {
                let vol = lock_unpoisoned(&vol_arc);
                if vol.state() != VolumeState::Mounted || !vol.base().is_visible() {
                    continue;
                }
                let mount_user = vol.base().mount_user_id();
                if user_id == mount_user || mount_user != shared_user {
                    continue;
                }
                f(&vol);
            }
        }
    }

    fn update_virtual_disk(
        &mut self,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) -> VolumeResult<()> {
        if sys.is_virtual_disk_enabled() {
            if !sys.path_exists(K_PATH_VIRTUAL_DISK) {
                sys.loop_create_image_file(K_PATH_VIRTUAL_DISK, K_SIZE_VIRTUAL_DISK_BYTES / 512)?;
            }
            if self.virtual_disk.is_none() {
                let loop_path = sys.loop_create(K_PATH_VIRTUAL_DISK)?;
                let rdev = sys.stat_rdev(&loop_path)?;
                let disk = Disk::new(
                    "virtual",
                    rdev,
                    "virtual",
                    disk_flags::ADOPTABLE | disk_flags::SD,
                    sys.as_ref(),
                );
                let disk_arc = Arc::new(Mutex::new(DiskObject::Whole(disk)));
                self.virtual_disk_path = loop_path;
                self.virtual_disk = Some(Arc::clone(&disk_arc));
                self.handle_disk_added(disk_arc, sys, crypto);
            }
        } else {
            if let Some(vdisk) = self.virtual_disk.take() {
                let dev = lock_unpoisoned(&vdisk).disk().device();
                self.handle_disk_removed(dev, sys, crypto);
                if !self.virtual_disk_path.is_empty() {
                    let _ = sys.loop_destroy_by_device(&self.virtual_disk_path);
                    self.virtual_disk_path.clear();
                }
            }
            if sys.path_exists(K_PATH_VIRTUAL_DISK) {
                let _ = sys.unlink_file(K_PATH_VIRTUAL_DISK);
            }
        }
        Ok(())
    }

    fn unmount_all_locked(
        &mut self,
        sys: &Arc<dyn SysBackend>,
        crypto: &Arc<dyn CryptoBackend>,
    ) -> VolumeResult<()> {
        let ctx = self.build_context(sys, crypto);

        // 1. Unmount StubVolume disks first (ARC++ bind-mount ordering).
        for disk in &self.disks {
            let guard = lock_unpoisoned(disk);
            if guard.disk().is_stub() {
                let _ = guard.unmount_all(&ctx);
            }
        }
        // 2. Unmount internal emulated volumes.
        for vol in &self.internal_emulated_volumes {
            let _ = lock_unpoisoned(vol).unmount(&ctx);
        }
        // 3. Unmount remaining non-stub disks.
        for disk in &self.disks {
            let guard = lock_unpoisoned(disk);
            if !guard.disk().is_stub() {
                let _ = guard.unmount_all(&ctx);
            }
        }

        // 4. Reverse-order stale mount sweep of /proc/mounts.
        if let Ok(mounts) = sys.read_proc_mounts() {
            let mut to_unmount: Vec<String> = Vec::new();
            for mnt in mounts {
                let is_vold_mnt = mnt.starts_with("/mnt/")
                    && !mnt.starts_with("/mnt/scratch")
                    && !mnt.starts_with("/mnt/vendor")
                    && !mnt.starts_with("/mnt/product")
                    && !mnt.starts_with("/mnt/installer")
                    && !mnt.starts_with("/mnt/androidwritable")
                    && !mnt.starts_with("/mnt/vm");
                if is_vold_mnt || mnt.starts_with("/storage/") {
                    to_unmount.push(mnt);
                }
            }
            for path in to_unmount.into_iter().rev() {
                let _ = sys.force_unmount(&path);
            }
        }
        let _ = yasvara_vold_vm_bump_epoch();
        Ok(())
    }
}

// ============================================================================
// VolumeManager Public API
// ============================================================================

/// Central volume & disk manager for Pure Rust Android 17 `vold`.
///
/// **Lock-order contract (preserving AOSP `VolumeManager.h`):**
/// - `m_lock` (`state`) protects disk/volume/user registries.
/// - `m_crypt_lock` (`crypt_lock`) serializes fscrypt / encryption state transitions.
/// - These locks are strictly separated: `VolumeManager` never acquires `m_crypt_lock`
///   inside `m_lock`, nor `m_lock` inside `m_crypt_lock`, preventing AB/BA deadlocks.
static GLOBAL_VOLUME_MANAGER: OnceLock<Arc<VolumeManager>> = OnceLock::new();

pub struct VolumeManager {
    service_lock: Mutex<()>,
    state: Mutex<VolumeManagerState>,
    crypt_lock: Mutex<()>,
    sys: Arc<dyn SysBackend>,
    crypto: Arc<dyn CryptoBackend>,
}

impl VolumeManager {
    /// Returns the process-wide singleton `VolumeManager` instance.
    pub fn instance() -> &'static Arc<VolumeManager> {
        GLOBAL_VOLUME_MANAGER.get_or_init(|| Arc::new(Self::with_default_backends()))
    }

    /// Creates a new `VolumeManager` with explicit `SysBackend` and `CryptoBackend`.
    pub fn new(sys: Arc<dyn SysBackend>, crypto: Arc<dyn CryptoBackend>) -> Self {
        Self {
            service_lock: Mutex::new(()),
            state: Mutex::new(VolumeManagerState::new()),
            crypt_lock: Mutex::new(()),
            sys,
            crypto,
        }
    }

    /// Creates a `VolumeManager` wired to the real Linux/Android backends.
    pub fn with_default_backends() -> Self {
        Self::new(
            Arc::new(LinuxSysBackend::new()),
            Arc::new(DefaultCryptoBackend::new(35, "default")),
        )
    }

    /// Acquires the outer `mLock` guarding Binder service operations (never nested
    /// inside `mCryptLock`, and distinct from internal `state` lock to prevent re-entrancy).
    #[inline]
    pub fn lock(&self) -> MutexGuard<'_, ()> {
        lock_unpoisoned(&self.service_lock)
    }

    /// Exposes `mCryptLock` for fscrypt/encryption callers without touching `mLock`.
    #[inline]
    pub fn crypt_lock(&self) -> MutexGuard<'_, ()> {
        lock_unpoisoned(&self.crypt_lock)
    }

    /// Returns the raw `mCryptLock` mutex reference for callers needing `&Mutex<()>`.
    #[inline]
    pub fn crypt_mutex(&self) -> &Mutex<()> {
        &self.crypt_lock
    }

    /// Returns a `VolumeContext` bound to this manager's backends and current listener.
    pub fn volume_context(&self) -> VolumeContext {
        let st = lock_unpoisoned(&self.state);
        st.build_context(&self.sys, &self.crypto)
    }

    /// Remounts storage namespaces for `uid` into `mode` (`IVold::remountUid`).
    pub fn remount_uid(&self, _uid: i32, _mode: i32) -> VolumeResult<()> {
        // Android 17 uses FUSE / MediaProvider app data isolation; remountUid is a
        // lightweight compatibility hook when sdcardfs is absent.
        Ok(())
    }

    /// Remounts or unmounts per-app storage dirs for `(uid, pid, pkgs)`
    /// (`IVold::remountAppStorageDirs` / `unmountAppStorageDirs`).
    ///
    /// Mirrors AOSP `VolumeManager::handleAppStorageDirs` / `forkAndRemountStorage`
    /// (`VolumeManager.cpp:738-941`).
    pub fn handle_app_storage_dirs(
        &self,
        uid: i32,
        pid: i32,
        unmount: bool,
        pkgs: &[String],
    ) -> VolumeResult<()> {
        let user_id = multiuser_get_user_id(uid as u32);
        let fuse_mounted = {
            let st = lock_unpoisoned(&self.state);
            let mut mounted = false;
            for vol_arc in &st.internal_emulated_volumes {
                let vol = lock_unpoisoned(vol_arc);
                if vol.base().mount_user_id() == user_id
                    && vol.state() == VolumeState::Mounted
                {
                    mounted = vol.is_fuse_mounted();
                    break;
                }
            }
            mounted
        };

        if !fuse_mounted {
            return Ok(());
        }

        self.fork_and_remount_storage(uid, pid, unmount, pkgs)
    }

    fn fork_and_remount_storage(
        &self,
        uid: i32,
        pid: i32,
        do_unmount: bool,
        package_names: &[String],
    ) -> VolumeResult<()> {
        use std::ffi::CStr;

        const O_RDONLY: c_int = 0;
        const O_CLOEXEC: c_int = 0o200_0000;
        const CLONE_NEWNS: c_int = 0x0002_0000;

        extern "C" {
            fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
            fn close(fd: c_int) -> c_int;
            fn fork() -> c_int;
            fn _exit(status: c_int) -> !;
            fn setns(fd: c_int, nstype: c_int) -> c_int;
            fn mount(
                source: *const c_char,
                target: *const c_char,
                filesystemtype: *const c_char,
                mountflags: u64,
                data: *const c_void,
            ) -> c_int;
            fn umount2(target: *const c_char, flags: c_int) -> c_int;
            fn mkdir(path: *const c_char, mode: c_uint) -> c_int;
            fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
            #[cfg(target_os = "android")]
            fn __errno() -> *mut c_int;
            #[cfg(not(target_os = "android"))]
            fn __errno_location() -> *mut c_int;
        }

        struct NsFd(c_int);
        impl Drop for NsFd {
            fn drop(&mut self) {
                if self.0 >= 0 {
                    unsafe {
                        let _ = close(self.0);
                    }
                }
            }
        }

        #[inline]
        unsafe fn raw_errno() -> c_int {
            #[cfg(target_os = "android")]
            {
                *__errno()
            }
            #[cfg(not(target_os = "android"))]
            {
                *__errno_location()
            }
        }

        #[inline]
        unsafe fn retry_eintr<F: FnMut() -> c_int>(mut f: F) -> c_int {
            loop {
                let rc = f();
                if rc == -1 && raw_errno() == EINTR {
                    continue;
                }
                return rc;
            }
        }

        #[inline]
        unsafe fn umount_storage_dirs(
            ns_fd: c_int,
            android_data_dir: &CStr,
            android_obb_dir: &CStr,
            targets: &[*const c_char],
        ) -> bool {
            if setns(ns_fd, CLONE_NEWNS) != 0 {
                return false;
            }

            let mut result = true;
            for &target in targets {
                let rc = retry_eintr(|| umount2(target, MNT_DETACH));
                if rc < 0 {
                    let err = raw_errno();
                    if err != EINVAL && err != ENOENT {
                        result = false;
                    }
                }
            }

            let rc = retry_eintr(|| umount2(android_data_dir.as_ptr(), MNT_DETACH));
            if rc < 0 {
                let err = raw_errno();
                if err != EINVAL && err != ENOENT {
                    result = false;
                }
            }

            let rc = retry_eintr(|| umount2(android_obb_dir.as_ptr(), MNT_DETACH));
            if rc < 0 {
                let err = raw_errno();
                if err != EINVAL && err != ENOENT {
                    result = false;
                }
            }

            result
        }

        #[inline]
        unsafe fn remount_storage_dirs(
            ns_fd: c_int,
            android_data_dir: &CStr,
            android_obb_dir: &CStr,
            tmpfs: &CStr,
            tmpfs_opts: &CStr,
            sources: &[*const c_char],
            targets: &[*const c_char],
        ) -> bool {
            if setns(ns_fd, CLONE_NEWNS) != 0 {
                return false;
            }

            let flags = MS_NOSUID | MS_NODEV | MS_NOEXEC;
            if retry_eintr(|| {
                mount(
                    tmpfs.as_ptr(),
                    android_data_dir.as_ptr(),
                    tmpfs.as_ptr(),
                    flags,
                    tmpfs_opts.as_ptr() as *const c_void,
                )
            }) == -1
            {
                return false;
            }

            if retry_eintr(|| {
                mount(
                    tmpfs.as_ptr(),
                    android_obb_dir.as_ptr(),
                    tmpfs.as_ptr(),
                    flags,
                    tmpfs_opts.as_ptr() as *const c_void,
                )
            }) == -1
            {
                return false;
            }

            for i in 0..sources.len() {
                if retry_eintr(|| mkdir(targets[i], 0o700)) == -1 {
                    return false;
                }
                if retry_eintr(|| {
                    mount(
                        sources[i],
                        targets[i],
                        ptr::null(),
                        MS_BIND | MS_REC,
                        ptr::null(),
                    )
                }) == -1
                {
                    return false;
                }
            }

            true
        }

        let to_cstr = |s: &str| {
            CString::new(s).map_err(|_| {
                VolumeError::InvalidInput(format!("interior NUL in path: {}", s))
            })
        };

        let user_id = multiuser_get_user_id(uid as u32);
        let mnt_path = format!("/proc/{}/ns/mnt", pid);
        let c_mnt_path = to_cstr(&mnt_path)?;
        let raw_ns_fd = unsafe { retry_eintr(|| open(c_mnt_path.as_ptr(), O_RDONLY | O_CLOEXEC)) };
        if raw_ns_fd == -1 {
            return Err(VolumeError::last_errno());
        }
        let ns_fd = NsFd(raw_ns_fd);

        let is_sdcardfs = self.sys.is_sdcardfs_used();
        let src_for = |dir_name: &str, pkg: &str| -> String {
            if is_sdcardfs {
                format!(
                    "/mnt/runtime/default/emulated/{}/{}/{}",
                    user_id, dir_name, pkg
                )
            } else {
                format!(
                    "/mnt/pass_through/{}/emulated/{}/{}/{}",
                    user_id, user_id, dir_name, pkg
                )
            }
        };
        let target_for = |dir_name: &str, pkg: &str| -> String {
            format!("/storage/emulated/{}/{}/{}", user_id, dir_name, pkg)
        };

        let mut sources = Vec::with_capacity(package_names.len() * 2);
        let mut targets = Vec::with_capacity(package_names.len() * 2);
        for pkg in package_names {
            sources.push(src_for("Android/data", pkg));
            targets.push(target_for("Android/data", pkg));
            sources.push(src_for("Android/obb", pkg));
            targets.push(target_for("Android/obb", pkg));
        }

        for (src, tgt) in sources.iter().zip(targets.iter()) {
            // Setup /storage/emulated/... before EnsureDirExists so Android/ is created first.
            self.setup_app_dir(tgt, uid, false, false)?;
            self.sys.prepare_dir(src, 0o771, AID_MEDIA_RW, AID_MEDIA_RW)?;
        }

        // Pre-allocate all CStrings and pointer arrays before fork() so the child
        // performs strictly async-signal-safe syscalls.
        let c_android_data = to_cstr(&format!("/storage/emulated/{}/Android/data", user_id))?;
        let c_android_obb = to_cstr(&format!("/storage/emulated/{}/Android/obb", user_id))?;
        let c_tmpfs = to_cstr("tmpfs")?;
        let c_tmpfs_opts = to_cstr("uid=0,gid=0,mode=0751")?;

        let mut c_sources = Vec::with_capacity(sources.len());
        for s in &sources {
            c_sources.push(to_cstr(s)?);
        }
        let mut c_targets = Vec::with_capacity(targets.len());
        for t in &targets {
            c_targets.push(to_cstr(t)?);
        }
        let source_ptrs: Vec<*const c_char> = c_sources.iter().map(|s| s.as_ptr()).collect();
        let target_ptrs: Vec<*const c_char> = c_targets.iter().map(|t| t.as_ptr()).collect();

        // Fork a child so setns/mount/umount2 never mutate vold's own mount namespace.
        let child = unsafe { fork() };
        if child == 0 {
            let ok = unsafe {
                if do_unmount {
                    umount_storage_dirs(
                        ns_fd.0,
                        &c_android_data,
                        &c_android_obb,
                        &target_ptrs,
                    )
                } else {
                    remount_storage_dirs(
                        ns_fd.0,
                        &c_android_data,
                        &c_android_obb,
                        &c_tmpfs,
                        &c_tmpfs_opts,
                        &source_ptrs,
                        &target_ptrs,
                    )
                }
            };
            unsafe { _exit(if ok { 0 } else { 1 }) };
        }

        if child == -1 {
            return Err(VolumeError::last_errno());
        }

        let mut status: c_int = 0;
        let waited = unsafe { retry_eintr(|| waitpid(child, &mut status, 0)) };
        if waited == -1 {
            return Err(VolumeError::last_errno());
        }
        if (status & 0x7f) != 0 {
            return Err(VolumeError::Io(format!(
                "remount child {} did not exit normally (status={})",
                child, status
            )));
        }
        let exit_code = (status >> 8) & 0xff;
        if exit_code != 0 {
            return Err(VolumeError::ExitStatus(exit_code));
        }

        Ok(())
    }

    /// Executes `f` while holding `mCryptLock` exclusively.
    pub fn with_crypt_lock<R, F: FnOnce() -> R>(&self, f: F) -> R {
        let _guard = lock_unpoisoned(&self.crypt_lock);
        f()
    }

    /// Returns a snapshot of the current lock-free mount epoch counter.
    #[inline]
    pub fn current_mount_epoch(&self) -> u64 {
        yasvara_vold_vm_current_epoch()
    }

    pub fn set_listener(&self, listener: Option<Arc<dyn VoldListener>>) {
        lock_unpoisoned(&self.state).listener = listener;
    }

    pub fn get_listener(&self) -> Option<Arc<dyn VoldListener>> {
        lock_unpoisoned(&self.state).listener.clone()
    }

    pub fn set_debug(&self, enable: bool) {
        lock_unpoisoned(&self.state).debug = enable;
    }

    /// Starts `VolumeManager`: cleans stale mounts, tears down stale loops,
    /// creates the initial internal emulated volume for user 0, and checks virtual disk.
    pub fn start(&self) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        st.unmount_all_locked(&self.sys, &self.crypto)?;
        let _ = self.sys.loop_destroy_all();

        if !st.internal_emulated_volumes.is_empty() {
            return Err(VolumeError::Busy(
                "VolumeManager::start called with existing internal emulated volumes".into(),
            ));
        }

        let ctx = st.build_context(&self.sys, &self.crypto);
        let mut vol = EmulatedVolume::new_internal(
            "/data/media",
            0,
            self.sys.is_sdcardfs_used(),
            self.sys.is_app_data_isolation_enabled(),
        );
        let _ = vol.base_mut().set_mount_user_id(0);
        let mut obj = VolumeObject::Emulated(vol);
        let _ = obj.create(&ctx);
        st.internal_emulated_volumes
            .push(Arc::new(Mutex::new(obj)));

        let _ = st.update_virtual_disk(&self.sys, &self.crypto);
        let _ = yasvara_vold_vm_bump_epoch();
        Ok(())
    }

    pub fn add_disk_source(&self, source: Arc<DiskSource>) {
        lock_unpoisoned(&self.state).disk_sources.push(source);
    }

    pub fn find_disk(&self, id: &str) -> Option<Arc<Mutex<DiskObject>>> {
        let st = lock_unpoisoned(&self.state);
        for d in &st.disks {
            if lock_unpoisoned(d).disk().id() == id {
                return Some(Arc::clone(d));
            }
        }
        None
    }

    pub fn find_volume(&self, id: &str) -> Option<Arc<Mutex<VolumeObject>>> {
        lock_unpoisoned(&self.state).find_volume(id)
    }

    pub fn find_volume_with_filter<F>(&self, predicate: F) -> Option<Arc<Mutex<VolumeObject>>>
    where
        F: FnMut(&VolumeObject) -> bool,
    {
        lock_unpoisoned(&self.state).find_volume_with_filter(predicate)
    }

    pub fn list_volumes(&self, vol_type: VolumeType) -> Vec<String> {
        lock_unpoisoned(&self.state).list_volumes(vol_type)
    }

    pub fn get_started_users(&self) -> Vec<i32> {
        lock_unpoisoned(&self.state)
            .started_users
            .iter()
            .copied()
            .collect()
    }

    pub fn get_shared_storage_user(&self, user_id: i32) -> i32 {
        lock_unpoisoned(&self.state).get_shared_storage_user(user_id)
    }

    pub fn forget_partition(&self, part_guid: &str, _fs_uuid: &str) -> bool {
        let Some(norm_bytes) = normalize_uuid_hex(part_guid.as_bytes()) else {
            return false;
        };
        let Ok(norm_guid) = std::str::from_utf8(&norm_bytes) else {
            return false;
        };
        let key_path = build_key_path(norm_guid);
        self.sys.unlink_file(&key_path).is_ok()
    }

    pub fn on_user_added(
        &self,
        user_id: i32,
        user_serial_number: i32,
        shares_storage_with_user_id: i32,
    ) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        st.added_users.insert(user_id, user_serial_number);
        if shares_storage_with_user_id != USER_UNKNOWN {
            st.shared_storage_user
                .insert(user_id, shares_storage_with_user_id);
        }
        Ok(())
    }

    pub fn on_user_removed(&self, user_id: i32) -> VolumeResult<()> {
        self.on_user_stopped(user_id)?;
        let mut st = lock_unpoisoned(&self.state);
        st.added_users.remove(&user_id);
        st.shared_storage_user.remove(&user_id);
        Ok(())
    }

    pub fn on_user_started(&self, user_id: i32) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        if !st.started_users.contains(&user_id) {
            st.create_emulated_volumes_for_user(user_id, &self.sys, &self.crypto);
            let ctx = st.build_context(&self.sys, &self.crypto);
            st.for_shared_public_volumes(user_id, |vol| {
                if let Some(pvol) = vol.as_public() {
                    let _ = self.sys.prepare_mount_dir_for_user(user_id);
                    let _ = pvol.bind_mount_for_user(user_id, &ctx);
                }
            });
        }
        st.started_users.insert(user_id);
        st.create_pending_disks_if_needed(&self.sys, &self.crypto);
        let _ = yasvara_vold_vm_bump_epoch();
        Ok(())
    }

    pub fn on_user_stopped(&self, user_id: i32) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        if st.started_users.contains(&user_id) {
            st.destroy_emulated_volumes_for_user(user_id, &self.sys, &self.crypto);
            st.for_shared_public_volumes(user_id, |vol| {
                if let Some(pvol) = vol.as_public() {
                    let mount_path = get_fuse_mount_path_for_user(user_id, &pvol.get_stable_name());
                    let _ = self.sys.force_unmount(&mount_path);
                    let _ = self.sys.rmdir(&mount_path);
                }
            });
        }
        st.started_users.remove(&user_id);
        let _ = yasvara_vold_vm_bump_epoch();
        Ok(())
    }

    pub fn on_secure_keyguard_state_changed(&self, is_showing: bool) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        st.secure_keyguard_showing = is_showing;
        st.create_pending_disks_if_needed(&self.sys, &self.crypto);
        Ok(())
    }

    pub fn create_pending_disks_if_needed(&self) {
        let mut st = lock_unpoisoned(&self.state);
        st.create_pending_disks_if_needed(&self.sys, &self.crypto);
    }

    pub fn update_virtual_disk(&self) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        st.update_virtual_disk(&self.sys, &self.crypto)
    }

    pub fn abort_fuse(&self) -> VolumeResult<()> {
        self.sys.abort_fuse_connections()
    }

    /// Resets all disks, volumes, and user state so a restarted framework sees a fresh slate.
    pub fn reset(&self) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        let ctx = st.build_context(&self.sys, &self.crypto);

        // 1. Destroy StubVolume disks before EmulatedVolumes (ARC++ Downloads bind-mount order).
        for disk in &st.disks {
            let mut guard = lock_unpoisoned(disk);
            if guard.disk().is_stub() && guard.disk().is_created() {
                let _ = guard.destroy(&ctx);
            }
        }
        st.disks.retain(|d| !lock_unpoisoned(d).disk().is_stub());
        st.pending_disks
            .retain(|d| !lock_unpoisoned(d).disk().is_stub());

        // 2. Destroy internal emulated volumes.
        for vol in std::mem::take(&mut st.internal_emulated_volumes) {
            let mut guard = lock_unpoisoned(&vol);
            if guard.base().is_created() {
                let _ = guard.destroy(&ctx);
            }
        }

        // 3. Destroy and recreate non-stub disks.
        for disk in &st.disks {
            let mut guard = lock_unpoisoned(disk);
            if guard.disk().is_created() {
                let _ = guard.destroy(&ctx);
            }
            let _ = guard.create(&ctx);
        }

        let _ = st.update_virtual_disk(&self.sys, &self.crypto);
        st.added_users.clear();
        st.started_users.clear();
        st.shared_storage_user.clear();
        let _ = self.sys.abort_fuse_connections();
        let _ = yasvara_vold_vm_bump_epoch();
        Ok(())
    }

    /// Safely tears down all volumes and disks for device shutdown (idempotent).
    pub fn shutdown(&self) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        if st.internal_emulated_volumes.is_empty() && st.disks.is_empty() {
            return Ok(());
        }
        let ctx = st.build_context(&self.sys, &self.crypto);

        for disk in &st.disks {
            let mut guard = lock_unpoisoned(disk);
            if guard.disk().is_stub() && guard.disk().is_created() {
                let _ = guard.destroy(&ctx);
            }
        }
        for vol in std::mem::take(&mut st.internal_emulated_volumes) {
            let mut guard = lock_unpoisoned(&vol);
            if guard.base().is_created() {
                let _ = guard.destroy(&ctx);
            }
        }
        for disk in std::mem::take(&mut st.disks) {
            let mut guard = lock_unpoisoned(&disk);
            if !guard.disk().is_stub() && guard.disk().is_created() {
                let _ = guard.destroy(&ctx);
            }
        }
        st.pending_disks.clear();
        let _ = yasvara_vold_vm_bump_epoch();
        Ok(())
    }

    pub fn unmount_all(&self) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        st.unmount_all_locked(&self.sys, &self.crypto)
    }

    // -- App Storage Directories --

    /// Alias matching Workstream 4 API naming (`setup_app_storage` -> `setup_app_dir`).
    pub fn setup_app_storage(
        &self,
        path: &str,
        app_uid: i32,
        fixup_existing_only: bool,
        skip_if_dir_exists: bool,
    ) -> VolumeResult<()> {
        self.setup_app_dir(path, app_uid, fixup_existing_only, skip_if_dir_exists)
    }

    pub fn setup_app_dir(
        &self,
        path: &str,
        app_uid: i32,
        fixup_existing_only: bool,
        skip_if_dir_exists: bool,
    ) -> VolumeResult<()> {
        if !path.starts_with("/storage/") {
            return Err(VolumeError::InvalidInput(format!(
                "path {} does not start with /storage/",
                path
            )));
        }
        if path.split('/').any(|seg| seg == "." || seg == "..") {
            return Err(VolumeError::InvalidInput(format!(
                "path {} contains relative traversal",
                path
            )));
        }

        let target_user = multiuser_get_user_id(app_uid as u32);
        let (lower_path, volume_root, is_public) = {
            let st = lock_unpoisoned(&self.state);
            let vol_arc = st
                .find_volume_with_filter(|vol| {
                    if vol.state() != VolumeState::Mounted || !vol.base().is_visible_for_write() {
                        return false;
                    }
                    if vol.base().internal_path().is_empty() {
                        return false;
                    }
                    let mount_user = vol.base().mount_user_id();
                    if mount_user != USER_UNKNOWN && mount_user != target_user {
                        return false;
                    }
                    let vp = vol.base().path();
                    !vp.is_empty() && path.starts_with(vp)
                })
                .ok_or_else(|| {
                    VolumeError::InvalidInput(format!("no mounted volume for {}", path))
                })?;

            let vol = lock_unpoisoned(&vol_arc);
            let suffix = &path[vol.base().path().len()..];
            let lower = format!("{}{}", vol.base().internal_path(), suffix);
            let root = vol.get_root_path();
            let is_pub = vol.base().vol_type() == VolumeType::Public;
            (lower, root, is_pub)
        };

        let exists = self.sys.path_exists(&lower_path);
        if fixup_existing_only && !exists {
            return Ok(());
        }
        if skip_if_dir_exists && exists {
            return Ok(());
        }
        if is_public {
            return self.sys.fs_mkdirs(&lower_path, 0o700);
        }
        self.sys
            .prepare_app_dir_from_root(&lower_path, &volume_root, app_uid, fixup_existing_only)
    }

    pub fn fixup_app_dir(&self, path: &str, app_uid: i32) -> VolumeResult<()> {
        if self.sys.is_sdcardfs_used() {
            return Ok(());
        }
        self.setup_app_dir(path, app_uid, true, false)
    }

    pub fn ensure_app_dirs_created(&self, paths: &[String], app_uid: i32) -> VolumeResult<()> {
        for p in paths {
            self.setup_app_dir(p, app_uid, false, true)?;
        }
        Ok(())
    }

    // -- OBB Volumes --

    pub fn create_obb(&self, source_path: &str, owner_gid: u32) -> VolumeResult<String> {
        let mut st = lock_unpoisoned(&self.state);
        let id = st.next_obb_id;
        st.next_obb_id = st.next_obb_id.wrapping_add(1);

        let lower_source = if source_path.starts_with("/storage/") {
            let vol_arc = st
                .find_volume_with_filter(|vol| {
                    vol.state() == VolumeState::Mounted
                        && vol.base().is_visible_for_write()
                        && !vol.base().internal_path().is_empty()
                        && !vol.base().path().is_empty()
                        && source_path.starts_with(vol.base().path())
                })
                .ok_or_else(|| {
                    VolumeError::InvalidInput(format!(
                        "failed to find mounted volume for OBB {}",
                        source_path
                    ))
                })?;
            let vol = lock_unpoisoned(&vol_arc);
            format!(
                "{}{}",
                vol.base().internal_path(),
                &source_path[vol.base().path().len()..]
            )
        } else {
            source_path.to_string()
        };

        let ctx = st.build_context(&self.sys, &self.crypto);
        let mut obj = VolumeObject::Obb(ObbVolume::new(id, lower_source, owner_gid));
        obj.create(&ctx)?;
        let vol_id = obj.base().id().to_string();
        st.obb_volumes.push(Arc::new(Mutex::new(obj)));
        Ok(vol_id)
    }

    pub fn destroy_obb(&self, vol_id: &str) -> VolumeResult<()> {
        let mut st = lock_unpoisoned(&self.state);
        let ctx = st.build_context(&self.sys, &self.crypto);
        let mut remaining = Vec::with_capacity(st.obb_volumes.len());
        for vol in std::mem::take(&mut st.obb_volumes) {
            if lock_unpoisoned(&vol).base().id() == vol_id {
                let mut guard = lock_unpoisoned(&vol);
                if guard.base().is_created() {
                    let _ = guard.destroy(&ctx);
                }
            } else {
                remaining.push(vol);
            }
        }
        st.obb_volumes = remaining;
        Ok(())
    }

    // -- Stub Volumes --

    pub fn create_stub_volume(
        &self,
        source_path: &str,
        mount_path: &str,
        fs_type: &str,
        fs_uuid: &str,
        fs_label: &str,
        flags: i32,
    ) -> VolumeResult<String> {
        let mut st = lock_unpoisoned(&self.state);
        let stub_id = st.next_stub_id;
        st.next_stub_id = st.next_stub_id.wrapping_sub(1);

        let stub = StubVolume::new(stub_id, source_path, mount_path, fs_type, fs_uuid, fs_label);
        let vol_id = stub.base().id().to_string();

        let mut passed_flags = 0;
        passed_flags |= flags & disk_flags::USB;
        passed_flags |= flags & disk_flags::SD;
        if (flags & disk_flags::STUB_VISIBLE) != 0 {
            passed_flags |= disk_flags::STUB_VISIBLE;
        } else {
            passed_flags |= disk_flags::STUB_INVISIBLE;
        }

        let mut disk = Disk::new("stub", stub_id, "stub", passed_flags, self.sys.as_ref());
        disk.initialize_partition(stub)?;
        st.handle_disk_added(
            Arc::new(Mutex::new(DiskObject::Whole(disk))),
            &self.sys,
            &self.crypto,
        );
        Ok(vol_id)
    }

    pub fn destroy_stub_volume(&self, vol_id: &str) -> VolumeResult<()> {
        let mut parts = vol_id.split(':');
        let prefix = parts.next().unwrap_or("");
        let id_str = parts.next().ok_or_else(|| {
            VolumeError::InvalidInput(format!("invalid stub volume id {}", vol_id))
        })?;
        if prefix != "stub" || parts.next().is_some() {
            return Err(VolumeError::InvalidInput(format!(
                "invalid stub volume id {}",
                vol_id
            )));
        }
        let stub_id = id_str.parse::<u64>().map_err(|_| {
            VolumeError::InvalidInput(format!("invalid numeric stub id {}", id_str))
        })?;
        let mut st = lock_unpoisoned(&self.state);
        st.handle_disk_removed(stub_id, &self.sys, &self.crypto);
        Ok(())
    }

    // -- AppFuse --

    pub fn mount_app_fuse(&self, uid: u32, mount_id: i32) -> VolumeResult<AppFuseHandle> {
        appfuse_mount(uid, mount_id, self.sys.as_ref())
    }

    pub fn unmount_app_fuse(&self, uid: u32, mount_id: i32) -> VolumeResult<()> {
        appfuse_unmount(uid, mount_id, self.sys.as_ref())
    }

    pub fn open_app_fuse_file(
        &self,
        uid: u32,
        mount_id: i32,
        file_id: i32,
        flags: i32,
    ) -> VolumeResult<RawFd> {
        appfuse_open(uid, mount_id, file_id, flags, self.sys.as_ref())
    }

    // -- Netlink Block Event Handling --

    pub fn handle_block_event(&self, evt: &NetlinkEvent) {
        let mut st = lock_unpoisoned(&self.state);

        if evt.devtype != "disk" {
            return;
        }
        let (Some(major), Some(minor)) = (evt.major, evt.minor) else {
            return;
        };
        let device = makedev(major, minor);

        match evt.action {
            NetlinkAction::Add => {
                let matched_source = st
                    .disk_sources
                    .iter()
                    .find(|src| src.matches(&evt.devpath))
                    .cloned();

                if let Some(source) = matched_source {
                    let mut flags = source.flags();
                    if major == block_major::MMC || self.sys.is_virtio_blk_device(major) {
                        flags |= disk_flags::SD;
                    } else if major == block_major::CDROM {
                        flags |= disk_flags::CDROM;
                    } else {
                        flags |= disk_flags::USB;
                    }

                    let disk_obj = if source.part_num() == -1 {
                        DiskObject::Whole(Disk::new(
                            &evt.devpath,
                            device,
                            source.nickname(),
                            flags,
                            self.sys.as_ref(),
                        ))
                    } else {
                        DiskObject::Partition(DiskPartition::new(
                            &evt.devpath,
                            device,
                            source.nickname(),
                            flags,
                            source.part_num(),
                            self.sys.as_ref(),
                        ))
                    };
                    st.handle_disk_added(Arc::new(Mutex::new(disk_obj)), &self.sys, &self.crypto);
                }
            }
            NetlinkAction::Change => {
                st.handle_disk_changed(device, &self.sys, &self.crypto);
            }
            NetlinkAction::Remove => {
                st.handle_disk_removed(device, &self.sys, &self.crypto);
            }
            _ => {}
        }
    }
}

impl BlockEventSink for VolumeManager {
    fn handle_block_event(&self, evt: &NetlinkEvent) {
        VolumeManager::handle_block_event(self, evt);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::FsMetadata;
    use crate::volume_model::mount_flags;

    struct MockVmSys {
        mounts: Mutex<Vec<String>>,
        unmounted: Mutex<Vec<String>>,
        existing: Mutex<Vec<String>>,
        created_dirs: Mutex<Vec<String>>,
    }

    impl MockVmSys {
        fn new() -> Self {
            Self {
                mounts: Mutex::new(vec![
                    "/mnt/vendor/persist".into(),
                    "/mnt/media_rw/SD1".into(),
                    "/storage/SD1".into(),
                ]),
                unmounted: Mutex::new(Vec::new()),
                existing: Mutex::new(Vec::new()),
                created_dirs: Mutex::new(Vec::new()),
            }
        }
    }

    impl SysBackend for MockVmSys {
        fn create_device_node(&self, _: &str, _: u64) -> VolumeResult<()> { Ok(()) }
        fn destroy_device_node(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn get_block_dev_size(&self, _: &str) -> VolumeResult<u64> { Ok(16 * 1024 * 1024 * 1024) }
        fn wipe_block_device(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn read_metadata(&self, _: &str, _: bool) -> VolumeResult<FsMetadata> {
            Ok(FsMetadata {
                fs_type: "vfat".into(),
                fs_uuid: "CAFE-1234".into(),
                fs_label: "USB".into(),
            })
        }
        fn is_filesystem_supported(&self, _: &str) -> bool { true }
        fn is_virtio_blk_device(&self, _: u32) -> bool { false }
        fn is_sdcardfs_used(&self) -> bool { false }
        fn is_fuse_bpf_enabled(&self) -> bool { true }
        fn is_app_data_isolation_enabled(&self) -> bool { true }
        fn is_enhance_fuse_unmount_enabled(&self) -> bool { true }
        fn is_virtual_disk_enabled(&self) -> bool { false }
        fn is_blocking_exec_enabled(&self) -> bool { true }
        fn fs_check(&self, _: &str, _: &str, _: &str, _: bool) -> VolumeResult<()> { Ok(()) }
        fn fs_mount(&self, _: &str, _: &str, _: &str, _: bool, _: u32, _: u32, _: u32, _: &str, _: bool) -> VolumeResult<()> { Ok(()) }
        fn fs_format(&self, _: &str, _: &str, _: &str) -> VolumeResult<()> { Ok(()) }
        fn fork_execvp(&self, _: &[String]) -> VolumeResult<()> { Ok(()) }
        fn fork_execvp_output(&self, _: &[String]) -> VolumeResult<Vec<String>> {
            Ok(vec!["DISK mbr".into(), "PART 1 0c".into()])
        }
        fn spawn_async(&self, _: &[String]) -> VolumeResult<i32> { Ok(1) }
        fn try_wait_pid(&self, _: i32) -> VolumeResult<Option<i32>> { Ok(Some(0)) }
        fn raw_mount(&self, _: &str, _: &str, _: Option<&str>, _: u64, _: Option<&str>) -> VolumeResult<()> { Ok(()) }
        fn raw_umount2(&self, target: &str, _: i32) -> VolumeResult<()> {
            self.unmounted.lock().unwrap().push(target.to_string());
            Ok(())
        }
        fn bind_mount(&self, _: &str, _: &str) -> VolumeResult<()> { Ok(()) }
        fn force_unmount(&self, path: &str) -> VolumeResult<()> {
            self.unmounted.lock().unwrap().push(path.to_string());
            Ok(())
        }
        fn unmount_tree(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn kill_processes_using_path(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn kill_processes_with_tmpfs_mount_prefix(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn mount_user_fuse(&self, _: i32, _: &str, _: &str) -> VolumeResult<RawFd> { Ok(9) }
        fn unmount_user_fuse(&self, _: i32, _: &str, _: &str) -> VolumeResult<()> { Ok(()) }
        fn unmount_user_fuse_enhanced(&self, _: i32, _: &str, _: &str, _: &str, _: &[String]) -> VolumeResult<()> { Ok(()) }
        fn configure_read_ahead_for_fuse(&self, _: &str, _: u32) -> VolumeResult<()> { Ok(()) }
        fn configure_max_dirty_ratio_for_fuse(&self, _: &str, _: u32) -> VolumeResult<()> { Ok(()) }
        fn abort_fuse_connections(&self) -> VolumeResult<()> { Ok(()) }
        fn start_sdcardfs(&self, _: &str, _: &str, _: i32, _: bool, _: bool, _: &str) -> VolumeResult<()> { Ok(()) }
        fn loop_create(&self, _: &str) -> VolumeResult<String> { Ok("/dev/block/loop1".into()) }
        fn loop_destroy_by_device(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn loop_destroy_all(&self) -> VolumeResult<()> { Ok(()) }
        fn loop_create_image_file(&self, _: &str, _: u64) -> VolumeResult<()> { Ok(()) }
        fn prepare_dir(&self, _: &str, _: u32, _: u32, _: u32) -> VolumeResult<()> { Ok(()) }
        fn prepare_dir_with_attrs(&self, _: &str, _: u32, _: u32, _: u32, _: u32) -> VolumeResult<()> { Ok(()) }
        fn prepare_mount_dir_for_user(&self, _: i32) -> VolumeResult<()> { Ok(()) }
        fn prepare_android_dirs(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn prepare_app_dir_from_root(&self, lower_path: &str, _: &str, _: i32, _: bool) -> VolumeResult<()> {
            self.created_dirs.lock().unwrap().push(lower_path.to_string());
            Ok(())
        }
        fn fs_mkdirs(&self, path: &str, _: u32) -> VolumeResult<()> {
            self.created_dirs.lock().unwrap().push(path.to_string());
            Ok(())
        }
        fn restorecon_recursive(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn read_file_to_string(&self, path: &str) -> VolumeResult<String> {
            if path.ends_with("/device/vendor") {
                Ok("SanDisk\n".into())
            } else {
                Err(VolumeError::NotFound(path.to_string()))
            }
        }
        fn write_bytes_to_file(&self, _: &str, _: &[u8]) -> VolumeResult<()> { Ok(()) }
        fn path_exists(&self, path: &str) -> bool {
            self.existing.lock().unwrap().iter().any(|p| p == path)
        }
        fn rename_path(&self, _: &str, _: &str) -> VolumeResult<()> { Ok(()) }
        fn unlink_file(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn rmdir(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn stat_rdev(&self, _: &str) -> VolumeResult<u64> { Ok(makedev(7, 1)) }
        fn stat_dev(&self, _: &str) -> VolumeResult<u64> { Ok(1) }
        fn open_file(&self, _: &str, _: i32) -> VolumeResult<RawFd> { Ok(15) }
        fn close_fd(&self, _: RawFd) {}
        fn read_dir_entries(&self, _: &str) -> VolumeResult<Vec<String>> { Ok(Vec::new()) }
        fn get_tree_bytes(&self, _: &str) -> u64 { 0 }
        fn get_free_bytes(&self, _: &str) -> u64 { 0 }
        fn generate_random_uuid(&self) -> VolumeResult<[u8; 16]> { Ok([0; 16]) }
        fn read_proc_mounts(&self) -> VolumeResult<Vec<String>> {
            Ok(self.mounts.lock().unwrap().clone())
        }
    }

    #[test]
    fn test_fnmatch_glob_patterns() {
        assert!(fnmatch_glob("/devices/platform/soc/*.usb/*", "/devices/platform/soc/a600000.usb/sda"));
        assert!(!fnmatch_glob("/devices/platform/soc/*.usb/*", "/devices/platform/soc/ufshc/sda"));
        assert!(fnmatch_glob("sd[a-z]", "sdb"));
        assert!(!fnmatch_glob("sd[!a-z]", "sdb"));
    }

    #[test]
    fn test_volume_manager_full_flow_and_pending_disks() {
        let sys = Arc::new(MockVmSys::new());
        let vm = VolumeManager::new(sys.clone(), Arc::new(DefaultCryptoBackend::new(35, "default")));

        vm.start().unwrap();
        // /mnt/vendor/persist must NOT be force-unmounted; /storage/SD1 and /mnt/media_rw/SD1 MUST be in reverse order.
        let unmounted = sys.unmounted.lock().unwrap().clone();
        assert_eq!(unmounted, vec!["/storage/SD1", "/mnt/media_rw/SD1"]);
        assert!(vm.find_volume("emulated;0").is_some());

        vm.add_disk_source(Arc::new(DiskSource::new(
            "/devices/platform/usb/*",
            "usb",
            -1,
            disk_flags::ADOPTABLE,
            "",
            "",
        )));

        let evt = NetlinkEvent {
            action: NetlinkAction::Add,
            subsystem: "block".into(),
            devpath: "/devices/platform/usb/sda".into(),
            devtype: "disk".into(),
            major: Some(8),
            minor: Some(0),
            partn: None,
            diskseq: 1,
        };
        // Keyguard is showing and user 0 not started -> disk stays pending.
        vm.handle_block_event(&evt);
        assert!(vm.find_disk("disk:8,0").is_none());

        vm.on_user_added(0, 0, USER_UNKNOWN).unwrap();
        vm.on_user_started(0).unwrap();
        // Still gated by secure keyguard.
        assert!(vm.find_disk("disk:8,0").is_none());

        vm.on_secure_keyguard_state_changed(false).unwrap();
        // Now pending disk is created and scanned!
        assert!(vm.find_disk("disk:8,0").is_some());
        assert_eq!(vm.list_volumes(VolumeType::Public), vec!["public:8,1"]);

        // Mount emulated;0 and test setup_app_dir.
        {
            let ctx = VolumeContext::new(
                sys.clone(),
                Arc::new(DefaultCryptoBackend::new(35, "default")),
                None,
            );
            let vol = vm.find_volume("emulated;0").unwrap();
            let mut vg = vol.lock().unwrap();
            vg.base_mut()
                .set_mount_flags(mount_flags::PRIMARY | mount_flags::VISIBLE_FOR_WRITE)
                .unwrap();
            vg.mount(&ctx).unwrap();
        }
        vm.setup_app_storage("/storage/emulated/0/Android/data/com.example/files", 10123, false, false)
            .unwrap();
        assert_eq!(
            sys.created_dirs.lock().unwrap().as_slice(),
            &["/data/media/0/Android/data/com.example/files"]
        );

        // OBB & Stub lifecycle.
        let obb_id = vm.create_obb("/storage/emulated/0/test.obb", 10123).unwrap();
        assert_eq!(obb_id, "obb:0");
        assert!(vm.find_volume(&obb_id).is_some());
        vm.destroy_obb(&obb_id).unwrap();
        assert!(vm.find_volume(&obb_id).is_none());

        let stub_id = vm
            .create_stub_volume("/mnt/host", "/storage/stub", "fuse", "U1", "Host", disk_flags::STUB_VISIBLE)
            .unwrap();
        assert!(vm.find_volume(&stub_id).is_some());
        vm.destroy_stub_volume(&stub_id).unwrap();
        assert!(vm.find_volume(&stub_id).is_none());

        // Lock separation smoke check.
        let val = vm.with_crypt_lock(|| 42);
        assert_eq!(val, 42);

        vm.reset().unwrap();
        vm.shutdown().unwrap();
        // Idempotent second shutdown.
        vm.shutdown().unwrap();
    }
}
