// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `VolumeBase` state machine and lifecycle controller (`model/VolumeBase.{h,cpp}`).
//!
//! Wraps the verified 9-state FSM from `crate::volume_model` (`Unmounted`, `Checking`,
//! `Mounted`, `MountedReadOnly`, `Formatting`, `Ejecting`, `Unmountable`, `Removed`,
//! `BadRemoval`) and `VolumeType` (`Public`, `Private`, `Emulated`, `Asec`, `Obb`, `Stub`),
//! enforcing state preconditions without panicking and dispatching `VoldListener`
//! notifications (unless silenced).

#![allow(clippy::all)]

use std::sync::{Arc, Mutex};

pub use crate::volume_model::{
    is_valid_volume_transition, mount_flags, VolumeState, VolumeStateMachine, VolumeType,
};

use super::volumes::VolumeObject;
use super::{
    lock_unpoisoned, CryptoBackend, MountCallback, SysBackend, VoldListener, VolumeError,
    VolumeResult, USER_UNKNOWN,
};

// ============================================================================
// Runtime Context Passed to Volume Lifecycle Methods
// ============================================================================

/// Execution context injected into volume lifecycle operations, eliminating
/// global singletons while preserving exact AOSP `VolumeManager` semantics.
#[derive(Clone)]
pub struct VolumeContext {
    pub sys: Arc<dyn SysBackend>,
    pub crypto: Arc<dyn CryptoBackend>,
    pub listener: Option<Arc<dyn VoldListener>>,
    /// Currently started Android user IDs (ordered, user 0 first).
    pub started_users: Vec<i32>,
    /// Shared-storage parent user ID for the volume's owner (clone profile), if any.
    pub shared_storage_user: Option<i32>,
    /// Mapping of `(user_id -> shared_storage_parent_user_id)` for bind mounts.
    pub shared_storage_map: Vec<(i32, i32)>,
}

impl VolumeContext {
    pub fn new(
        sys: Arc<dyn SysBackend>,
        crypto: Arc<dyn CryptoBackend>,
        listener: Option<Arc<dyn VoldListener>>,
    ) -> Self {
        Self {
            sys,
            crypto,
            listener,
            started_users: Vec::new(),
            shared_storage_user: None,
            shared_storage_map: Vec::new(),
        }
    }

    /// Returns the shared-storage user ID for `user_id`, or `USER_UNKNOWN`.
    pub fn get_shared_storage_user(&self, user_id: i32) -> i32 {
        for &(u, parent) in &self.shared_storage_map {
            if u == user_id {
                return parent;
            }
        }
        USER_UNKNOWN
    }
}

// ============================================================================
// VolumeLifecycle Trait
// ============================================================================

/// Subclass hook trait implemented by concrete volume types (`PublicVolume`,
/// `PrivateVolume`, `EmulatedVolume`, `ObbVolume`, `StubVolume`).
pub trait VolumeLifecycle {
    fn base(&self) -> &VolumeBase;
    fn base_mut(&mut self) -> &mut VolumeBase;

    fn do_create(&mut self, _ctx: &VolumeContext) -> VolumeResult<()> {
        Ok(())
    }

    fn do_destroy(&mut self, _ctx: &VolumeContext) -> VolumeResult<()> {
        Ok(())
    }

    fn do_mount(&mut self, ctx: &VolumeContext) -> VolumeResult<()>;

    fn do_post_mount(&mut self, _ctx: &VolumeContext) {}

    fn do_unmount(&mut self, ctx: &VolumeContext) -> VolumeResult<()>;

    fn do_format(&mut self, _fs_type: &str, _ctx: &VolumeContext) -> VolumeResult<()> {
        Err(VolumeError::Unsupported("format not supported on this volume".into()))
    }

    fn get_root_path(&self) -> String {
        self.base().internal_path().to_string()
    }
}

// ============================================================================
// VolumeBase Core State
// ============================================================================

/// Shared state and FSM invariants for all Android `vold` volume types.
pub struct VolumeBase {
    id: String,
    disk_id: String,
    part_guid: String,
    vol_type: VolumeType,
    mount_flags: i32,
    mount_user_id: i32,
    fsm: VolumeStateMachine,
    path: String,
    internal_path: String,
    silent: bool,
    mount_callback: Option<Arc<dyn MountCallback>>,
    stacked_volumes: Vec<Arc<Mutex<VolumeObject>>>,
}

impl VolumeBase {
    /// Creates a new uncreated `VolumeBase` in [`VolumeState::Unmounted`].
    pub fn new(vol_type: VolumeType) -> Self {
        Self {
            id: String::new(),
            disk_id: String::new(),
            part_guid: String::new(),
            vol_type,
            mount_flags: 0,
            mount_user_id: USER_UNKNOWN,
            fsm: VolumeStateMachine::new(),
            path: String::new(),
            internal_path: String::new(),
            silent: false,
            mount_callback: None,
            stacked_volumes: Vec::new(),
        }
    }

    // -- Getters --

    #[inline]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[inline]
    pub fn disk_id(&self) -> &str {
        &self.disk_id
    }

    #[inline]
    pub fn part_guid(&self) -> &str {
        &self.part_guid
    }

    #[inline]
    pub fn vol_type(&self) -> VolumeType {
        self.vol_type
    }

    #[inline]
    pub fn mount_flags(&self) -> i32 {
        self.mount_flags
    }

    #[inline]
    pub fn mount_user_id(&self) -> i32 {
        self.mount_user_id
    }

    #[inline]
    pub fn state(&self) -> VolumeState {
        self.fsm.state()
    }

    #[inline]
    pub fn is_created(&self) -> bool {
        self.fsm.is_created()
    }

    #[inline]
    pub fn path(&self) -> &str {
        &self.path
    }

    #[inline]
    pub fn internal_path(&self) -> &str {
        &self.internal_path
    }

    #[inline]
    pub fn is_silent(&self) -> bool {
        self.silent
    }

    #[inline]
    pub fn is_emulated(&self) -> bool {
        self.vol_type == VolumeType::Emulated
    }

    #[inline]
    pub fn is_stub(&self) -> bool {
        self.vol_type == VolumeType::Stub
    }

    #[inline]
    pub fn is_visible_for_read(&self) -> bool {
        (self.mount_flags & mount_flags::VISIBLE_FOR_READ) != 0
    }

    #[inline]
    pub fn is_visible_for_write(&self) -> bool {
        (self.mount_flags & mount_flags::VISIBLE_FOR_WRITE) != 0
    }

    #[inline]
    pub fn is_visible(&self) -> bool {
        self.is_visible_for_read() || self.is_visible_for_write()
    }

    #[inline]
    pub fn is_primary(&self) -> bool {
        (self.mount_flags & mount_flags::PRIMARY) != 0
    }

    #[inline]
    pub fn mount_callback(&self) -> Option<Arc<dyn MountCallback>> {
        self.mount_callback.clone()
    }

    #[inline]
    pub fn volumes(&self) -> &[Arc<Mutex<VolumeObject>>] {
        &self.stacked_volumes
    }

    // -- Setters with exact AOSP state preconditions --

    pub fn set_id(&mut self, id: impl Into<String>) -> VolumeResult<()> {
        if self.fsm.is_created() {
            return Err(VolumeError::Busy(format!(
                "{} id change requires not created",
                self.id
            )));
        }
        self.id = id.into();
        Ok(())
    }

    pub fn set_disk_id(&mut self, disk_id: impl Into<String>) -> VolumeResult<()> {
        if self.fsm.is_created() {
            return Err(VolumeError::Busy(format!(
                "{} diskId change requires destroyed",
                self.id
            )));
        }
        self.disk_id = disk_id.into();
        Ok(())
    }

    pub fn set_part_guid(&mut self, part_guid: impl Into<String>) -> VolumeResult<()> {
        if self.fsm.is_created() {
            return Err(VolumeError::Busy(format!(
                "{} partGuid change requires destroyed",
                self.id
            )));
        }
        self.part_guid = part_guid.into();
        Ok(())
    }

    pub fn set_mount_flags(&mut self, flags: i32) -> VolumeResult<()> {
        if !self.fsm.state().allows_mount_or_format() {
            return Err(VolumeError::Busy(format!(
                "{} flags change requires state unmounted or unmountable",
                self.id
            )));
        }
        self.mount_flags = flags;
        Ok(())
    }

    pub fn set_mount_user_id(&mut self, user_id: i32) -> VolumeResult<()> {
        if !self.fsm.state().allows_mount_or_format() {
            return Err(VolumeError::Busy(format!(
                "{} user change requires state unmounted or unmountable",
                self.id
            )));
        }
        self.mount_user_id = user_id;
        Ok(())
    }

    pub fn set_silent(&mut self, silent: bool) -> VolumeResult<()> {
        if self.fsm.is_created() {
            return Err(VolumeError::Busy(format!(
                "{} silence change requires destroyed",
                self.id
            )));
        }
        self.silent = silent;
        Ok(())
    }

    pub fn set_mount_callback(&mut self, cb: Option<Arc<dyn MountCallback>>) -> VolumeResult<()> {
        self.mount_callback = cb;
        Ok(())
    }

    pub fn set_path(&mut self, path: impl Into<String>, ctx: &VolumeContext) -> VolumeResult<()> {
        if !self.fsm.state().allows_path_update() {
            return Err(VolumeError::Busy(format!(
                "{} path change requires state checking",
                self.id
            )));
        }
        self.path = path.into();
        if let Some(listener) = self.active_listener(ctx) {
            listener.on_volume_path_changed(&self.id, &self.path);
        }
        Ok(())
    }

    pub fn set_internal_path(
        &mut self,
        internal_path: impl Into<String>,
        ctx: &VolumeContext,
    ) -> VolumeResult<()> {
        if !self.fsm.state().allows_path_update() {
            return Err(VolumeError::Busy(format!(
                "{} internal path change requires state checking",
                self.id
            )));
        }
        self.internal_path = internal_path.into();
        if let Some(listener) = self.active_listener(ctx) {
            listener.on_volume_internal_path_changed(&self.id, &self.internal_path);
        }
        Ok(())
    }

    /// Returns the active `VoldListener` if `silent == false`.
    #[inline]
    pub fn active_listener<'a>(&self, ctx: &'a VolumeContext) -> Option<&'a dyn VoldListener> {
        if self.silent {
            None
        } else {
            ctx.listener.as_deref()
        }
    }

    /// Transitions the internal state machine and notifies the listener.
    pub(crate) fn set_state(&mut self, next: VolumeState, ctx: &VolumeContext) {
        // Attempt validated transition; if a recovery/re-creation path resets
        // from terminal state on re-create, `mark_created` resets the FSM.
        if self.fsm.transition(next).is_err() && next == VolumeState::Unmounted {
            self.fsm = VolumeStateMachine::new();
            let _ = self.fsm.mark_created();
        }
        if let Some(listener) = self.active_listener(ctx) {
            listener.on_volume_state_changed(&self.id, self.fsm.state(), self.mount_user_id);
        }
    }

    // -- Stacked volume management --

    pub fn add_volume(&mut self, volume: Arc<Mutex<VolumeObject>>) {
        self.stacked_volumes.push(volume);
    }

    pub fn remove_volume_by_id(&mut self, vol_id: &str) {
        self.stacked_volumes
            .retain(|v| lock_unpoisoned(v).base().id() != vol_id);
    }

    pub fn find_volume(&self, vol_id: &str) -> Option<Arc<Mutex<VolumeObject>>> {
        for v in &self.stacked_volumes {
            if lock_unpoisoned(v).base().id() == vol_id {
                return Some(Arc::clone(v));
            }
        }
        None
    }

    pub fn take_stacked_volumes(&mut self) -> Vec<Arc<Mutex<VolumeObject>>> {
        std::mem::take(&mut self.stacked_volumes)
    }

    // -- Lifecycle Driver Helpers (called by VolumeLifecycle wrappers) --

    pub fn drive_create<V: VolumeLifecycle>(vol: &mut V, ctx: &VolumeContext) -> VolumeResult<()> {
        if vol.base().is_created() {
            return Err(VolumeError::Busy(format!(
                "{} already created",
                vol.base().id()
            )));
        }
        // Reset FSM in case this volume was previously destroyed and is being
        // recreated (e.g. MoveStorage bringOffline / bringOnline).
        vol.base_mut().fsm = VolumeStateMachine::new();
        let _ = vol.base_mut().fsm.mark_created();

        let res = vol.do_create(ctx);

        {
            let b = vol.base();
            if let Some(listener) = b.active_listener(ctx) {
                listener.on_volume_created(
                    b.id(),
                    b.vol_type(),
                    b.disk_id(),
                    b.part_guid(),
                    b.mount_user_id(),
                );
            }
        }
        vol.base_mut().set_state(VolumeState::Unmounted, ctx);
        res
    }

    pub fn drive_destroy<V: VolumeLifecycle>(vol: &mut V, ctx: &VolumeContext) -> VolumeResult<()> {
        if !vol.base().is_created() {
            return Err(VolumeError::Busy(format!(
                "{} destroy requires created",
                vol.base().id()
            )));
        }

        if vol.base().state() == VolumeState::Mounted {
            let _ = Self::drive_unmount(vol, ctx);
            vol.base_mut().set_state(VolumeState::BadRemoval, ctx);
        } else {
            vol.base_mut().set_state(VolumeState::Removed, ctx);
        }

        {
            let b = vol.base();
            if let Some(listener) = b.active_listener(ctx) {
                listener.on_volume_destroyed(b.id());
            }
        }

        let res = vol.do_destroy(ctx);
        // Ensure created flag is cleared even if state machine already cleared it.
        vol.base_mut().fsm = VolumeStateMachine::new();
        res
    }

    pub fn drive_mount<V: VolumeLifecycle>(vol: &mut V, ctx: &VolumeContext) -> VolumeResult<()> {
        if !vol.base().state().allows_mount_or_format() {
            return Err(VolumeError::Busy(format!(
                "{} mount requires state unmounted or unmountable",
                vol.base().id()
            )));
        }

        vol.base_mut().set_state(VolumeState::Checking, ctx);
        let res = vol.do_mount(ctx);
        let next_state = if res.is_ok() {
            VolumeState::Mounted
        } else {
            VolumeState::Unmountable
        };
        vol.base_mut().set_state(next_state, ctx);

        if res.is_ok() {
            vol.do_post_mount(ctx);
        }
        res
    }

    pub fn drive_unmount<V: VolumeLifecycle>(vol: &mut V, ctx: &VolumeContext) -> VolumeResult<()> {
        if vol.base().state() != VolumeState::Mounted {
            return Err(VolumeError::Busy(format!(
                "{} unmount requires state mounted",
                vol.base().id()
            )));
        }

        vol.base_mut().set_state(VolumeState::Ejecting, ctx);
        let stacked = vol.base_mut().take_stacked_volumes();
        for stacked_vol in stacked {
            let mut guard = lock_unpoisoned(&stacked_vol);
            let _ = guard.destroy(ctx);
        }

        let res = vol.do_unmount(ctx);
        vol.base_mut().set_state(VolumeState::Unmounted, ctx);
        res
    }

    pub fn drive_format<V: VolumeLifecycle>(
        vol: &mut V,
        fs_type: &str,
        ctx: &VolumeContext,
    ) -> VolumeResult<()> {
        if vol.base().state() == VolumeState::Mounted {
            let _ = Self::drive_unmount(vol, ctx);
        }
        if !vol.base().state().allows_mount_or_format() {
            return Err(VolumeError::Busy(format!(
                "{} format requires state unmounted or unmountable",
                vol.base().id()
            )));
        }

        vol.base_mut().set_state(VolumeState::Formatting, ctx);
        let res = vol.do_format(fs_type, ctx);
        vol.base_mut().set_state(VolumeState::Unmounted, ctx);
        res
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::{DefaultCryptoBackend, LinuxSysBackend};

    #[derive(Default)]
    struct RecordingListener {
        events: Mutex<Vec<String>>,
    }

    impl VoldListener for RecordingListener {
        fn on_disk_created(&self, disk_id: &str, flags: i32) {
            self.events
                .lock()
                .unwrap()
                .push(format!("disk_created:{}:{}", disk_id, flags));
        }
        fn on_disk_scanned(&self, disk_id: &str) {
            self.events
                .lock()
                .unwrap()
                .push(format!("disk_scanned:{}", disk_id));
        }
        fn on_disk_metadata_changed(&self, disk_id: &str, size: u64, label: &str, sys_path: &str) {
            self.events.lock().unwrap().push(format!(
                "disk_meta:{}:{}:{}:{}",
                disk_id, size, label, sys_path
            ));
        }
        fn on_disk_destroyed(&self, disk_id: &str) {
            self.events
                .lock()
                .unwrap()
                .push(format!("disk_destroyed:{}", disk_id));
        }
        fn on_volume_created(
            &self,
            vol_id: &str,
            vol_type: VolumeType,
            disk_id: &str,
            part_guid: &str,
            user_id: i32,
        ) {
            self.events.lock().unwrap().push(format!(
                "vol_created:{}:{:?}:{}:{}:{}",
                vol_id, vol_type, disk_id, part_guid, user_id
            ));
        }
        fn on_volume_state_changed(&self, vol_id: &str, state: VolumeState, user_id: i32) {
            self.events.lock().unwrap().push(format!(
                "vol_state:{}:{:?}:{}",
                vol_id, state, user_id
            ));
        }
        fn on_volume_metadata_changed(
            &self,
            vol_id: &str,
            fs_type: &str,
            fs_uuid: &str,
            fs_label: &str,
        ) {
            self.events.lock().unwrap().push(format!(
                "vol_meta:{}:{}:{}:{}",
                vol_id, fs_type, fs_uuid, fs_label
            ));
        }
        fn on_volume_path_changed(&self, vol_id: &str, path: &str) {
            self.events
                .lock()
                .unwrap()
                .push(format!("vol_path:{}:{}", vol_id, path));
        }
        fn on_volume_internal_path_changed(&self, vol_id: &str, internal_path: &str) {
            self.events
                .lock()
                .unwrap()
                .push(format!("vol_ipath:{}:{}", vol_id, internal_path));
        }
        fn on_volume_destroyed(&self, vol_id: &str) {
            self.events
                .lock()
                .unwrap()
                .push(format!("vol_destroyed:{}", vol_id));
        }
    }

    struct DummyVolume {
        base: VolumeBase,
        fail_mount: bool,
    }

    impl VolumeLifecycle for DummyVolume {
        fn base(&self) -> &VolumeBase {
            &self.base
        }
        fn base_mut(&mut self) -> &mut VolumeBase {
            &mut self.base
        }
        fn do_mount(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
            self.base.set_internal_path("/mnt/raw/dummy", ctx)?;
            self.base.set_path("/storage/dummy", ctx)?;
            if self.fail_mount {
                Err(VolumeError::Io("simulated mount failure".into()))
            } else {
                Ok(())
            }
        }
        fn do_unmount(&mut self, _ctx: &VolumeContext) -> VolumeResult<()> {
            Ok(())
        }
        fn do_format(&mut self, _fs_type: &str, _ctx: &VolumeContext) -> VolumeResult<()> {
            Ok(())
        }
    }

    #[test]
    fn test_volume_base_full_lifecycle_and_silent_mode() {
        let listener = Arc::new(RecordingListener::default());
        let ctx = VolumeContext::new(
            Arc::new(LinuxSysBackend::new()),
            Arc::new(DefaultCryptoBackend::default()),
            Some(listener.clone()),
        );

        let mut vol = DummyVolume {
            base: VolumeBase::new(VolumeType::Public),
            fail_mount: false,
        };
        vol.base.set_id("public:8,1").unwrap();
        vol.base.set_disk_id("disk:8,0").unwrap();
        vol.base.set_mount_user_id(0).unwrap();

        VolumeBase::drive_create(&mut vol, &ctx).unwrap();
        assert_eq!(vol.base.state(), VolumeState::Unmounted);
        // Setting disk_id while created must return Busy.
        assert!(matches!(
            vol.base.set_disk_id("disk:9,0"),
            Err(VolumeError::Busy(_))
        ));

        VolumeBase::drive_mount(&mut vol, &ctx).unwrap();
        assert_eq!(vol.base.state(), VolumeState::Mounted);
        assert_eq!(vol.base.path(), "/storage/dummy");

        // Destroying while mounted must emit Ejecting -> Unmounted -> BadRemoval -> Destroyed.
        VolumeBase::drive_destroy(&mut vol, &ctx).unwrap();
        assert!(!vol.base.is_created());

        let ev = listener.events.lock().unwrap().clone();
        assert!(ev.iter().any(|s| s.contains("vol_created:public:8,1")));
        assert!(ev.iter().any(|s| s == "vol_state:public:8,1:Checking:0"));
        assert!(ev.iter().any(|s| s == "vol_state:public:8,1:Mounted:0"));
        assert!(ev.iter().any(|s| s == "vol_state:public:8,1:BadRemoval:0"));
        assert!(ev.iter().any(|s| s == "vol_destroyed:public:8,1"));

        // Silent mode suppresses all listener notifications.
        listener.events.lock().unwrap().clear();
        vol.base.set_silent(true).unwrap();
        VolumeBase::drive_create(&mut vol, &ctx).unwrap();
        VolumeBase::drive_format(&mut vol, "auto", &ctx).unwrap();
        VolumeBase::drive_destroy(&mut vol, &ctx).unwrap();
        assert!(listener.events.lock().unwrap().is_empty());
    }

    #[test]
    fn test_volume_base_mount_failure_transitions_to_unmountable() {
        let ctx = VolumeContext::new(
            Arc::new(LinuxSysBackend::new()),
            Arc::new(DefaultCryptoBackend::default()),
            None,
        );
        let mut vol = DummyVolume {
            base: VolumeBase::new(VolumeType::Public),
            fail_mount: true,
        };
        vol.base.set_id("public:8,2").unwrap();
        VolumeBase::drive_create(&mut vol, &ctx).unwrap();
        assert!(VolumeBase::drive_mount(&mut vol, &ctx).is_err());
        assert_eq!(vol.base.state(), VolumeState::Unmountable);
        VolumeBase::drive_destroy(&mut vol, &ctx).unwrap();
    }
}
