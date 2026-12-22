// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `MoveStorage` background migration worker (`MoveStorage.{h,cpp}`)
//! and `AppFuseUtil` (`/dev/fuse` mount/unmount/open, `AppFuseUtil.{h,cpp}`).
//!
//! Reuses overflow-safe progress/space math and mount-option formatting from
//! `crate::appfuse_move`.

#![allow(clippy::all)]

use std::os::unix::io::RawFd;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::appfuse_move::{
    build_appfuse_file_path, build_appfuse_mount_path_for_id, move_calc_progress,
    move_copy_delta_bytes, move_has_enough_space, move_rm_delta_bytes, AppFuseMountOptions,
    MOVE_FAILED_INTERNAL_ERROR, MOVE_PROGRESS_CLEANUP_START, MOVE_PROGRESS_COPY_DONE,
    MOVE_PROGRESS_COPY_START, MOVE_PROGRESS_RM_TARGET_START, MOVE_SUCCEEDED,
};
use crate::volume_model::VolumeType;

use super::volume_base::VolumeContext;
use super::volumes::VolumeObject;
use super::{
    lock_unpoisoned, SysBackend, TaskListener, VolumeError, VolumeResult, AID_ROOT, EINVAL, ENOENT,
    MNT_DETACH, MS_NOATIME, MS_NODEV, MS_NOEXEC, MS_NOSUID, UMOUNT_NOFOLLOW,
};

const K_CP_PATH: &str = "/system/bin/cp";
const K_RM_PATH: &str = "/system/bin/rm";
const O_RDWR: i32 = 2;

// ============================================================================
// AppFuseUtil (AppFuseUtil.{h,cpp})
// ============================================================================

/// Owned FUSE device file descriptor returned by [`mount_app_fuse`].
#[derive(Debug)]
pub struct AppFuseHandle {
    pub device_fd: RawFd,
    pub mount_path: String,
}

/// Mounts an AppFuse `/dev/fuse` instance at `/mnt/appfuse/<uid>_<mount_id>`.
///
/// Mirrors `AppFuseUtil.cpp::MountAppFuse`:
/// 1. Validates `mount_id` and builds `/mnt/appfuse/<uid>_<mount_id>`
/// 2. Force-unmounts any dangling mount at the target path
/// 3. Prepares the mount directory (`0700`, root:root)
/// 4. Opens `/dev/fuse` (`O_RDWR`, deliberately without `O_CLOEXEC`)
/// 5. Mounts `fuse` with `MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_NOATIME` and
///    formatted SELinux + FUSE options via `crate::appfuse_move::AppFuseMountOptions`.
pub fn mount_app_fuse(
    uid: u32,
    mount_id: i32,
    sys: &dyn SysBackend,
) -> VolumeResult<AppFuseHandle> {
    let path = build_appfuse_mount_path_for_id(uid, mount_id)
        .map_err(|e| VolumeError::InvalidInput(e.to_string()))?;

    let _ = sys.force_unmount(&path);
    sys.prepare_dir(&path, 0o700, AID_ROOT, AID_ROOT)?;

    let device_fd = sys.open_file("/dev/fuse", O_RDWR)?;
    let opts = match AppFuseMountOptions::new(device_fd, 0, 0).build() {
        Ok(o) => o,
        Err(e) => {
            sys.close_fd(device_fd);
            return Err(VolumeError::InvalidInput(e.to_string()));
        }
    };

    if let Err(e) = sys.raw_mount(
        "/dev/fuse",
        &path,
        Some("fuse"),
        MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_NOATIME,
        Some(&opts),
    ) {
        sys.close_fd(device_fd);
        return Err(e);
    }

    Ok(AppFuseHandle {
        device_fd,
        mount_path: path,
    })
}

/// Unmounts `/mnt/appfuse/<uid>_<mount_id>` using `UMOUNT_NOFOLLOW | MNT_DETACH`
/// (ignoring `EINVAL`/`ENOENT`) and removes the mount directory.
pub fn unmount_app_fuse(uid: u32, mount_id: i32, sys: &dyn SysBackend) -> VolumeResult<()> {
    let path = build_appfuse_mount_path_for_id(uid, mount_id)
        .map_err(|e| VolumeError::InvalidInput(e.to_string()))?;

    match sys.raw_umount2(&path, UMOUNT_NOFOLLOW | MNT_DETACH) {
        Ok(()) => {}
        Err(VolumeError::Errno(EINVAL)) | Err(VolumeError::Errno(ENOENT)) => {}
        Err(e) => return Err(e),
    }

    sys.rmdir(&path)
}

/// Opens `/mnt/appfuse/<uid>_<mount_id>/<file_id>` with `flags` (retrying on `EINTR`).
pub fn open_app_fuse_file(
    uid: u32,
    mount_id: i32,
    file_id: i32,
    flags: i32,
    sys: &dyn SysBackend,
) -> VolumeResult<RawFd> {
    if mount_id < 0 {
        return Err(VolumeError::InvalidInput("negative appfuse mount_id".into()));
    }
    let name = mount_id.to_string();
    let path = build_appfuse_file_path(uid, &name, file_id)
        .map_err(|e| VolumeError::InvalidInput(e.to_string()))?;
    sys.open_file(&path, flags)
}

// ============================================================================
// MoveStorage (MoveStorage.{h,cpp})
// ============================================================================

fn notify_progress(progress: i32, listener: Option<&dyn TaskListener>) {
    if let Some(l) = listener {
        l.on_status(progress, &[]);
    }
}

fn push_back_contents(
    path: &str,
    cmd: &mut Vec<String>,
    search_levels: usize,
    sys: &dyn SysBackend,
) -> bool {
    if search_levels == 0 {
        cmd.push(path.to_string());
        return true;
    }
    let entries = match sys.read_dir_entries(path) {
        Ok(e) => e,
        Err(_) => return false,
    };
    let mut found = false;
    for name in entries {
        let subdir = format!("{}/{}", path, name);
        found |= push_back_contents(&subdir, cmd, search_levels - 1, sys);
    }
    found
}

fn exec_rm(
    path: &str,
    start_progress: i32,
    step_progress: i32,
    listener: Option<&dyn TaskListener>,
    sys: &dyn SysBackend,
) -> VolumeResult<()> {
    notify_progress(start_progress, listener);

    let expected_bytes = sys.get_tree_bytes(path);
    let start_free_bytes = sys.get_free_bytes(path);

    let mut cmd = vec![K_RM_PATH.to_string(), "-f".to_string(), "-R".to_string()];
    if !push_back_contents(path, &mut cmd, 2, sys) {
        return Ok(());
    }

    if sys.is_blocking_exec_enabled() {
        return sys.fork_execvp(&cmd);
    }

    let pid = sys.spawn_async(&cmd)?;
    let end_progress = start_progress.saturating_add(step_progress);
    loop {
        match sys.try_wait_pid(pid)? {
            Some(0) => return Ok(()),
            Some(code) => return Err(VolumeError::ExitStatus(code)),
            None => {}
        }
        thread::sleep(Duration::from_secs(1));
        let delta = move_rm_delta_bytes(start_free_bytes, sys.get_free_bytes(path));
        let pct = move_calc_progress(delta, expected_bytes, start_progress, end_progress);
        notify_progress(pct, listener);
    }
}

fn exec_cp(
    from_path: &str,
    to_path: &str,
    start_progress: i32,
    step_progress: i32,
    listener: Option<&dyn TaskListener>,
    sys: &dyn SysBackend,
) -> VolumeResult<()> {
    notify_progress(start_progress, listener);

    let expected_bytes = sys.get_tree_bytes(from_path);
    let start_free_bytes = sys.get_free_bytes(to_path);

    if !move_has_enough_space(expected_bytes, start_free_bytes, 0) {
        return Err(VolumeError::Io(format!(
            "source data size {} exceeds target free space {}",
            expected_bytes, start_free_bytes
        )));
    }

    let mut cmd = vec![
        K_CP_PATH.to_string(),
        "-p".to_string(),
        "-R".to_string(),
        "-P".to_string(),
        "-d".to_string(),
    ];
    if !push_back_contents(from_path, &mut cmd, 1, sys) {
        return Ok(());
    }
    cmd.push(to_path.to_string());

    if sys.is_blocking_exec_enabled() {
        return sys.fork_execvp(&cmd);
    }

    let pid = sys.spawn_async(&cmd)?;
    let end_progress = start_progress.saturating_add(step_progress);
    loop {
        match sys.try_wait_pid(pid)? {
            Some(0) => return Ok(()),
            Some(code) => return Err(VolumeError::ExitStatus(code)),
            None => {}
        }
        thread::sleep(Duration::from_secs(1));
        let delta = move_copy_delta_bytes(start_free_bytes, sys.get_free_bytes(to_path));
        let pct = move_calc_progress(delta, expected_bytes, start_progress, end_progress);
        notify_progress(pct, listener);
    }
}

fn bring_offline(vol: &Arc<Mutex<VolumeObject>>, ctx: &VolumeContext) {
    let mut guard = lock_unpoisoned(vol);
    if guard.base().is_created() {
        let _ = guard.destroy(ctx);
    }
    let _ = guard.base_mut().set_silent(true);
    let _ = guard.create(ctx);
    let _ = guard.base_mut().set_mount_flags(0);
    let _ = guard.mount(ctx);
}

fn bring_online(vol: &Arc<Mutex<VolumeObject>>, ctx: &VolumeContext) {
    let mut guard = lock_unpoisoned(vol);
    if guard.base().is_created() {
        let _ = guard.destroy(ctx);
    }
    let _ = guard.base_mut().set_silent(false);
    let _ = guard.create(ctx);
}

/// Executes a storage migration between two emulated volumes synchronously.
///
/// Lock discipline matches `MoveStorage.cpp`: `vm_lock` is held ONLY while
/// transitioning `from` and `to` offline/online, never while running `rm`/`cp`.
pub fn move_storage(
    from: Arc<Mutex<VolumeObject>>,
    to: Arc<Mutex<VolumeObject>>,
    vm_lock: Arc<Mutex<()>>,
    ctx: VolumeContext,
    listener: Option<Arc<dyn TaskListener>>,
) -> i32 {
    let res = move_storage_internal(&from, &to, &vm_lock, &ctx, listener.as_deref());
    let status = match res {
        Ok(()) => 0,
        Err(_) => -1,
    };
    if let Some(ref l) = listener {
        l.on_finished(status, &[]);
    }
    status
}

/// Spawns [`move_storage`] on a dedicated background worker thread.
pub struct MoveStorageWorker {
    handle: Option<JoinHandle<i32>>,
}

impl MoveStorageWorker {
    pub fn join(mut self) -> i32 {
        match self.handle.take() {
            Some(h) => h.join().unwrap_or(-1),
            None => -1,
        }
    }
}

pub fn move_storage_async(
    from: Arc<Mutex<VolumeObject>>,
    to: Arc<Mutex<VolumeObject>>,
    vm_lock: Arc<Mutex<()>>,
    ctx: VolumeContext,
    listener: Option<Arc<dyn TaskListener>>,
) -> VolumeResult<MoveStorageWorker> {
    let handle = thread::Builder::new()
        .name("vold-move-storage".to_string())
        .spawn(move || move_storage(from, to, vm_lock, ctx, listener))
        .map_err(|e| VolumeError::Io(format!("failed to spawn MoveStorage thread: {}", e)))?;
    Ok(MoveStorageWorker {
        handle: Some(handle),
    })
}

fn move_storage_internal(
    from: &Arc<Mutex<VolumeObject>>,
    to: &Arc<Mutex<VolumeObject>>,
    vm_lock: &Arc<Mutex<()>>,
    ctx: &VolumeContext,
    listener: Option<&dyn TaskListener>,
) -> VolumeResult<()> {
    let from_type = lock_unpoisoned(from).base().vol_type();
    let to_type = lock_unpoisoned(to).base().vol_type();
    if from_type != VolumeType::Emulated || to_type != VolumeType::Emulated {
        notify_progress(MOVE_FAILED_INTERNAL_ERROR, listener);
        return Err(VolumeError::Unsupported(
            "MoveStorage only supports Emulated volumes".into(),
        ));
    }

    // Step 1: bring both volumes offline silently under VM lock.
    {
        let _guard = lock_unpoisoned(vm_lock);
        bring_offline(from, ctx);
        bring_offline(to, ctx);
    }

    let from_path = lock_unpoisoned(from).base().internal_path().to_string();
    let to_path = lock_unpoisoned(to).base().internal_path().to_string();

    // Step 2: clean stale target data (10..20%).
    if let Err(e) = exec_rm(
        &to_path,
        MOVE_PROGRESS_RM_TARGET_START,
        10,
        listener,
        ctx.sys.as_ref(),
    ) {
        {
            let _guard = lock_unpoisoned(vm_lock);
            bring_online(from, ctx);
            bring_online(to, ctx);
        }
        notify_progress(MOVE_FAILED_INTERNAL_ERROR, listener);
        return Err(e);
    }

    // Step 3: copy source -> target (20..80%).
    if let Err(e) = exec_cp(
        &from_path,
        &to_path,
        MOVE_PROGRESS_COPY_START,
        60,
        listener,
        ctx.sys.as_ref(),
    ) {
        // Clean partially copied target data.
        let _ = exec_rm(&to_path, 80, 1, listener, ctx.sys.as_ref());
        {
            let _guard = lock_unpoisoned(vm_lock);
            bring_online(from, ctx);
            bring_online(to, ctx);
        }
        notify_progress(MOVE_FAILED_INTERNAL_ERROR, listener);
        return Err(e);
    }

    // Magic progress 82 watched by StorageManagerService to confirm copy completion.
    notify_progress(MOVE_PROGRESS_COPY_DONE, listener);
    {
        let _guard = lock_unpoisoned(vm_lock);
        bring_online(from, ctx);
        bring_online(to, ctx);
    }

    // Step 4: clean old source data (85..100%).
    if let Err(e) = exec_rm(
        &from_path,
        MOVE_PROGRESS_CLEANUP_START,
        15,
        listener,
        ctx.sys.as_ref(),
    ) {
        {
            let _guard = lock_unpoisoned(vm_lock);
            bring_online(from, ctx);
            bring_online(to, ctx);
        }
        notify_progress(MOVE_FAILED_INTERNAL_ERROR, listener);
        return Err(e);
    }

    notify_progress(MOVE_SUCCEEDED, listener);
    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::volumes::EmulatedVolume;
    use crate::volume::{DefaultCryptoBackend, FsMetadata};

    struct MockMoveSys {
        free_bytes: u64,
        tree_bytes: u64,
        mounted: Mutex<Vec<String>>,
        unmounted: Mutex<Vec<String>>,
        removed_dirs: Mutex<Vec<String>>,
        cmds: Mutex<Vec<Vec<String>>>,
    }

    impl MockMoveSys {
        fn new(tree_bytes: u64, free_bytes: u64) -> Self {
            Self {
                free_bytes,
                tree_bytes,
                mounted: Mutex::new(Vec::new()),
                unmounted: Mutex::new(Vec::new()),
                removed_dirs: Mutex::new(Vec::new()),
                cmds: Mutex::new(Vec::new()),
            }
        }
    }

    impl SysBackend for MockMoveSys {
        fn create_device_node(&self, _: &str, _: u64) -> VolumeResult<()> { Ok(()) }
        fn destroy_device_node(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn get_block_dev_size(&self, _: &str) -> VolumeResult<u64> { Ok(0) }
        fn wipe_block_device(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn read_metadata(&self, _: &str, _: bool) -> VolumeResult<FsMetadata> {
            Ok(FsMetadata::default())
        }
        fn is_filesystem_supported(&self, _: &str) -> bool { true }
        fn is_virtio_blk_device(&self, _: u32) -> bool { false }
        fn is_sdcardfs_used(&self) -> bool { false }
        fn is_fuse_bpf_enabled(&self) -> bool { false }
        fn is_app_data_isolation_enabled(&self) -> bool { false }
        fn is_enhance_fuse_unmount_enabled(&self) -> bool { true }
        fn is_virtual_disk_enabled(&self) -> bool { false }
        fn is_blocking_exec_enabled(&self) -> bool { true }
        fn fs_check(&self, _: &str, _: &str, _: &str, _: bool) -> VolumeResult<()> { Ok(()) }
        fn fs_mount(&self, _: &str, _: &str, _: &str, _: bool, _: u32, _: u32, _: u32, _: &str, _: bool) -> VolumeResult<()> { Ok(()) }
        fn fs_format(&self, _: &str, _: &str, _: &str) -> VolumeResult<()> { Ok(()) }
        fn fork_execvp(&self, args: &[String]) -> VolumeResult<()> {
            self.cmds.lock().unwrap().push(args.to_vec());
            Ok(())
        }
        fn fork_execvp_output(&self, _: &[String]) -> VolumeResult<Vec<String>> { Ok(Vec::new()) }
        fn spawn_async(&self, _: &[String]) -> VolumeResult<i32> { Ok(1) }
        fn try_wait_pid(&self, _: i32) -> VolumeResult<Option<i32>> { Ok(Some(0)) }
        fn raw_mount(&self, _: &str, target: &str, _: Option<&str>, _: u64, _: Option<&str>) -> VolumeResult<()> {
            self.mounted.lock().unwrap().push(target.to_string());
            Ok(())
        }
        fn raw_umount2(&self, target: &str, _: i32) -> VolumeResult<()> {
            self.unmounted.lock().unwrap().push(target.to_string());
            Ok(())
        }
        fn bind_mount(&self, _: &str, _: &str) -> VolumeResult<()> { Ok(()) }
        fn force_unmount(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn unmount_tree(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn kill_processes_using_path(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn kill_processes_with_tmpfs_mount_prefix(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn mount_user_fuse(&self, _: i32, _: &str, _: &str) -> VolumeResult<RawFd> { Ok(7) }
        fn unmount_user_fuse(&self, _: i32, _: &str, _: &str) -> VolumeResult<()> { Ok(()) }
        fn unmount_user_fuse_enhanced(&self, _: i32, _: &str, _: &str, _: &str, _: &[String]) -> VolumeResult<()> { Ok(()) }
        fn configure_read_ahead_for_fuse(&self, _: &str, _: u32) -> VolumeResult<()> { Ok(()) }
        fn configure_max_dirty_ratio_for_fuse(&self, _: &str, _: u32) -> VolumeResult<()> { Ok(()) }
        fn abort_fuse_connections(&self) -> VolumeResult<()> { Ok(()) }
        fn start_sdcardfs(&self, _: &str, _: &str, _: i32, _: bool, _: bool, _: &str) -> VolumeResult<()> { Ok(()) }
        fn loop_create(&self, _: &str) -> VolumeResult<String> { Ok("/dev/block/loop0".into()) }
        fn loop_destroy_by_device(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn loop_destroy_all(&self) -> VolumeResult<()> { Ok(()) }
        fn loop_create_image_file(&self, _: &str, _: u64) -> VolumeResult<()> { Ok(()) }
        fn prepare_dir(&self, _: &str, _: u32, _: u32, _: u32) -> VolumeResult<()> { Ok(()) }
        fn prepare_dir_with_attrs(&self, _: &str, _: u32, _: u32, _: u32, _: u32) -> VolumeResult<()> { Ok(()) }
        fn prepare_mount_dir_for_user(&self, _: i32) -> VolumeResult<()> { Ok(()) }
        fn prepare_android_dirs(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn prepare_app_dir_from_root(&self, _: &str, _: &str, _: i32, _: bool) -> VolumeResult<()> { Ok(()) }
        fn fs_mkdirs(&self, _: &str, _: u32) -> VolumeResult<()> { Ok(()) }
        fn restorecon_recursive(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn read_file_to_string(&self, _: &str) -> VolumeResult<String> { Ok(String::new()) }
        fn write_bytes_to_file(&self, _: &str, _: &[u8]) -> VolumeResult<()> { Ok(()) }
        fn path_exists(&self, _: &str) -> bool { false }
        fn rename_path(&self, _: &str, _: &str) -> VolumeResult<()> { Ok(()) }
        fn unlink_file(&self, _: &str) -> VolumeResult<()> { Ok(()) }
        fn rmdir(&self, path: &str) -> VolumeResult<()> {
            self.removed_dirs.lock().unwrap().push(path.to_string());
            Ok(())
        }
        fn stat_rdev(&self, _: &str) -> VolumeResult<u64> { Ok(0) }
        fn stat_dev(&self, _: &str) -> VolumeResult<u64> { Ok(0) }
        fn open_file(&self, _: &str, _: i32) -> VolumeResult<RawFd> { Ok(12) }
        fn close_fd(&self, _: RawFd) {}
        fn read_dir_entries(&self, path: &str) -> VolumeResult<Vec<String>> {
            if path == "/data/media" || path == "/mnt/expand/u1/media" {
                Ok(vec!["0".to_string()])
            } else {
                Ok(vec!["Download".to_string()])
            }
        }
        fn get_tree_bytes(&self, _: &str) -> u64 { self.tree_bytes }
        fn get_free_bytes(&self, _: &str) -> u64 { self.free_bytes }
        fn generate_random_uuid(&self) -> VolumeResult<[u8; 16]> { Ok([0; 16]) }
        fn read_proc_mounts(&self) -> VolumeResult<Vec<String>> { Ok(Vec::new()) }
    }

    #[derive(Default)]
    struct RecordingTask {
        statuses: Mutex<Vec<i32>>,
        finished: Mutex<Option<i32>>,
    }

    impl TaskListener for RecordingTask {
        fn on_status(&self, status: i32, _extras: &[(String, String)]) {
            self.statuses.lock().unwrap().push(status);
        }
        fn on_finished(&self, status: i32, _extras: &[(String, String)]) {
            *self.finished.lock().unwrap() = Some(status);
        }
    }

    #[test]
    fn test_appfuse_mount_unmount_open() {
        let sys = MockMoveSys::new(0, 0);
        let handle = mount_app_fuse(10123, 5, &sys).unwrap();
        assert_eq!(handle.device_fd, 12);
        assert_eq!(handle.mount_path, "/mnt/appfuse/10123_5");

        let fd = open_app_fuse_file(10123, 5, 99, 0, &sys).unwrap();
        assert_eq!(fd, 12);

        unmount_app_fuse(10123, 5, &sys).unwrap();
        assert_eq!(sys.unmounted.lock().unwrap().as_slice(), &["/mnt/appfuse/10123_5"]);
        assert_eq!(sys.removed_dirs.lock().unwrap().as_slice(), &["/mnt/appfuse/10123_5"]);

        // Negative mount_id rejected cleanly.
        assert!(mount_app_fuse(10123, -1, &sys).is_err());
    }

    #[test]
    fn test_move_storage_progress_milestones_and_async_worker() {
        let sys = Arc::new(MockMoveSys::new(1024, 10_000));
        let ctx = VolumeContext::new(
            sys.clone(),
            Arc::new(DefaultCryptoBackend::default()),
            None,
        );
        let from = Arc::new(Mutex::new(VolumeObject::Emulated(
            EmulatedVolume::new_internal("/data/media", 0, false, false),
        )));
        let to = Arc::new(Mutex::new(VolumeObject::Emulated(
            EmulatedVolume::new_internal("/mnt/expand/u1/media", 0, false, false),
        )));
        from.lock().unwrap().create(&ctx).unwrap();
        to.lock().unwrap().create(&ctx).unwrap();

        let task = Arc::new(RecordingTask::default());
        let vm_lock = Arc::new(Mutex::new(()));
        let worker =
            move_storage_async(from, to, vm_lock, ctx, Some(task.clone())).unwrap();
        assert_eq!(worker.join(), 0);

        let statuses = task.statuses.lock().unwrap().clone();
        assert_eq!(statuses, vec![10, 20, 82, 85, MOVE_SUCCEEDED]);
        assert_eq!(*task.finished.lock().unwrap(), Some(0));
    }

    #[test]
    fn test_move_storage_insufficient_space_fails_cleanly() {
        let sys = Arc::new(MockMoveSys::new(50_000, 10_000));
        let ctx = VolumeContext::new(sys, Arc::new(DefaultCryptoBackend::default()), None);
        let from = Arc::new(Mutex::new(VolumeObject::Emulated(
            EmulatedVolume::new_internal("/data/media", 0, false, false),
        )));
        let to = Arc::new(Mutex::new(VolumeObject::Emulated(
            EmulatedVolume::new_internal("/mnt/expand/u1/media", 0, false, false),
        )));
        from.lock().unwrap().create(&ctx).unwrap();
        to.lock().unwrap().create(&ctx).unwrap();

        let task = Arc::new(RecordingTask::default());
        let rc = move_storage(from, to, Arc::new(Mutex::new(())), ctx, Some(task.clone()));
        assert_eq!(rc, -1);
        assert!(task.statuses.lock().unwrap().contains(&MOVE_FAILED_INTERNAL_ERROR));
        assert_eq!(*task.finished.lock().unwrap(), Some(-1));
    }
}
