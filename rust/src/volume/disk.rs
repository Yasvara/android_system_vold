// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `Disk` and `DiskPartition` models (`model/Disk.{h,cpp}`, `model/DiskPartition.{h,cpp}`).
//!
//! Handles:
//! - Sysfs block device inspection (`size`, `ro`, `removable`, `queue/logical_block_size`,
//!   `device/vendor`, `device/manfid`, `device/model`)
//! - `sgdisk --android-dump` MBR/GPT partition table parsing via `crate::volume_model`
//! - `blkid` whole-disk fallback (including ISO9660/UDF CD-ROMs)
//! - Public (MBR), Private (GPT), and Mixed (GPT) partitioning with persisted adoptable keys
//! - Virtual disk and `StubVolume` disk support
//! - `DiskPartition` single-partition specialization.

#![allow(clippy::all)]

use std::sync::{Arc, Mutex};

use crate::volume_model::{
    block_major, classify_gpt_type_guid, disk_flags, format_disk_dev_path, format_disk_id,
    is_supported_mbr_public_type, mmc_manfid_label, normalize_uuid_hex, sanitize_label_to_string,
    static_max_minors, GptPartitionType, VolumeType,
};

use super::volume_base::VolumeContext;
use super::volumes::{KeyBuffer, PrivateVolume, PublicVolume, StubVolume, VolumeEncryption, VolumeObject};
use super::{
    dev_major, dev_minor, lock_unpoisoned, makedev, SysBackend, VolumeError, VolumeResult,
};

const K_SGDISK_PATH: &str = "/system/bin/sgdisk";

const K_SYSFS_LOOP_MAX_MINORS: &str = "/sys/module/loop/parameters/max_part";
const K_SYSFS_MMC_MAX_MINORS: &str = "/sys/module/mmc_block/parameters/mmcblk.perdev_minors";
const K_SYSFS_MMC_MAX_MINORS_DEPRECATED: &str = "/sys/module/mmcblk/parameters/perdev_minors";

const K_GPT_BASIC_DATA: &str = "EBD0A0A2-B9E5-4433-87C0-68B6B72699C7";
const K_GPT_ANDROID_META: &str = "19A710A2-B3CA-11E4-B026-10604B889DCF";
const K_GPT_ANDROID_EXPAND: &str = "193D1EA4-B3CA-11E4-B075-10604B889DCF";

/// Detected partition table format from `sgdisk --android-dump`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionTableKind {
    Unknown,
    Mbr,
    Gpt,
}

/// Sysfs block device attributes read from `/sys/<eventPath>/...`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SysfsBlockInfo {
    /// Block device size in 512-byte sectors from `<sys>/size`.
    pub size_sectors: Option<u64>,
    /// Read-only flag from `<sys>/ro`.
    pub read_only: bool,
    /// Removable media flag from `<sys>/removable`.
    pub removable: bool,
    /// Logical block size in bytes from `<sys>/queue/logical_block_size`.
    pub logical_block_size: Option<u32>,
}

impl SysfsBlockInfo {
    /// Reads sysfs block attributes best-effort without failing if optional files are absent.
    pub fn read(sys_path: &str, sys: &dyn SysBackend) -> Self {
        let size_sectors = sys
            .read_file_to_string(&format!("{}/size", sys_path))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let read_only = sys
            .read_file_to_string(&format!("{}/ro", sys_path))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .is_some_and(|v| v != 0);
        let removable = sys
            .read_file_to_string(&format!("{}/removable", sys_path))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .is_some_and(|v| v != 0);
        let logical_block_size = sys
            .read_file_to_string(&format!("{}/queue/logical_block_size", sys_path))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        Self {
            size_sectors,
            read_only,
            removable,
            logical_block_size,
        }
    }

    /// Size in bytes derived from `size_sectors * 512`.
    #[inline]
    pub fn size_bytes(&self) -> Option<u64> {
        self.size_sectors.map(|s| s.saturating_mul(512))
    }
}

/// Builds the adoptable partition key file path (`/data/misc/vold/expand_<hex>.key`).
#[inline]
pub fn build_key_path(normalized_guid_hex: &str) -> String {
    format!("/data/misc/vold/expand_{}.key", normalized_guid_hex)
}

/// Lowercase hex encoding for 16-byte random GUIDs.
fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[inline]
fn is_nvme_blk_device(major: u32, sys_path: &str) -> bool {
    sys_path.contains("nvme") && block_major::is_dynamic(major)
}

/// Parses an integer that may be decimal or `0x`-prefixed hex (e.g. sysfs `manfid`).
fn parse_int_auto_radix(s: &str) -> Option<u32> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u32>().ok()
    }
}

// ============================================================================
// Disk (model/Disk.{h,cpp})
// ============================================================================

/// Representation of a detected physical, virtual, or stub block disk.
pub struct Disk {
    id: String,
    event_path: String,
    sys_path: String,
    dev_path: String,
    device: u64,
    size: u64,
    label: String,
    sysfs_info: SysfsBlockInfo,
    volumes: Vec<Arc<Mutex<VolumeObject>>>,
    nickname: String,
    flags: i32,
    created: bool,
    just_partitioned: bool,
    skip_change: bool,
}

impl Disk {
    /// Creates a new `Disk` instance and prepares its `/dev/block/vold/disk:<maj>,<min>`
    /// device node (unless it is a stub disk).
    pub fn new(
        event_path: impl Into<String>,
        device: u64,
        nickname: impl Into<String>,
        flags: i32,
        sys: &dyn SysBackend,
    ) -> Self {
        let maj = dev_major(device);
        let min = dev_minor(device);
        let id = format_disk_id(maj, min);
        let event_path_s = event_path.into();
        let sys_path = format!("/sys/{}", event_path_s.trim_start_matches('/'));
        let dev_path = format_disk_dev_path(maj, min);

        let is_stub = (flags & (disk_flags::STUB_INVISIBLE | disk_flags::STUB_VISIBLE)) != 0;
        if !is_stub {
            let _ = sys.create_device_node(&dev_path, device);
        }

        Self {
            id,
            event_path: event_path_s,
            sys_path,
            dev_path,
            device,
            size: u64::MAX,
            label: String::new(),
            sysfs_info: SysfsBlockInfo::default(),
            volumes: Vec::new(),
            nickname: nickname.into(),
            flags,
            created: false,
            just_partitioned: false,
            skip_change: false,
        }
    }

    // -- Getters --

    #[inline]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[inline]
    pub fn event_path(&self) -> &str {
        &self.event_path
    }

    #[inline]
    pub fn sys_path(&self) -> &str {
        &self.sys_path
    }

    #[inline]
    pub fn dev_path(&self) -> &str {
        &self.dev_path
    }

    #[inline]
    pub fn device(&self) -> u64 {
        self.device
    }

    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[inline]
    pub fn label(&self) -> &str {
        &self.label
    }

    #[inline]
    pub fn nickname(&self) -> &str {
        &self.nickname
    }

    #[inline]
    pub fn flags(&self) -> i32 {
        self.flags
    }

    #[inline]
    pub fn sysfs_info(&self) -> &SysfsBlockInfo {
        &self.sysfs_info
    }

    #[inline]
    pub fn is_created(&self) -> bool {
        self.created
    }

    #[inline]
    pub fn is_stub(&self) -> bool {
        (self.flags & (disk_flags::STUB_INVISIBLE | disk_flags::STUB_VISIBLE)) != 0
    }

    #[inline]
    pub fn is_virtual(&self) -> bool {
        self.event_path == "virtual" || dev_major(self.device) == block_major::LOOP
    }

    /// Cleans up the `/dev/block/vold/disk:...` device node after destruction.
    pub fn cleanup_device_node(&self, sys: &dyn SysBackend) {
        if !self.is_stub() {
            let _ = sys.destroy_device_node(&self.dev_path);
        }
    }

    // -- Volume lookup & enumeration --

    pub fn find_volume(&self, id: &str) -> Option<Arc<Mutex<VolumeObject>>> {
        for vol in &self.volumes {
            let guard = lock_unpoisoned(vol);
            if guard.base().id() == id {
                drop(guard);
                return Some(Arc::clone(vol));
            }
            if let Some(stacked) = guard.base().find_volume(id) {
                return Some(stacked);
            }
        }
        None
    }

    pub fn list_volumes(&self, vol_type: VolumeType, out: &mut Vec<String>) {
        for vol in &self.volumes {
            let guard = lock_unpoisoned(vol);
            if guard.base().vol_type() == vol_type {
                out.push(guard.base().id().to_string());
            }
        }
    }

    pub fn get_volumes(&self) -> Vec<Arc<Mutex<VolumeObject>>> {
        let mut vols = Vec::new();
        for vol in &self.volumes {
            vols.push(Arc::clone(vol));
            let guard = lock_unpoisoned(vol);
            for stacked in guard.base().volumes() {
                vols.push(Arc::clone(stacked));
            }
        }
        vols
    }

    // -- Lifecycle --

    pub fn create(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if self.created {
            return Err(VolumeError::Busy(format!("disk {} already created", self.id)));
        }
        self.created = true;

        if let Some(ref listener) = ctx.listener {
            listener.on_disk_created(&self.id, self.flags);
        }

        if self.is_stub() {
            return self.create_stub_volume(ctx);
        }

        let _ = self.read_metadata(ctx);
        let _ = self.read_partitions(ctx);
        Ok(())
    }

    pub fn destroy(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if !self.created {
            return Err(VolumeError::Busy(format!(
                "disk {} destroy requires created",
                self.id
            )));
        }
        self.destroy_all_volumes(ctx);
        self.created = false;

        if let Some(ref listener) = ctx.listener {
            listener.on_disk_destroyed(&self.id);
        }
        self.cleanup_device_node(ctx.sys.as_ref());
        Ok(())
    }

    pub fn initialize_partition(&mut self, stub: StubVolume) -> VolumeResult<()> {
        if !self.is_stub() || !self.volumes.is_empty() {
            return Err(VolumeError::InvalidInput(
                "initialize_partition requires empty stub disk".into(),
            ));
        }
        self.volumes
            .push(Arc::new(Mutex::new(VolumeObject::Stub(stub))));
        Ok(())
    }

    fn create_stub_volume(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if self.volumes.len() != 1 {
            return Err(VolumeError::InvalidInput(
                "stub disk must have exactly 1 initialized stub volume".into(),
            ));
        }
        if let Some(ref listener) = ctx.listener {
            listener.on_disk_metadata_changed(&self.id, self.size, &self.label, &self.sys_path);
            listener.on_disk_scanned(&self.id);
        }
        let mut guard = lock_unpoisoned(&self.volumes[0]);
        let _ = guard.base_mut().set_disk_id(&self.id);
        guard.create(ctx)
    }

    pub fn destroy_all_volumes(&mut self, ctx: &VolumeContext) {
        let vols = std::mem::take(&mut self.volumes);
        for vol in vols {
            let mut guard = lock_unpoisoned(&vol);
            if guard.base().is_created() {
                let _ = guard.destroy(ctx);
            }
        }
    }

    pub fn unmount_all(&self, ctx: &VolumeContext) -> VolumeResult<()> {
        for vol in &self.volumes {
            let mut guard = lock_unpoisoned(vol);
            let _ = guard.unmount(ctx);
        }
        Ok(())
    }

    // -- Metadata & Partition Scanning --

    pub fn read_metadata(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if self.skip_change {
            return Ok(());
        }

        self.size = u64::MAX;
        self.label.clear();
        self.sysfs_info = SysfsBlockInfo::read(&self.sys_path, ctx.sys.as_ref());

        if let Ok(sz) = ctx.sys.get_block_dev_size(&self.dev_path) {
            self.size = sz;
        } else if let Some(sz) = self.sysfs_info.size_bytes() {
            self.size = sz;
        }

        let major_id = dev_major(self.device);
        match major_id {
            block_major::LOOP => {
                self.label = "Virtual".to_string();
            }
            m if m == block_major::CDROM || block_major::is_scsi(m) => {
                let path = format!("{}/device/vendor", self.sys_path);
                let tmp = ctx.sys.read_file_to_string(&path)?;
                self.label = sanitize_label_to_string(tmp.trim().as_bytes());
            }
            block_major::MMC => {
                let path = format!("{}/device/manfid", self.sys_path);
                let tmp = ctx.sys.read_file_to_string(&path)?;
                let manfid = parse_int_auto_radix(&tmp).ok_or_else(|| {
                    VolumeError::InvalidInput(format!("invalid MMC manfid: {}", tmp.trim()))
                })?;
                if let Some(brand) = mmc_manfid_label(manfid) {
                    self.label = brand.to_string();
                }
            }
            _ => {
                if ctx.sys.is_virtio_blk_device(major_id) {
                    self.label = "Virtual".to_string();
                } else if is_nvme_blk_device(major_id, &self.sys_path) {
                    let path = format!("{}/device/model", self.sys_path);
                    let tmp = ctx.sys.read_file_to_string(&path)?;
                    self.label = sanitize_label_to_string(tmp.trim().as_bytes());
                } else {
                    return Err(VolumeError::Unsupported(format!(
                        "unsupported block major {}",
                        major_id
                    )));
                }
            }
        }

        if let Some(ref listener) = ctx.listener {
            listener.on_disk_metadata_changed(&self.id, self.size, &self.label, &self.sys_path);
        }
        Ok(())
    }

    pub fn read_partitions(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        let max_minors = self.get_max_minors(ctx.sys.as_ref())?;

        if self.skip_change {
            self.skip_change = false;
            return Ok(());
        }

        self.destroy_all_volumes(ctx);

        let mut table = PartitionTableKind::Unknown;
        let mut found_parts = false;
        let mut treat_as_whole_disk = false;

        if max_minors == 0 {
            if let Ok(meta) = ctx.sys.read_metadata(&self.dev_path, true) {
                if meta.fs_type == "iso9660" || meta.fs_type == "udf" {
                    treat_as_whole_disk = true;
                }
            }
        }

        if !treat_as_whole_disk {
            let cmd = vec![
                K_SGDISK_PATH.to_string(),
                "--android-dump".to_string(),
                self.dev_path.clone(),
            ];
            let output = match ctx.sys.fork_execvp_output(&cmd) {
                Ok(lines) => lines,
                Err(e) => {
                    if let Some(ref listener) = ctx.listener {
                        listener.on_disk_scanned(&self.id);
                    }
                    self.just_partitioned = false;
                    return Err(e);
                }
            };

            let disk_maj = dev_major(self.device);
            let disk_min = dev_minor(self.device);

            for line in &output {
                let mut tokens = line.split_whitespace();
                let Some(kind) = tokens.next() else {
                    continue;
                };
                if kind == "DISK" {
                    match tokens.next() {
                        Some("mbr") => table = PartitionTableKind::Mbr,
                        Some("gpt") => table = PartitionTableKind::Gpt,
                        _ => {}
                    }
                } else if kind == "PART" {
                    let Some(part_str) = tokens.next() else {
                        continue;
                    };
                    let Ok(part_num) = part_str.parse::<i32>() else {
                        continue;
                    };
                    if part_num < 1 || part_num > max_minors {
                        continue;
                    }
                    let part_dev = makedev(disk_maj, disk_min.saturating_add(part_num as u32));

                    match table {
                        PartitionTableKind::Mbr => {
                            let Some(type_hex) = tokens.next() else {
                                continue;
                            };
                            if let Ok(code) = u8::from_str_radix(type_hex, 16) {
                                if is_supported_mbr_public_type(code) {
                                    self.create_public_volume(part_dev, "", "", ctx);
                                    found_parts = true;
                                }
                            }
                        }
                        PartitionTableKind::Gpt => {
                            let (Some(type_guid), Some(part_guid)) = (tokens.next(), tokens.next())
                            else {
                                continue;
                            };
                            match classify_gpt_type_guid(type_guid.as_bytes()) {
                                GptPartitionType::MsBasicData
                                | GptPartitionType::LinuxFilesystem => {
                                    self.create_public_volume(part_dev, "", "", ctx);
                                    found_parts = true;
                                }
                                GptPartitionType::AndroidExpand => {
                                    self.create_private_volume(part_dev, part_guid, ctx);
                                    found_parts = true;
                                }
                                GptPartitionType::AndroidMeta | GptPartitionType::Unknown => {}
                            }
                        }
                        PartitionTableKind::Unknown => {}
                    }
                }
            }
        }

        if table == PartitionTableKind::Unknown || !found_parts {
            if let Ok(meta) = ctx.sys.read_metadata(&self.dev_path, true) {
                if !meta.fs_type.is_empty() {
                    self.create_public_volume(self.device, "", "", ctx);
                }
            }
        }

        if let Some(ref listener) = ctx.listener {
            listener.on_disk_scanned(&self.id);
        }
        self.just_partitioned = false;
        Ok(())
    }

    pub(crate) fn create_public_volume(
        &mut self,
        device: u64,
        fs_type: &str,
        mnt_opts: &str,
        ctx: &VolumeContext,
    ) {
        let mut obj = VolumeObject::Public(PublicVolume::new(
            device,
            fs_type,
            mnt_opts,
            ctx.sys.is_sdcardfs_used(),
        ));
        if self.just_partitioned {
            let _ = obj.base_mut().set_silent(true);
            let _ = obj.create(ctx);
            let _ = obj.format("auto", ctx);
            let _ = obj.destroy(ctx);
            let _ = obj.base_mut().set_silent(false);
        }
        let _ = obj.base_mut().set_disk_id(&self.id);
        let _ = obj.create(ctx);
        self.volumes.push(Arc::new(Mutex::new(obj)));
    }

    fn create_private_volume(&mut self, device: u64, part_guid: &str, ctx: &VolumeContext) {
        let Some(norm_bytes) = normalize_uuid_hex(part_guid.as_bytes()) else {
            return;
        };
        let norm_guid = match std::str::from_utf8(&norm_bytes) {
            Ok(s) => s,
            Err(_) => return,
        };
        let key_path = build_key_path(norm_guid);
        let key_raw = match ctx.sys.read_file_to_string(&key_path) {
            Ok(s) => s.into_bytes(),
            Err(_) => return,
        };
        let mut obj = VolumeObject::Private(PrivateVolume::new(device, KeyBuffer::new(key_raw)));
        if self.just_partitioned {
            let _ = obj.base_mut().set_silent(true);
            let _ = obj.create(ctx);
            let _ = obj.format("auto", ctx);
            let _ = obj.destroy(ctx);
            let _ = obj.base_mut().set_silent(false);
        }
        let _ = obj.base_mut().set_disk_id(&self.id);
        let _ = obj.base_mut().set_part_guid(part_guid);
        let _ = obj.create(ctx);
        self.volumes.push(Arc::new(Mutex::new(obj)));
    }

    // -- Partitioning --

    pub fn partition_public(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        self.destroy_all_volumes(ctx);
        self.just_partitioned = true;

        // Detect MBR -> GPT transition so we skip the first change uevent.
        let dump_cmd = vec![
            K_SGDISK_PATH.to_string(),
            "--android-dump".to_string(),
            self.dev_path.clone(),
        ];
        if let Ok(output) = ctx.sys.fork_execvp_output(&dump_cmd) {
            for line in &output {
                let mut tokens = line.split_whitespace();
                if tokens.next() == Some("DISK") && tokens.next() == Some("mbr") {
                    self.skip_change = true;
                    break;
                }
            }
        }

        // Zap existing table (warnings ignored per AOSP Disk.cpp).
        let _ = ctx.sys.fork_execvp(&[
            K_SGDISK_PATH.to_string(),
            "--zap-all".to_string(),
            self.dev_path.clone(),
        ]);

        ctx.sys.fork_execvp(&[
            K_SGDISK_PATH.to_string(),
            "--new=0:0:-0".to_string(),
            "--typecode=0:0c00".to_string(),
            "--gpttombr=1".to_string(),
            self.dev_path.clone(),
        ])
    }

    pub fn partition_private(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        self.partition_mixed(0, ctx)
    }

    pub fn partition_mixed(&mut self, ratio: i8, ctx: &VolumeContext) -> VolumeResult<()> {
        if ratio > 0 && !(10..=90).contains(&ratio) {
            return Err(VolumeError::InvalidInput(format!(
                "mixed partition ratio {} must be between 10 and 90",
                ratio
            )));
        }

        self.destroy_all_volumes(ctx);
        self.just_partitioned = true;

        let _ = ctx.sys.fork_execvp(&[
            K_SGDISK_PATH.to_string(),
            "--zap-all".to_string(),
            self.dev_path.clone(),
        ]);

        let uuid_raw = ctx.sys.generate_random_uuid()?;
        let key = VolumeEncryption::generate_volume_key(ctx.crypto.as_ref())?;
        let part_guid = bytes_to_lower_hex(&uuid_raw);
        let key_path = build_key_path(&part_guid);
        ctx.sys.write_bytes_to_file(&key_path, key.as_slice())?;

        let mut cmd = vec![K_SGDISK_PATH.to_string()];

        if ratio > 0 {
            let split_mb = ((self.size / 100).saturating_mul(ratio as u64)) / 1024 / 1024;
            cmd.push(format!("--new=0:0:+{}M", split_mb));
            cmd.push(format!("--typecode=0:{}", K_GPT_BASIC_DATA));
            cmd.push("--change-name=0:shared".to_string());
        }

        cmd.push("--new=0:0:+16M".to_string());
        cmd.push(format!("--typecode=0:{}", K_GPT_ANDROID_META));
        cmd.push("--change-name=0:android_meta".to_string());

        cmd.push("--new=0:0:-0".to_string());
        cmd.push(format!("--typecode=0:{}", K_GPT_ANDROID_EXPAND));
        cmd.push(format!("--partition-guid=0:{}", part_guid));
        cmd.push("--change-name=0:android_expand".to_string());
        cmd.push(self.dev_path.clone());

        ctx.sys.fork_execvp(&cmd)
    }

    pub fn get_max_minors(&self, sys: &dyn SysBackend) -> VolumeResult<i32> {
        let major_id = dev_major(self.device);
        let is_virtio = sys.is_virtio_blk_device(major_id);
        let is_nvme = is_nvme_blk_device(major_id, &self.sys_path);

        if let Some(static_val) = static_max_minors(major_id, is_virtio, is_nvme) {
            return Ok(static_val);
        }

        match major_id {
            block_major::LOOP => {
                let raw = sys.read_file_to_string(K_SYSFS_LOOP_MAX_MINORS)?;
                raw.trim()
                    .parse::<i32>()
                    .map_err(|_| VolumeError::InvalidInput("invalid loop max_part".into()))
            }
            block_major::MMC => {
                let raw = sys
                    .read_file_to_string(K_SYSFS_MMC_MAX_MINORS)
                    .or_else(|_| sys.read_file_to_string(K_SYSFS_MMC_MAX_MINORS_DEPRECATED))?;
                raw.trim()
                    .parse::<i32>()
                    .map_err(|_| VolumeError::InvalidInput("invalid mmc perdev_minors".into()))
            }
            _ => Err(VolumeError::Unsupported(format!(
                "unsupported block major {}",
                major_id
            ))),
        }
    }
}

// ============================================================================
// DiskPartition (model/DiskPartition.{h,cpp})
// ============================================================================

/// Representation of a single media partition treated as a disk.
pub struct DiskPartition {
    disk: Disk,
    part_num: i32,
}

impl DiskPartition {
    pub fn new(
        event_path: impl Into<String>,
        device: u64,
        nickname: impl Into<String>,
        flags: i32,
        part_num: i32,
        sys: &dyn SysBackend,
    ) -> Self {
        Self {
            disk: Disk::new(event_path, device, nickname, flags, sys),
            part_num,
        }
    }

    #[inline]
    pub fn disk(&self) -> &Disk {
        &self.disk
    }

    #[inline]
    pub fn disk_mut(&mut self) -> &mut Disk {
        &mut self.disk
    }

    #[inline]
    pub fn part_num(&self) -> i32 {
        self.part_num
    }

    pub fn create(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        if self.disk.created {
            return Err(VolumeError::Busy(format!(
                "disk partition {} already created",
                self.disk.id
            )));
        }
        self.disk.created = true;
        if let Some(ref listener) = ctx.listener {
            listener.on_disk_created(&self.disk.id, self.disk.flags);
        }
        let part_dev = makedev(
            dev_major(self.disk.device),
            dev_minor(self.disk.device).saturating_add(self.part_num.max(0) as u32),
        );
        self.disk.create_public_volume(part_dev, "", "", ctx);
        Ok(())
    }

    pub fn destroy(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        self.disk.destroy(ctx)
    }

    pub fn partition_public(&mut self, _ctx: &VolumeContext) -> VolumeResult<()> {
        Err(VolumeError::Unsupported(
            "partition_public not supported on DiskPartition".into(),
        ))
    }

    pub fn partition_private(&mut self, _ctx: &VolumeContext) -> VolumeResult<()> {
        Err(VolumeError::Unsupported(
            "partition_private not supported on DiskPartition".into(),
        ))
    }

    pub fn partition_mixed(&mut self, _ratio: i8, _ctx: &VolumeContext) -> VolumeResult<()> {
        Err(VolumeError::Unsupported(
            "partition_mixed not supported on DiskPartition".into(),
        ))
    }
}

/// Unified wrapper allowing `VolumeManager` to hold both whole [`Disk`]s and [`DiskPartition`]s.
pub enum DiskObject {
    Whole(Disk),
    Partition(DiskPartition),
}

impl DiskObject {
    pub fn disk(&self) -> &Disk {
        match self {
            Self::Whole(d) => d,
            Self::Partition(p) => p.disk(),
        }
    }

    pub fn disk_mut(&mut self) -> &mut Disk {
        match self {
            Self::Whole(d) => d,
            Self::Partition(p) => p.disk_mut(),
        }
    }

    pub fn create(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Whole(d) => d.create(ctx),
            Self::Partition(p) => p.create(ctx),
        }
    }

    pub fn destroy(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Whole(d) => d.destroy(ctx),
            Self::Partition(p) => p.destroy(ctx),
        }
    }

    pub fn read_metadata(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        self.disk_mut().read_metadata(ctx)
    }

    pub fn read_partitions(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        self.disk_mut().read_partitions(ctx)
    }

    pub fn unmount_all(&self, ctx: &VolumeContext) -> VolumeResult<()> {
        self.disk().unmount_all(ctx)
    }

    pub fn partition_public(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Whole(d) => d.partition_public(ctx),
            Self::Partition(p) => p.partition_public(ctx),
        }
    }

    pub fn partition_private(&mut self, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Whole(d) => d.partition_private(ctx),
            Self::Partition(p) => p.partition_private(ctx),
        }
    }

    pub fn partition_mixed(&mut self, ratio: i8, ctx: &VolumeContext) -> VolumeResult<()> {
        match self {
            Self::Whole(d) => d.partition_mixed(ratio, ctx),
            Self::Partition(p) => p.partition_mixed(ratio, ctx),
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::{DefaultCryptoBackend, FsMetadata, LinuxSysBackend};
    use std::collections::HashMap;

    struct MockDiskSys {
        files: Mutex<HashMap<String, String>>,
        sgdisk_out: Mutex<Vec<String>>,
        exec_log: Mutex<Vec<Vec<String>>>,
        blk_size: u64,
    }

    impl MockDiskSys {
        fn new(blk_size: u64) -> Self {
            Self {
                files: Mutex::new(HashMap::new()),
                sgdisk_out: Mutex::new(Vec::new()),
                exec_log: Mutex::new(Vec::new()),
                blk_size,
            }
        }
        fn set_file(&self, path: &str, val: &str) {
            self.files
                .lock()
                .unwrap()
                .insert(path.to_string(), val.to_string());
        }
        fn set_sgdisk(&self, lines: Vec<&str>) {
            *self.sgdisk_out.lock().unwrap() = lines.into_iter().map(String::from).collect();
        }
    }

    impl SysBackend for MockDiskSys {
        fn create_device_node(&self, _path: &str, _device: u64) -> VolumeResult<()> {
            Ok(())
        }
        fn destroy_device_node(&self, _path: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn get_block_dev_size(&self, _path: &str) -> VolumeResult<u64> {
            Ok(self.blk_size)
        }
        fn wipe_block_device(&self, _path: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn read_metadata(&self, _path: &str, _untrusted: bool) -> VolumeResult<FsMetadata> {
            Ok(FsMetadata {
                fs_type: "vfat".into(),
                fs_uuid: "1234-ABCD".into(),
                fs_label: "SDCARD".into(),
            })
        }
        fn is_filesystem_supported(&self, _fs_type: &str) -> bool {
            true
        }
        fn is_virtio_blk_device(&self, _major: u32) -> bool {
            false
        }
        fn is_sdcardfs_used(&self) -> bool {
            false
        }
        fn is_fuse_bpf_enabled(&self) -> bool {
            false
        }
        fn is_app_data_isolation_enabled(&self) -> bool {
            true
        }
        fn is_enhance_fuse_unmount_enabled(&self) -> bool {
            true
        }
        fn is_virtual_disk_enabled(&self) -> bool {
            false
        }
        fn is_blocking_exec_enabled(&self) -> bool {
            true
        }
        fn fs_check(&self, _: &str, _: &str, _: &str, _: bool) -> VolumeResult<()> {
            Ok(())
        }
        fn fs_mount(
            &self,
            _: &str,
            _: &str,
            _: &str,
            _: bool,
            _: u32,
            _: u32,
            _: u32,
            _: &str,
            _: bool,
        ) -> VolumeResult<()> {
            Ok(())
        }
        fn fs_format(&self, _: &str, _: &str, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn fork_execvp(&self, args: &[String]) -> VolumeResult<()> {
            self.exec_log.lock().unwrap().push(args.to_vec());
            Ok(())
        }
        fn fork_execvp_output(&self, args: &[String]) -> VolumeResult<Vec<String>> {
            self.exec_log.lock().unwrap().push(args.to_vec());
            Ok(self.sgdisk_out.lock().unwrap().clone())
        }
        fn spawn_async(&self, _args: &[String]) -> VolumeResult<i32> {
            Ok(100)
        }
        fn try_wait_pid(&self, _pid: i32) -> VolumeResult<Option<i32>> {
            Ok(Some(0))
        }
        fn raw_mount(
            &self,
            _: &str,
            _: &str,
            _: Option<&str>,
            _: u64,
            _: Option<&str>,
        ) -> VolumeResult<()> {
            Ok(())
        }
        fn raw_umount2(&self, _: &str, _: i32) -> VolumeResult<()> {
            Ok(())
        }
        fn bind_mount(&self, _: &str, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn force_unmount(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn unmount_tree(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn kill_processes_using_path(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn kill_processes_with_tmpfs_mount_prefix(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn mount_user_fuse(&self, _: i32, _: &str, _: &str) -> VolumeResult<i32> {
            Ok(42)
        }
        fn unmount_user_fuse(&self, _: i32, _: &str, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn unmount_user_fuse_enhanced(
            &self,
            _: i32,
            _: &str,
            _: &str,
            _: &str,
            _: &[String],
        ) -> VolumeResult<()> {
            Ok(())
        }
        fn configure_read_ahead_for_fuse(&self, _: &str, _: u32) -> VolumeResult<()> {
            Ok(())
        }
        fn configure_max_dirty_ratio_for_fuse(&self, _: &str, _: u32) -> VolumeResult<()> {
            Ok(())
        }
        fn abort_fuse_connections(&self) -> VolumeResult<()> {
            Ok(())
        }
        fn start_sdcardfs(&self, _: &str, _: &str, _: i32, _: bool, _: bool, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn loop_create(&self, _: &str) -> VolumeResult<String> {
            Ok("/dev/block/loop0".into())
        }
        fn loop_destroy_by_device(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn loop_destroy_all(&self) -> VolumeResult<()> {
            Ok(())
        }
        fn loop_create_image_file(&self, _: &str, _: u64) -> VolumeResult<()> {
            Ok(())
        }
        fn prepare_dir(&self, _: &str, _: u32, _: u32, _: u32) -> VolumeResult<()> {
            Ok(())
        }
        fn prepare_dir_with_attrs(&self, _: &str, _: u32, _: u32, _: u32, _: u32) -> VolumeResult<()> {
            Ok(())
        }
        fn prepare_mount_dir_for_user(&self, _: i32) -> VolumeResult<()> {
            Ok(())
        }
        fn prepare_android_dirs(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn prepare_app_dir_from_root(&self, _: &str, _: &str, _: i32, _: bool) -> VolumeResult<()> {
            Ok(())
        }
        fn fs_mkdirs(&self, _: &str, _: u32) -> VolumeResult<()> {
            Ok(())
        }
        fn restorecon_recursive(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn read_file_to_string(&self, path: &str) -> VolumeResult<String> {
            self.files
                .lock()
                .unwrap()
                .get(path)
                .cloned()
                .ok_or_else(|| VolumeError::NotFound(path.to_string()))
        }
        fn write_bytes_to_file(&self, path: &str, data: &[u8]) -> VolumeResult<()> {
            self.files.lock().unwrap().insert(
                path.to_string(),
                String::from_utf8_lossy(data).into_owned(),
            );
            Ok(())
        }
        fn path_exists(&self, path: &str) -> bool {
            self.files.lock().unwrap().contains_key(path)
        }
        fn rename_path(&self, _: &str, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn unlink_file(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn rmdir(&self, _: &str) -> VolumeResult<()> {
            Ok(())
        }
        fn stat_rdev(&self, _: &str) -> VolumeResult<u64> {
            Ok(makedev(7, 0))
        }
        fn stat_dev(&self, _: &str) -> VolumeResult<u64> {
            Ok(1)
        }
        fn open_file(&self, _: &str, _: i32) -> VolumeResult<i32> {
            Ok(10)
        }
        fn close_fd(&self, _: i32) {}
        fn read_dir_entries(&self, _: &str) -> VolumeResult<Vec<String>> {
            Ok(Vec::new())
        }
        fn get_tree_bytes(&self, _: &str) -> u64 {
            0
        }
        fn get_free_bytes(&self, _: &str) -> u64 {
            0
        }
        fn generate_random_uuid(&self) -> VolumeResult<[u8; 16]> {
            Ok([0x11; 16])
        }
        fn read_proc_mounts(&self) -> VolumeResult<Vec<String>> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn test_disk_mmc_metadata_and_gpt_partition_scan() {
        let sys = Arc::new(MockDiskSys::new(64 * 1024 * 1024 * 1024));
        sys.set_file(K_SYSFS_MMC_MAX_MINORS, "8\n");
        sys.set_file("/sys/devices/mmc0/block/mmcblk0/device/manfid", "0x00001b\n");
        sys.set_file("/sys/devices/mmc0/block/mmcblk0/size", "134217728\n");
        sys.set_file("/sys/devices/mmc0/block/mmcblk0/removable", "1\n");
        sys.set_file(
            "/sys/devices/mmc0/block/mmcblk0/queue/logical_block_size",
            "512\n",
        );
        sys.set_sgdisk(vec![
            "DISK gpt",
            "PART 1 EBD0A0A2-B9E5-4433-87C0-68B6B72699C7 11111111-1111-1111-1111-111111111111",
        ]);

        let ctx = VolumeContext::new(
            sys.clone(),
            Arc::new(DefaultCryptoBackend::new(35, "default")),
            None,
        );
        let mut disk = Disk::new(
            "/devices/mmc0/block/mmcblk0",
            makedev(179, 0),
            "sdcard",
            disk_flags::SD | disk_flags::ADOPTABLE,
            sys.as_ref(),
        );
        disk.create(&ctx).unwrap();

        assert_eq!(disk.id(), "disk:179,0");
        assert_eq!(disk.label(), "Samsung");
        assert!(disk.sysfs_info().removable);
        assert_eq!(disk.sysfs_info().logical_block_size, Some(512));

        let mut pub_vols = Vec::new();
        disk.list_volumes(VolumeType::Public, &mut pub_vols);
        assert_eq!(pub_vols, vec!["public:179,1"]);

        disk.destroy(&ctx).unwrap();
    }

    #[test]
    fn test_disk_partition_mixed_validation_and_disk_partition() {
        let sys = Arc::new(MockDiskSys::new(32 * 1024 * 1024 * 1024));
        let ctx = VolumeContext::new(
            sys.clone(),
            Arc::new(DefaultCryptoBackend::new(35, "default")),
            None,
        );
        let mut disk = Disk::new(
            "/devices/usb/sda",
            makedev(8, 0),
            "usb",
            disk_flags::USB | disk_flags::ADOPTABLE,
            sys.as_ref(),
        );
        // Ratio outside 10..=90 must fail cleanly without panicking.
        assert!(matches!(
            disk.partition_mixed(5, &ctx),
            Err(VolumeError::InvalidInput(_))
        ));
        // Valid 50% mixed partitioning succeeds and persists the key file.
        disk.partition_mixed(50, &ctx).unwrap();
        let key_path = build_key_path("11111111111111111111111111111111");
        assert!(sys.path_exists(&key_path));

        // DiskPartition creates single public volume at minor + part_num.
        let mut dp = DiskPartition::new(
            "/devices/mmc/mmcblk0",
            makedev(179, 0),
            "internal",
            disk_flags::SD,
            3,
            sys.as_ref(),
        );
        dp.create(&ctx).unwrap();
        assert!(dp.disk().find_volume("public:179,3").is_some());
        assert!(dp.partition_public(&ctx).is_err());
        dp.destroy(&ctx).unwrap();
        let _ = LinuxSysBackend::new();
    }
}
