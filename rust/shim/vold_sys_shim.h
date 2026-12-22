/*
 * Copyright (C) 2026 Yasvara OS
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal extern "C" seam exposing ONLY C++-only AOSP libraries to Pure Rust vold:
 *   - libfs_mgr
 *   - libdm
 *   - libboot_control_client
 *   - libgsi
 *   - libincfs
 *   - libcasefoldingremover
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * libfs_mgr fstab & mount helpers
 * ========================================================================= */

#define VOLD_SHIM_MAX_STR 256

/* Bitmask values for VoldFstabEntry::fs_mgr_flags_mask */
#define VOLD_FSTAB_FLAG_VOLD_MANAGED    (1u << 0)
#define VOLD_FSTAB_FLAG_NONREMOVABLE    (1u << 1)
#define VOLD_FSTAB_FLAG_NO_EMULATED_SD  (1u << 2)
#define VOLD_FSTAB_FLAG_ENCRYPTABLE     (1u << 3)
#define VOLD_FSTAB_FLAG_QUOTA           (1u << 4)
#define VOLD_FSTAB_FLAG_FS_COMPRESS     (1u << 5)
#define VOLD_FSTAB_FLAG_LOGICAL         (1u << 6)
#define VOLD_FSTAB_FLAG_NO_FAIL         (1u << 7)
#define VOLD_FSTAB_FLAG_NO_TRIM         (1u << 8)
#define VOLD_FSTAB_FLAG_WRAPPED_KEY     (1u << 9)
#define VOLD_FSTAB_FLAG_CHECKPOINT_BLK  (1u << 10)
#define VOLD_FSTAB_FLAG_CHECKPOINT_FS   (1u << 11)
#define VOLD_FSTAB_FLAG_FORMATTABLE     (1u << 12)

typedef struct VoldFstabEntry {
    char blk_device[VOLD_SHIM_MAX_STR];
    char mount_point[VOLD_SHIM_MAX_STR];
    char fs_type[64];
    char fs_options[VOLD_SHIM_MAX_STR];
    char label[128];
    char metadata_key_dir[VOLD_SHIM_MAX_STR];
    char metadata_encryption[128];
    uint64_t mount_flags;
    int64_t length;
    int64_t reserved_size;
    int32_t partnum;
    uint32_t fs_mgr_flags_mask;
    uint32_t user_device_count;
} VoldFstabEntry;

/* Loads the default fstab into the shim's internal fstab store. Returns 0 on success, -errno on error. */
int32_t vold_shim_fstab_read_default(void);

/* Returns the number of entries in the loaded default fstab. */
size_t vold_shim_fstab_count(void);

/* Copies fstab entry at `index` into `out_entry`. Returns 0 on success, -EINVAL/-ENOENT on error. */
int32_t vold_shim_fstab_get_entry(size_t index, VoldFstabEntry* out_entry);

/* Looks up an fstab entry by `mount_point` (and optional `fs_type`, may be NULL). Returns 0 or -ENOENT. */
int32_t vold_shim_fstab_get_entry_for_mount_point(const char* mount_point,
                                                  const char* fs_type,
                                                  VoldFstabEntry* out_entry);

/* Retrieves the `dev_index`-th user_device and its aliased flag for `mount_point`. Returns 0 or -ENOENT. */
int32_t vold_shim_fstab_get_user_device(const char* mount_point,
                                        size_t dev_index,
                                        char* out_dev,
                                        size_t out_dev_cap,
                                        bool* out_aliased);

/* Updates `blk_device` for logical partition entry at `index`. Returns 0 on success, -errno on error. */
int32_t vold_shim_fstab_update_logical_partition(size_t index);

/* Calls fs_mgr_do_mount with optional SELinux exec context (`fsck_context`, may be NULL). */
int32_t vold_shim_fs_mgr_do_mount(const char* mount_point,
                                  const char* blk_device,
                                  bool needs_checkpoint,
                                  bool needs_encrypt,
                                  const char* fsck_context);

/* Returns true if `blk_device` contains an F2FS superblock (`fs_mgr_is_f2fs`). */
bool vold_shim_fs_mgr_is_f2fs(const char* blk_device);

/* Resolves the dm-bow sysfs path for `blk_device` (`fs_mgr_find_bow_device`). Returns >=0 len or -errno. */
int32_t vold_shim_fs_mgr_find_bow_device(const char* blk_device,
                                         char* out_path,
                                         size_t out_cap);

/* Resolves the metadata-encryption-in-progress marker path for `mount_point`. Returns >=0 len or -errno. */
int32_t vold_shim_fs_mgr_metadata_encryption_in_progress_file(const char* mount_point,
                                                              char* out_path,
                                                              size_t out_cap);

/* Waits up to `timeout_ms` for `path` to appear (`android::fs_mgr::WaitForFile`). Returns 0 or -ETIMEDOUT. */
int32_t vold_shim_fs_mgr_wait_for_file(const char* path, uint64_t timeout_ms);

/* =========================================================================
 * libdm (DeviceMapper) helpers
 * ========================================================================= */

/* Matches android::dm::DmDeviceState */
#define VOLD_DM_STATE_INVALID   0
#define VOLD_DM_STATE_SUSPENDED 1
#define VOLD_DM_STATE_ACTIVE    2

/* Returns VOLD_DM_STATE_* for `dm_name`. */
int32_t vold_shim_dm_get_state(const char* dm_name);

/* Pre-creates a suspended placeholder dm device (`DeviceMapper::CreatePlaceholderDevice`). */
int32_t vold_shim_dm_create_placeholder(const char* dm_name);

/* Creates (or activates suspended userdata) a dm-default-key target device.
 * Writes the resulting block device path into `out_path`. Returns 0 on success, -errno on error. */
int32_t vold_shim_dm_create_default_key(const char* dm_name,
                                        const char* blk_device,
                                        uint64_t nr_sectors,
                                        const char* cipher_kernel_name,
                                        const char* hex_key,
                                        bool set_dun,
                                        bool use_legacy_options_format,
                                        bool wrapped_key_v0,
                                        bool is_userdata,
                                        uint64_t timeout_ms,
                                        char* out_path,
                                        size_t out_cap);

/* Creates a dm-crypt target device with retries (`DmTargetCrypt`).
 * Writes the resulting block device path into `out_path`. Returns 0 on success, -errno on error. */
int32_t vold_shim_dm_create_crypt(const char* dm_name,
                                  const char* blk_device,
                                  uint64_t nr_sectors,
                                  const char* cipher_kernel_name,
                                  const char* hex_key,
                                  bool allow_discards,
                                  bool allow_encrypt_override,
                                  uint32_t sector_size,
                                  uint32_t max_retries,
                                  char* out_path,
                                  size_t out_cap);

/* Deletes a dm device (`DeviceMapper::DeleteDevice`), retrying on EBUSY up to `max_retries`. */
int32_t vold_shim_dm_delete_device(const char* dm_name, uint32_t max_retries);

/* Deletes a dm device if it exists (`DeviceMapper::DeleteDeviceIfExists`). */
int32_t vold_shim_dm_delete_device_if_exists(const char* dm_name, uint32_t max_retries);

/* Resolves `/dev/block/dm-N` path for `dm_name`. Returns >=0 len or -ENOENT. */
int32_t vold_shim_dm_get_device_path_by_name(const char* dm_name,
                                             char* out_path,
                                             size_t out_cap);

/* Returns true if `path` is a dm block device (`DeviceMapper::IsDmBlockDevice`). */
bool vold_shim_dm_is_dm_block_device(const char* path);

/* Resolves the immediate parent block device of a dm device (`GetParentBlockDeviceByPath`).
 * Returns >=0 len if a parent exists, -ENOENT if none. */
int32_t vold_shim_dm_get_parent_block_device(const char* dm_path,
                                             char* out_parent,
                                             size_t out_cap);

typedef void (*VoldVerityStatusCallback)(const char* dm_name,
                                         bool is_valid,
                                         uint64_t corrected_blocks,
                                         void* user_data);

/* Iterates all active dm-verity devices and invokes `cb` with parsed status info. Returns 0 or -errno. */
int32_t vold_shim_dm_list_verity_status(VoldVerityStatusCallback cb, void* user_data);

/* =========================================================================
 * libboot_control_client helpers
 * ========================================================================= */

/* Queries the current A/B boot slot index via `BootControlClient::WaitForService`. Returns >=0 or -errno. */
int32_t vold_shim_boot_control_get_current_slot(void);

/* Queries the current A/B slot suffix (e.g. "_a" or "_b"). Returns >=0 len or -errno. */
int32_t vold_shim_boot_control_get_current_slot_suffix(char* out_suffix, size_t out_cap);

/* =========================================================================
 * libgsi helpers
 * ========================================================================= */

/* Returns `android::gsi::GetDsuMetadataKeyDir(dsu_slot)`. Returns >=0 len or -errno. */
int32_t vold_shim_gsi_get_dsu_metadata_key_dir(const char* dsu_slot,
                                               char* out_dir,
                                               size_t out_cap);

/* =========================================================================
 * libincfs helpers
 * ========================================================================= */

typedef struct VoldIncFsControlFds {
    int32_t cmd_fd;
    int32_t pending_reads_fd;
    int32_t log_fd;
    int32_t blocks_written_fd; /* -1 if unavailable */
} VoldIncFsControlFds;

/* Triggers IncFS feature detection / initialization (`incfs::features()`). */
void vold_shim_incfs_initialize(void);

/* Returns true if IncFS is enabled (`incfs::enabled()`). */
bool vold_shim_incfs_enabled(void);

/* Mounts an IncFS instance (`incfs::mount`) and returns owned control FDs in `out_fds`. */
int32_t vold_shim_incfs_mount(const char* backing_path,
                              const char* target_dir,
                              int32_t flags,
                              const char* sysfs_name,
                              VoldIncFsControlFds* out_fds);

/* Unmounts an IncFS instance (`incfs::unmount`). */
int32_t vold_shim_incfs_unmount(const char* dir);

/* Applies IncFS mount options with ENOMEM log-buffer halving (`incfs::setOptions`). */
int32_t vold_shim_incfs_set_mount_options(const VoldIncFsControlFds* fds,
                                          bool enable_read_logs,
                                          bool enable_read_timeouts,
                                          const char* sysfs_name);

/* Bind-mounts an IncFS directory (`incfs::bindMount`). */
int32_t vold_shim_incfs_bind_mount(const char* source_dir, const char* target_dir);

/* =========================================================================
 * libcasefoldingremover helper
 * ========================================================================= */

/* Invokes `ICasefoldingRemover::moveFolder` if `ro.casefolding.original_folder` is set.
 * Returns 0 on success or no-op, -errno on failure. */
int32_t vold_shim_casefolding_remove_from_folder(const char* folder, const char* leaf);

/* =========================================================================
 * libbinder_ndk <-> libbinder raw FileDescriptor parcel helpers
 *
 * AIDL bare `FileDescriptor` (e.g. IVold::mountAppFuse, openAppFuseFile,
 * IVoldMountCallback::onVolumeChecking) writes/reads a raw binder FD via
 * Parcel::writeDupFileDescriptor / readUniqueFileDescriptor (Java
 * Parcel.readRawFileDescriptor), NOT a ParcelFileDescriptor Parcelable.
 * ========================================================================= */

int32_t vold_shim_parcel_write_raw_fd(void* aparcel, int32_t fd);
int32_t vold_shim_parcel_read_raw_fd(const void* aparcel, int32_t* out_fd);

/* =========================================================================
 * Additional maint / checkpoint / reboot / telemetry shims
 * ========================================================================= */

int32_t vold_shim_bootctl_is_slot_successful(void);
int32_t vold_shim_bootctl_get_current_slot_suffix(char* out_buf, size_t out_cap);
int32_t vold_shim_bootctl_mark_boot_successful(char* err_buf, size_t err_cap);
bool vold_shim_fstab_has_checkpoint_blk(void);
bool vold_shim_fstab_has_checkpoint_fs(void);
bool vold_shim_fstab_get_checkpoint_entry(const char* mount_point,
                                          const char* fs_type,
                                          uint64_t* out_flags,
                                          int32_t* out_mode);
int32_t vold_shim_get_userdata_blk_device(char* out_buf, size_t out_cap);
int32_t vold_shim_android_reboot(int32_t cmd, int32_t flags, const char* arg);
void vold_shim_stats_write_verity_fec(int32_t partition_enum,
                                      int32_t verity_status,
                                      int64_t corrected_blocks,
                                      bool fec_enabled);

#ifdef __cplusplus
}  // extern "C"
#endif
