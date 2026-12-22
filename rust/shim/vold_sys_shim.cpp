/*
 * Copyright (C) 2026 Yasvara OS
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal C++ seam for C++-only AOSP libraries consumed by Pure Rust vold.
 * Exposes narrow extern "C" wrappers ONLY for:
 *   - libfs_mgr
 *   - libdm
 *   - libboot_control_client
 *   - libgsi
 *   - libincfs
 *   - libcasefoldingremover
 */

#include "vold_sys_shim.h"

#include <BootControlClient.h>
#include <android-base/logging.h>
#include <android-base/properties.h>
#include <android-base/stringprintf.h>
#include <android/binder_libbinder.h>
#include <android/os/casefoldingremover/ICasefoldingRemover.h>
#include <binder/IServiceManager.h>
#include <fs_mgr.h>
#include <fs_mgr/file_wait.h>
#include <fstab/fstab.h>
#include <libdm/dm.h>
#include <libgsi/libgsi.h>
#include <selinux/selinux.h>
#include <utils/String16.h>

#include "incfs.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using android::defaultServiceManager;
using android::interface_cast;
using android::String16;
using android::base::GetProperty;
using android::base::StringPrintf;
using android::dm::DeviceMapper;
using android::dm::DmDeviceState;
using android::dm::DmTable;
using android::dm::DmTargetCrypt;
using android::dm::DmTargetDefaultKey;
using android::dm::DmTargetVerity;
using android::dm::DmVerityStatusInfo;
using android::fs_mgr::Fstab;
using android::fs_mgr::FstabEntry;
using android::fs_mgr::GetEntryForMountPoint;
using android::fs_mgr::ReadDefaultFstab;
using android::hal::BootControlClient;
using android::os::casefoldingremover::ICasefoldingRemover;

namespace {

constexpr const char* kDmNameUserdata = "userdata";
constexpr auto kIncFsReadNoTimeoutMs = 100;

std::mutex g_fstab_lock;
Fstab g_fstab_default;

int32_t copy_str_to_buf(const std::string& src, char* dst, size_t cap) {
    if (dst == nullptr || cap == 0) {
        return -EINVAL;
    }
    if (src.size() >= cap) {
        return -ERANGE;
    }
    memcpy(dst, src.data(), src.size());
    dst[src.size()] = '\0';
    return static_cast<int32_t>(src.size());
}

void copy_str_trunc(const std::string& src, char* dst, size_t cap) {
    if (dst == nullptr || cap == 0) {
        return;
    }
    size_t n = src.size() < (cap - 1) ? src.size() : (cap - 1);
    memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

void populate_fstab_entry(const FstabEntry& src, VoldFstabEntry* dst) {
    memset(dst, 0, sizeof(*dst));
    copy_str_trunc(src.blk_device, dst->blk_device, sizeof(dst->blk_device));
    copy_str_trunc(src.mount_point, dst->mount_point, sizeof(dst->mount_point));
    copy_str_trunc(src.fs_type, dst->fs_type, sizeof(dst->fs_type));
    copy_str_trunc(src.fs_options, dst->fs_options, sizeof(dst->fs_options));
    copy_str_trunc(src.label, dst->label, sizeof(dst->label));
    copy_str_trunc(src.metadata_key_dir, dst->metadata_key_dir, sizeof(dst->metadata_key_dir));
    copy_str_trunc(src.metadata_encryption_options, dst->metadata_encryption,
                   sizeof(dst->metadata_encryption));

    dst->mount_flags = static_cast<uint64_t>(src.flags);
    dst->length = src.length;
    dst->reserved_size = src.reserved_size;
    dst->partnum = src.partnum;
    dst->user_device_count = static_cast<uint32_t>(src.user_devices.size());

    uint32_t mask = 0;
    if (src.fs_mgr_flags.vold_managed) mask |= VOLD_FSTAB_FLAG_VOLD_MANAGED;
    if (src.fs_mgr_flags.nonremovable) mask |= VOLD_FSTAB_FLAG_NONREMOVABLE;
    if (src.fs_mgr_flags.no_emulated_sd) mask |= VOLD_FSTAB_FLAG_NO_EMULATED_SD;
    if (src.is_encryptable()) mask |= VOLD_FSTAB_FLAG_ENCRYPTABLE;
    if (src.fs_mgr_flags.quota) mask |= VOLD_FSTAB_FLAG_QUOTA;
    if (src.fs_mgr_flags.fs_compress) mask |= VOLD_FSTAB_FLAG_FS_COMPRESS;
    if (src.fs_mgr_flags.logical) mask |= VOLD_FSTAB_FLAG_LOGICAL;
    if (src.fs_mgr_flags.no_fail) mask |= VOLD_FSTAB_FLAG_NO_FAIL;
    if (src.fs_mgr_flags.no_trim) mask |= VOLD_FSTAB_FLAG_NO_TRIM;
    if (src.fs_mgr_flags.wrapped_key) mask |= VOLD_FSTAB_FLAG_WRAPPED_KEY;
    if (src.fs_mgr_flags.checkpoint_blk) mask |= VOLD_FSTAB_FLAG_CHECKPOINT_BLK;
    if (src.fs_mgr_flags.checkpoint_fs) mask |= VOLD_FSTAB_FLAG_CHECKPOINT_FS;
    if (src.fs_mgr_flags.formattable) mask |= VOLD_FSTAB_FLAG_FORMATTABLE;
    dst->fs_mgr_flags_mask = mask;
}

}  // namespace

/* =========================================================================
 * libfs_mgr
 * ========================================================================= */

extern "C" int32_t vold_shim_fstab_read_default(void) {
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    Fstab loaded;
    if (!ReadDefaultFstab(&loaded)) {
        return errno ? -errno : -EIO;
    }
    g_fstab_default = std::move(loaded);
    return 0;
}

extern "C" size_t vold_shim_fstab_count(void) {
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    return g_fstab_default.size();
}

extern "C" int32_t vold_shim_fstab_get_entry(size_t index, VoldFstabEntry* out_entry) {
    if (out_entry == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    if (index >= g_fstab_default.size()) {
        return -ENOENT;
    }
    populate_fstab_entry(g_fstab_default[index], out_entry);
    return 0;
}

extern "C" int32_t vold_shim_fstab_get_entry_for_mount_point(const char* mount_point,
                                                             const char* fs_type,
                                                             VoldFstabEntry* out_entry) {
    if (mount_point == nullptr || out_entry == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    FstabEntry* entry = nullptr;
    if (fs_type != nullptr && fs_type[0] != '\0') {
        entry = GetEntryForMountPoint(&g_fstab_default, mount_point, fs_type);
    } else {
        entry = GetEntryForMountPoint(&g_fstab_default, mount_point);
    }
    if (entry == nullptr) {
        return -ENOENT;
    }
    populate_fstab_entry(*entry, out_entry);
    return 0;
}

extern "C" int32_t vold_shim_fstab_get_user_device(const char* mount_point,
                                                   size_t dev_index,
                                                   char* out_dev,
                                                   size_t out_dev_cap,
                                                   bool* out_aliased) {
    if (mount_point == nullptr || out_dev == nullptr || out_dev_cap == 0) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    FstabEntry* entry = GetEntryForMountPoint(&g_fstab_default, mount_point);
    if (entry == nullptr || dev_index >= entry->user_devices.size()) {
        return -ENOENT;
    }
    if (out_aliased != nullptr) {
        *out_aliased = (dev_index < entry->device_aliased.size()) && entry->device_aliased[dev_index];
    }
    return copy_str_to_buf(entry->user_devices[dev_index], out_dev, out_dev_cap);
}

extern "C" int32_t vold_shim_fstab_update_logical_partition(size_t index) {
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    if (index >= g_fstab_default.size()) {
        return -ENOENT;
    }
    if (!fs_mgr_update_logical_partition(&g_fstab_default[index])) {
        return errno ? -errno : -EIO;
    }
    return 0;
}

extern "C" int32_t vold_shim_fs_mgr_do_mount(const char* mount_point,
                                             const char* blk_device,
                                             bool needs_checkpoint,
                                             bool needs_encrypt,
                                             const char* fsck_context) {
    if (mount_point == nullptr || blk_device == nullptr) {
        return -EINVAL;
    }
    if (fsck_context != nullptr && fsck_context[0] != '\0') {
        if (setexeccon(fsck_context) != 0) {
            return errno ? -errno : -EACCES;
        }
    }

    int rc = 0;
    {
        std::lock_guard<std::mutex> lock(g_fstab_lock);
        rc = fs_mgr_do_mount(&g_fstab_default, mount_point, blk_device, needs_checkpoint,
                             needs_encrypt);
    }

    if (fsck_context != nullptr && fsck_context[0] != '\0') {
        if (setexeccon(nullptr) != 0 && rc == 0) {
            return errno ? -errno : -EACCES;
        }
    }
    return rc;
}

extern "C" bool vold_shim_fs_mgr_is_f2fs(const char* blk_device) {
    if (blk_device == nullptr) {
        return false;
    }
    return fs_mgr_is_f2fs(blk_device);
}

extern "C" int32_t vold_shim_fs_mgr_find_bow_device(const char* blk_device,
                                                    char* out_path,
                                                    size_t out_cap) {
    if (blk_device == nullptr) {
        return -EINVAL;
    }
    std::string bow = fs_mgr_find_bow_device(blk_device);
    if (bow.empty()) {
        return -ENOENT;
    }
    return copy_str_to_buf(bow, out_path, out_cap);
}

extern "C" int32_t vold_shim_fs_mgr_metadata_encryption_in_progress_file(const char* mount_point,
                                                                         char* out_path,
                                                                         size_t out_cap) {
    if (mount_point == nullptr) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    FstabEntry* entry = GetEntryForMountPoint(&g_fstab_default, mount_point);
    if (entry == nullptr) {
        return -ENOENT;
    }
    std::string file = fs_mgr_metadata_encryption_in_progress_file_name(*entry);
    return copy_str_to_buf(file, out_path, out_cap);
}

extern "C" int32_t vold_shim_fs_mgr_wait_for_file(const char* path, uint64_t timeout_ms) {
    if (path == nullptr) {
        return -EINVAL;
    }
    bool ok = android::fs_mgr::WaitForFile(path, std::chrono::milliseconds(timeout_ms));
    return ok ? 0 : -ETIMEDOUT;
}

/* =========================================================================
 * libdm (DeviceMapper)
 * ========================================================================= */

extern "C" int32_t vold_shim_dm_get_state(const char* dm_name) {
    if (dm_name == nullptr) {
        return VOLD_DM_STATE_INVALID;
    }
    auto& dm = DeviceMapper::Instance();
    switch (dm.GetState(dm_name)) {
        case DmDeviceState::SUSPENDED:
            return VOLD_DM_STATE_SUSPENDED;
        case DmDeviceState::ACTIVE:
            return VOLD_DM_STATE_ACTIVE;
        case DmDeviceState::INVALID:
        default:
            return VOLD_DM_STATE_INVALID;
    }
}

extern "C" int32_t vold_shim_dm_create_placeholder(const char* dm_name) {
    if (dm_name == nullptr) {
        return -EINVAL;
    }
    auto& dm = DeviceMapper::Instance();
    if (dm.GetState(dm_name) != DmDeviceState::INVALID) {
        return 0;
    }
    return dm.CreatePlaceholderDevice(dm_name) ? 0 : (errno ? -errno : -EIO);
}

extern "C" int32_t vold_shim_dm_create_default_key(const char* dm_name,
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
                                                   size_t out_cap) {
    if (dm_name == nullptr || blk_device == nullptr || cipher_kernel_name == nullptr ||
        hex_key == nullptr || out_path == nullptr || out_cap == 0) {
        return -EINVAL;
    }

    auto target = std::make_unique<DmTargetDefaultKey>(0, nr_sectors, cipher_kernel_name, hex_key,
                                                       blk_device, 0);
    if (use_legacy_options_format) {
        target->SetUseLegacyOptionsFormat();
    }
    if (set_dun) {
        target->SetSetDun();
    }
    if (wrapped_key_v0) {
        target->SetWrappedKeyV0();
    }

    DmTable table;
    table.AddTarget(std::move(target));

    auto& dm = DeviceMapper::Instance();
    std::string crypto_blkdev;
    std::string name_str(dm_name);
    auto timeout = std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 5000);

    if (name_str == kDmNameUserdata && dm.GetState(name_str) == DmDeviceState::SUSPENDED) {
        if (!dm.LoadTableAndActivate(name_str, table)) {
            return errno ? -errno : -EIO;
        }
        auto wait_timeout = std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 20000);
        if (!dm.WaitForDevice(name_str, wait_timeout, &crypto_blkdev)) {
            return errno ? -errno : -ETIMEDOUT;
        }
    } else if (!dm.CreateDevice(name_str, table, &crypto_blkdev, timeout)) {
        return errno ? -errno : -EIO;
    }

    if (is_userdata) {
        crypto_blkdev = "/dev/block/mapper/" + name_str;
    }
    int32_t rc = copy_str_to_buf(crypto_blkdev, out_path, out_cap);
    return rc >= 0 ? 0 : rc;
}

extern "C" int32_t vold_shim_dm_create_crypt(const char* dm_name,
                                             const char* blk_device,
                                             uint64_t nr_sectors,
                                             const char* cipher_kernel_name,
                                             const char* hex_key,
                                             bool allow_discards,
                                             bool allow_encrypt_override,
                                             uint32_t sector_size,
                                             uint32_t max_retries,
                                             char* out_path,
                                             size_t out_cap) {
    if (dm_name == nullptr || blk_device == nullptr || cipher_kernel_name == nullptr ||
        hex_key == nullptr || out_path == nullptr || out_cap == 0) {
        return -EINVAL;
    }

    auto target = std::make_unique<DmTargetCrypt>(0, nr_sectors, cipher_kernel_name, hex_key, 0,
                                                  blk_device, 0);
    if (allow_discards) {
        target->AllowDiscards();
    }
    if (allow_encrypt_override) {
        target->AllowEncryptOverride();
    }
    if (sector_size > 0) {
        target->SetSectorSize(sector_size);
        target->SetIvLargeSectors();
    }

    DmTable table;
    table.AddTarget(std::move(target));

    auto& dm = DeviceMapper::Instance();
    uint32_t attempts = max_retries > 0 ? max_retries : 1;
    bool created = false;
    for (uint32_t i = 0; i < attempts; ++i) {
        if (dm.CreateDevice(dm_name, table)) {
            created = true;
            break;
        }
    }
    if (!created) {
        return errno ? -errno : -EIO;
    }

    std::string dev_path;
    if (!dm.GetDmDevicePathByName(dm_name, &dev_path)) {
        return -ENOENT;
    }
    int32_t rc = copy_str_to_buf(dev_path, out_path, out_cap);
    return rc >= 0 ? 0 : rc;
}

extern "C" int32_t vold_shim_dm_delete_device(const char* dm_name, uint32_t max_retries) {
    if (dm_name == nullptr) {
        return -EINVAL;
    }
    auto& dm = DeviceMapper::Instance();
    uint32_t tries = max_retries > 0 ? max_retries : 1;
    while (tries-- > 0) {
        if (dm.DeleteDevice(dm_name)) {
            return 0;
        }
        if (errno != EBUSY) {
            return errno ? -errno : -EIO;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return -EBUSY;
}

extern "C" int32_t vold_shim_dm_delete_device_if_exists(const char* dm_name,
                                                        uint32_t max_retries) {
    if (dm_name == nullptr) {
        return -EINVAL;
    }
    auto& dm = DeviceMapper::Instance();
    uint32_t tries = max_retries > 0 ? max_retries : 1;
    while (tries-- > 0) {
        if (dm.DeleteDeviceIfExists(dm_name)) {
            return 0;
        }
        if (errno != EBUSY) {
            return errno ? -errno : -EIO;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return -EBUSY;
}

extern "C" int32_t vold_shim_dm_get_device_path_by_name(const char* dm_name,
                                                        char* out_path,
                                                        size_t out_cap) {
    if (dm_name == nullptr) {
        return -EINVAL;
    }
    auto& dm = DeviceMapper::Instance();
    std::string path;
    if (!dm.GetDmDevicePathByName(dm_name, &path)) {
        return -ENOENT;
    }
    return copy_str_to_buf(path, out_path, out_cap);
}

extern "C" bool vold_shim_dm_is_dm_block_device(const char* path) {
    if (path == nullptr) {
        return false;
    }
    return DeviceMapper::Instance().IsDmBlockDevice(path);
}

extern "C" int32_t vold_shim_dm_get_parent_block_device(const char* dm_path,
                                                        char* out_parent,
                                                        size_t out_cap) {
    if (dm_path == nullptr) {
        return -EINVAL;
    }
    auto parent = DeviceMapper::Instance().GetParentBlockDeviceByPath(dm_path);
    if (!parent.has_value()) {
        return -ENOENT;
    }
    return copy_str_to_buf(*parent, out_parent, out_cap);
}

extern "C" int32_t vold_shim_dm_list_verity_status(VoldVerityStatusCallback cb, void* user_data) {
    if (cb == nullptr) {
        return -EINVAL;
    }
    auto& dm = DeviceMapper::Instance();
    std::vector<DeviceMapper::DmBlockDevice> devices;
    if (!dm.GetAvailableDevices(&devices)) {
        return errno ? -errno : -EIO;
    }

    for (const auto& device : devices) {
        std::vector<DeviceMapper::TargetInfo> targets;
        if (!dm.GetTableStatus(device.name(), &targets)) {
            continue;
        }
        for (const auto& target : targets) {
            if (DeviceMapper::GetTargetType(target.spec) != "verity") {
                continue;
            }
            DmVerityStatusInfo parsed;
            if (!DmTargetVerity::ParseStatusInfo(target.data, &parsed)) {
                continue;
            }
            cb(device.name().c_str(), parsed.is_valid,
               static_cast<uint64_t>(parsed.corrected_blocks), user_data);
        }
    }
    return 0;
}

/* =========================================================================
 * libboot_control_client
 * ========================================================================= */

extern "C" int32_t vold_shim_boot_control_get_current_slot(void) {
    auto module = BootControlClient::WaitForService();
    if (!module) {
        return -ENODEV;
    }
    return static_cast<int32_t>(module->GetCurrentSlot());
}

extern "C" int32_t vold_shim_boot_control_get_current_slot_suffix(char* out_suffix,
                                                                  size_t out_cap) {
    auto module = BootControlClient::WaitForService();
    if (!module) {
        return -ENODEV;
    }
    std::string suffix = module->GetSuffix(module->GetCurrentSlot());
    if (suffix.empty()) {
        return -ENOENT;
    }
    return copy_str_to_buf(suffix, out_suffix, out_cap);
}

/* =========================================================================
 * libgsi
 * ========================================================================= */

extern "C" int32_t vold_shim_gsi_get_dsu_metadata_key_dir(const char* dsu_slot,
                                                          char* out_dir,
                                                          size_t out_cap) {
    if (dsu_slot == nullptr) {
        return -EINVAL;
    }
    std::string dir = android::gsi::GetDsuMetadataKeyDir(dsu_slot);
    return copy_str_to_buf(dir, out_dir, out_cap);
}

/* =========================================================================
 * libincfs
 * ========================================================================= */

extern "C" void vold_shim_incfs_initialize(void) {
    (void)android::incfs::features();
}

extern "C" bool vold_shim_incfs_enabled(void) {
    return android::incfs::enabled();
}

extern "C" int32_t vold_shim_incfs_mount(const char* backing_path,
                                         const char* target_dir,
                                         int32_t flags,
                                         const char* sysfs_name,
                                         VoldIncFsControlFds* out_fds) {
    if (backing_path == nullptr || target_dir == nullptr || sysfs_name == nullptr ||
        out_fds == nullptr) {
        return -EINVAL;
    }
    out_fds->cmd_fd = -1;
    out_fds->pending_reads_fd = -1;
    out_fds->log_fd = -1;
    out_fds->blocks_written_fd = -1;

    auto control = android::incfs::mount(
            backing_path, target_dir,
            {.flags = IncFsMountFlags(flags),
             .defaultReadTimeoutMs = INCFS_DEFAULT_READ_TIMEOUT_MS,
             .readLogBufferPages = 0,
             .sysfsName = sysfs_name});
    if (!control) {
        return errno ? -errno : -EIO;
    }

    auto fds = control.releaseFds();
    out_fds->cmd_fd = fds[CMD].release();
    out_fds->pending_reads_fd = fds[PENDING_READS].release();
    out_fds->log_fd = fds[LOGS].release();
    if (fds[BLOCKS_WRITTEN].ok()) {
        out_fds->blocks_written_fd = fds[BLOCKS_WRITTEN].release();
    }
    return 0;
}

extern "C" int32_t vold_shim_incfs_unmount(const char* dir) {
    if (dir == nullptr) {
        return -EINVAL;
    }
    return android::incfs::unmount(dir);
}

extern "C" int32_t vold_shim_incfs_set_mount_options(const VoldIncFsControlFds* fds,
                                                     bool enable_read_logs,
                                                     bool enable_read_timeouts,
                                                     const char* sysfs_name) {
    if (fds == nullptr || sysfs_name == nullptr) {
        return -EINVAL;
    }
    auto incfs_control = android::incfs::createControl(
            fds->cmd_fd, fds->pending_reads_fd, fds->log_fd, fds->blocks_written_fd);
    auto cleanup = [](android::incfs::Control* ctrl) {
        for (auto& fd : ctrl->releaseFds()) {
            (void)fd.release();
        }
    };
    std::unique_ptr<android::incfs::Control, decltype(cleanup)> guard(&incfs_control, cleanup);

    constexpr auto kMinReadLogBufferPages = INCFS_DEFAULT_PAGE_READ_BUFFER_PAGES;
    constexpr auto kMaxReadLogBufferPages = 8 * INCFS_DEFAULT_PAGE_READ_BUFFER_PAGES;
    auto options = android::incfs::MountOptions{
            .defaultReadTimeoutMs =
                    enable_read_timeouts ? INCFS_DEFAULT_READ_TIMEOUT_MS : kIncFsReadNoTimeoutMs,
            .readLogBufferPages = enable_read_logs ? kMaxReadLogBufferPages : 0,
            .sysfsName = sysfs_name};

    for (;;) {
        const int error = android::incfs::setOptions(incfs_control, options);
        if (error == 0) {
            return 0;
        }
        if (!enable_read_logs || error != -ENOMEM) {
            return error;
        }
        options.readLogBufferPages /= 2;
        if (options.readLogBufferPages < kMinReadLogBufferPages) {
            return error;
        }
    }
}

extern "C" int32_t vold_shim_incfs_bind_mount(const char* source_dir, const char* target_dir) {
    if (source_dir == nullptr || target_dir == nullptr) {
        return -EINVAL;
    }
    return android::incfs::bindMount(source_dir, target_dir);
}

/* =========================================================================
 * libcasefoldingremover
 * ========================================================================= */

extern "C" int32_t vold_shim_casefolding_remove_from_folder(const char* folder, const char* leaf) {
    if (folder == nullptr || leaf == nullptr) {
        return -EINVAL;
    }
    std::string original_folder = GetProperty("ro.casefolding.original_folder", "");
    if (original_folder.empty()) {
        return 0;
    }
    original_folder = StringPrintf("%s/%s", original_folder.c_str(), leaf);
    auto binder = defaultServiceManager()->waitForService(
            String16("android.os.casefoldingremover"));
    if (binder == nullptr) {
        return -ENODEV;
    }
    auto service = interface_cast<ICasefoldingRemover>(binder);
    if (service == nullptr) {
        return -ENODEV;
    }
    auto status = service->moveFolder(String16(original_folder.c_str()), String16(folder));
    return status.isOk() ? 0 : -EIO;
}

/* =========================================================================
 * libbinder_ndk <-> libbinder raw FileDescriptor parcel helpers
 * ========================================================================= */

extern "C" int32_t vold_shim_parcel_write_raw_fd(void* aparcel, int32_t fd) {
    if (aparcel == nullptr || fd < 0) {
        return -EINVAL;
    }
    android::Parcel* parcel = AParcel_viewPlatformParcel(static_cast<AParcel*>(aparcel));
    if (parcel == nullptr) {
        return -EINVAL;
    }
    return parcel->writeDupFileDescriptor(fd);
}

extern "C" int32_t vold_shim_parcel_read_raw_fd(const void* aparcel, int32_t* out_fd) {
    if (aparcel == nullptr || out_fd == nullptr) {
        return -EINVAL;
    }
    const android::Parcel* parcel =
            AParcel_viewPlatformParcel(static_cast<const AParcel*>(aparcel));
    if (parcel == nullptr) {
        return -EINVAL;
    }
    android::base::unique_fd ufd;
    android::status_t st = parcel->readUniqueFileDescriptor(&ufd);
    if (st != android::OK) {
        *out_fd = -1;
        return st;
    }
    *out_fd = ufd.release();
    return 0;
}

/* =========================================================================
 * Additional maint / checkpoint / reboot / telemetry shims
 * ========================================================================= */

extern "C" int32_t vold_shim_bootctl_is_slot_successful(void) {
    auto module = BootControlClient::WaitForService();
    if (!module) {
        return -1;
    }
    auto res = module->IsSlotMarkedSuccessful(module->GetCurrentSlot());
    if (!res.has_value()) {
        return -1;
    }
    return *res ? 1 : 0;
}

extern "C" int32_t vold_shim_bootctl_get_current_slot_suffix(char* out_buf, size_t out_cap) {
    return vold_shim_boot_control_get_current_slot_suffix(out_buf, out_cap);
}

extern "C" int32_t vold_shim_bootctl_mark_boot_successful(char* err_buf, size_t err_cap) {
    auto module = BootControlClient::WaitForService();
    if (!module) {
        return 1;
    }
    auto cr = module->MarkBootSuccessful();
    if (!cr.success) {
        if (err_buf != nullptr && err_cap > 0) {
            copy_str_to_buf(std::string(cr.errMsg), err_buf, err_cap);
        }
        return -1;
    }
    return 0;
}

extern "C" bool vold_shim_fstab_has_checkpoint_blk(void) {
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    for (const auto& entry : g_fstab_default) {
        if (entry.fs_mgr_flags.checkpoint_blk) {
            return true;
        }
    }
    return false;
}

extern "C" bool vold_shim_fstab_has_checkpoint_fs(void) {
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    for (const auto& entry : g_fstab_default) {
        if (entry.fs_mgr_flags.checkpoint_fs) {
            return true;
        }
    }
    return false;
}

extern "C" bool vold_shim_fstab_get_checkpoint_entry(const char* mount_point,
                                                     const char* fs_type,
                                                     uint64_t* out_flags,
                                                     int32_t* out_mode) {
    if (mount_point == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    for (const auto& entry : g_fstab_default) {
        if (entry.mount_point != mount_point) {
            continue;
        }
        if (fs_type != nullptr && fs_type[0] != '\0' && entry.fs_type != fs_type) {
            continue;
        }
        if (out_flags != nullptr) {
            *out_flags = entry.flags;
        }
        if (out_mode != nullptr) {
            if (entry.fs_mgr_flags.checkpoint_fs) {
                *out_mode = 1; // CHECKPOINT_MODE_FILE
            } else if (entry.fs_mgr_flags.checkpoint_blk) {
                *out_mode = 2; // CHECKPOINT_MODE_BLOCK
            } else {
                *out_mode = 0; // CHECKPOINT_MODE_NONE
            }
        }
        return true;
    }
    return false;
}

extern "C" int32_t vold_shim_get_userdata_blk_device(char* out_buf, size_t out_cap) {
    std::lock_guard<std::mutex> lock(g_fstab_lock);
    for (const auto& entry : g_fstab_default) {
        if (entry.mount_point == "/data") {
            return copy_str_to_buf(entry.blk_device, out_buf, out_cap);
        }
    }
    return -ENOENT;
}

extern "C" int32_t vold_shim_android_reboot(int32_t /*cmd*/, int32_t /*flags*/, const char* arg) {
    std::string val = "reboot";
    if (arg != nullptr && arg[0] != '\0') {
        val += ",";
        val += arg;
    }
    return android::base::SetProperty("sys.powerctl", val) ? 0 : -EIO;
}

extern "C" void vold_shim_stats_write_verity_fec(int32_t partition_enum,
                                                 int32_t verity_status,
                                                 int64_t corrected_blocks,
                                                 bool fec_enabled) {
    LOG(INFO) << "dm-verity FEC telemetry: partition=" << partition_enum
              << " status=" << verity_status << " corrected=" << corrected_blocks
              << " fec=" << fec_enabled;
}
