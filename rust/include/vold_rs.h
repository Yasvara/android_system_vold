// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- neon_hex ----
ssize_t yasvara_vold_bytes_to_hex(const uint8_t* src, size_t src_len, uint8_t* dst,
                                  size_t dst_cap, bool uppercase);
ssize_t yasvara_vold_hex_to_bytes(const uint8_t* src, size_t src_len, uint8_t* dst,
                                  size_t dst_cap);
ssize_t yasvara_vold_normalize_hex(const uint8_t* src, size_t src_len, uint8_t* dst,
                                   size_t dst_cap);

// ---- neon_validate ----
int32_t yasvara_vold_check_argument_id(const uint8_t* ptr, size_t len);
int32_t yasvara_vold_check_argument_path(const uint8_t* ptr, size_t len);
int32_t yasvara_vold_check_argument_hex(const uint8_t* ptr, size_t len);
int32_t yasvara_vold_check_incremental_path(int32_t kind, const uint8_t* ptr, size_t len);
bool yasvara_vold_find_value(const uint8_t* raw, size_t raw_len, const uint8_t* key,
                             size_t key_len, size_t* out_start, size_t* out_len);

// ---- crypto_wipe ----
void yasvara_vold_secure_zeroize(uint8_t* ptr, size_t len);
bool yasvara_vold_ct_eq(const uint8_t* a, const uint8_t* b, size_t len);
int32_t yasvara_vold_read_random_bytes(uint8_t* dst, size_t len);
bool yasvara_vold_is_all_zero(const uint8_t* ptr, size_t len);

// ---- proc_scan ----
bool yasvara_vold_check_maps_prefix(const uint8_t* maps_path_cstr, const uint8_t* const* prefixes,
                                    size_t prefix_count);
bool yasvara_vold_scan_maps_buf(const uint8_t* buf, size_t buf_len, const uint8_t* const* prefixes,
                                size_t prefix_count);
bool yasvara_vold_check_mountinfo_tmpfs(const uint8_t* mountinfo_path_cstr,
                                        const uint8_t* prefix_cstr);
int32_t yasvara_vold_parse_pid_bytes(const uint8_t* name, size_t len);

// ---- fs_walk ----
uint64_t yasvara_vold_get_tree_bytes(const uint8_t* path_cstr);
int32_t yasvara_vold_delete_dir_contents(const uint8_t* path_cstr, bool delete_self);
bool yasvara_vold_is_dot_or_dotdot(const uint8_t* name);

// ---- ufs_wb ----
bool yasvara_vold_parse_sysfs_u64(const uint8_t* buf, size_t len, uint64_t* out);
int32_t yasvara_vold_wb_calc_buffer_mib(uint8_t alloc_unit_size, uint32_t segment_size,
                                        uint32_t wb_cur_buf, uint64_t raw_dev_cap);
int32_t yasvara_vold_wb_calc_avail_pct(uint32_t wb_avail_buf);
int32_t yasvara_vold_wb_calc_lifetime_pct(uint32_t wb_life_time_est);
int32_t yasvara_vold_wb_get_buffer_size(const uint8_t* sysfs_root_cstr);
int32_t yasvara_vold_wb_get_buffer_avail_pct(const uint8_t* sysfs_root_cstr);
int32_t yasvara_vold_wb_get_lifetime_pct(const uint8_t* sysfs_root_cstr);

// ---- idle_maint ----
bool yasvara_vold_f2fs_parse_u64_file(const uint8_t* path_cstr, uint64_t* out);
bool yasvara_vold_f2fs_should_run_gc(uint64_t dirty_segments, uint64_t free_segments,
                                     uint64_t ovp_segments, uint64_t dirty_threshold);
int32_t yasvara_vold_ufs_lifetime_pct(uint32_t pre_eol_info, uint32_t life_time_a,
                                      uint32_t life_time_b);
uint32_t yasvara_vold_calc_gc_sleep_ms(uint64_t dirty_segments, uint32_t min_sleep_ms,
                                       uint32_t max_sleep_ms);

// ---- block_io ----
uint32_t yasvara_vold_crc32c(uint32_t init, const uint8_t* data, size_t len);
bool yasvara_vold_is_fs_supported_buf(const uint8_t* proc_fs_buf, size_t buf_len,
                                      const uint8_t* fs_type, size_t fs_len);
bool yasvara_vold_is_filesystem_supported(const uint8_t* fs_type_cstr);
bool yasvara_vold_align_discard_range(uint64_t offset, uint64_t length, uint64_t block_size,
                                      uint64_t* out_offset, uint64_t* out_length);

// ---- netlink_parse ----
typedef struct VoldUeventInfo {
    int32_t action;
    int32_t major;
    int32_t minor;
    int32_t partn;
    uint32_t devpath_off;
    uint32_t devpath_len;
    uint32_t subsystem_off;
    uint32_t subsystem_len;
    uint32_t devtype_off;
    uint32_t devtype_len;
    uint64_t diskseq;
} VoldUeventInfo;

bool yasvara_vold_parse_uevent(const uint8_t* buf, size_t len, VoldUeventInfo* out);
bool yasvara_vold_find_uevent_param(const uint8_t* buf, size_t len, const uint8_t* key,
                                    size_t key_len, size_t* out_off, size_t* out_len);

// ---- checkpoint_sec ----
bool yasvara_vold_secdiscard_align_extent(uint64_t phys, uint64_t len, uint64_t block_size,
                                          uint64_t* out_start, uint64_t* out_len);
int32_t yasvara_vold_encrypt_progress_pct(uint64_t done_sectors, uint64_t total_sectors);
bool yasvara_vold_ranges_overlap(uint64_t a_start, uint64_t a_len, uint64_t b_start,
                                 uint64_t b_len);
size_t yasvara_vold_coalesce_ranges(uint64_t* starts, uint64_t* lens, size_t count);

// ---- fs_ops ----
ssize_t yasvara_vold_fs_sanitize_label(int32_t fs_kind, const uint8_t* src, size_t src_len,
                                       uint8_t* dst, size_t dst_cap);
bool yasvara_vold_fs_validate_mount_opts(const uint8_t* opts, size_t len);
uint64_t yasvara_vold_fs_f2fs_calc_sectors(uint64_t size_bytes, uint32_t sector_size);
uint64_t yasvara_vold_fs_ext4_calc_blocks(uint64_t size_bytes, uint32_t block_size);
uint64_t yasvara_vold_fs_build_mount_flags(bool ro, bool executable, bool trusted, bool dirsync);

// ---- loop_dm ----
ssize_t yasvara_vold_loop_format_path(int32_t nr, uint8_t* out, size_t cap);
bool yasvara_vold_loop_backing_matches(const uint8_t* sysfs_backing_buf, size_t buf_len,
                                       const uint8_t* target, size_t target_len);
int32_t yasvara_vold_loop_clear_fd(int32_t loop_fd);
int32_t yasvara_vold_loop_set_direct_io(int32_t loop_fd, bool enable);
bool yasvara_vold_block_is_power_of_two(uint64_t val);

// ---- appfuse_move ----
ssize_t yasvara_vold_appfuse_build_opts(int32_t dev_fd, uint32_t uid, uint32_t gid, uint8_t* out,
                                        size_t cap);
bool yasvara_vold_appfuse_validate_name(const uint8_t* name, size_t len);
int32_t yasvara_vold_move_calc_progress(uint64_t copied_bytes, uint64_t total_bytes,
                                        int32_t min_pct, int32_t max_pct);
bool yasvara_vold_move_has_enough_space(uint64_t required_bytes, uint64_t free_bytes,
                                        uint64_t headroom_bytes);

// ---- benchmark_rs ----
void yasvara_vold_bench_fill_pattern(uint8_t* buf, size_t len, uint64_t seed);
bool yasvara_vold_bench_verify_pattern(const uint8_t* buf, size_t len, uint64_t seed);
uint64_t yasvara_vold_bench_calc_kbps(uint64_t bytes, uint64_t elapsed_ns);
uint64_t yasvara_vold_bench_calc_iops(uint64_t ops, uint64_t elapsed_ns);

// ---- key_storage_rs ----
int32_t yasvara_vold_crypto_type_keysize(const uint8_t* name, size_t len);
int32_t yasvara_vold_keystorage_parse_version(const uint8_t* buf, size_t len);
bool yasvara_vold_keystorage_parse_stretching(const uint8_t* buf, size_t len, int32_t* out_kind,
                                              uint32_t* out_n, uint32_t* out_r, uint32_t* out_p);
bool yasvara_vold_key_validate_raw_ref(int32_t policy_version, size_t ref_len);

// ---- fscrypt_core ----
typedef struct VoldFscryptOptions {
    uint8_t version;
    uint8_t contents_mode;
    uint8_t filenames_mode;
    uint8_t flags;
    bool use_hw_wrapped_key;
} VoldFscryptOptions;

bool yasvara_vold_fscrypt_parse_options(const uint8_t* opt_str, size_t len,
                                        VoldFscryptOptions* out);
bool yasvara_vold_fscrypt_is_valid_user_id(int32_t user_id);
bool yasvara_vold_metadata_validate_cipher(const uint8_t* cipher, size_t len);

// ---- checkpoint_core ----
bool yasvara_vold_cp_parse_retry_count(const uint8_t* buf, size_t len, int32_t* out_count);
int32_t yasvara_vold_cp_next_retry_count(int32_t current);
int32_t yasvara_vold_cp_detect_mode_from_opts(const uint8_t* opts, size_t len);
bool yasvara_vold_cp_validate_bow_header(uint32_t magic, uint16_t header_version,
                                         uint32_t sector_size, uint32_t count);

// ---- volume_model ----
bool yasvara_vold_vol_transition_valid(int32_t from_state, int32_t to_state);
ssize_t yasvara_vold_disk_format_id(uint32_t major, uint32_t minor, uint8_t* out, size_t cap);
ssize_t yasvara_vold_disk_sanitize_label(const uint8_t* src, size_t src_len, uint8_t* dst,
                                         size_t dst_cap);
int32_t yasvara_vold_gpt_classify_type_guid(const uint8_t* guid_ascii, size_t len);

// ---- volume_mgr_rs ----
ssize_t yasvara_vold_build_data_path(const uint8_t* uuid, size_t uuid_len, uint8_t* out,
                                     size_t cap);
ssize_t yasvara_vold_build_user_path(int32_t kind, const uint8_t* uuid, size_t uuid_len,
                                     uint32_t user_id, uint8_t* out, size_t cap);
ssize_t yasvara_vold_build_fuse_mount_path(uint32_t user_id, const uint8_t* rel, size_t rel_len,
                                           uint8_t* out, size_t cap);
uint64_t yasvara_vold_vm_bump_epoch(void);
uint64_t yasvara_vold_vm_current_epoch(void);

// ---- vold_daemon_rs ----
int32_t yasvara_vold_coldboot_trigger(const uint8_t* root_cstr);
bool yasvara_vold_vdc_parse_wait_flag(const uint8_t* arg, size_t len);
uint64_t yasvara_vold_fec_record_errors(uint64_t corrected, uint64_t uncorrected);
void yasvara_vold_fec_get_totals(uint64_t* out_corrected, uint64_t* out_uncorrected);
bool yasvara_vold_validate_ufs_sysfs_path(const uint8_t* path, size_t len);

#ifdef __cplusplus
}
#endif
