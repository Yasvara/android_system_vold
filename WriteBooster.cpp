/*
 * Copyright (C) 2024 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "WriteBooster.h"
#include "Utils.h"
#include "VoldUtil.h"
#include "vold_rs.h"

#include <android-base/file.h>
#include <android-base/logging.h>
#include <android-base/strings.h>

using android::base::WriteStringToFile;

namespace android {
namespace vold {

int32_t GetWriteBoosterBufferSize() {
    std::string sysfs_path = GetUfsHostControllerSysfsPath();
    if (sysfs_path.empty()) {
        return -1;
    }
    return yasvara_vold_wb_get_buffer_size(reinterpret_cast<const uint8_t*>(sysfs_path.c_str()));
}

/*
 * Returns the WriteBooster buffer's remaining capacity as a percentage (0-100).
 */
int32_t GetWriteBoosterBufferAvailablePercent() {
    std::string sysfs_path = GetUfsHostControllerSysfsPath();
    if (sysfs_path.empty()) {
        return -1;
    }
    return yasvara_vold_wb_get_buffer_avail_pct(
            reinterpret_cast<const uint8_t*>(sysfs_path.c_str()));
}

bool SetWriteBoosterBufferFlush(bool enable) {
    std::string path = GetUfsHostControllerSysfsPath();
    if (path.empty()) {
        return false;
    }

    path += "/enable_wb_buf_flush";

    std::string s = enable ? "1" : "0";

    LOG(DEBUG) << "Toggle WriteBoosterBufferFlush to " << s;
    if (!WriteStringToFile(s, std::string(path))) {
        PLOG(WARNING) << "Failed to set WriteBoosterBufferFlush to " << s << " on " << path;
        return false;
    }
    return true;
}

bool SetWriteBoosterBufferOn(bool enable) {
    std::string path = GetUfsHostControllerSysfsPath();
    if (path.empty()) {
        return false;
    }

    path += "/wb_on";

    std::string s = enable ? "1" : "0";

    LOG(DEBUG) << "Toggle WriteBoosterBufferOn to " << s;
    if (!WriteStringToFile(s, std::string(path))) {
        PLOG(WARNING) << "Failed to set WriteBoosterBufferOn to " << s << " on " << path;
        return false;
    }
    return true;
}

/**
 * Returns WriteBooster buffer lifetime as a percentage (0-100).
 *
 */
int32_t GetWriteBoosterLifeTimeEstimate() {
    std::string sysfs_path = GetUfsHostControllerSysfsPath();
    if (sysfs_path.empty()) {
        return -1;
    }
    return yasvara_vold_wb_get_lifetime_pct(reinterpret_cast<const uint8_t*>(sysfs_path.c_str()));
}

}  // namespace vold
}  // namespace android
