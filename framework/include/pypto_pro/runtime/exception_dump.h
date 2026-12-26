/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/dtype.h"

namespace pypto::runtime {

int32_t RegisterExceptionDumpCallback();

// libascend_dump DT_* codes, 0 when the dtype has no dump encoding.
constexpr int32_t GetDumpTypeCode(ir::DataType dtype)
{
    // DataType code -> dump code; dtypes without a dump encoding are absent.
    constexpr std::pair<uint8_t, int32_t> table[] = {
        {ir::DataType::kFp32Code, 1},       {ir::DataType::kFp16Code, 2},       {ir::DataType::kInt8Code, 3},
        {ir::DataType::kUInt8Code, 4},      {ir::DataType::kInt16Code, 5},      {ir::DataType::kUInt16Code, 6},
        {ir::DataType::kInt32Code, 7},      {ir::DataType::kInt64Code, 8},      {ir::DataType::kUInt32Code, 9},
        {ir::DataType::kUInt64Code, 10},    {ir::DataType::kBoolCode, 11},      {ir::DataType::kFp64Code, 12},
        {ir::DataType::kBf16Code, 27},      {ir::DataType::kInt4Code, 28},      {ir::DataType::kHf8Code, 33},
        {ir::DataType::kFp8e5m2Code, 34},   {ir::DataType::kFp8e4m3fnCode, 35}, {ir::DataType::kFp8e8m0Code, 36},
        {ir::DataType::kFp4e2m1Code, 39},   {ir::DataType::kFp4e1m2Code, 40},   {ir::DataType::kHf4Code, 41},
        {ir::DataType::kHif4ScaleCode, 42},
    };
    for (const auto& [type, code] : table) {
        if (type == dtype.Code()) {
            return code;
        }
    }
    return 0;
}

struct KernelSignature;

struct KernelDumpConfig {
    static constexpr size_t MAX_PARAMS = 128;

    KernelDumpConfig(const std::shared_ptr<const KernelSignature>& kernelSignature, const char* debugCommand);

    // The asynchronous callback can outlive the entry that submitted the kernel.
    std::shared_ptr<const KernelSignature> signature;
    std::vector<size_t> bufferSizeIndices;
    std::string debugCmd;
    std::atomic<bool> dumpEnabled{false};
};

// A new request gets a new record. Late submissions can update only the record they prepared.
struct ExceptionDumpLaunchState {
    ExceptionDumpLaunchState(int32_t launchStreamId, uint32_t launchBlocks, std::vector<size_t> launchBufferSizes)
        : streamId(launchStreamId),
          requestedBlocks(launchBlocks),
          bufferSizes(std::move(launchBufferSizes)),
          blockDim(launchBlocks)
    {}

    void RecordBlockDim(uint32_t actualBlocks) { blockDim.store(actualBlocks); }

    const int32_t streamId;
    const uint32_t requestedBlocks;
    const std::vector<size_t> bufferSizes;
    // Published after call_kernel returns while the asynchronous dump callback may read it.
    std::atomic<uint32_t> blockDim;
};

std::shared_ptr<ExceptionDumpLaunchState> PrepareDump(const std::shared_ptr<KernelDumpConfig>& dumpConfig,
                                                      uint32_t deviceId, void* stream, uint32_t blocks,
                                                      std::vector<size_t> bufferSizes);

} // namespace pypto::runtime
