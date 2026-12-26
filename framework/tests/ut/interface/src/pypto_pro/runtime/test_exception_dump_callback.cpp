/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <gtest/gtest.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#include "ir/function.h"
#include "ir/scalar_expr.h"
#include "pypto_pro/backend/common/cann_runtime.h"
#include "pypto_pro/runtime/kernel_launch.h"

extern "C" {
int32_t pro_test_make_directories(const char* path);
int32_t pro_test_exception_dump_callback_nullptr();
int32_t pro_test_exception_dump_callback_without_runtime_info(uint32_t* outRealSize, uint32_t* outMode);
int32_t pro_test_exception_dump_callback_with_runtime_info(const char* kernelName, void* argAddr, uint32_t argsSize,
                                                           void* bin, uint32_t deviceId, uint32_t streamId,
                                                           void** outArgAddr, uint32_t* outArgSize, void** outBin,
                                                           char* outKernelName, uint32_t kernelNameBufSize,
                                                           uint32_t* outExtraTensorNum, uint32_t* outMode,
                                                           uint32_t dumpCapacity = 1U, uint32_t* outRealSize = nullptr);
}

namespace ir = pypto::ir;
using pypto::ir::DataType;
using pypto::runtime::KernelDumpConfig;
using pypto::runtime::KernelSignature;
using pypto::runtime::PrepareDump;

namespace {
class WorkPathRestorer {
public:
    WorkPathRestorer()
    {
        if (const char* path = std::getenv("ASCEND_WORK_PATH")) {
            original_ = path;
        }
    }

    ~WorkPathRestorer()
    {
        const int result = original_ ? ::setenv("ASCEND_WORK_PATH", original_->c_str(), 1) :
                                       ::unsetenv("ASCEND_WORK_PATH");
        EXPECT_EQ(result, 0);
    }

private:
    std::optional<std::string> original_;
};

ir::VarPtr MakeParam(const std::string& name, ir::TypePtr type)
{
    return std::make_shared<ir::Var>(name, std::move(type), ir::Span::Unknown());
}

ir::VarPtr MakeInput(int64_t rows, bool dynamic = false)
{
    std::vector<ir::ExprPtr> shape{std::make_shared<ir::ConstInt>(rows, DataType::INT64, ir::Span::Unknown())};
    if (dynamic) {
        // The parser marks a dynamic axis with the constant -1.
        shape.push_back(std::make_shared<ir::ConstInt>(-1, DataType::INT64, ir::Span::Unknown()));
    }
    return MakeParam("input", std::make_shared<ir::TensorType>(std::move(shape), DataType::FP16));
}

std::shared_ptr<KernelDumpConfig> MakeDump(const std::string& name, std::vector<ir::VarPtr> params,
                                           const char* debugCmd = "")
{
    ir::Function kernel(ir::Span::Unknown());
    kernel.name_ = name;
    kernel.funcType_ = ir::FunctionType::OPAQUE;
    kernel.params_ = std::move(params);
    return std::make_shared<KernelDumpConfig>(std::make_shared<KernelSignature>(kernel), debugCmd);
}

std::shared_ptr<KernelDumpConfig> MakeDynamicDump(const char* kernelName, const char* debugCmd = "")
{
    return MakeDump(kernelName,
                    {
                        MakeInput(4, true),
                        MakeParam("scale", std::make_shared<ir::ScalarType>(DataType::INT64)),
                        MakeParam("workspace", std::make_shared<ir::PtrType>(DataType::UINT8)),
                    },
                    debugCmd);
}

void RegisterDynamicDump(const char* kernelName, const char* debugCmd = "")
{
    auto dump = MakeDynamicDump(kernelName, debugCmd);
    ASSERT_NE(PrepareDump(dump, 0, nullptr, 8, {64}), nullptr);
}
} // namespace

TEST(ExceptionDumpCallbackTest, TensorTypeCodesMatchDumpFormat)
{
    // Keep the codes from on-board dumps and the serializer independent of ACL numbering.
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::FP32), 1);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::FP16), 2);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::INT8), 3);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::INT32), 7);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::UINT8), 4);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::INT16), 5);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::UINT16), 6);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::UINT32), 9);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::INT64), 8);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::UINT64), 10);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::BOOL), 11);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::FP64), 12);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::BF16), 27);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::INT4), 28);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::HF8), 33);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::FP8E5M2), 34);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::FP8E4M3FN), 35);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::FP8E8M0), 36);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::FP4E2M1), 39);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::FP4E1M2), 40);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::HF4), 41);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::HF4_SCALE), 42);
    EXPECT_EQ(pypto::runtime::GetDumpTypeCode(DataType::UINT4), 0);
}

TEST(ExceptionDumpCallbackTest, RegisterCallbackReturnsResultCode)
{
    const int32_t ret = pypto::runtime::RegisterExceptionDumpCallback();
    EXPECT_TRUE(ret == 0 || ret == -1);
}

TEST(ExceptionDumpCallbackTest, CallbackNullptrDumpInfoReturnsError)
{
    EXPECT_EQ(pro_test_exception_dump_callback_nullptr(), 1);
}

TEST(ExceptionDumpCallbackTest, CallbackWithoutRuntimeInfoProducesNoDump)
{
    uint32_t realSize = 1U;
    uint32_t mode = 1U;
    ASSERT_EQ(pro_test_exception_dump_callback_without_runtime_info(&realSize, &mode), 0);
    EXPECT_EQ(realSize, 0U);
    EXPECT_EQ(mode, 0U);
}

TEST(ExceptionDumpCallbackTest, RejectsInvalidSchemaAndRuntimeUpdates)
{
    const char kernelName[] = "PyPTO_InvalidSchemaKernel";
    auto dump = MakeDump(kernelName, {MakeInput(16)});
    ASSERT_NE(PrepareDump(dump, 0, nullptr, 8, {}), nullptr);
    EXPECT_EQ(PrepareDump(dump, 0, nullptr, 8, {64}), nullptr);
    EXPECT_FALSE(dump->dumpEnabled.load());
    EXPECT_EQ(PrepareDump(dump, 0, nullptr, 8, {}), nullptr);
}

TEST(ExceptionDumpCallbackTest, ParameterlessKernelAcceptsEmptyArgumentBuffer)
{
    const char name[] = "PyPTO_NoArgs";
    auto dump = MakeDump(name, {});
    ASSERT_NE(PrepareDump(dump, 0, nullptr, 8, {}), nullptr);
    uint32_t tensors = 1U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(name, nullptr, 0, nullptr, 0, 0, nullptr, nullptr,
                                                                 nullptr, nullptr, 0, &tensors, &mode),
              0);
    EXPECT_EQ(tensors, 0U);
    EXPECT_EQ(mode, 2U);
}

TEST(ExceptionDumpCallbackTest, CallbackWithoutSchemaDoesNotReturnStaleDumpInfo)
{
    const char kernelName[] = "PyPTO_NoSchemaKernel";
    uint64_t launchArgs[] = {0x1000U};
    uint32_t extraTensorNum = 99U;
    uint32_t mode = 99U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 0U);
    EXPECT_EQ(mode, 0U);
}

TEST(ExceptionDumpCallbackTest, DisabledSchemaPreventsStaleDumpInfo)
{
    const char kernelName[] = "PyPTO_UnregisteredSchemaKernel";
    RegisterDynamicDump(kernelName);
    auto disabled = MakeDump(kernelName, {}, nullptr);
    EXPECT_EQ(PrepareDump(disabled, 0, nullptr, 0, {}), nullptr);

    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 99U;
    uint32_t mode = 99U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 0U);
    EXPECT_EQ(mode, 0U);
}

TEST(ExceptionDumpCallbackTest, CallbackReconstructsDynamicTensorFromRegisteredSchema)
{
    const char kernelName[] = "PyPTO_SchemaKernel";
    RegisterDynamicDump(kernelName);

    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint8_t kernelBinary[64] = {};
    void* outArgAddr = nullptr;
    uint32_t outArgSize = 0;
    void* outBin = nullptr;
    char outKernelName[1024] = {};
    uint32_t extraTensorNum = 0;
    uint32_t mode = 0;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(
                  kernelName, launchArgs, sizeof(launchArgs), kernelBinary, 0, 0, &outArgAddr, &outArgSize, &outBin,
                  outKernelName, sizeof(outKernelName), &extraTensorNum, &mode),
              0);

    EXPECT_EQ(outArgAddr, nullptr);
    EXPECT_EQ(outArgSize, 0U);
    EXPECT_EQ(outBin, nullptr);
    EXPECT_STREQ(outKernelName, kernelName);
    EXPECT_EQ(extraTensorNum, 2U);
    EXPECT_EQ(mode, 2U); // ADDITIONAL retains CANN's native all-core diagnostics.
}

TEST(ExceptionDumpCallbackTest, MultiCoreCapacitySupplementsNativeDiagnosticsAndRebuildsOnlyOnce)
{
    const std::string workPath = testing::TempDir();
    const std::string markerPath = workPath + "/pypto_exception_rebuild_count";
    std::remove(markerPath.c_str());
    const char kernelName[] = "PyPTO_MultiCoreSnapshotKernel";
    const std::string debugCmd = "printf x >> '" + markerPath + "'";
    RegisterDynamicDump(kernelName, debugCmd.c_str());
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint8_t kernelBinary[64] = {};

    for (uint32_t capacity : {0U, 56U, 1U}) {
        uint32_t realSize = 99U;
        uint32_t extraTensorNum = 99U;
        uint32_t mode = 99U;
        void* outArgAddr = launchArgs;
        uint32_t outArgSize = sizeof(launchArgs);
        void* outBin = kernelBinary;
        ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(
                      kernelName, launchArgs, sizeof(launchArgs), kernelBinary, 0, 0, &outArgAddr, &outArgSize, &outBin,
                      nullptr, 0, &extraTensorNum, &mode, capacity, &realSize),
                  0);
        EXPECT_EQ(realSize, capacity == 0U ? 0U : 1U);
        EXPECT_EQ(extraTensorNum, capacity == 0U ? 0U : 2U);
        EXPECT_EQ(mode, capacity == 0U ? 0U : 2U);
        EXPECT_EQ(outArgAddr, nullptr);
        EXPECT_EQ(outArgSize, 0U);
        EXPECT_EQ(outBin, nullptr);
        if (capacity == 0U) {
            FILE* marker = std::fopen(markerPath.c_str(), "rb");
            EXPECT_EQ(marker, nullptr);
            if (marker != nullptr) {
                std::fclose(marker);
            }
        }
    }
    FILE* marker = std::fopen(markerPath.c_str(), "rb");
    ASSERT_NE(marker, nullptr);
    EXPECT_EQ(std::fgetc(marker), 'x');
    EXPECT_EQ(std::fgetc(marker), EOF);
    std::fclose(marker);
    std::remove(markerPath.c_str());
}

TEST(ExceptionDumpCallbackTest, CallbackRejectsInvalidRuntimeArgumentsAndTensorExtents)
{
    const char kernelName[] = "PyPTO_InvalidRuntimeArgsKernel";
    RegisterDynamicDump(kernelName);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    const auto check = [&](void* args, uint32_t size, uint32_t expectedTensors, uint32_t expectedMode) {
        uint32_t extraTensorNum = 99U;
        uint32_t mode = 99U;
        EXPECT_EQ(
            pro_test_exception_dump_callback_with_runtime_info(kernelName, args, size, nullptr, 0, 0, nullptr, nullptr,
                                                               nullptr, nullptr, 0, &extraTensorNum, &mode),
            0);
        EXPECT_EQ(extraTensorNum, expectedTensors);
        EXPECT_EQ(mode, expectedMode);
    };

    check(nullptr, sizeof(launchArgs), 0U, 0U);
    check(launchArgs, 0U, 0U, 0U);
    check(launchArgs, 7U, 0U, 0U);
    check(launchArgs, 1024U * 1024U + 8U, 0U, 0U);
    check(launchArgs, sizeof(launchArgs) - sizeof(uint64_t), 1U, 2U); // Missing dynamic extent.
    check(launchArgs, 2U * sizeof(uint64_t), 0U, 2U);                 // Both Tensor and Ptr slots are incomplete.
    launchArgs[3] = 0U;
    check(launchArgs, sizeof(launchArgs), 1U, 2U);
    launchArgs[3] = static_cast<uint64_t>(INT64_MAX);
    check(launchArgs, sizeof(launchArgs), 1U, 2U); // 4 * extent overflows uint64_t.
    launchArgs[3] = 8U;
    launchArgs[0] = 0U;
    check(launchArgs, sizeof(launchArgs), 1U, 2U);
    launchArgs[2] = 0U;
    check(launchArgs, sizeof(launchArgs), 0U, 2U);
}

TEST(ExceptionDumpCallbackTest, CallbackMatchesMangledKernelName)
{
    const char kernelName[] = "oob_load_tile_kernel";
    const char runtimeName[] = "_Z20oob_load_tile_kernelPDhPfS_S0_llllllll_mix_aiv";
    RegisterDynamicDump(kernelName);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    char outKernelName[1024] = {};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(runtimeName, launchArgs, sizeof(launchArgs), nullptr,
                                                                 0, 0, nullptr, nullptr, nullptr, outKernelName,
                                                                 sizeof(outKernelName), &extraTensorNum, &mode),
              0);
    EXPECT_STREQ(outKernelName, kernelName);
    EXPECT_EQ(extraTensorNum, 2U);
    EXPECT_EQ(mode, 2U);
}

TEST(ExceptionDumpCallbackTest, CallbackWritesLaunchMetadataFromRuntimeArguments)
{
    const WorkPathRestorer restoreWorkPath;
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    // The callback must create the dump directory itself.
    const std::string dumpDir = workPath + "/extra-info/data-dump/0";

    const char kernelName[] = "PyPTO_MetadataKernel";
    auto dump = MakeDynamicDump(kernelName);
    ASSERT_NE(PrepareDump(dump, 0, nullptr, 16, {128}), nullptr);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    void* outArgAddr = nullptr;
    uint32_t outArgSize = 0U;
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, &outArgAddr, &outArgSize, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(outArgAddr, nullptr);
    EXPECT_EQ(outArgSize, 0U);
    EXPECT_EQ(extraTensorNum, 2U);
    EXPECT_EQ(mode, 2U);

    const std::string metaPath = dumpDir + "/PyPTO_MetadataKernel_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr);
    char buffer[1024] = {};
    const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string metadata(buffer, size);
    EXPECT_NE(metadata.find("{\"kernel_name\":\"PyPTO_MetadataKernel\",\"block_dim\":16,\"abi\":["), std::string::npos);
    EXPECT_EQ(metadata.find("packed_abi"), std::string::npos);
    EXPECT_EQ(metadata.find("dynamic_args"), std::string::npos);
    EXPECT_NE(metadata.find(
                  "\"name\":\"input\",\"kind\":\"ptr\",\"dtype\":\"fp16\",\"addr\":4096,\"size\":64,\"shape\":[4,8],"
                  "\"dynamic_slots\":[-1,3],\"direction\":\"input\"}"),
              std::string::npos);
    EXPECT_NE(metadata.find(
                  "\"name\":\"workspace\",\"kind\":\"ptr\",\"dtype\":\"uint8\",\"addr\":8192,\"size\":128,\"shape\":[],"
                  "\"dynamic_slots\":[],\"direction\":\"input\"}"),
              std::string::npos);
    EXPECT_NE(metadata.find("{\"name\":\"scale\",\"kind\":\"scalar\",\"value\":17}"), std::string::npos);

    launchArgs[2] = 0U;
    launchArgs[3] = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, &outArgAddr, &outArgSize, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr);
    const size_t unresolvedSize = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string unresolvedMeta(buffer, unresolvedSize);
    EXPECT_NE(unresolvedMeta.find(
                  "\"name\":\"workspace\",\"kind\":\"ptr\",\"dtype\":\"uint8\",\"addr\":0,\"size\":0,\"shape\":[],"
                  "\"is_null\":true,\"direction\":\"input\"}"),
              std::string::npos);
    EXPECT_NE(
        unresolvedMeta.find("\"name\":\"input\",\"kind\":\"ptr\",\"dtype\":\"fp16\",\"addr\":0,\"size\":0,\"shape\":[],"
                            "\"is_null\":false,\"direction\":\"input\"}"),
        std::string::npos);
}

TEST(ExceptionDumpCallbackTest, UnresolvedPointerKeepsBufferSlotForLaterPointers)
{
    const WorkPathRestorer restoreWorkPath;
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_NullPointerKernel";
    auto dump = MakeDump(kernelName, {
                                         MakeParam("first", std::make_shared<ir::PtrType>(DataType::UINT8)),
                                         MakeParam("second", std::make_shared<ir::PtrType>(DataType::UINT8)),
                                     });
    ASSERT_NE(PrepareDump(dump, 0, nullptr, 8, {8, 16}), nullptr);

    // The first pointer is null and cannot be resolved; the second must keep its own size.
    uint64_t launchArgs[] = {0U, 0x2000U};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 1U);
    EXPECT_EQ(mode, 2U);

    const std::string metaPath = workPath + "/extra-info/data-dump/0/PyPTO_NullPointerKernel_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr);
    char buffer[1024] = {};
    const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string metadata(buffer, size);
    EXPECT_NE(
        metadata.find("\"name\":\"first\",\"kind\":\"ptr\",\"dtype\":\"uint8\",\"addr\":0,\"size\":0,\"shape\":[],"
                      "\"is_null\":true,\"direction\":\"input\"}"),
        std::string::npos);
    EXPECT_NE(
        metadata.find("\"name\":\"second\",\"kind\":\"ptr\",\"dtype\":\"uint8\",\"addr\":8192,\"size\":16,\"shape\":[],"
                      "\"dynamic_slots\":[],\"direction\":\"input\"}"),
        std::string::npos);
}

TEST(ExceptionDumpCallbackTest, WindowDoesNotPreventTensorDumpAndNonfiniteScalarMetadata)
{
    const WorkPathRestorer restoreWorkPath;
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    // The callback must create the dump directory itself.
    const std::string dumpDir = workPath + "/extra-info/data-dump/0";

    const char kernelName[] = "PyPTO_WindowSchemaKernel";
    auto dump = MakeDump(
        kernelName, {
                        MakeParam("window", std::make_shared<ir::PtrType>(std::make_shared<ir::StructType>(
                                                "Window", std::vector<ir::StructField>{}, ir::Span::Unknown(), true))),
                        MakeInput(16),
                        MakeParam("nonfinite", std::make_shared<ir::ScalarType>(DataType::FP32)),
                        MakeParam("precise", std::make_shared<ir::ScalarType>(DataType::FP32)),
                        MakeParam("negative_zero", std::make_shared<ir::ScalarType>(DataType::FP32)),
                    });
    ASSERT_NE(PrepareDump(dump, 0, nullptr, 1, {}), nullptr);
    uint64_t launchArgs[] = {0x3000U, 0x1000U, 0x7fc00000U, 0x3f9e0652U, 0x80000000U}; // NaN, 1.23456788f, -0.0f
    uint32_t extraTensorNum = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, nullptr),
              0);
    EXPECT_EQ(extraTensorNum, 1U);

    const std::string metaPath = dumpDir + "/PyPTO_WindowSchemaKernel_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr);
    char buffer[1024] = {};
    const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string metadata(buffer, size);
    EXPECT_NE(metadata.find("\"kind\":\"window\""), std::string::npos);
    EXPECT_NE(metadata.find("\"value\":NaN"), std::string::npos);
    EXPECT_NE(metadata.find("\"value\":1.23456788"), std::string::npos);
    EXPECT_NE(metadata.find("\"name\":\"negative_zero\",\"kind\":\"scalar\",\"value\":-0."), std::string::npos);
}

namespace {
std::shared_ptr<KernelDumpConfig> MakePointerDump(const std::string& name)
{
    return MakeDump(name, {MakeParam("workspace", std::make_shared<ir::PtrType>(DataType::UINT8))});
}
} // namespace

TEST(ExceptionDumpCallbackTest, SimdLaunchReusesOnlyTheCurrentRequest)
{
    const std::string name = "PyPTO_SimdRequest";
    auto dump = MakePointerDump(name);
    const auto first = PrepareDump(dump, 0, nullptr, 0, {64});
    ASSERT_NE(first, nullptr);
    first->RecordBlockDim(28);
    auto hit = PrepareDump(dump, 0, nullptr, 0, {64});
    ASSERT_EQ(hit, first);
    EXPECT_EQ(hit->blockDim.load(), 28U);
    hit->RecordBlockDim(24);
    EXPECT_EQ(first->blockDim.load(), 24U);

    auto other = PrepareDump(dump, 1, nullptr, 0, {64});
    ASSERT_NE(other, nullptr);
    EXPECT_NE(other, first);
    ASSERT_NE(PrepareDump(dump, 0, nullptr, 4, {64}), first);
    auto current = PrepareDump(dump, 0, nullptr, 0, {64});
    ASSERT_NE(current, nullptr);
    current->RecordBlockDim(6);
    first->RecordBlockDim(8); // A late completion after 0 -> 4 -> 0 must not overwrite 6.
    EXPECT_EQ(current->blockDim.load(), 6U);
    EXPECT_EQ(PrepareDump(dump, 1, nullptr, 0, {64}), other);
    EXPECT_NE(PrepareDump(dump, 0, nullptr, 0, {128}), current);
    EXPECT_EQ(PrepareDump(dump, 0, nullptr, 0, {}), nullptr);
}

TEST(ExceptionDumpCallbackTest, CallbackReadsSimdRecordAfterVariantSwitch)
{
    const WorkPathRestorer restoreWorkPath;
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char name[] = "PyPTO_SimdVariant";
    auto first = MakePointerDump(name);
    auto second = MakePointerDump(name);
    auto old = PrepareDump(first, 0, nullptr, 0, {64});
    auto current = PrepareDump(second, 0, nullptr, 0, {64});
    ASSERT_NE(old, nullptr);
    ASSERT_NE(current, nullptr);
    current->RecordBlockDim(13);
    old->RecordBlockDim(28);

    uint64_t args[] = {0x1000U};
    uint32_t count = 0;
    uint32_t mode = 0;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(name, args, sizeof(args), nullptr, 0, 0, nullptr,
                                                                 nullptr, nullptr, nullptr, 0, &count, &mode),
              0);
    ASSERT_EQ(count, 1U);
    const auto path = workPath + "/extra-info/data-dump/0/PyPTO_SimdVariant_launch_args.json";
    FILE* file = std::fopen(path.c_str(), "rb");
    ASSERT_NE(file, nullptr);
    char buffer[1024] = {};
    const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string metadata(buffer, size);
    EXPECT_NE(metadata.find("\"block_dim\":13"), std::string::npos);
    EXPECT_NE(metadata.find("\"size\":64"), std::string::npos);
    EXPECT_EQ(PrepareDump(second, 0, nullptr, 0, {64}), current);
}

TEST(ExceptionDumpCallbackTest, LaunchStateIsIsolatedPerStream)
{
    // Two streams of one kernel register different block dims; a fault on stream 1
    // must read stream 1's value, not the most recently written one.
    const WorkPathRestorer restoreWorkPath;
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_PerStreamKernel";
    auto dump = MakeDynamicDump(kernelName);
    // A null stream resolves to ID 0, so the device ID distinguishes these two launches.
    ASSERT_NE(PrepareDump(dump, 0, nullptr, 1, {128}), nullptr);
    ASSERT_NE(PrepareDump(dump, 1, nullptr, 4, {128}), nullptr);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 1,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    const std::string metaPath = workPath + "/extra-info/data-dump/1/PyPTO_PerStreamKernel_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr) << "sidecar must land in the faulting device's directory";
    char buffer[1024] = {};
    const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string metadata(buffer, size);
    EXPECT_NE(metadata.find("\"block_dim\":4"), std::string::npos);
    EXPECT_EQ(metadata.find("\"block_dim\":1"), std::string::npos);
}

TEST(ExceptionDumpCallbackTest, FaultWithoutLaunchStateSkipsMetadataInsteadOfGuessing)
{
    const WorkPathRestorer restoreWorkPath;
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_NoStateKernel";
    RegisterDynamicDump(kernelName);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 7,
                                                                 3, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 0U);
    EXPECT_EQ(mode, 0U);
    const std::string metaPath = workPath + "/extra-info/data-dump/7/PyPTO_NoStateKernel_launch_args.json";
    EXPECT_EQ(::access(metaPath.c_str(), F_OK), -1) << "no launch state must mean no sidecar, never a guessed one";
}

TEST(ExceptionDumpCallbackTest, FaultWithoutLaunchStateStillProducesDebugArtifacts)
{
    // The sidecar needs block_dim from the launch state and is skipped without it, but the
    // -g rebuild and source copy do not; Error-PC symbolisation depends on them.
    const WorkPathRestorer restoreWorkPath;
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_DebugOnlyKernel";
    const std::string dumpDir = workPath + "/extra-info/data-dump/3";
    const std::string marker = dumpDir + "/debug_cmd_ran";
    const std::string debugCmd = "mkdir -p __PYPTO_DUMP_DIR__ && touch __PYPTO_DUMP_DIR__/debug_cmd_ran";
    RegisterDynamicDump(kernelName, debugCmd.c_str());
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 3,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 0U);
    EXPECT_EQ(::access((workPath + "/extra-info/data-dump/3/PyPTO_DebugOnlyKernel_launch_args.json").c_str(), F_OK),
              -1);
    EXPECT_EQ(::access(marker.c_str(), F_OK), 0) << "debug command must still run without launch state";
}

TEST(ExceptionDumpCallbackTest, FaultWithoutLaunchStateDoesNotReadPastTheStateTable)
{
    // Regression: the no-state branch used to fall through to `state = stateIt->second`
    // with stateIt == end(). A non-empty debug command makes the skipped path use the
    // shared config, so an invalid read here would surface as a crash or garbage run.
    const WorkPathRestorer restoreWorkPath;
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_NoStateDebugKernel";
    const std::string marker = workPath + "/extra-info/data-dump/5/debug_cmd_ran";
    const std::string debugCmd = "mkdir -p __PYPTO_DUMP_DIR__ && touch __PYPTO_DUMP_DIR__/debug_cmd_ran";
    RegisterDynamicDump(kernelName, debugCmd.c_str());
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 99U;
    uint32_t mode = 99U;
    for (int i = 0; i < 2; ++i) { // second fault on the same device must not rebuild
        ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs),
                                                                     nullptr, 5, 9, nullptr, nullptr, nullptr, nullptr,
                                                                     0, &extraTensorNum, &mode),
                  0);
        EXPECT_EQ(extraTensorNum, 0U);
        EXPECT_EQ(mode, 0U);
    }
    EXPECT_EQ(::access((workPath + "/extra-info/data-dump/5/PyPTO_NoStateDebugKernel_launch_args.json").c_str(), F_OK),
              -1);
    EXPECT_EQ(::access(marker.c_str(), F_OK), 0);
}

TEST(ExceptionDumpCallbackTest, MakeDirectoriesCreatesMissingParentsAndAcceptsExisting)
{
    const std::string base = testing::TempDir() + "/pypto_mkdir_test";
    ::remove(base.c_str());
    const std::string deep = base + "/a/b/c";
    ASSERT_EQ(pro_test_make_directories(deep.c_str()), 1); // creates every missing level
    struct stat st = {};
    ASSERT_EQ(::stat(deep.c_str(), &st), 0);
    EXPECT_TRUE(S_ISDIR(st.st_mode));
    ASSERT_EQ(pro_test_make_directories(deep.c_str()), 1);          // already exists: not an error
    ASSERT_EQ(pro_test_make_directories((base + "/a").c_str()), 1); // exists: not an error
}

TEST(ExceptionDumpCallbackTest, MakeDirectoriesRejectsFileInPathComponent)
{
    const std::string base = testing::TempDir() + "/pypto_mkdir_file_test";
    ::remove(base.c_str());
    FILE* f = std::fopen(base.c_str(), "w"); // a plain file where a directory is needed
    ASSERT_NE(f, nullptr);
    std::fclose(f);
    EXPECT_EQ(pro_test_make_directories((base + "/child").c_str()), 0); // cannot descend through a file
    EXPECT_EQ(pro_test_make_directories(base.c_str()), 0);              // a plain file is not a directory either
    EXPECT_EQ(pro_test_make_directories(""), 0);                        // empty path is not a directory
    ::remove(base.c_str());
}
