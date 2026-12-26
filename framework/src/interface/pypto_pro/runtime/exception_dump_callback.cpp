/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unordered_map>
#include <unistd.h>
#include <utility>
#include <vector>

#include "core/logging.h"
#include "pypto_pro/backend/common/cann_runtime.h"
#include "pypto_pro/runtime/kernel_launch.h"

using pypto::backend::KernelParamKind;
using pypto::ir::DataType;
using pypto::runtime::ExceptionDumpLaunchState;
using pypto::runtime::KernelDumpConfig;
using pypto::runtime::KernelSignature;
static constexpr int32_t MAX_KERNEL_BUF_LEN = 1024;
static constexpr int32_t MAX_TENSOR_NUM = 128;
static constexpr uint32_t MAX_RUNTIME_ARGS_SIZE = 1024U * 1024U;

struct ExceptionLaunchInfo {
    std::string kernelName;
    void* argAddr = nullptr;
    uint32_t argsize = 0U;
};

// ACL exposes exception arguments through accessors, so this library does not
// need to depend on the adapter's private RtExceptionInfo layout.
struct AclExceptionApi {
    using GetArgs = int32_t (*)(const void*, void**, uint32_t*);
    using GetFuncHandle = int32_t (*)(const void*, void**);
    using GetFunctionName = int32_t (*)(void*, uint32_t, char*);
    using Memcpy = int32_t (*)(void*, size_t, const void*, size_t, int32_t);
    using GetDeviceIdFromException = uint32_t (*)(const void*);
    using GetStreamIdFromException = uint32_t (*)(const void*);
    using GetStreamId = int32_t (*)(void*, int32_t*);

    GetArgs getArgs = nullptr;
    GetFuncHandle getFuncHandle = nullptr;
    GetFunctionName getFunctionName = nullptr;
    Memcpy memcpy = nullptr;
    GetDeviceIdFromException getDeviceId = nullptr;
    GetStreamIdFromException getStreamIdFromException = nullptr;
    GetStreamId getStreamId = nullptr;
};

static const AclExceptionApi& GetAclExceptionApi()
{
    static const AclExceptionApi api = []() {
        AclExceptionApi result;
        void* handle = dlopen("libacl_rt.so", RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            return result;
        }
        result.getArgs = reinterpret_cast<AclExceptionApi::GetArgs>(dlsym(handle, "aclrtGetArgsFromExceptionInfo"));
        result.getFuncHandle = reinterpret_cast<AclExceptionApi::GetFuncHandle>(
            dlsym(handle, "aclrtGetFuncHandleFromExceptionInfo"));
        result.getFunctionName = reinterpret_cast<AclExceptionApi::GetFunctionName>(
            dlsym(handle, "aclrtGetFunctionName"));
        result.memcpy = reinterpret_cast<AclExceptionApi::Memcpy>(dlsym(RTLD_DEFAULT, "aclrtMemcpy"));
        if (result.memcpy == nullptr) {
            result.memcpy = reinterpret_cast<AclExceptionApi::Memcpy>(dlsym(handle, "aclrtMemcpy"));
        }
        result.getDeviceId = reinterpret_cast<AclExceptionApi::GetDeviceIdFromException>(
            dlsym(handle, "aclrtGetDeviceIdFromExceptionInfo"));
        result.getStreamIdFromException = reinterpret_cast<AclExceptionApi::GetStreamIdFromException>(
            dlsym(handle, "aclrtGetStreamIdFromExceptionInfo"));
        result.getStreamId = reinterpret_cast<AclExceptionApi::GetStreamId>(dlsym(handle, "aclrtStreamGetId"));
        return result;
    }();
    return api;
}

static bool GetKernelExceptionArgs(const void* exceptionInfo, ExceptionLaunchInfo& launchInfo)
{
    const auto& api = GetAclExceptionApi();
    if (exceptionInfo == nullptr || api.getArgs == nullptr || api.getFuncHandle == nullptr ||
        api.getFunctionName == nullptr) {
        return false;
    }
    void* funcHandle = nullptr;
    char kernelName[MAX_KERNEL_BUF_LEN] = {};
    if (api.getArgs(exceptionInfo, &launchInfo.argAddr, &launchInfo.argsize) != 0 ||
        api.getFuncHandle(exceptionInfo, &funcHandle) != 0 || funcHandle == nullptr ||
        api.getFunctionName(funcHandle, MAX_KERNEL_BUF_LEN - 1U, kernelName) != 0 || kernelName[0] == '\0') {
        return false;
    }
    launchInfo.kernelName = kernelName;
    return true;
}

enum class AdxTensorType : int32_t { INPUT, OUTPUT, WORKSPACE };
enum class AdxAddressType : int32_t { TRADITIONAL, NOTILING, RAW };
enum class AdxExceptionDumpMode : uint32_t {
    ADX_DUMP_MODE_NONE = 0,
    ADX_DUMP_MODE_OVERWRITE = 1,
    ADX_DUMP_MODE_ADDITIONAL = 2,
};

struct AdxTensorInfo {
    AdxTensorType type;
    size_t tensorSize;
    int32_t format;
    int32_t dataType;
    int64_t* tensorAddr;
    AdxAddressType addrType;
    int32_t placement;
    uint32_t argsOffSet;
    std::vector<int64_t> shape;
    std::vector<int64_t> originShape;
};

struct AdxExceptionDumpInfo {
    uint32_t coreId;
    int32_t coreType;
    uint32_t argssize;
    void* argAddr;
    void* bin;
    char kernelName[MAX_KERNEL_BUF_LEN];
    char kernelDisplayName[MAX_KERNEL_BUF_LEN];
    uint32_t extraTensorNum;
    AdxTensorInfo tensorInfo[MAX_TENSOR_NUM];
};

using LaunchStreamKey = std::pair<uint32_t, uintptr_t>;
struct KernelDumpState {
    std::shared_ptr<const KernelDumpConfig> dumpConfig;
    // The launch path looks up the handle; only the exception callback receives a stream ID.
    std::map<LaunchStreamKey, std::shared_ptr<ExceptionDumpLaunchState>> launchStates;

    auto FindByStreamId(uint32_t deviceId, int32_t streamId) const
    {
        return std::find_if(launchStates.begin(), launchStates.end(), [=](const auto& item) {
            return item.first.first == deviceId && item.second->streamId == streamId;
        });
    }

    // Devices whose dump directory already received the one-time debug rebuild.
    // A vector is enough: it holds at most one entry per NPU on the host, and it is
    // only ever searched, never iterated or ordered.
    std::vector<uint32_t> debugCmdExecutedDevices;
};

using AdumpExceptionDumpCallback = int32_t (*)(void*, AdxExceptionDumpInfo*, uint32_t, uint32_t*,
                                               AdxExceptionDumpMode*);
using AdumpRegExceptionDumpCallBack = int32_t (*)(AdumpExceptionDumpCallback);

static void* g_adumpHandle = nullptr;
static AdumpRegExceptionDumpCallBack g_regFunc = nullptr;
static std::unordered_map<std::string, KernelDumpState> g_dumpSchemas;
static std::mutex g_dumpSchemasMutex;
// aclFormat::ACL_FORMAT_ND. Tensor arguments are contiguous ND storage and
// pointer/tiling payloads are raw byte buffers, so ND is the only honest label;
// the dump header previously printed NCHW because 0 was hard-coded.
constexpr int32_t ADX_FORMAT_ND = 2;
// Replaced with the faulting device's dump directory right before the debug
// command runs; the directory is only known once an exception reports it.
constexpr const char* DUMP_DIR_PLACEHOLDER = "__PYPTO_DUMP_DIR__";

static std::string GetSchemaKernelName(const std::string& runtimeName)
{
    // JIT registers the IR function name, while Runtime reports the Itanium-mangled
    // global kernel symbol (and may append a mixed-core suffix).
    if (runtimeName.compare(0, 2, "_Z") != 0) {
        return runtimeName;
    }
    size_t pos = 2;
    size_t nameLength = 0;
    while (pos < runtimeName.size() && runtimeName[pos] >= '0' && runtimeName[pos] <= '9') {
        const size_t digit = static_cast<size_t>(runtimeName[pos] - '0');
        if (nameLength > (std::numeric_limits<size_t>::max() - digit) / 10) {
            return runtimeName;
        }
        nameLength = nameLength * 10 + digit;
        ++pos;
    }
    return nameLength > 0 && nameLength <= runtimeName.size() - pos ? runtimeName.substr(pos, nameLength) : runtimeName;
}

static AdumpRegExceptionDumpCallBack LoadAdumpRegFunc()
{
    if (g_regFunc != nullptr) {
        return g_regFunc;
    }
    const char* cannPath = std::getenv("ASCEND_CANN_PACKAGE_PATH");
    if (cannPath == nullptr) {
        cannPath = std::getenv("ASCEND_HOME_PATH");
    }
    if (cannPath != nullptr) {
        std::string soPath = std::string(cannPath) + "/lib64/libascend_dump.so";
        g_adumpHandle = dlopen(soPath.c_str(), RTLD_NOW | RTLD_GLOBAL);
    }
    if (g_adumpHandle == nullptr) {
        g_adumpHandle = dlopen("libascend_dump.so", RTLD_NOW | RTLD_GLOBAL);
    }
    if (g_adumpHandle == nullptr) {
        return nullptr;
    }
    g_regFunc = reinterpret_cast<AdumpRegExceptionDumpCallBack>(
        dlsym(g_adumpHandle,
              "_ZN3Adx29AdumpRegExceptionDumpCallbackEPFjPvPNS_17ExceptionDumpInfoEjPjPNS_17ExceptionDumpModeEE"));
    return g_regFunc;
}

static std::string DumpDirForDevice(uint32_t deviceId)
{
    // ASCEND_WORK_PATH may be unset; fall back to the process cwd so the launch
    // meta lands next to CANN's own dump data files (which use the same default).
    char cwdBuf[4096] = {0};
    const char* workPath = std::getenv("ASCEND_WORK_PATH");
    if (workPath == nullptr || workPath[0] == '\0') {
        if (getcwd(cwdBuf, sizeof(cwdBuf)) == nullptr) {
            return "";
        }
        workPath = cwdBuf;
    }
    return std::string(workPath) + "/extra-info/data-dump/" + std::to_string(deviceId);
}

// Creates one directory, treating "already exists" as success only when it really is a directory.
static bool MakeOneDir(const std::string& dir)
{
    if (::mkdir(dir.c_str(), 0755) == 0) {
        return true;
    }
    if (errno != EEXIST) {
        return false;
    }
    struct stat st = {};
    return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// Creates every missing directory of `path` (like mkdir -p). Returns false only when a
// component exists but is not a directory or cannot be created. POSIX is used instead of
// std::filesystem because the CI toolchain is GCC 7, whose libstdc++ lacks <filesystem>.
static bool MakeDirectories(const std::string& path)
{
    if (path.empty()) {
        return false;
    }
    // The loop below creates every parent; the final call creates `path` itself.
    for (size_t pos = 1U; pos < path.size(); ++pos) {
        if (path[pos] != '/') {
            continue;
        }
        if (!MakeOneDir(path.substr(0, pos))) {
            return false;
        }
    }
    return MakeOneDir(path);
}

static void WriteLaunchMetaFile(const char* kernelName, uint32_t deviceId, const char* launchMeta)
{
    if (kernelName == nullptr || kernelName[0] == '\0' || launchMeta == nullptr || launchMeta[0] == '\0') {
        return;
    }
    // The device id comes from the exception itself, so the sidecar lands in the
    // same data-dump/<id>/ directory CANN writes the tensor payload to. Reading
    // TILE_FWK_DEVICE_ID here split one fault across two directories whenever
    // that variable did not match the launching device.
    const std::string dumpDir = DumpDirForDevice(deviceId);
    if (dumpDir.empty()) {
        IR_LOGW() << "ProExceptionDumpCallback: getcwd failed, launch meta skipped";
        return;
    }
    // The directory may not exist yet: the debug compile command creates it, but
    // runs after this write. Create it here so the sidecar is never lost.
    if (!MakeDirectories(dumpDir)) {
        IR_LOGW() << "ProExceptionDumpCallback: cannot create dump directory " << dumpDir << ": "
                  << std::strerror(errno);
        return;
    }
    const std::string metaPath = dumpDir + "/" + kernelName + "_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "w");
    if (file == nullptr) {
        IR_LOGW() << "ProExceptionDumpCallback: write launch meta failed: " << metaPath;
        return;
    }
    std::fwrite(launchMeta, 1, std::strlen(launchMeta), file);
    std::fclose(file);
}

static std::string ReplaceAll(std::string text, const std::string& from, const std::string& to)
{
    size_t pos = 0U;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.length(), to);
        pos += to.length();
    }
    return text;
}

static bool ResolveSchemaTensor(const KernelSignature& signature, size_t paramIndex, const uint64_t* argWords,
                                uint32_t argSlotCount, const ExceptionDumpLaunchState& launchState, size_t pointerIndex,
                                AdxTensorInfo& tensorInfo)
{
    const auto& param = signature.params[paramIndex];
    if (param.kind == KernelParamKind::WINDOW) {
        return false; // The descriptor size and contents are owned by distributed runtime.
    }
    if (paramIndex >= argSlotCount) {
        return false;
    }
    const auto dtype = param.dtype;
    const auto code = pypto::runtime::GetDumpTypeCode(dtype);
    const uint64_t address = argWords[paramIndex];
    if (address == 0U) {
        return false;
    }

    std::vector<int64_t> shape;
    // Pointer-like payloads have no shape to recompute from, so their size is the
    // allocation recorded for this specific launch, not a value shared across streams.
    uint64_t tensorBytes = pointerIndex < launchState.bufferSizes.size() ?
                               static_cast<uint64_t>(launchState.bufferSizes[pointerIndex]) :
                               0U;
    if (param.kind == KernelParamKind::TENSOR) {
        uint64_t numel = 1U;
        shape.reserve(param.shape.size());
        for (size_t i = 0; i < param.shape.size(); ++i) {
            int64_t extent = param.shape[i];
            if (extent < 0) {
                const auto slot = signature.params.size() + static_cast<size_t>(-(extent + 1));
                if (slot >= argSlotCount) {
                    return false;
                }
                extent = static_cast<int64_t>(argWords[slot]);
            }
            if (extent <= 0 || numel > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(extent)) {
                return false;
            }
            numel *= static_cast<uint64_t>(extent);
            shape.push_back(extent);
        }

        const uint64_t elementBits = dtype.GetBit();
        if (elementBits == 0U || numel > (std::numeric_limits<uint64_t>::max() - 7U) / elementBits) {
            return false;
        }
        tensorBytes = (numel * elementBits + 7U) / 8U;
    } else if (tensorBytes == 0U) {
        return false;
    }
    const size_t tensorSize = static_cast<size_t>(tensorBytes);
    if (static_cast<uint64_t>(tensorSize) != tensorBytes) {
        return false;
    }

    tensorInfo.tensorSize = tensorSize;
    tensorInfo.format = ADX_FORMAT_ND;
    tensorInfo.dataType = code;
    tensorInfo.tensorAddr = reinterpret_cast<int64_t*>(static_cast<uintptr_t>(address));
    tensorInfo.addrType = AdxAddressType::TRADITIONAL;
    tensorInfo.placement = 0;
    tensorInfo.argsOffSet = 0U;
    tensorInfo.shape = shape;
    tensorInfo.originShape = std::move(shape);
    return true;
}

static void AppendScalarJson(std::ostringstream& stream, DataType dtype, uint64_t value)
{
    if (dtype == DataType::FP32) {
        uint32_t bits = static_cast<uint32_t>(value);
        float scalar = 0.0F;
        std::memcpy(&scalar, &bits, sizeof(scalar));
        if (std::isnan(scalar)) {
            stream << "NaN";
        } else if (std::isinf(scalar)) {
            stream << (scalar < 0.0F ? "-Infinity" : "Infinity");
        } else {
            // Keep -0.0 as a floating-point JSON value; Python parses -0 as integer zero.
            stream << std::showpoint << std::setprecision(std::numeric_limits<float>::max_digits10) << scalar
                   << std::noshowpoint;
        }
    } else if (dtype == DataType::BOOL) {
        stream << (value == 0U ? "false" : "true");
    } else if (dtype.IsSignedInt()) {
        stream << static_cast<int64_t>(value);
    } else {
        stream << value;
    }
}

static const char* DirectionName(AdxTensorType direction)
{
    switch (direction) {
        case AdxTensorType::OUTPUT:
            return "output";
        case AdxTensorType::WORKSPACE:
            return "workspace";
        default:
            return "input";
    }
}

static std::string BuildSchemaLaunchMeta(const char* kernelName, const KernelSignature& signature,
                                         const uint64_t* argWords, uint32_t argSlotCount,
                                         const ExceptionDumpLaunchState& launchState, uint32_t blockDim,
                                         AdxExceptionDumpInfo& dumpInfo)
{
    std::ostringstream stream;
    stream << "{\"kernel_name\":\"" << kernelName << "\",\"block_dim\":" << blockDim << ",\"abi\":[";
    bool first = true;
    size_t pointerIndex = 0U;
    for (size_t paramIndex = 0; paramIndex < signature.params.size(); ++paramIndex) {
        if (paramIndex >= argSlotCount) {
            return "";
        }
        if (!first) {
            stream << ',';
        }
        first = false;
        const auto& param = signature.params[paramIndex];
        const auto word = argWords[paramIndex];
        if (param.kind == KernelParamKind::WINDOW) {
            stream << "{\"name\":\"" << param.name << "\",\"kind\":\"window\",\"addr\":" << word << '}';
        } else if (param.kind != KernelParamKind::SCALAR) {
            AdxTensorInfo tensorInfo;
            tensorInfo.type = AdxTensorType::INPUT;
            if (param.kind == KernelParamKind::TILING) {
                tensorInfo.type = AdxTensorType::WORKSPACE;
            } else if (std::find(signature.outputIndices.begin(), signature.outputIndices.end(), paramIndex) !=
                       signature.outputIndices.end()) {
                tensorInfo.type = AdxTensorType::OUTPUT;
            }
            // A pointer that cannot be resolved still owns its slot in the recorded buffer sizes.
            const size_t bufferIndex = pointerIndex;
            if (param.kind == KernelParamKind::PTR || param.kind == KernelParamKind::TILING) {
                pointerIndex++;
            }
            if (!ResolveSchemaTensor(signature, paramIndex, argWords, argSlotCount, launchState, bufferIndex,
                                     tensorInfo)) {
                stream << "{\"name\":\"" << param.name << "\",\"kind\":\"ptr\",\"dtype\":\"" << param.dtype.ToString()
                       << "\",\"addr\":0,\"size\":0,\"shape\":[],\"is_null\":" << (word == 0U ? "true" : "false")
                       << ",\"direction\":\"" << DirectionName(tensorInfo.type) << "\"}";
                continue;
            }
            stream << "{\"name\":\"" << param.name << "\",\"kind\":\"ptr\",\"dtype\":\"" << param.dtype.ToString()
                   << "\",\"addr\":" << word << ",\"size\":" << tensorInfo.tensorSize << ",\"shape\":[";
            for (size_t i = 0; i < tensorInfo.shape.size(); ++i) {
                if (i != 0U) {
                    stream << ',';
                }
                stream << tensorInfo.shape[i];
            }
            // Launch-argument slot feeding each dynamic dimension (-1 = static), so an
            // offline replay can rebuild __pypto_dyn_* without parsing call_kernel.cpp.
            stream << "],\"dynamic_slots\":[";
            for (size_t i = 0; i < param.shape.size(); ++i) {
                if (i != 0U) {
                    stream << ',';
                }
                // A dynamic extent is encoded as -(slot + 1); its launch argument follows the explicit parameters.
                const int64_t extent = param.shape[i];
                stream << (extent < 0 ? static_cast<int64_t>(signature.params.size()) - (extent + 1) : -1);
            }
            stream << "],\"direction\":\"" << DirectionName(tensorInfo.type) << "\"}";
            if (dumpInfo.extraTensorNum < MAX_TENSOR_NUM) {
                dumpInfo.tensorInfo[dumpInfo.extraTensorNum++] = std::move(tensorInfo);
            }
        } else {
            stream << "{\"name\":\"" << param.name << "\",\"kind\":\"scalar\",\"value\":";
            AppendScalarJson(stream, param.dtype, word);
            stream << '}';
        }
    }
    stream << "]}";
    return stream.str();
}

static bool ValidateRuntimeArgs(const ExceptionLaunchInfo& runtimeArgs)
{
    const char* runtimeKernelName = runtimeArgs.kernelName.c_str();
    if (runtimeKernelName[0] == '\0') {
        IR_LOGW() << "ProExceptionDumpCallback: runtime kernel name unavailable; dump skipped";
        return false;
    }
    const std::string kernelName = GetSchemaKernelName(runtimeKernelName);
    const char* invalidArgsReason = nullptr;
    if (runtimeArgs.argsize != 0U && runtimeArgs.argAddr == nullptr) {
        invalidArgsReason = "null launch argument address";
    } else if (runtimeArgs.argsize > MAX_RUNTIME_ARGS_SIZE) {
        invalidArgsReason = "launch argument buffer exceeds size limit";
    } else if (runtimeArgs.argsize % sizeof(uint64_t) != 0U) {
        invalidArgsReason = "launch argument size is not 8-byte aligned";
    }
    if (invalidArgsReason != nullptr) {
        IR_LOGW() << "ProExceptionDumpCallback: dump skipped for runtime kernel '" << runtimeKernelName
                  << "' (schema name '" << kernelName << "'): " << invalidArgsReason
                  << " (argsize=" << runtimeArgs.argsize << ")";
        return false;
    }
    return true;
}

static void RunDebugCommand(const KernelDumpConfig& dumpConfig, uint32_t deviceId, bool run)
{
    if (!run || dumpConfig.debugCmd.empty()) {
        return;
    }
    // The command was built at registration, before the faulting device was known;
    // bind its output directory to this device's dump directory now. The Python
    // builder leaves the placeholder unquoted (underscores are shell-safe), and the
    // replacement is single-quoted so spaces and quotes in the path survive.
    const std::string dumpDir = DumpDirForDevice(deviceId);
    const std::string quotedDir = "'" + ReplaceAll(dumpDir, "'", "'\\''") + "'";
    const std::string cmd = ReplaceAll(dumpConfig.debugCmd, DUMP_DIR_PLACEHOLDER, quotedDir);
    int ret = std::system(cmd.c_str());
    if (ret != 0) {
        IR_LOGW() << "ProExceptionDumpCallback: debug compile command failed (ret=" << ret << ")";
    }
}

static int32_t ProExceptionDumpCallbackImpl(const ExceptionLaunchInfo& runtimeArgs, const uint64_t* runtimeArgSlots,
                                            uint32_t runtimeArgSlotCount, uint32_t deviceId, int32_t streamId,
                                            AdxExceptionDumpInfo* exceptionDumpInfo, uint32_t* exceptionDumpRealSize,
                                            AdxExceptionDumpMode* dumpMode)
{
    const char* runtimeKernelName = runtimeArgs.kernelName.c_str();
    const std::string kernelName = GetSchemaKernelName(runtimeKernelName);

    std::shared_ptr<const KernelDumpConfig> dumpConfig;
    std::shared_ptr<ExceptionDumpLaunchState> state;
    uint32_t blockDim = 0;
    bool runDebugCmd = false;
    {
        std::lock_guard<std::mutex> lock(g_dumpSchemasMutex);
        auto it = g_dumpSchemas.find(kernelName);
        if (it == g_dumpSchemas.end()) {
            IR_LOGW() << "ProExceptionDumpCallback: no registered schema for runtime kernel '" << runtimeKernelName
                      << "' (normalized name '" << kernelName << "'); PyPTO dump skipped";
            return 0;
        }
        dumpConfig = it->second.dumpConfig;
        // Only a parameterless entry can legitimately have no runtime argument buffer.
        if (runtimeArgSlotCount == 0 && !dumpConfig->signature->params.empty()) {
            return 0;
        }
        auto& executed = it->second.debugCmdExecutedDevices;
        if (!dumpConfig->debugCmd.empty() && std::find(executed.begin(), executed.end(), deviceId) == executed.end()) {
            executed.push_back(deviceId);
            runDebugCmd = true;
        }
        const auto launch = it->second.FindByStreamId(deviceId, streamId);
        if (launch != it->second.launchStates.end()) {
            state = launch->second;
            blockDim = state->blockDim.load();
        }
    }

    if (!state) {
        // The debug rebuild does not require launch metadata and must run outside the lock.
        IR_LOGW() << "ProExceptionDumpCallback: no launch state for kernel '" << kernelName << "' on device "
                  << deviceId << " stream " << streamId << "; launch meta skipped, debug artifacts kept";
        RunDebugCommand(*dumpConfig, deviceId, runDebugCmd);
        return 0;
    }

    // Supplement the native exception dump rather than replacing it: CANN's
    // default path reads the original binary and locates ALL faulting cores.
    *dumpMode = AdxExceptionDumpMode::ADX_DUMP_MODE_ADDITIONAL;

    // The capacity is based on the number of faulting cores, but these tensors
    // describe one launch and are identical across cores. Dump them only once.
    auto& dumpInfo = exceptionDumpInfo[0];
    dumpInfo = {};
    // Keep native ABI/binary fields empty in this supplemental record. CANN
    // handles them once through its default path, with the real core IDs/types;
    // repeating them here would run a second diagnostic on the fake core 0/0.
    snprintf(dumpInfo.kernelName, MAX_KERNEL_BUF_LEN, "%s", kernelName.c_str());
    snprintf(dumpInfo.kernelDisplayName, MAX_KERNEL_BUF_LEN, "%s", kernelName.c_str());
    const std::string launchMeta = BuildSchemaLaunchMeta(kernelName.c_str(), *dumpConfig->signature, runtimeArgSlots,
                                                         runtimeArgSlotCount, *state, blockDim, dumpInfo);
    *exceptionDumpRealSize = 1U;
    WriteLaunchMetaFile(kernelName.c_str(), deviceId, launchMeta.c_str());

    RunDebugCommand(*dumpConfig, deviceId, runDebugCmd);

    return 0;
}

static int32_t ProExceptionDumpCallback(void* exceptionInfo, AdxExceptionDumpInfo* exceptionDumpInfo,
                                        uint32_t dumpInfoCapacity, uint32_t* dumpInfoCount,
                                        AdxExceptionDumpMode* dumpMode)
{
    if (exceptionDumpInfo == nullptr || dumpInfoCount == nullptr || dumpMode == nullptr) {
        return 1;
    }
    *dumpMode = AdxExceptionDumpMode::ADX_DUMP_MODE_NONE;
    *dumpInfoCount = 0U;
    if (dumpInfoCapacity == 0U) {
        return 0;
    }
    ExceptionLaunchInfo runtimeArgs;
    if (!GetKernelExceptionArgs(exceptionInfo, runtimeArgs)) {
        IR_LOGW() << "ProExceptionDumpCallback: ACL could not resolve exception launch arguments; PyPTO dump skipped";
        return 0;
    }
    if (!ValidateRuntimeArgs(runtimeArgs)) {
        return 0;
    }
    std::vector<uint64_t> runtimeArgStorage(runtimeArgs.argsize / sizeof(uint64_t));
    if (!runtimeArgStorage.empty()) {
        const auto aclMemcpy = GetAclExceptionApi().memcpy;
        // ACL_MEMCPY_DEVICE_TO_HOST is 2; keep this C ABI boundary independent of ACL headers.
        const auto ret = aclMemcpy == nullptr ? -1 :
                                                aclMemcpy(runtimeArgStorage.data(), runtimeArgs.argsize,
                                                          runtimeArgs.argAddr, runtimeArgs.argsize, 2);
        if (ret != 0) {
            IR_LOGW() << "ProExceptionDumpCallback: copy runtime launch arguments failed (ret=" << ret << ")";
            return 0;
        }
    }
    // Device and stream identify which launch faulted; both come from the exception
    // record so they agree with the directory CANN writes the payload into.
    const auto& api = GetAclExceptionApi();
    const uint32_t deviceId = api.getDeviceId != nullptr ? api.getDeviceId(exceptionInfo) : 0xFFFFFFFFU;
    const uint32_t streamRaw = api.getStreamIdFromException != nullptr ? api.getStreamIdFromException(exceptionInfo) :
                                                                         0xFFFFFFFFU;
    if (deviceId == 0xFFFFFFFFU || streamRaw == 0xFFFFFFFFU) {
        IR_LOGW() << "ProExceptionDumpCallback: device/stream id unavailable from exception info; PyPTO dump skipped";
        return 0;
    }
    return ProExceptionDumpCallbackImpl(runtimeArgs, runtimeArgStorage.data(),
                                        static_cast<uint32_t>(runtimeArgStorage.size()), deviceId,
                                        static_cast<int32_t>(streamRaw), exceptionDumpInfo, dumpInfoCount, dumpMode);
}

static bool ResolveDumpStreamId(const char* kernelName, void* stream, int32_t& streamId)
{
    const auto& api = GetAclExceptionApi();
    if (api.getStreamId == nullptr) {
        IR_LOGW() << "ProExceptionDumpCallback: aclrtStreamGetId unavailable; launch states of kernel '" << kernelName
                  << "' collapse onto stream 0";
        return true;
    }
    return api.getStreamId(stream, &streamId) == 0;
}

std::shared_ptr<ExceptionDumpLaunchState> pypto::runtime::PrepareDump(
    const std::shared_ptr<KernelDumpConfig>& dumpConfig, uint32_t deviceId, void* stream, uint32_t blocks,
    std::vector<size_t> bufferSizes)
{
    const auto& name = dumpConfig->signature->name;
    const LaunchStreamKey key{deviceId, reinterpret_cast<uintptr_t>(stream)};
    std::unique_lock<std::mutex> lock(g_dumpSchemasMutex);
    const bool enabled = dumpConfig->dumpEnabled;
    if (!enabled || bufferSizes.size() != dumpConfig->bufferSizeIndices.size()) {
        if (enabled) {
            dumpConfig->dumpEnabled = false;
        }
        g_dumpSchemas.erase(name);
        return nullptr;
    }

    const auto findRequest = [&]() -> std::shared_ptr<ExceptionDumpLaunchState> {
        const auto it = g_dumpSchemas.find(name);
        if (it == g_dumpSchemas.end() || it->second.dumpConfig != dumpConfig) {
            return nullptr;
        }
        const auto& launchStates = it->second.launchStates;
        const auto found = launchStates.find(key);
        if (found == launchStates.end() || found->second->requestedBlocks != blocks ||
            found->second->bufferSizes != bufferSizes) {
            return nullptr;
        }
        return found->second;
    };
    if (auto hit = findRequest()) {
        return hit;
    }

    int32_t streamId = 0;
    if (stream != nullptr) {
        // Another launch may disable this config or install the request while ACL runs outside the lock.
        lock.unlock();
        const bool resolved = ResolveDumpStreamId(name.c_str(), stream, streamId);
        lock.lock();
        if (!dumpConfig->dumpEnabled) {
            return nullptr;
        }
        if (auto hit = findRequest()) {
            return hit;
        }
        if (!resolved) {
            IR_LOGW() << "ProExceptionDumpCallback: failed to resolve stream for '" << name << "'";
            g_dumpSchemas.erase(name);
            return nullptr;
        }
    }
    auto& active = g_dumpSchemas[name];
    if (active.dumpConfig != dumpConfig) {
        active = {dumpConfig, {}, {}};
    }
    // A new handle may reuse a stream ID. Keep the callback lookup unambiguous.
    const auto previous = active.FindByStreamId(deviceId, streamId);
    if (previous != active.launchStates.end() && previous->first != key) {
        active.launchStates.erase(previous);
    }
    auto& record = active.launchStates[key];
    record = std::make_shared<ExceptionDumpLaunchState>(streamId, blocks, std::move(bufferSizes));
    return record;
}

int32_t pypto::runtime::RegisterExceptionDumpCallback()
{
    // Serialize loading and registration, but allow a later bind to retry after failure.
    static std::mutex registrationMutex;
    static bool registered = false;
    std::lock_guard<std::mutex> lock(registrationMutex);
    if (registered) {
        return 0;
    }
    auto regFunc = LoadAdumpRegFunc();
    if (regFunc == nullptr) {
        return -1;
    }
    const int32_t ret = regFunc(ProExceptionDumpCallback);
    registered = ret == 0;
    return ret;
}

#ifdef ENABLE_TESTS
extern "C" int32_t pro_test_make_directories(const char* path)
{
    return MakeDirectories(path == nullptr ? std::string() : std::string(path)) ? 1 : 0;
}

extern "C" int32_t pro_test_exception_dump_callback_nullptr()
{
    return ProExceptionDumpCallback(nullptr, nullptr, 1, nullptr, nullptr);
}

extern "C" int32_t pro_test_exception_dump_callback_without_runtime_info(uint32_t* outRealSize, uint32_t* outMode)
{
    AdxExceptionDumpInfo dumpInfo = {};
    AdxExceptionDumpMode mode = AdxExceptionDumpMode::ADX_DUMP_MODE_OVERWRITE;
    uint32_t realSize = 1U;
    const int32_t ret = ProExceptionDumpCallback(nullptr, &dumpInfo, 1U, &realSize, &mode);
    *outRealSize = realSize;
    *outMode = static_cast<uint32_t>(mode);
    return ret;
}

extern "C" int32_t pro_test_exception_dump_callback_with_runtime_info(
    const char* kernelName, void* argAddr, uint32_t argsSize, void* bin, uint32_t deviceId, uint32_t streamId,
    void** outArgAddr, uint32_t* outArgSize, void** outBin, char* outKernelName, uint32_t kernelNameBufSize,
    uint32_t* outExtraTensorNum, uint32_t* outMode, uint32_t dumpCapacity, uint32_t* outRealSize)
{
    std::vector<AdxExceptionDumpInfo> dumpInfos(dumpCapacity == 0U ? 1U : dumpCapacity);
    auto& dumpInfo = dumpInfos[0];
    AdxExceptionDumpMode dumpMode = AdxExceptionDumpMode::ADX_DUMP_MODE_NONE;
    uint32_t realDumpSize = 0;
    ExceptionLaunchInfo runtimeArgs{kernelName == nullptr ? "" : kernelName, argAddr, argsSize};
    int32_t ret = 0;
    if (dumpCapacity == 0U) {
        ret = ProExceptionDumpCallback(nullptr, dumpInfos.data(), dumpCapacity, &realDumpSize, &dumpMode);
    } else if (ValidateRuntimeArgs(runtimeArgs)) {
        dumpInfo.argAddr = argAddr;
        dumpInfo.argssize = argsSize;
        dumpInfo.bin = bin;
        std::vector<uint64_t> runtimeArgStorage(argsSize / sizeof(uint64_t));
        if (argsSize != 0U) {
            std::memcpy(runtimeArgStorage.data(), argAddr, argsSize);
        }
        ret = ProExceptionDumpCallbackImpl(runtimeArgs, runtimeArgStorage.data(),
                                           static_cast<uint32_t>(runtimeArgStorage.size()), deviceId,
                                           static_cast<int32_t>(streamId), dumpInfos.data(), &realDumpSize, &dumpMode);
    }
    if (outArgAddr != nullptr) {
        *outArgAddr = dumpInfo.argAddr;
    }
    if (outArgSize != nullptr) {
        *outArgSize = dumpInfo.argssize;
    }
    if (outBin != nullptr) {
        *outBin = dumpInfo.bin;
    }
    if (outKernelName != nullptr && kernelNameBufSize > 0) {
        snprintf(outKernelName, kernelNameBufSize, "%s", dumpInfo.kernelName);
    }
    if (outExtraTensorNum != nullptr) {
        *outExtraTensorNum = dumpInfo.extraTensorNum;
    }
    if (outMode != nullptr) {
        *outMode = static_cast<uint32_t>(dumpMode);
    }
    if (outRealSize != nullptr) {
        *outRealSize = realDumpSize;
    }
    return ret;
}
#endif
