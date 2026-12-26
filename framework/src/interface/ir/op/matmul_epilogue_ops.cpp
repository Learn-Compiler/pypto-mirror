/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <utility>

#include "ir/op_registry.h"
#include "ir/op/op_common.h"
#include "ir/type_inference.h"

namespace pypto {
namespace ir {
namespace {
using npu::tile_fwk::kCubeEpilogueArchs;

// Each target needs its own static entries from REGISTER_OP_WITH_ARCH.
template <npu::tile_fwk::NPUArch Arch>
void RegisterMatmulEpilogueOps()
{
    // block.matmul: (out, lhs, rhs[, bias][, quant_pre]) -> NoneType
    REGISTER_OP_WITH_ARCH("block.matmul", Arch)
        .set_op_category("BlockOp")
        .set_description("Block explicit-output matrix multiplication with optional bias and pre-quantization")
        .add_argument("out", "Pre-allocated output tile [M,N] (TileType)")
        .add_argument("lhs", "Left matrix tile [M,K] (TileType)")
        .add_argument("rhs", "Right matrix tile [K,N] (TileType)")
        .add_argument("bias", "Optional bias tile [1,N] in Bias (TileType)")
        .add_argument("quant_pre", "Optional pre-quant tile [1,N] in Scaling (TileType)")
        .set_attr<int>("phase")
        .f_deduce_type(
            [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
                PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() >= 3 && args.size() <= 5)
                    << "The operator block.matmul requires 3 to 5 arguments (out, lhs, rhs[, bias][, quant_pre])";
                ValidateMatmulPhase(kwargs, "block.matmul");
                CheckTileArg(args, 0, "block.matmul", {MemorySpace::Mat});
                CheckTileArg(args, 1, "block.matmul", {MemorySpace::Mat});
                CheckTileArg(args, 2, "block.matmul", {MemorySpace::Right});
                if (args.size() == 4) {
                    CheckTileArg(args, 3, "block.matmul", {MemorySpace::Bias, MemorySpace::Scaling});
                } else if (args.size() == 5) {
                    CheckTileArg(args, 3, "block.matmul", {MemorySpace::Bias});
                    CheckTileArg(args, 4, "block.matmul", {MemorySpace::Scaling});
                }
                return DeduceBlockOutType(args, kwargs, "block.matmul", args.size());
            });

    // block.matmul_acc: (out, acc, lhs, rhs[, quant_pre]) -> NoneType
    REGISTER_OP_WITH_ARCH("block.matmul_acc", Arch)
        .set_op_category("BlockOp")
        .set_description("Block matmul accumulation: out = acc + lhs @ rhs")
        .add_argument("out", "Initialized input/output accumulator tile [M,N] (TileType)")
        .add_argument("acc", "Same tile as out, or an INT32 partial sum for final conversion (TileType)")
        .add_argument("lhs", "Left matrix tile [M,K] (TileType)")
        .add_argument("rhs", "Right matrix tile [K,N] (TileType)")
        .add_argument("quant_pre", "Optional pre-quant tile [1,N] in Scaling (TileType)")
        .set_attr<int>("phase")
        .f_deduce_type(
            [](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
                PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x4 || args.size() == 0x5)
                    << "The operator block.matmul_acc requires 4 or 5 arguments (out, acc, lhs, rhs[, quant_pre])";
                ValidateMatmulPhase(kwargs, "block.matmul_acc");
                CheckTileArg(args, 0, "block.matmul_acc", {MemorySpace::Mat});
                CheckTileArg(args, 1, "block.matmul_acc", {MemorySpace::Mat});
                CheckTileArg(args, 2, "block.matmul_acc", {MemorySpace::Mat});
                CheckTileArg(args, 3, "block.matmul_acc", {MemorySpace::Right});
                if (args.size() == 0x5) {
                    CheckTileArg(args, 4, "block.matmul_acc", {MemorySpace::Scaling});
                }
                return DeduceBlockOutType(args, kwargs, "block.matmul_acc", args.size());
            });
}

template <size_t... I>
bool RegisterMatmulEpilogueTargets(std::index_sequence<I...>)
{
    (RegisterMatmulEpilogueOps<kCubeEpilogueArchs[I]>(), ...);
    return true;
}

[[maybe_unused]] const bool kRegistered = RegisterMatmulEpilogueTargets(
    std::make_index_sequence<kCubeEpilogueArchs.size()>{});
} // namespace
} // namespace ir
} // namespace pypto
