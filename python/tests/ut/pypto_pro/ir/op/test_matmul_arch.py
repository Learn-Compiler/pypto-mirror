#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check target selection at the IR binding, before frontend checks or CCE lowering."""

from itertools import count

import pytest

from pypto.pypto_impl import ir

_MEMREF_IDS = count()


def _tile(name, space):
    span = ir.Span.unknown()
    dims = [ir.ConstInt(64, ir.DataType.INT64, span) for _ in range(2)]
    memref = ir.MemRef(space, ir.ConstInt(0, ir.DataType.INT64, span), 8192, next(_MEMREF_IDS))
    return ir.Var(name, ir.TileType(dims, ir.DataType.FP16, memref, None), span)


@pytest.mark.parametrize("op", ["block.matmul", "block.matmul_acc"])
def test_matmul_uses_current_target_on_each_call(monkeypatch, op):
    """Both create_op_call overloads must follow target switches in the same process."""
    span = ir.Span.unknown()
    space = ir.MemorySpace
    rhs = _tile("rhs", space.Right)

    def operands(dst_space, lhs_space):
        dst = _tile("dst", dst_space)
        args = [dst, dst] if op == "block.matmul_acc" else [dst]
        return [*args, _tile("lhs", lhs_space), rhs]

    standard = operands(space.Acc, space.Left)
    unified = operands(space.Mat, space.Mat)
    for arch in ("3510", "5101", "9201", "5101", "3510"):
        monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
        valid, invalid = (unified, standard) if arch == "5101" else (standard, unified)
        assert ir.is_op_registered(op)
        assert ir.get_op(op).name == op
        assert ir.create_op_call(op, valid, span).name == op
        assert ir.create_op_call(op, valid, {"phase": ir.AccPhase.Final}, span).name == op
        with pytest.raises(RuntimeError, match="requires argument 0"):
            ir.create_op_call(op, invalid, span)
        with pytest.raises(RuntimeError, match="requires argument 0"):
            ir.create_op_call(op, invalid, {"phase": ir.AccPhase.Final}, span)


@pytest.mark.parametrize("arch", ["3510", "9201"])
@pytest.mark.parametrize("op", ["block.matmul", "block.matmul_acc"])
def test_default_matmul_rejects_mat_lhs(monkeypatch, arch, op):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    space = ir.MemorySpace
    dst = _tile("dst", space.Acc)
    args = [dst, dst] if op == "block.matmul_acc" else [dst]
    with pytest.raises(RuntimeError, match="Left tile, but got Mat"):
        ir.create_op_call(op, [*args, _tile("lhs", space.Mat), _tile("rhs", space.Right)], ir.Span.unknown())


def test_matmul_default_target_accepts_acc_and_left(monkeypatch):
    monkeypatch.delenv("PYPTOPRO_JIT_ARCH", raising=False)
    space = ir.MemorySpace
    args = [_tile("dst", space.Acc), _tile("lhs", space.Left), _tile("rhs", space.Right)]
    call = ir.create_op_call("block.matmul", args, ir.Span.unknown())
    assert isinstance(call.type, ir.NoneType)
