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

"""Build the debug compilation command for PyPTO Pro exception dumps.

The C++ SIMD binding builds the dump schema and registers the callback.

On AICORE error, CANN asynchronously invokes the callback which writes
dump files (tensor data + ``_host.o``) to
``ASCEND_WORK_PATH/extra-info/data-dump/<device_id>/``.

The callback also automatically recompiles the JIT caller (``call_kernel.cpp``,
which includes ``kernel.cpp``) with ``-g`` via bisheng — same flags as the JIT
build, so the device code stays bit-identical to what was launched — and places
the resulting ``<kernel_name>_call_kernel.so`` in the dump directory. That one
artifact serves both offline reproduction (ctypes relaunch) and Error-PC
symbolization (fixedPCOffset -> source line). No manual intervention is
needed — the SIMD bridge registers the command and Tensor/scalar ABI schema
before launch and re-registers them if another compiled variant with
the same kernel name becomes active. Pointer-like allocation sizes and block
dim are only refreshed when their values change.
"""

from __future__ import annotations

import glob
import logging
import os
import shlex
import shutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pypto_pro.runtime.jit import CompiledKernel


def _build_debug_compile_cmd(compiled: "CompiledKernel") -> str | None:
    """Pre-construct the shell command for the C++ callback to execute.

    Returns a shell command string that:
      1. mkdir -p the dump directory
      2. recompiles call_kernel.cpp (which includes kernel.cpp) with -g and the
         exact same flags the JIT used, linking it into
         <dump_dir>/<kernel_name>_call_kernel.so

    The -g build carries DWARF for the device code while leaving the device
    .text bit-identical to the launched binary (verified: -g and linking never
    rewrite the embedded kernel image), so this single artifact serves BOTH
    offline reproduction (ctypes.CDLL + call_kernel relaunch) and Error-PC
    symbolization (fixedPCOffset -> source line via the embedded line table).

    None disables dump when setup fails. An empty command keeps metadata
    and tensor dumps enabled without recompiling the kernel.
    """
    kernel_name = compiled.kernel_name
    try:
        build_dir = compiled.build_dir
        if not build_dir or not os.path.isdir(build_dir):
            logging.warning("Cannot build exception-dump debug command for %s: invalid build directory %r",
                            kernel_name, build_dir)
            return None

        caller_cpp = os.path.join(build_dir, "call_kernel.cpp")
        if not os.path.isfile(caller_cpp):
            return ""

        # The output directory is only known when a fault reports its device, so the
        # command carries a placeholder that the callback replaces with
        # <work>/extra-info/data-dump/<deviceId>/ before running it.
        dump_dir = "__PYPTO_DUMP_DIR__"
        so_path = os.path.join(dump_dir, f"{kernel_name}_call_kernel.so")

        ascend_home = os.environ.get("ASCEND_HOME_PATH", "")
        if not ascend_home:
            return ""

        toolkit_home = os.environ.get("ASCEND_TOOLKIT_HOME", ascend_home)

        bisheng = shutil.which("bisheng")
        if bisheng is None:
            return ""

        from pypto_pro.runtime.compile_config import get_jit_compile_config
        from pypto_pro.runtime.jit import get_current_arch

        arch = get_current_arch()

        cfg = get_jit_compile_config()

        target = compiled.target
        if target is None:
            return ""

        # Mirror the JIT's own shared-library invocation (see jit._compile_shared_library):
        # the same arch/fatobj/print-debug flags and include roots all come from one builder,
        # and the same llvm args / link args are used; only -g and the output location differ.
        cmd_parts = [
            shlex.quote(bisheng),
            *[shlex.quote(f) for f in cfg.build_bisheng_flags(
                toolkit_home=toolkit_home,
                arch=arch,
                target=target,
                enable_print_debug=compiled.needs_print_debug,
                sk_cap=compiled.sk_cap,
            )],
            *[shlex.quote(f) for f in cfg.build_llvm_args(arch)],
        ]
        cmd_parts.append("-g")
        cmd_parts.append(shlex.quote(caller_cpp))
        cmd_parts.extend(shlex.quote(f) for f in cfg.runtime_link_args())
        cmd_parts.extend(["-o", shlex.quote(so_path)])

        cmd = f"mkdir -p {shlex.quote(dump_dir)} && {' '.join(cmd_parts)}"  # dir is the placeholder

        # Copy the kernel sources next to the .so so the dump directory is fully
        # self-contained: the repro tool and the user never need the (ephemeral)
        # build directory to read the source lines the Error PC resolves to.
        # *.h matters as much as *.cpp here: kernels with a tiling struct include
        # <Tiling>_tiling.h from kernel.cpp, so without it the -g rebuild cannot
        # be replayed from the dump directory alone.
        src_artifacts = sorted(
            glob.glob(os.path.join(build_dir, "*.cpp"))
            + glob.glob(os.path.join(build_dir, "*.h"))
        )
        if src_artifacts:
            cmd += " && cp " + " ".join(shlex.quote(f) for f in src_artifacts) + f" {shlex.quote(dump_dir)}/"

        # Preserve the original JIT-launched library (call_kernel_<digest>.so) as
        # well: the -g rebuild is verified bit-identical in .text, but keeping the
        # exact launched bytes allows audit/compare and a highest-fidelity repro
        # path that does not depend on that verification.
        jit_lib_path = compiled.lib_path
        if jit_lib_path and os.path.isfile(jit_lib_path):
            cmd += f" && cp {shlex.quote(jit_lib_path)} {shlex.quote(dump_dir)}/"

        return cmd
    except Exception:
        logging.exception("Failed to prepare debug compile command for %s", kernel_name)
        return None
