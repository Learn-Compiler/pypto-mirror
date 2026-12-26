# Kernel Function Creation

<!-- md-trans-meta sourceCommit=b0d1574f26eb610317ac25862c15c38f7e2d1e6e translatedAt=2026-12-08T01:11:13.363Z pushedAt=2026-12-21T06:39:04.342Z nl=2 -->

An AI CPU Kernel is declared through `@pypto_pro.language.jit(mode="aicpu_kernel")`. Input and output Tensor parameters and runtime Scalar parameters are defined in the function signature, and the function body uses scalar interfaces to describe serial logic. The function body does not support any context manager used with the `with` statement: not only are execution domains such as [pypto_pro.language.section_vector](../../../../api/pro_api/SIMD-API/controlflow/section_vector.md) and [pypto_pro.language.section_cube](../../../../api/pro_api/SIMD-API/controlflow/section_cube.md) unavailable, but other expressions in the form of `with pypto_pro.language.XXX()` also report an error during the parsing phase. For the programming model and execution characteristics, see [AI CPU Programming Overview](../programming_paradigm/AICPU/programming_paradigm.md).

## Parameters

| Parameter Type | Support Status |
| --- | --- |
| Tensor parameter | Supported. Declared with pypto_pro.language.Tensor. The dimension supports pypto_pro.language.DYNAMIC. The input/output annotations (pypto_pro.language.Input and pypto_pro.language.Output) are the same as those of the AI Core Kernel. DT_BF16 and DT_FP16 are not supported (only DT_FP32 is supported for floating-point types): when the dtype of a Tensor parameter is DT_BF16 or DT_FP16, the frontend throws NotSupported during the parsing phase and locates the parameter declaration, and compilation will not proceed. |
| Scalar parameter | Supported. Declared with a data type annotation (such as pypto_pro.language.DT_INT32 and pypto_pro.language.DT_INT64), and passed by value at runtime. DT_BF16 and DT_FP16 scalar formal parameters are not supported (only DT_FP32 is supported for floating-point types): the frontend throws NotSupported during the parsing phase and locates the parameter declaration. Declare a floating-point scalar as DT_FP32, or carry the value in a one-element Tensor. |
| Ptr parameter | Supported. In offline mode, it is passed as a data pointer in the same way as a Tensor parameter. When None is passed at runtime, it is treated as a null pointer. DT_BF16 and DT_FP16 are not supported. |
| TILING parameter | Not supported. Both JIT fast-launch and offline modes reject it during parameter validation. |
| TilingData, TilingKey, and datatype specialization | Not supported. The decorator rejects the tiling_key and datatype options. |

For the tensor declaration syntax and read/write operations in the function body, see [Tensor Creation and Operations](tensor_creation_and_operations.md).

## Decorator Options

| Option | Support Status | Description |
| --- | --- | --- |
| arch, name, compile_timeout, max_threads | Supported | arch and name follow standard code generation and symbol naming. compile_timeout constrains cross-compilation. max_threads is harmless metadata. |
| pipeline, tiling_key, datatype, sanitizer | Not supported | These are Tile/SIMT-specific mechanisms. NotSupported is thrown during decoration. |
| sk_cap, schedmode | Not supported | SuperKernel and scheduling modes are AI Core mechanisms. NotSupported is thrown during decoration. |
| auto_mutex | Forcibly disabled | The AI CPU kernel uses single-task serial execution and does not have a device-side mutex locking mechanism. |

## Status Return and Error Reporting

An AI CPU kernel reports its status through the return value: a bare `return` in the function body indicates success (**KERNEL_STATUS_OK**), and `return 1` indicates an invalid parameter (**KERNEL_STATUS_PARAM_INVALID**). A non-zero status marks the task as failed by the AI CPU runtime, and the error is reported only when the host synchronizes.

```python
import pypto_pro.language as pl


@pl.jit(mode="aicpu_kernel")
def plan_kernel(
    seq_lens: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64, pl.Input],
    plan: pl.Tensor[[pl.DYNAMIC], pl.DT_UINT32, pl.Output],
    max_blocks: pl.DT_INT32,
):
    n = pl.numel(seq_lens)
    if n <= 0 or max_blocks <= 0:
        return 1  # KERNEL_STATUS_PARAM_INVALID
    for i in pl.range(0, n):
        pl.setval(plan, i, pl.getval(seq_lens, i) * 2)
    return  # KERNEL_STATUS_OK
```

A failed task contaminates the device context of the initiating process: subsequent device operations in the same process may keep reporting errors. When validating a failure path, it is recommended to run it in a separately started subprocess. After the subprocess exits, the device context is destroyed and will not affect the main test process. See [AI CPU Kernel Task Failure: Error Reported During Stream Synchronization](../../../appendix/faq/aicpu-stream-task-failed.md).

## Start Mode

The AI CPU kernel uses single-task serial execution and does not have start configurations such as **block_dim**. Only a stream is accepted in the square brackets:

```python
import torch
import torch_npu


seq_lens = torch.tensor([8, 16, 32], dtype=torch.int64, device="npu")
plan = torch.zeros(3, dtype=torch.int32, device="npu")

metadata_kernel(seq_lens, plan, 8)          # Current stream
metadata_kernel[stream](seq_lens, plan, 8)  # Explicit stream
torch.npu.synchronize()
```

The `kernel[stream, block_dim]` form is rejected: AI CPU delivery is fixed to a single task, and **block_dim** is silently discarded after validation, so the frontend reports an error directly.

## Compilation and Execution

The AI CPU kernel reuses the shared CCE code generation output to produce the function body (without device entry qualifiers such as `__global__`), which is then wrapped by AI CPU-specific wrapper code into a unified parameter structure entry. After BiSheng cross-compilation, it is embedded into the `.aicpu_binary` section. Two usage modes are supported:

- JIT fast-launch mode: the kernel is automatically compiled into a dynamic library on the first call, and subsequent calls directly reuse it. During delivery, the automatically generated `<op>Run` wrapper function is responsible for passing parameters. This mode is suitable for development and debugging. See [JIT Compilation](../development/compilation_and_execution/JIT_compilation.md).
- Offline CpuKernel mode: generates `REGISTER_CPU_KERNEL` adaptation code and opInfo json (operator registration information) that are the same as those of a hand-written AI CPU operator, packages them into a custom operator package, and does not depend on JIT at runtime. See [Offline Binary Compilation](../development/compilation_and_execution/offline_binary_compilation.md#aicpu-kernel-offline-compilation).
