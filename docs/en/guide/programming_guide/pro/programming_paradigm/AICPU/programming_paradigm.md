# AI CPU Kernel Programming Overview

<!-- md-trans-meta sourceCommit=315754867d9a6731dd5a021a90d7b4f687db500b translatedAt=2026-12-08T01:34:16.400Z pushedAt=2026-12-21T07:04:50.515Z nl=2 -->

## Overview

An AI CPU Kernel computes scheduling information at runtime, such as the tiling core partitioning strategy, task partitioning, and runtime value dependencies. PyPTO Pro declares an AI CPU Kernel through the `mode` parameter of `pypto_pro.language.jit`:

```python
import pypto_pro.language as pl


@pl.jit(mode="aicpu_kernel")
def metadata_kernel(
    seq_lens: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64, pl.Input],
    metadata: pl.Tensor[[pl.DYNAMIC], pl.DT_UINT32, pl.Output],
    num_heads: pl.DT_INT32,
):
    ...
```

Typical scenarios for AI CPU kernels include:

- Tiling core partitioning and offset computation: for example, multi-core task partitioning tables and scheduling table generation for attention operators.
- Dynamic shape preprocessing: reading shape data from the device and outputting index and control flow information that subsequent AI Core kernels depend on.

## Data Access

An AI CPU kernel performs computation by directly reading from and writing to device GM memory. The input and output tensors must reside on device GM.

## Relationship with SuperKernel

SuperKernel is a binary fusion technology on the AI Core side. An AI CPU Kernel does not generate a `__sk__` entry and does not participate in fusion. In the graph, it serves as an independent AI CPU task that is connected with AI Core tasks (including SuperKernel containers) in stream dependency order. For details, see [SuperKernel](../../development/advanced_programming/superkernel.md#relationship-between-ai-cpu-kernel-and-superkernel).

## Related Documents

- [Kernel Function Creation](../../aicpu_development/kernel_function.md): declaration, parameters, decorator options, and launch methods of AI CPU kernels.
- [Tensor Creation and Operations](../../aicpu_development/tensor_creation_and_operations.md): description of tensor declaration and scalar read/write APIs such as **numel**/**getval**/**setval**.
