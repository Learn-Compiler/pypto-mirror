# pypto_pro.language.mark_stamp

<!-- md-trans-meta sourceCommit=b7fbb4c6e28eca54feeab3d9374a595b2bc0a78d translatedAt=2026-12-08T01:55:07.313Z pushedAt=2026-12-21T06:38:38.248Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->

## Function Description

Inserts a performance logging point with an integer ID on the specified pipeline for msprof collection. Kernels that do not call this API do not generate logging instructions. During actual collection, `msprof --instr-profiling=on` is required to enable instruction-level collection.
All Blocks that execute to the call position are logged, without implicitly restricting the Block or sub-core index.
If only part of the Blocks need to be observed, a condition can be written explicitly using [pypto_pro.language.get_block_idx()](../../SIMD-API/system_variables/get_block_idx.md).

## Prototype

```python
pypto_pro.language.mark_stamp(pipe: PipeType, id: int) -> None
```

## Parameters

| Parameter | Input/Output | Description |
| ---- | --------- | ---- |
| pipe | Input | Compile-time constant whose value is a [pypto_pro.language.PipeType](../../SIMD-API/basic_data_structures/PipeType.md) enumeration. Cube supports S, MTE2, MTE1, M, FIX, and MTE3; Vector supports S, MTE2, V, and MTE3; ALL is not supported. |
| id | Input | Logging ID, used to distinguish different logging positions in msprof collection records. It must be a compile-time integer in the range [0, 4095] and does not accept a boolean value. |

## Constraints

- Only compilation target 3510 is supported. Calls are supported in SIMD Cube or Vector code, but not in **@pypto_pro.language.vector_function**, and SIMT Kernels are not supported.
- **pipe** and **id** must be determined at compile time. Runtime parameters or loop variables are not accepted as IDs, and floating-point numbers, strings, and boolean values are not accepted either.
  Parameter types, the ID range, the matching between the pipeline and the Kernel, and function scope restrictions are all validated before device code is generated.
- Within the same execution unit (Cube or Vector), each logging point (including each expanded call of an inline function or pipeline orchestration segment) must use a different ID. Repeated execution of the same logging point in a loop body at runtime is not restricted. Cube and Vector can use the same ID.
- msprof collection records distinguish logging points by integer ID. This API does not accept names and does not generate a source mapping file.
- Logging only marks a checkpoint on the pipeline and does not guarantee the start/completion timestamps of the observed operation. It is recommended to place logging points sparsely near existing program synchronization points, and not to insert additional synchronization solely for aligning logging points.
- Logging may introduce synchronous side effects. CANN can insert a synchronous barrier for the corresponding pipeline before logging points on MTE1, MTE2, and MTE3 on the Cube side and MTE2 and MTE3 on the Vector side, waiting for the previous operations on that pipeline to complete. The actual synchronous behavior is subject to the CANN version in use.
  Such synchronization affects the wait time and pipeline overlap of the observed program, and the logging overhead is not limited to the delay at the end of the Kernel.
- When logging points are too dense, some logging points may be dropped or merged by the collector.
- To drain the logging points at the end, a Kernel that includes logging points executes a loop task before each Block returns (which increases the Kernel execution time), even if runtime conditions cause some Blocks to skip the logging points.
  The total Kernel time includes this overhead. When comparing the performance of the actual operator, use the version without logging points.

## Return Value

None

## Examples

The following snippet is placed in a **@pypto_pro.language.jit** function, with the definitions of Tile and Tensor omitted:

```python
import pypto_pro.language as pl

with pl.section_vector():
    pl.mark_stamp(pl.PipeType.MTE2, 0)  # Before input transfer.
    pl.load(a, x, [0, 0])
    pl.mark_stamp(pl.PipeType.MTE2, 1)  # After input transfer.
```

If only the core whose global AIV logical index is 1 needs to be logged, it can be filtered explicitly in the **@pypto_pro.language.jit** function:

```python
import pypto_pro.language as pl
with pl.section_vector():
    if pl.get_block_idx() == 1:
        pl.mark_stamp(pl.PipeType.S, 2)
```

Other Blocks still execute the computation outside the condition normally.
