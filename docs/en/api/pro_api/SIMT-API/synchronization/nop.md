# pypto_pro.language.simt.nop

<!-- md-trans-meta sourceCommit=827a253162ca51b13bb43b3b4d1211acf1c023c8 translatedAt=2026-12-08T01:51:32.349Z pushedAt=2026-12-21T06:38:38.240Z nl=2 -->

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

SIMT delay instruction that inserts approximately `n` periods of no-operation (NOP) into each SIMT thread.

This API accepts a period budget `n`. The actual delay is rounded up to the NOP granularity of the target implementation and may be slightly greater than `n`.

NOP is used to control execution timing, reduce the access pressure of spin-wait, and help avoid potential deadlocks when multiple SIMT threads, or SIMT threads and other cores, concurrently read and write the same address. NOP is not a synchronization or memory order primitive: it does not provide memory visibility or access order guarantee, and cannot replace [syncthreads](syncthreads.md) or [threadfence](threadfence.md).

## Prototype

```python
pypto_pro.language.simt.nop(
    n: int,
) -> None
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| n | Input | Number of delay periods. A non-negative integer constant at compile time, with a value range of 0 ≤ n ≤ INT32_MAX (2147483647). |

## Constraints

- `n` must be a compile time constant (an integer literal or an expression that can be constant-folded). A runtime scalar is not supported. A negative value or a value exceeding INT32_MAX causes an error at the parsing stage.
- This API can be called only in a SIMT kernel, SIMT vector function, or SIMT helper. The equivalent API in a SIMD kernel is [pypto_pro.language.system.nop](../../SIMD-API/synchronization/nop.md).
- This API must be called as a standalone statement. Using its result in an expression is not supported.
- A fixed delay may not be optimal for either short waits or long waits. Adjust `n` as needed.
- NOP only delays and does not provide synchronization or memory order guarantee.

## Return Value

None

## Examples

When polling the flag bit in GM, insert NOP into the loop body to reduce the repeated access frequency:

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=32)
def wait_for_flag(
    flag: pl.Tensor[[1, 1], pl.DT_INT32],
    expected: pl.DT_INT32,
):
    # atomic_add(..., 0) reads the old value without modifying the flag bit.
    while pl.simt.atomic_add(flag, [0, 0], 0) != expected:
        pl.simt.nop(16)


@pl.jit
def simt_nop_polling_kernel(
    flag: pl.Tensor[[1, 1], pl.DT_INT32],
    expected: pl.DT_INT32,
):
    with pl.section_vector():
        wait_for_flag[32](flag, expected)
```

For more usage, see [Scalar Atomic Operation Overview](../../SIMD-API/atomic/atomic_overview.md).
