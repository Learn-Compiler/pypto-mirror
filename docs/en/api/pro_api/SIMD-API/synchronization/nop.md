# pypto_pro.language.system.nop

<!-- md-trans-meta sourceCommit=827a253162ca51b13bb43b3b4d1211acf1c023c8 translatedAt=2026-12-08T01:31:59.995Z pushedAt=2026-12-21T06:38:38.157Z nl=2 -->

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

Delay instruction that inserts approximately `n` periods of no-operation (NOP) into the current instruction stream.

NOP is used to control instruction execution timing, reduce access pressure in polling loops, and help avoid potential deadlocks when multiple cores concurrently read and write the same address. NOP is not a synchronization or memory ordering primitive: it does not provide memory visibility or access ordering guarantees, and it cannot replace synchronous APIs such as [dsb](dsb.md), bar_*, or set_cross_core/wait_cross_core.

## Prototype

```python
pypto_pro.language.system.nop(
    n: int,
) -> None
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| n | Input | Number of delay periods. A non-negative integer constant at compile time, with a value range of 0 ≤ n ≤ INT32_MAX (2147483647). |

## Constraints

- `n` must be a compile-time constant (an integer literal or an expression that can be constant-folded). Runtime scalars are not supported. A negative value or a value exceeding INT32_MAX causes an error at the parsing stage.
- It can be called only in a SIMD kernel (`with pl.section_vector():` or `with pl.section_cube():`), and both AIC and AIV can execute it. In SIMT functions, use [pypto_pro.language.simt.nop](../../SIMT-API/synchronization/nop.md).
- It must be called as a standalone statement. Using its result in an expression is not supported.
- NOP only delays and does not provide synchronization or memory ordering guarantees. When waiting for other cores or an asynchronous pipe, use the corresponding synchronous API.

## Return Value

None

## Examples

When polling a flag in GM, insert NOP in the loop body to reduce the repeated access frequency:

```python
import pypto_pro.language as pl


@pl.jit
def nop_polling_kernel(
    flag: pl.Tensor[[1], pl.DT_INT32],
    expected: pl.DT_INT32,
):
    with pl.section_vector():
        while pl.atomic_load(flag, 0) != expected:
            pl.system.nop(16)
```

For more usage, see [Scalar Atomic Operation Overview](../atomic/atomic_overview.md).
