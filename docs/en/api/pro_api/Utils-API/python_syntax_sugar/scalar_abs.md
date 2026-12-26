# pypto_pro.language.scalar_abs

<!-- md-trans-meta sourceCommit=f9739cdfe450ea07e7b5499d7c358bb54c5ed7c6 translatedAt=2026-12-08T01:58:38.756Z pushedAt=2026-12-21T06:38:38.253Z nl=2 -->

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

In kernel code, the Python built-in abs(x) can be used directly. During compilation, it is automatically converted to **pypto_pro.language.scalar_abs(x)**, which calculates the absolute value |x| of a single scalar.

## Prototype

```python
pypto_pro.language.scalar_abs(
    x: Union[int, float],
    /,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| x | Input | Source operand (Python int, Python float, or an integer or floating-point scalar expression in the Kernel). Supports DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_FP16, DT_BF16, and DT_FP32. A DT_BOOL operand participates in the calculation as DT_INT64. |

## Return Value

Returns the absolute value |x| of x, as a scalar value expression (of the same type as the operand). When x is DT_BOOL, a DT_INT64 scalar is returned.

## Constraints

- **Applicable scope**: This API is used only for calculating the absolute value of a scalar, and is commonly used for loop boundaries and index calculation. For element-wise absolute value on a Tile, use [pypto_pro.language.abs](../../SIMD-API/tile_computation/elementwise/abs.md).

## Examples

```python
import pypto_pro.language as pl

@pl.jit()
def example_kernel(...):
    count = abs(start - end)
    bound = pl.scalar_abs(total - i)

    for _ in pl.range(bound):
        ...
```
