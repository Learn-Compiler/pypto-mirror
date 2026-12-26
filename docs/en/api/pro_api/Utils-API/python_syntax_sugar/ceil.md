# pypto_pro.language.ceil

<!-- md-trans-meta sourceCommit=f9739cdfe450ea07e7b5499d7c358bb54c5ed7c6 translatedAt=2026-12-08T01:54:56.233Z pushedAt=2026-12-21T06:38:38.248Z nl=2 -->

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

Computes the ceiling of a single scalar, that is, `res = ceil(x)`, where the result is the smallest integer not less than x. The integer operand remains unchanged, and the floating-point operand (DT_FP16/DT_BF16/DT_FP32) is rounded up.

## Prototype

```python
pypto_pro.language.ceil(
    x: Union[int, float],
    /,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| x | Input | Source operand (Python int, Python float, or an integer or floating-point scalar expression in the Kernel). Supports DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64, DT_FP16, DT_BF16, and DT_FP32. A DT_BOOL operand participates in the calculation as DT_INT64 (the rounding result is the operand itself), and an unsigned integer operand remains unchanged. |

## Return Value

Returns `ceil(x)`, which is a scalar value expression: an integer operand returns its original value, and a floating-point operand returns the rounding result (of the same type as the operand). When x is DT_BOOL, a DT_INT64 scalar is returned.

## Constraints

- **Applicable scope**: This API is used only for scalar rounding up, commonly for loop boundaries and index calculation. For element-wise rounding up on a Tile, use [pypto.ceil](../../../tensor_api/operation/pypto-ceil.md).

## Examples

```python
import pypto_pro.language as pl

@pl.jit()
def example_kernel(...):
    # x is a floating-point scalar expression in the Kernel, and the result is a floating-point scalar of the same type.
    rounded = pl.ceil(x)

    # Use integer rounding-up division for loop boundaries; do not use a floating-point result.
    n_blocks = pl.ceildiv(total, block_size)
    for i in pl.range(n_blocks):
        ...
```
