# pypto_pro.language.floor

<!-- md-trans-meta sourceCommit=f9739cdfe450ea07e7b5499d7c358bb54c5ed7c6 translatedAt=2026-12-08T01:56:23.408Z pushedAt=2026-12-21T06:38:38.250Z nl=2 -->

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

Computes the round-down of a single scalar, that is, `res = floor(x)`, where the result is the largest integer not greater than x. The integer operand remains unchanged, and the floating-point operand (DT_FP16/DT_BF16/DT_FP32) is rounded down.

## Prototype

```python
pypto_pro.language.floor(
    x: Union[int, float],
    /,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| x | Input | Source operand (Python int, Python float, or an integer or floating-point scalar expression in the Kernel). Supports DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64, DT_FP16, DT_BF16, and DT_FP32. A DT_BOOL operand participates in the calculation as DT_INT64 (the rounding result is itself), and an unsigned integer operand remains unchanged. |

## Return Value

Returns `floor(x)`, which is a scalar value expression: an integer operand returns its original value, and a floating-point operand returns the round-down result (of the same type as the operand). When x is DT_BOOL, a DT_INT64 scalar is returned.

## Constraints

- **Applicable scope**: This API is used only for scalar round-down, commonly for loop boundaries and index calculation. For element-wise round-down on a Tile, please use [pypto.floor](../../../tensor_api/operation/pypto-floor.md).
- **Loop boundary**: When the result type is floating-point, it cannot be used as a loop boundary. For an integer quotient, please use the integer division operator //.

## Examples

```python
import pypto_pro.language as pl

@pl.jit()
def example_kernel(...):
    # x is a floating-point scalar expression in the Kernel, and the result is a floating-point scalar of the same type.
    floored = pl.floor(x)

    # Use integer division for the loop boundary; a floating-point result cannot be used.
    n_chunks = total // chunk_size
    for i in pl.range(n_chunks):
        ...
```
