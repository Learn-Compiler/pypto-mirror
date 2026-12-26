# pypto_pro.language.max

<!-- md-trans-meta sourceCommit=f9739cdfe450ea07e7b5499d7c358bb54c5ed7c6 translatedAt=2026-12-08T01:57:37.611Z pushedAt=2026-12-21T06:38:38.251Z nl=2 -->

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

In Kernel code, the Python built-in max(lhs, rhs) can be used directly. It is automatically converted to pypto_pro.language.max(lhs, rhs) at compile time to obtain the larger of two scalars.

## Prototype

```python
pypto_pro.language.max(
    lhs: Union[int, float],
    rhs: Union[int, float],
    /,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Left operand (Python int, Python float, or an integer or floating-point scalar expression in the Kernel). |
| rhs | Input | Right operand (Python int, Python float, or an integer or floating-point scalar expression in the Kernel). Within the same numeric category (integer/floating-point), the operand with the larger bit width is promoted; when the bit widths are equal, the type of lhs is used. When an integer and a floating-point operand are mixed, both operands are converted to DT_FP32 before comparison. |

## Constraints

- **Applicable scope**: This API is used only to obtain the maximum value of scalars, and is commonly used for loop bounds and index computation. For element-wise maximum on a Tile, use [pypto_pro.language.maximum](../../SIMD-API/tile_computation/elementwise/maximum.md).

## Return Value

Returns the larger scalar value of lhs and rhs.

## Examples

```python
import pypto_pro.language as pl

@pl.jit()
def example_kernel(...):
    bottom_k = max(1, trunk_len - topk + 1)
    end = pl.max(start, min_end)

    offset = max(i - window, 0)
    c = max(a, b)
```
