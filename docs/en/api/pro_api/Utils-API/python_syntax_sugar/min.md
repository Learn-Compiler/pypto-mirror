# pypto_pro.language.min

<!-- md-trans-meta sourceCommit=f9739cdfe450ea07e7b5499d7c358bb54c5ed7c6 translatedAt=2026-12-08T01:58:29.627Z pushedAt=2026-12-21T06:38:38.252Z nl=2 -->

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

In kernel code, the Python built-in min(lhs, rhs) can be used directly. It is automatically converted to pypto_pro.language.min(lhs, rhs) at compile time to obtain the smaller of two scalars.

## Prototype

```python
pypto_pro.language.min(
    lhs: Union[int, float],
    rhs: Union[int, float],
    /,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Left operand (a Python int, Python float, or an integer or floating-point scalar expression in the kernel). |
| rhs | Input | Right operand (a Python int, Python float, or an integer or floating-point scalar expression in the kernel). Within the same numeric category (integer/floating-point), the operand with the larger bit width is promoted; when the bit widths are equal, the type of lhs is used. When an integer and a floating-point operand are mixed, both operands are converted to DT_FP32 before comparison. |

## Constraints

- **Applicable scope**: This API is used only for obtaining the minimum of scalars, and is commonly used for loop bounds and index computation. For element-wise minimum over a Tile, use **pypto_pro.language.minimum**.

## Return Value

Returns the smaller scalar value of lhs and rhs.

## Examples

```python
import pypto_pro.language as pl

@pl.jit()
def example_kernel(...):
    m_size = min(m_dim - i, 64)
    n_size = pl.min(n_dim - j, 128)

    causal_kv_tiles = min(qi + 1, skv_tiles)
    bottom = min(a, 0)
```
