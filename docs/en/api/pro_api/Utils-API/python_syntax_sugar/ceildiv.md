# pypto_pro.language.ceildiv

<!-- md-trans-meta sourceCommit=f9739cdfe450ea07e7b5499d7c358bb54c5ed7c6 translatedAt=2026-12-08T01:55:18.229Z pushedAt=2026-12-21T06:38:38.249Z nl=2 -->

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

Computes the ceiling division of two scalars, that is, `res = ceil(lhs ÷ rhs)`, where the result is the smallest integer not less than lhs/rhs. Integer operands yield an integer ceiling result, and floating-point operands yield a floating-point ceiling result. The operand type rules are consistent with the floor division operator //.

## Prototype

```python
pypto_pro.language.ceildiv(
    lhs: Union[int, float],
    rhs: Union[int, float],
    /,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Dividend (a Python int, Python float, or an integer or floating-point scalar expression in the Kernel). Supports DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64, DT_FP16, DT_BF16, and DT_FP32. A DT_BOOL operand participates in computation as DT_INT64. Unsigned integer types follow the same operation rules as signed integer types. |
| rhs | Input | Divisor (a Python int, Python float, or an integer or floating-point scalar expression in the Kernel). Supports the same types as lhs. A compile-time-known 0 is rejected. |

## Return Value

Returns `ceil(lhs / rhs)`, a scalar value expression. Let the scalar types of lhs and rhs participating in computation be A_TYPE and B_TYPE, respectively. The result type OUT_TYPE is determined by the following table, consistent with the promotion rules of the floor division operator //:

| A_TYPE | B_TYPE | OUT_TYPE |
|---|---|---|
| Integer | Integer | The type on the side with the larger bit width; if the bit widths are equal (including different signs, such as DT_INT32×DT_UINT32), A_TYPE is used. |
| Integer | Floating-point | DT_FP32 (both sides are first converted to DT_FP32 before computation). |
| Floating-point | Integer | DT_FP32 (same rule as the row above, applied symmetrically). |
| Floating-point | Floating-point | The type on the side with the larger bit width; if the bit widths are equal (DT_FP16×DT_BF16), A_TYPE is used. |
| DT_BOOL | Any type | DT_BOOL is substituted into the above rules as DT_INT64 (for example, DT_BOOL×DT_INT16→DT_INT64, DT_BOOL×DT_FP16→DT_FP32). |

- Integer types include DT_INT8/16/32/64 and DT_UINT8/16/32/64; floating-point types include DT_FP16, DT_BF16, and DT_FP32.
- A bare Python int literal is substituted into the above table as DT_INT64 (or DT_UINT64 if the value exceeds INT64_MAX), a bare Python float literal as DT_FP32, and a Python DT_BOOL as DT_INT64.

## Constraints

- **Applicable scope**: This API is used only for scalar ceiling division, commonly for loop bounds and index computation. For element-wise ceiling division on Tile, use [pypto.ceil_div](../../../tensor_api/operation/pypto-ceil_div.md).
- **Floating-point precision and boundaries**: Floating-point operands are computed as DT_FP32, equivalent to `-((-lhs) // rhs)`. When an operand contains Inf or NaN, the result follows Python floating-point integer division semantics (for example, `Inf / 2` yields NaN, and `0.5 / Inf` yields 1). Use integer operands for loop bounds or index computation.
- **Integer result overflow**: For integer combinations, overflow occurs only when the mathematical result exceeds the representable range of OUT_TYPE, typically when lhs equals the minimum value of OUT_TYPE and rhs is -1 (for example, the mathematical value of `ceil(-2147483648 / -1)` is 2147483648, which exceeds DT_INT32). When both sides are compile-time constants, folding is computed with exact Python integers, and a compile-time `OutOfRange` error is reported if the result cannot be represented. When an operand contains a runtime value, no compile-time error is reported, and the runtime result follows the overflow semantics of hardware truncating division, which is not guaranteed to equal the mathematical value. Use [astype](./astype.md) to promote the bit width first or avoid this combination.
- **Floating-point result overflow**: When `|ceil(lhs / rhs)|` exceeds the maximum finite value of OUT_TYPE (approximately 3.4e38 for DT_FP32 and DT_BF16, and 65504 for DT_FP16), the runtime result overflows and returns infinity with the corresponding sign. When both sides are compile-time constants and the folded result exceeds the representable range of OUT_TYPE, a compile-time `OutOfRange` error is reported.
- **Only integer operands are supported in vector functions**: Floating-point operands are not supported in the VF domain (the function body decorated with **pypto_pro.language.vector_function**), and a compile-time error is reported. Use integer operands instead, or move the floating-point division to the Kernel layer. **pypto_pro.language.ceildiv** with integer operands is available in the VF domain.

## Examples

```python
import pypto_pro.language as pl

@pl.jit()
def example_kernel(...):
    n_blocks = pl.ceildiv(total, block_size)

    for i in pl.range(n_blocks):
        ...
```
