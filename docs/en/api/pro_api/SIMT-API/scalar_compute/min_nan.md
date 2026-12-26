# pypto_pro.language.simt.min_nan

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:47:09.393Z pushedAt=2026-12-21T06:38:38.208Z nl=2 -->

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

Compares two low-precision floating-point numbers and returns the smaller value; propagates NaN when either input is NaN.

## Prototype

```python
pypto_pro.language.simt.min_nan(
    lhs: float,
    rhs: float,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Source operand, a floating-point constant or a runtime floating-point scalar expression. Supports DT_FP16 and DT_BF16. The data type must be consistent with the other source operand. Tensor or Tile elements must be accessed by subscript before being passed in. |
| rhs | Input | Source operand, a floating-point constant or a runtime floating-point scalar expression. Supports DT_FP16 and DT_BF16. The data type must be consistent with the other source operand. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

- Can only be called in a SIMT kernel, SIMT vector function, or SIMT helper.
- The two inputs must both be DT_FP16 or both be DT_BF16.

## Return Value

Returns the smaller of the two source operands, with a data type consistent with the input. For DT_FP16, when both inputs are not NaN and compare equal, lhs is returned except in the case of mixed positive and negative zero.

- Returns lhs when lhs is NaN; otherwise, returns rhs when rhs is NaN.
- For DT_FP16 and DT_BF16, when the two inputs are +0 and -0 respectively, -0 is returned regardless of the input order.

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def min_nan_example(
    lhs,
    rhs,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.min_nan(lhs[0, tid], rhs[0, tid])


@pl.jit()
def min_nan_kernel(
    lhs: pl.Tensor[[1, 64], pl.DT_FP16],
    rhs: pl.Tensor[[1, 64], pl.DT_FP16],
    output: pl.Tensor[[1, 64], pl.DT_FP16],
):
    with pl.section_vector():
        min_nan_example[64](lhs, rhs, output)
```
