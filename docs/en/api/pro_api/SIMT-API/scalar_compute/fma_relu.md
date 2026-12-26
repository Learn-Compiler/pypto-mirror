# pypto_pro.language.simt.fma_relu

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:44:31.208Z pushedAt=2026-12-21T06:38:38.193Z nl=2 -->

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

Performs a fused multiply-add on three operands and then clamps negative results to zero. No intermediate rounding is performed between the multiplication and the addition. The formula is as follows.

$$result = \max(lhs \times rhs + addend, 0)$$

## Prototype

```python
pypto_pro.language.simt.fma_relu(
    lhs: Scalar,
    rhs: Scalar,
    addend: Scalar,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Source operand of the Scalar type. Supports DT_FP16 and DT_BF16. The data type must be consistent with that of the other source operands. Tensor or Tile elements must be accessed by subscript before being passed in. |
| rhs | Input | Source operand of the Scalar type. Supports DT_FP16 and DT_BF16. The data type must be consistent with that of the other source operands. Tensor or Tile elements must be accessed by subscript before being passed in. |
| addend | Input | Source operand of the Scalar type. Supports DT_FP16 and DT_BF16. The data type must be consistent with that of the other source operands. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

- Can be called only in a SIMT kernel, SIMT vector function, or SIMT helper.
- The three inputs must all be DT_FP16 or all be DT_BF16.

## Return Value

Returns the result of the fused multiply-add followed by ReLU processing. The data type is consistent with that of the input. The result is rounded to the nearest even value. Special values are as follows:

| Fused multiply-add result | Return Value |
|---|---|
| Negative number (including -Inf) | +0 |
| ±0 | +0 |
| +Inf (including positive overflow) | +Inf |
| NaN | NaN |

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def fma_relu_example(
    lhs,
    rhs,
    addend,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.fma_relu(lhs[0, tid], rhs[0, tid], addend[0, tid])


@pl.jit()
def fma_relu_kernel(
    lhs: pl.Tensor[[1, 64], pl.DT_FP16],
    rhs: pl.Tensor[[1, 64], pl.DT_FP16],
    addend: pl.Tensor[[1, 64], pl.DT_FP16],
    output: pl.Tensor[[1, 64], pl.DT_FP16],
):
    with pl.section_vector():
        fma_relu_example[64](lhs, rhs, addend, output)
```
