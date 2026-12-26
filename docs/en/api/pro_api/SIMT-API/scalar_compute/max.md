# pypto_pro.language.simt.max

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:46:59.017Z pushedAt=2026-12-21T06:38:38.208Z nl=2 -->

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

Compares two source operands and returns the larger value. The calculation formula is as follows:

$$result = \max(lhs, rhs)$$

## Prototype

```python
pypto_pro.language.simt.max(
    lhs: Union[int, float],
    rhs: Union[int, float],
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Source operand, an integer or floating-point constant, or a runtime scalar expression of the corresponding type. Supports DT_FP16, DT_BF16, DT_FP32, DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, and DT_UINT64. Tensor or Tile elements must be accessed by subscript before being passed in. |
| rhs | Input | Source operand, an integer or floating-point constant, or a runtime scalar expression of the corresponding type. The data type must be consistent with lhs. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

This API can only be called in a SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

Returns the larger value of the two source operands, with the data type consistent with the input. For DT_FP16, when both inputs are not NaN and compare equal, lhs is returned, except in the case of mixed positive and negative zero.

- When only one input is NaN, the other input is returned. When both inputs are NaN, NaN is returned.
- For DT_FP16, when the two inputs are +0 and -0 respectively, +0 is returned, regardless of the input order.

## Examples

```python
import pypto_pro.language as pl

@pl.vector_function(mode="simt", max_threads=256)
def clamp_lower(
    source,
    output,
    lower,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.max(source[0, tid], lower)


@pl.jit()
def simt_max_kernel(
    source: pl.Tensor[[1, 256], pl.DT_FP32],
    output: pl.Tensor[[1, 256], pl.DT_FP32],
    lower: pl.DT_FP32,
):
    with pl.section_vector():
        clamp_lower[256](source, output, lower)
```
