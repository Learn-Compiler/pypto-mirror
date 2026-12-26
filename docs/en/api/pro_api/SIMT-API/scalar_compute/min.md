# pypto_pro.language.simt.min

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:47:15.566Z pushedAt=2026-12-21T06:38:38.209Z nl=2 -->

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

Compares two source operands and returns the smaller value. The calculation formula is as follows:

$$result = \min(lhs, rhs)$$

## Prototype

```python
pypto_pro.language.simt.min(
    lhs: Union[int, float],
    rhs: Union[int, float],
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Source operand, which is an integer or floating-point constant, or a runtime scalar expression of the corresponding type. DT_FP16, DT_BF16, DT_FP32, DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, and DT_UINT64 are supported. Tensor or Tile elements must be accessed by subscript before being passed in. |
| rhs | Input | Source operand, which is an integer or floating-point constant, or a runtime scalar expression of the corresponding type. The data type must be consistent with lhs. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

This API can only be called in a SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

Returns the smaller value of the two source operands, with the data type consistent with the input. For DT_FP16, when both inputs are not NaN and compare equal, lhs is returned except when the signs of zero are mixed.

- When only one input is NaN, the other input is returned; when both inputs are NaN, NaN is returned.
- For DT_FP16, when the two inputs are +0 and -0 respectively, -0 is returned regardless of the input order.

## Examples

```python
import pypto_pro.language as pl

@pl.vector_function(mode="simt", max_threads=256)
def clamp_upper(
    source,
    output,
    upper,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.min(source[0, tid], upper)


@pl.jit()
def simt_min_kernel(
    source: pl.Tensor[[1, 256], pl.DT_FP32],
    output: pl.Tensor[[1, 256], pl.DT_FP32],
    upper: pl.DT_FP32,
):
    with pl.section_vector():
        clamp_upper[256](source, output, upper)
```
