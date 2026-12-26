# pypto_pro.language.simt.erfcx

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:43:34.510Z pushedAt=2026-12-21T06:38:38.188Z nl=2 -->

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

Computes the scaled complementary error function. This form mitigates the underflow that occurs when the complementary error function is computed directly for large positive inputs.

$$result = e^{value^2}\operatorname{erfc}(value)$$

## Prototype

```python
pypto_pro.language.simt.erfcx(
    value: Scalar,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| value | Input | Source operand of the Scalar type. Only DT_FP32 is supported. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

- This API can be called only in a SIMT kernel, SIMT vector function, or SIMT helper.
- This API does not support the scenario where the internal division result is a subnormal number.

## Return Value

Returns the value of the scaled complementary error function, with the data type DT_FP32. The special values are listed below.

| value | Return Value |
|---|---|
| +Inf | +0 |
| -Inf | +Inf |
| NaN | NaN |

- When the internal division result is a subnormal number, 0 is output.

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def erfcx_example(
    value,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.erfcx(value[0, tid])


@pl.jit()
def erfcx_kernel(
    value: pl.Tensor[[1, 64], pl.DT_FP32],
    output: pl.Tensor[[1, 64], pl.DT_FP32],
):
    with pl.section_vector():
        erfcx_example[64](value, output)
```
