# pypto_pro.language.simt.cbrt

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:42:10.246Z pushedAt=2026-12-21T06:38:38.179Z nl=2 -->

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

Computes the real cube root of value. The negative sign is retained in the result of a negative input. The computation formula is as follows:

$$result = \operatorname{sign}(value)\sqrt[3]{|value|}$$

## Prototype

```python
pypto_pro.language.simt.cbrt(
    value: float,
) -> Scalar
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| value | Input| Source operand, which can be a floating-point constant or a runtime floating-point scalar expression. Only DT_FP32 is supported. The tensor or tile element needs to be accessed by subscript before being passed.|

## Constraints

This API can only be called in the SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

Returns the real cube root of value. The data type is DT_FP32. The signs of zero and finite results are reserved. The special values are listed below.

| value| Return Value|
|---|---|
| +0 | +0 |
| -0 | -0 |
| +Inf | +Inf |
| -Inf | -Inf |
| NaN | NaN |

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def cbrt_example(
    value,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.cbrt(value[0, tid])


@pl.jit()
def cbrt_kernel(
    value: pl.Tensor[[1, 64], pl.DT_FP32],
    output: pl.Tensor[[1, 64], pl.DT_FP32],
):
    with pl.section_vector():
        cbrt_example[64](value, output)
```
