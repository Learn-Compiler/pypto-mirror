# pypto_pro.language.simt.ilogb

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:45:01.549Z pushedAt=2026-12-21T06:38:38.197Z nl=2 -->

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

Returns the unbiased binary exponent of the absolute value of value as an integer. For a finite non-zero input, the result is equivalent to:

$$result = \lfloor\log_2(|value|)\rfloor$$

## Prototype

```python
pypto_pro.language.simt.ilogb(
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

Returns the unbiased binary exponent. The data type is DT_INT32. The special values are listed below.

| value| Return Value|
|---|---|
| ±0 | INT32_MIN |
| NaN | INT32_MIN |
| ±Inf | INT32_MAX |

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def ilogb_example(
    value,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.ilogb(value[0, tid])


@pl.jit()
def ilogb_kernel(
    value: pl.Tensor[[1, 64], pl.DT_FP32],
    output: pl.Tensor[[1, 64], pl.DT_INT32],
):
    with pl.section_vector():
        ilogb_example[64](value, output)
```
