# pypto_pro.language.simt.normcdfinv

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:48:10.611Z pushedAt=2026-12-21T06:38:38.215Z nl=2 -->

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

Computes the inverse function of the cumulative distribution function of the standard normal distribution. It mathematically satisfies **$\Phi(result)=value$**, and returns its floating-point approximation.

## Prototype

```python
pypto_pro.language.simt.normcdfinv(
    value: Scalar,
) -> Scalar
```

## Parameters

| Parameter| Input/Output | Description |
|---|---|---|
| value | Input | Cumulative probability, which is of the scalar type. Only DT_FP32 is supported. The domain of real numbers is $[0, 1]$. The tensor or tile element needs to be accessed by subscript before being passed. |

## Constraints

This API can only be called in the SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

Returns the standard normal distribution quantile. The data type is DT_FP32. The special values are listed below.

| Value | Return Value |
|---|---|
| 0 | -Inf |
| 1 | +Inf |
| 0.5 | 0 |
| Finite number exceeding $[0,1]$ | NaN |
| ±Inf | NaN |
| NaN | NaN |

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def normcdfinv_example(
    value,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.normcdfinv(value[0, tid])


@pl.jit()
def normcdfinv_kernel(
    value: pl.Tensor[[1, 64], pl.DT_FP32],
    output: pl.Tensor[[1, 64], pl.DT_FP32],
):
    with pl.section_vector():
        normcdfinv_example[64](value, output)
```
