# pypto_pro.language.simt.rcp

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:48:47.860Z pushedAt=2026-12-21T06:38:38.218Z nl=2 -->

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

Computes the reciprocal of value. The formula is as follows.

$$result = \frac{1}{value}$$

## Prototype

```python
pypto_pro.language.simt.rcp(
    value: float,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| value | Input | Source operand, a floating-point constant or a runtime floating-point scalar expression. DT_FP16 and DT_BF16 are supported. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

- This API can be called only in a SIMT kernel, SIMT vector function, or SIMT helper.
- When the data type is DT_BF16, this API does not support scenarios where the input or the division result is a subnormal number.

## Return Value

Returns the reciprocal of value, with the same data type as the input. The special values are as follows:

| value | Return Value |
|---|---|
| +0 | +Inf |
| -0 | -Inf |
| +Inf | +0 |
| -Inf | -0 |
| NaN | NaN |

- When the data type is DT_BF16 and the input is a subnormal number, the output is Inf with the same sign as value. When the division result is a subnormal number, the output is 0 with the sign of the result preserved.

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def rcp_example(
    value,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.rcp(value[0, tid])


@pl.jit()
def rcp_kernel(
    value: pl.Tensor[[1, 64], pl.DT_FP16],
    output: pl.Tensor[[1, 64], pl.DT_FP16],
):
    with pl.section_vector():
        rcp_example[64](value, output)
```
