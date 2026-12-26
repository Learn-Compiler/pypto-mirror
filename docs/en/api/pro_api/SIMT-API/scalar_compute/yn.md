# pypto_pro.language.simt.yn

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:51:25.879Z pushedAt=2026-12-21T06:38:38.232Z nl=2 -->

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

Calculates the Bessel function of the second kind for a non-negative integer order.

$$result = Y_{order}(value)$$

## Prototype

```python
pypto_pro.language.simt.yn(
    order: Scalar,
    value: Scalar,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| order | Input | Order, of Scalar type, supporting only DT_INT32, in the range of $[0,128]$. Tensor or Tile elements must be accessed by subscript before being passed in. |
| value | Input | Source operand, of Scalar type, supporting only DT_FP32, in the range of $(0,+\infty)$. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

- This API can be called only in a SIMT kernel, SIMT vector function, or SIMT helper.
- The scenario where order is greater than 128 is not supported, and the calculation result is not guaranteed.
- This API does not support the scenario where the internal calculation divisor is a subnormal number.

## Return Value

Returns the value of the Bessel function of the second kind for the specified order, with the data type DT_FP32. When order is 0 or 1, the result is consistent with [pypto_pro.language.simt.y0](y0.md) or [pypto_pro.language.simt.y1](y1.md), respectively. The special values are as follows:

| Input case | Return Value |
|---|---|
| order < 0, or value is negative or NaN | NaN |
| 0 ≤ order ≤ 128, value is ±0 | -Inf |
| 0 ≤ order ≤ 128, value is +Inf | +0 |

- When the internal calculation divisor is a subnormal number, -Inf may be output.

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def yn_example(
    order,
    value,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.yn(order[0, tid], value[0, tid])


@pl.jit()
def yn_kernel(
    order: pl.Tensor[[1, 64], pl.DT_INT32],
    value: pl.Tensor[[1, 64], pl.DT_FP32],
    output: pl.Tensor[[1, 64], pl.DT_FP32],
):
    with pl.section_vector():
        yn_example[64](order, value, output)
```
