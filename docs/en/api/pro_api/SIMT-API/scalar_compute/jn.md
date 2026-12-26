# pypto_pro.language.simt.jn

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:45:45.442Z pushedAt=2026-12-21T06:38:38.200Z nl=2 -->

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

Calculates the Bessel function of the first kind of non-negative integer order.

$$result = J_{order}(value)$$

## Prototype

```python
pypto_pro.language.simt.jn(
    order: Scalar,
    value: Scalar,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| order | Input | Order, of Scalar type, supporting only DT_INT32, in the range $[0,128]$. Tensor or Tile elements must be accessed by subscript before being passed in. |
| value | Input | Source operand, of Scalar type, supporting only DT_FP32. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

- It can be called only in a SIMT kernel, SIMT vector function, or SIMT helper.
- The case where order is greater than 128 is not supported, and the calculation result is not guaranteed.
- For input where order is 128 and value is a finite value, the maximum allowed absolute error is $2.2 \times 10^{-6}$.

## Return Value

Returns the value of the Bessel function of the first kind of the specified order, with the data type DT_FP32. When order is 0 or 1, the result is consistent with [pypto_pro.language.simt.j0](j0.md) or [pypto_pro.language.simt.j1](j1.md), respectively. The special values are as follows:

| Input case | Return Value |
|---|---|
| order < 0, or value is NaN | NaN |
| order = 1, value is ±0 or ±Inf | Zero with the same sign as value |
| 2 ≤ order ≤ 128, value is ±0 or ±Inf | +0 |

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def jn_example(
    order,
    value,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.jn(order[0, tid], value[0, tid])


@pl.jit()
def jn_kernel(
    order: pl.Tensor[[1, 64], pl.DT_INT32],
    value: pl.Tensor[[1, 64], pl.DT_FP32],
    output: pl.Tensor[[1, 64], pl.DT_FP32],
):
    with pl.section_vector():
        jn_example[64](order, value, output)
```
