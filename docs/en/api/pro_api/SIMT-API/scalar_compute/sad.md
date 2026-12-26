# pypto_pro.language.simt.sad

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:49:45.114Z pushedAt=2026-12-21T06:38:38.222Z nl=2 -->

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

Calculates the absolute difference of two integers and accumulates addend. The calculation formula is as follows.

$$result = |lhs-rhs|+addend$$

## Prototype

```python
pypto_pro.language.simt.sad(
    lhs: Scalar,
    rhs: Scalar,
    addend: Scalar,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Source operand of Scalar type. Supports DT_INT32 and DT_UINT32. The data type must be the same as that of the other source operand. Tensor or Tile elements must be accessed by subscript before being passed in. |
| rhs | Input | Source operand of Scalar type. Supports DT_INT32 and DT_UINT32. The data type must be the same as that of the other source operand. Tensor or Tile elements must be accessed by subscript before being passed in. |
| addend | Input | Accumulated value of Scalar type. Supports only DT_UINT32. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

- Can be called only in a SIMT kernel, SIMT vector function, or SIMT helper.
- lhs and rhs must both be DT_INT32 or both be DT_UINT32. Mixed input is not supported.

## Return Value

Returns the sum of the absolute difference and addend, with the data type DT_UINT32. If the result exceeds the DT_UINT32 range, it is truncated to the lower 32 bits.

The absolute difference is calculated as a mathematical integer and is not truncated to the input bit width first. The absolute difference of DT_INT32 inputs can exceed the maximum value of DT_INT32, and both inputs can take the full representable range of their respective data types.

| lhs Data Type | lhs | rhs | addend | Return Value |
|---|---|---|---|---|
| DT_INT32 | -2147483648 | 2147483647 | 0 | 4294967295 |
| DT_INT32 | -2147483648 | 2147483647 | 1 | 0 |
| DT_UINT32 | 0 | 4294967295 | 1 | 0 |

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def sad_example(
    lhs,
    rhs,
    addend,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.sad(lhs[0, tid], rhs[0, tid], addend[0, tid])


@pl.jit()
def sad_kernel(
    lhs: pl.Tensor[[1, 64], pl.DT_INT32],
    rhs: pl.Tensor[[1, 64], pl.DT_INT32],
    addend: pl.Tensor[[1, 64], pl.DT_UINT32],
    output: pl.Tensor[[1, 64], pl.DT_UINT32],
):
    with pl.section_vector():
        sad_example[64](lhs, rhs, addend, output)
```
