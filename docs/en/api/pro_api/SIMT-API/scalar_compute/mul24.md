# pypto_pro.language.simt.mul24

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:47:47.110Z pushedAt=2026-12-21T06:38:38.212Z nl=2 -->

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

Multiplies the low 24 bits of two 32-bit inputs and returns the low 32 bits of the product. For DT_INT32, the low 24 bits are first sign-extended as a 24-bit signed integer; for DT_UINT32, the low 24 bits are interpreted as an unsigned integer.

## Prototype

```python
pypto_pro.language.simt.mul24(
    lhs: Scalar,
    rhs: Scalar,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Source operand of the Scalar type. DT_INT32 and DT_UINT32 are supported, and the data type must be consistent with that of the other source operand. Tensor or Tile elements must be accessed by subscript before being passed in. |
| rhs | Input | Source operand of the Scalar type. DT_INT32 and DT_UINT32 are supported, and the data type must be consistent with that of the other source operand. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

- This API can be called only in a SIMT kernel, SIMT vector function, or SIMT helper.
- Mixed input of DT_INT32 and DT_UINT32 is not supported.

## Return Value

Returns the low 32 bits of the product of the low 24-bit operands, with the data type consistent with the input.

When the product exceeds the representable range of the input data type, the low 32 bits are still returned. The DT_INT32 result is interpreted as a 32-bit signed integer, and the DT_UINT32 result is interpreted as a 32-bit unsigned integer. The high 8 bits of the input do not participate in the computation.

| Input Data Type | lhs | rhs | Return Value |
|---|---|---|---|
| DT_INT32 | 8388607 | 8388607 | -16777215 |
| DT_INT32 | 16777215 | 2 | -2 |
| DT_UINT32 | 16777215 | 16777215 | 4261412865 |
| DT_UINT32 | 16777216 | 2 | 0 |

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def mul24_example(
    lhs,
    rhs,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.mul24(lhs[0, tid], rhs[0, tid])


@pl.jit()
def mul24_kernel(
    lhs: pl.Tensor[[1, 64], pl.DT_INT32],
    rhs: pl.Tensor[[1, 64], pl.DT_INT32],
    output: pl.Tensor[[1, 64], pl.DT_INT32],
):
    with pl.section_vector():
        mul24_example[64](lhs, rhs, output)
```
