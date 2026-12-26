# pypto_pro.language.simt.mul_hi

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:47:27.203Z pushedAt=2026-12-21T06:38:38.210Z nl=2 -->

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

Computes the high half of the full product of two integers of the same type. For inputs with a bit width of w, a 2w-bit product is first obtained according to the signed or unsigned semantics of the inputs, and then the high w bits are taken.

This API is not equivalent to first performing multiplication at the input bit width and then right shifting; the latter loses the high bits during multiplication. This API can be used in scenarios such as multi-precision integer computation.

## Prototype

```python
pypto_pro.language.simt.mul_hi(
    lhs: int,
    rhs: int,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| lhs | Input | Left operand, an integer constant or a runtime integer scalar expression. Supports DT_INT32, DT_UINT32, DT_INT64, and DT_UINT64. Tensor or Tile elements must be accessed by subscript before being passed in. |
| rhs | Input | Right operand, an integer constant or a runtime integer scalar expression. The data type must be consistent with lhs. Tensor or Tile elements must be accessed by subscript before being passed in. |

## Constraints

This API can only be called in a SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

Returns the high half of the full product. The result is a Scalar, and its data type is consistent with the input.

| lhs Data Type | rhs Data Type | Full Product Bit Width | Returned Part | Return Data Type |
|---|---|---|---|---|
| DT_INT32 | DT_INT32 | 64-bit | High 32 bits | DT_INT32 |
| DT_UINT32 | DT_UINT32 | 64-bit | High 32 bits | DT_UINT32 |
| DT_INT64 | DT_INT64 | 128-bit | High 64 bits | DT_INT64 |
| DT_UINT64 | DT_UINT64 | 128-bit | High 64 bits | DT_UINT64 |

The result of signed inputs is interpreted as a signed integer, equivalent to arithmetically right shifting the full signed product by w bits.

| Input Data Type | lhs | rhs | Return Value |
|---|---|---|---|
| DT_INT64 | 1099511627776 | 1073741824 | 64 |
| DT_INT64 | -9223372036854775808 | -1 | 0 |
| DT_INT64 | -1 | 1 | -1 |
| DT_UINT64 | 18446744073709551615 | 18446744073709551615 | 18446744073709551614 |

## Examples

```python
import pypto_pro.language as pl

THREADS = 128


@pl.vector_function(mode="simt", max_threads=THREADS)
def multiply_high(
    lhs,
    rhs,
    output,
):
    tid = pl.simt.linear_thread_idx()
    lhs_value = pl.simt.cast(lhs[0, tid], pl.DT_UINT32)
    rhs_value = pl.simt.cast(rhs[0, tid], pl.DT_UINT32)
    output[0, tid] = pl.simt.mul_hi(lhs_value, rhs_value)


@pl.jit()
def simt_mul_hi_kernel(
    lhs: pl.Tensor[[1, THREADS], pl.DT_UINT32],
    rhs: pl.Tensor[[1, THREADS], pl.DT_UINT32],
    output: pl.Tensor[[1, THREADS], pl.DT_UINT32],
):
    with pl.section_vector():
        multiply_high[THREADS](lhs, rhs, output)
```
