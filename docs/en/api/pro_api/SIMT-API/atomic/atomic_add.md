# pypto_pro.language.simt.atomic_add

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:35:22.407Z pushedAt=2026-12-21T06:38:38.161Z nl=2 -->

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

Atomically adds the source operand (value) to the destination operand (target).

## Prototype

```python
pypto_pro.language.simt.atomic_add(
    target: Union[int, float],
    value: Union[int, float],
    ) -> Optional[Scalar]
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| target | Input | Destination operand. Pass a tile or tensor. The element to be updated is specified using **offset**.<br>- UB tile: Must reside in the UB and use the ND format. DT_INT32, DT_UINT32, DT_FP16, DT_BF16, and DT_FP32 are supported.<br>- GM tensor: Must use the ND format. DT_INT32, DT_UINT32, DT_FP16, DT_BF16, DT_FP32, DT_INT64, and DT_UINT64 are supported. |
| offset | Input | A sequence of element coordinates, where each axis corresponds to a non-negative integer scalar, for example, [0, col]. The number of coordinates must match the number of dimensions of target, and static coordinates must be within the range of the corresponding dimension. |
| value | Input | Source operand, which can be an integer or floating-point constant, or a runtime scalar expression of the corresponding type. It indicates the accumulated value. The data type must be the same as that of target. Numeric literals are processed based on the data type of target. The integer destination operand does not accept floating-point literals.|

## Constraints

This API can only be called in the SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

- If the data type of target is DT_FP16 or DT_BF16, there is no return value. This function can only be called as an independent statement.
- If the data type of target is any other supported data type, the value of target before the update is returned. The return value type is the same as that of target.

## Examples

```python
import pypto_pro.language as pl

@pl.vector_function(mode="simt", max_threads=256)
def atomic_add_histogram_gm(
    histogram,
):
    tid = pl.simt.linear_thread_idx()
    pl.simt.atomic_add(histogram,[0, tid % 16], 1)


@pl.jit()
def simt_atomic_add_histogram_gm(
    histogram: pl.Tensor[[1, 16], pl.DT_INT32],
):
    with pl.section_vector():
        atomic_add_histogram_gm[256](histogram)
```
