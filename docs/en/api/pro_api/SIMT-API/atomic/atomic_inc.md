# pypto_pro.language.simt.atomic_inc

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:36:55.951Z pushedAt=2026-12-21T06:38:38.164Z nl=2 -->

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

Atomically increments the destination operand (target). If the old value of the destination operand is greater than or equal to the source operand (limit), 0 is written. Otherwise, the old value is incremented by 1.

## Prototype

```python
pypto_pro.language.simt.atomic_inc(
    target: Union[int, float],
    limit: Union[int, float],
    ) -> Scalar
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| target | Input | Destination operand. Pass a tile or tensor. The element to be updated is specified using **offset**.<br>- UB tile: Must reside in the UB and use the ND format. DT_UINT32 is supported.<br>- GM tensor: Must be in ND format. DT_UINT32 and DT_UINT64 are supported.|
| offset | Input | A sequence of element coordinates, where each axis corresponds to a non-negative integer scalar, for example, [0, col]. The number of coordinates must match the number of dimensions of target, and static coordinates must be within the range of the corresponding dimension. |
| limit | Input | Source operand, which can be an integer constant or a runtime integer scalar expression. It indicates the upper bound of the count. The upper bound of the closed interval is used. The data type must be the same as that of target. Integer literals are processed based on the data type of target.|

## Constraints

This API can only be called in the SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

Returns the value of target before the increment. The return value type is the same as that of target.

## Examples

```python
import pypto_pro.language as pl

@pl.vector_function(mode="simt", max_threads=256)
def allocate_ring_slot(
    ticket,
    slots,
):
    tid = pl.simt.linear_thread_idx()
    slots[0, tid] = pl.simt.atomic_inc(ticket, [0, 0], 255)


@pl.jit()
def atomic_inc_kernel(
    ticket: pl.Tensor[[1, 1], pl.DT_UINT32],
    slots: pl.Tensor[[1, 256], pl.DT_UINT32],
):
    with pl.section_vector():
        allocate_ring_slot[256](ticket, slots)
```
