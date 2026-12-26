# pypto_pro.language.atomic_load

<!-- md-trans-meta sourceCommit=cadb30160de9bf9734c19948b1e7eddefb3b3ad8 translatedAt=2026-12-08T01:11:15.427Z pushedAt=2026-12-21T06:38:38.136Z nl=2 -->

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

Atomically reads the element at the specified position of `tensor` in Global Memory and returns the value. This read bypasses the Scalar DCache and can observe the latest value published by other cores via atomic writes or DCache-bypass writes.

## Prototype

```python
pypto_pro.language.atomic_load(
    tensor: Tensor,
    offset: int,
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| tensor | Input | Source operand, a GM Tensor (a kernel parameter or a `pypto_pro.language.tensor_view`/`pypto_pro.language.make_tensor` view), from which the element to read is specified by `offset`. Supports DT_INT32, DT_UINT32, DT_FP32, DT_INT64, and DT_UINT64. |
| offset | Input | Element position, a linear offset in elements, consistent with [getval](../transpose_and_element_access/getval.md). Supports an integer constant or a runtime integer scalar expression (including loop variables). The value range is 0 ≤ offset < total number of elements; the behavior is undefined when out of range. |

## Constraints

For common constraints (call position, tensor restrictions, DCache consistency and ordering), see [Scalar Atomic Operation Overview](atomic_overview.md). This API has no additional constraints.

## Return Value

Returns the value of the read element, with the type consistent with the element type. It can be called as a standalone statement to discard the return value.

## Examples

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def atomic_load_kernel(state: pl.Tensor[[64], pl.DT_INT32]):
    with pl.section_vector():
        value = pl.atomic_load(state, 0)
        pl.setval(state, 1, value)
```
