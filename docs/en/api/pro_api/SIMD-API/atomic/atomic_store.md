# pypto_pro.language.atomic_store

<!-- md-trans-meta sourceCommit=cadb30160de9bf9734c19948b1e7eddefb3b3ad8 translatedAt=2026-12-08T01:14:36.159Z pushedAt=2026-12-21T06:38:38.139Z nl=2 -->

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

Atomically writes `value` to the element at the specified position of `tensor` in Global Memory. This write bypasses the Scalar DCache, and other cores can observe the written value via an atomic read or a DCache-bypassing read.

## Prototype

```python
pypto_pro.language.atomic_store(
    tensor: Tensor,
    offset: int,
    value: Union[int, float],
) -> None
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| tensor | Output | Destination operand, a GM Tensor (a kernel parameter or a `pypto_pro.language.tensor_view`/`pypto_pro.language.make_tensor` view). The element to write is specified by `offset`. DT_INT32, DT_UINT32, DT_FP32, DT_INT64, and DT_UINT64 are supported. |
| offset | Input | Element position, a linear offset in elements, consistent with [getval](../transpose_and_element_access/getval.md). Supports an integer constant or a runtime integer scalar expression (including loop variables). The value range is 0 ≤ offset < total number of elements. The behavior is undefined when the offset is out of range. |
| value | Input | Value to write, an integer or floating-point constant, or a runtime scalar expression of the corresponding type. The data type must be consistent with the element type of `tensor`. Numeric literals are processed according to the element type, and integer elements do not accept floating-point literals. |

## Constraints

For common constraints (call position, tensor restrictions, DCache consistency and ordering), see [Scalar Atomic Operation Overview](atomic_overview.md). The underlying implementation of this API is a posted write, which does not issue a `dsb` to drain the write buffer. The caller must explicitly insert a `dsb` or a synchronization API to establish the ordering for subsequent memory accesses on the current core or for cross-core visibility.

## Return Value

None.

## Examples

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def atomic_store_kernel(state: pl.Tensor[[64], pl.DT_INT32]):
    with pl.section_vector():
        pl.atomic_store(state, 0, 7)
        value = pl.atomic_load(state, 0)
        pl.setval(state, 1, value)
```
