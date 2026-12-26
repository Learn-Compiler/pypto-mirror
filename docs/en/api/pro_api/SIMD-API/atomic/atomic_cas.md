# pypto_pro.language.atomic_cas

<!-- md-trans-meta sourceCommit=40a27542af70cee079b968bbf7032bf6853a43a7 translatedAt=2026-12-08T01:09:15.446Z pushedAt=2026-12-21T06:38:38.133Z nl=2 -->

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

Performs an atomic compare-and-swap on the element at the specified position of `tensor` in Global Memory: reads the old value `old`, writes `value` back to the address when `old` equals `compare`, and otherwise leaves the address content unchanged; returns `old`. The entire read, compare, and write-back process is guaranteed by the hardware to be an atomic operation.

## Prototype

```python
pypto_pro.language.atomic_cas(
    tensor: Tensor,
    offset: int,
    compare: Union[int, float],
    value: Union[int, float],
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| tensor | Output | Destination operand, a GM Tensor (a kernel parameter or a `pypto_pro.language.tensor_view`/`pypto_pro.language.make_tensor` view). The element to be updated is specified by `offset`, and the API performs an atomic read-modify-write on the element and returns the old value. Supports DT_INT32, DT_UINT32, DT_FP32, DT_INT64, and DT_UINT64. |
| offset | Input | Element position, a linear offset in elements, consistent with [getval](../transpose_and_element_access/getval.md). Supports an integer constant or a runtime integer scalar expression (including loop variables). The value range is 0 ≤ offset < total number of elements; the behavior is undefined when out of range. |
| compare | Input | Expected value, an integer or floating-point constant, or a runtime scalar expression of the corresponding type. The data type must be consistent with the element type of `tensor`. |
| value | Input | Replacement value, an integer or floating-point constant, or a runtime scalar expression of the corresponding type. The data type must be consistent with the element type of `tensor`. |

## Constraints

- This API performs a single compare-and-swap, not a retry loop. Compare the return value with `compare` to determine whether the swap occurred.
- For common constraints (call position, tensor restrictions, DCache consistency and ordering), see [Scalar Atomic Operation Overview](atomic_overview.md).

## Return Value

Returns the element value before the update, with a type consistent with the element type. For details, see [Scalar Atomic Operation Overview](atomic_overview.md). It can be called as a standalone statement to discard the return value.

## Examples

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def atomic_cas_kernel(state: pl.Tensor[[64], pl.DT_INT32]):
    with pl.section_vector():
        old = pl.atomic_cas(state, 0, 0, 7)
        pl.setval(state, 1, old)
```
