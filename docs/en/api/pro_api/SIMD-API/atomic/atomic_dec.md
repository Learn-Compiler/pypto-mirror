# pypto_pro.language.atomic_dec

<!-- md-trans-meta sourceCommit=40a27542af70cee079b968bbf7032bf6853a43a7 translatedAt=2026-12-08T01:10:23.062Z pushedAt=2026-12-21T06:38:38.134Z nl=2 -->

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

Performs an atomic decrement on the unsigned counter element at the specified position of `tensor` in Global Memory: reads the old value `old`, computes the new value using the following formula, writes it back, and returns `old`.

$new = (old == 0 \lor old > limit) ? limit : (old - 1)$

The entire read, comparison, and write-back process is guaranteed by the hardware to be an atomic operation.

## Prototype

```python
pypto_pro.language.atomic_dec(
    tensor: Tensor,
    offset: int,
    limit: Union[int, float],
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| tensor | Output | Destination operand, a GM Tensor (a kernel parameter or a `pypto_pro.language.tensor_view`/`pypto_pro.language.make_tensor` view). The element to update is specified by `offset`, and the API performs an atomic read-modify-write on that element and returns the old value. Supports DT_UINT32 and DT_UINT64. |
| offset | Input | Element position, a linear offset in elements, consistent with [getval](../transpose_and_element_access/getval.md). Supports an integer constant or a runtime integer scalar expression (including loop variables). The value range is 0 ≤ offset < total number of elements; out-of-range behavior is undefined. |
| limit | Input | Wrap-around upper limit, an integer constant or a runtime scalar expression of the corresponding type. The data type must be consistent with the element type of `tensor`. Numeric literals are processed according to the element type; unsigned elements do not accept floating-point literals. |

## Constraints

For common constraints (call position, tensor restrictions, DCache consistency and ordering), see [Scalar Atomic Operation Overview](atomic_overview.md). This API has no additional constraints.

## Return Value

Returns the element value before the update, with a type consistent with the element type. For details, see [Scalar Atomic Operation Overview](atomic_overview.md). It can be called as a standalone statement to discard the return value.

## Examples

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def atomic_dec_kernel(counter: pl.Tensor[[64], pl.DT_UINT32]):
    with pl.section_vector():
        old = pl.atomic_dec(counter, 0, 63)
        pl.setval(counter, 1, old)
```
