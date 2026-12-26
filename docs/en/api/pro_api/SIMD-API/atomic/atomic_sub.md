# pypto_pro.language.atomic_sub

<!-- md-trans-meta sourceCommit=40a27542af70cee079b968bbf7032bf6853a43a7 translatedAt=2026-12-08T01:14:40.082Z pushedAt=2026-12-21T06:38:38.140Z nl=2 -->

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

Performs an atomic subtraction on the element at the position specified by `offset` in `tensor` in Global Memory: reads the old value `old`, writes `old - value` back to that address, and returns `old`. The entire read, compute, and write-back process is guaranteed by the hardware to be an atomic operation.

## Prototype

```python
pypto_pro.language.atomic_sub(
    tensor: Tensor,
    offset: int,
    value: Union[int, float],
) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| tensor | Output | Destination operand, a GM Tensor (a kernel parameter or a `pypto_pro.language.tensor_view`/`pypto_pro.language.make_tensor` view). The element to update is specified by `offset`. The API performs an atomic read-modify-write on that element and returns the old value. DT_INT32, DT_UINT32, DT_FP32, DT_INT64, and DT_UINT64 are supported. |
| offset | Input | Element position, a linear offset in elements, consistent with [getval](../transpose_and_element_access/getval.md). Supports an integer constant or a runtime integer scalar expression (including loop variables). The value range is 0 ≤ offset < total number of elements. Out-of-range behavior is undefined. |
| value | Input | Source operand, an integer or floating-point constant, or a runtime scalar expression of the corresponding type. The data type must be consistent with the element type of `tensor`. Numeric literals are processed according to the element type. Integer elements do not accept floating-point literals. |

## Constraints

- Unsigned elements wrap around modulo 2^N.
- For common constraints (call position, tensor restrictions, DCache consistency, and ordering), see [Scalar Atomic Operation Overview](atomic_overview.md).

## Return Value

Returns the element value before the update, with a type consistent with the element type. For details, see [Scalar Atomic Operation Overview](atomic_overview.md). It can be called as a standalone statement to discard the return value.

## Examples

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def atomic_sub_kernel(state: pl.Tensor[[64], pl.DT_INT32]):
    with pl.section_vector():
        old = pl.atomic_sub(state, 0, 1)
        pl.setval(state, 1, old)
```
