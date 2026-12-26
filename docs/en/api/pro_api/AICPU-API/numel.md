# pypto_pro.language.numel

<!-- md-trans-meta sourceCommit=315754867d9a6731dd5a021a90d7b4f687db500b translatedAt=2026-12-08T01:08:50.934Z pushedAt=2026-12-21T06:38:38.131Z nl=2 -->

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

Returns the total number of elements in a Tensor, that is, the product of all dimension sizes. **pypto_pro.language.numel** is an AI CPU kernel-specific API: it can only be used in a kernel declared with mode="aicpu_kernel", and calling it in an AI Core Kernel will be rejected. The total number of elements is calculated based on the shape declared for the Tensor. When the declaration contains a dynamic dimension (**pypto_pro.language.DYNAMIC**), it is evaluated at runtime.

## Prototype

```python
pypto_pro.language.numel(tensor: Tensor) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| tensor | Input | GM tensor, which supports dynamic dimension declaration. Passing in a tile will be rejected. |

## Return Value

Returns a scalar of the DT_INT64 type, equal to the product of all dimension sizes of the tensor.

## Constraints

- Only AI CPU Kernel is supported. Calling it in a kernel of another mode throws NotSupported.
- Only the tensor parameter is accepted. Passing in a Tile will be rejected.

## Examples

```python
import pypto_pro.language as pl


@pl.jit(mode="aicpu_kernel")
def batch_row_plan(
    seq_lens: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Input],
    plan: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Output],
):
    n = pl.numel(seq_lens)
    if n <= 0:
        return 1  # KERNEL_STATUS_PARAM_INVALID
    offset = 0
    for b in pl.range(0, n):
        rows = pl.getval(seq_lens, b)
        pl.setval(plan, 2 * b, offset)
        pl.setval(plan, 2 * b + 1, rows)
        offset = offset + rows
    return  # KERNEL_STATUS_OK
```

For a complete example, see [Metadata Operator Quick Start (AI CPU)](../../../guide/quick_start/pro/metadata_aicpu.md).
