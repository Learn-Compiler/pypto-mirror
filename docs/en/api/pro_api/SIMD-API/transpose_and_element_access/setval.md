# pypto_pro.language.setval

<!-- md-trans-meta sourceCommit=b0d1574f26eb610317ac25862c15c38f7e2d1e6e translatedAt=2026-12-08T01:34:32.868Z pushedAt=2026-12-21T06:38:38.160Z nl=2 -->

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

Writes a scalar value to a specified linear offset position in a Tile or Tensor, used together with [pypto_pro.language.getval](getval.md). The corresponding implementation is selected based on the type of the first parameter (Tile or Tensor).

## Prototype

```python
pypto_pro.language.setval(container: Tile | Tensor, offset: int, value: Union[int, float]) -> None
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| container | Output | Destination operand of Tile or Tensor type, into which a single element is written. The element type must be an integer or floating-point type that can participate in scalar expressions. The low-precision storage-only types DT_FP4, DT_FP4E2M1, DT_FP4E1M2, DT_FP8E4M3FN, DT_FP8E5M2, DT_FP8E8M0, DT_INT4, DT_UINT4, DT_HF4, and DT_HF8 are not supported. The type of the written value must be consistent with the element type or constructible by the frontend according to that element type.<br>- **AI Core Kernel**: The Tile must reside in UB; the Tensor is a GM Tensor.<br>- **AI CPU Kernel** (mode="aicpu_kernel"): container supports only Tensor. Passing a Tile is rejected (AI CPU Kernel does not support Tile programming and can only read and write GM Tensor directly). Only the function call form is supported. Tensor object method calls (such as `t.size()`) and other APIs that accept Tensor raise NotSupported at the parsing stage. DT_BF16 and DT_FP16 are not supported. When the container element type is DT_BF16 or DT_FP16, the frontend raises NotSupported at the parsing stage and locates the expression (only DT_FP32 is supported among floating-point types). For the overall constraints, see [Kernel Function Creation](../../../../guide/programming_guide/pro/aicpu_development/kernel_function.md). |
| offset | Input | Write position, a linear offset in elements. Supports an integer constant or a runtime integer scalar expression (including loop variables). The value range is 0 ≤ offset < total number of elements; out-of-range behavior is undefined. You can also write by coordinates using `container[i] = value` or `container[i, j, ...] = value`, where the compiler converts the subscripts to a linear offset. The number of subscripts must match the rank of the container. |
| value | Input | Scalar value to write. An integer or floating-point constant, or a runtime integer or floating-point scalar expression, whose type must be compatible with the container element type. |

## Return Value

None

## Constraints

None

## Examples

### Tile Scenario

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def getval_setval_kernel(
    a: pl.Tensor[[64, 128], pl.DT_FP16],
):
    tile_a_group = pl.make_tile_group(
        type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addrs=0x0000, mutex_ids=[0])
    with pl.section_vector():
        tile_a = tile_a_group.current()
        pl.load(tile_a, a, [0, 0])
        value = pl.getval(tile_a, 0)
        pl.setval(tile_a, 1, value)
        pl.store(a, tile_a, [0, 0])
```

### Tensor Scenario

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def tensor_getval_setval_kernel(
    scale_tensor: pl.Tensor[[2], pl.DT_FP32],
):
    scale = pl.getval(scale_tensor, 0)
    pl.setval(scale_tensor, 1, scale)
```
