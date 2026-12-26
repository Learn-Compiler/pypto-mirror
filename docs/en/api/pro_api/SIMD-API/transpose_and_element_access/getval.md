# pypto_pro.language.getval

<!-- md-trans-meta sourceCommit=b0d1574f26eb610317ac25862c15c38f7e2d1e6e translatedAt=2026-12-08T01:34:07.271Z pushedAt=2026-12-21T06:38:38.159Z nl=2 -->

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

Reads the value of a single element at a specified linear offset in a Tile or Tensor and returns a scalar. The corresponding implementation is selected based on the type of the first parameter (Tile or Tensor).

## Prototype

```python
pypto_pro.language.getval(container: Tile | Tensor, offset: int) -> Scalar
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| container | Input | Source operand of Tile or Tensor type, from which a single element is read. The element type must be an integer or floating-point type that can participate in scalar expressions. Low-precision types used only for storage, such as DT_FP4, DT_FP4E2M1, DT_FP4E1M2, DT_FP8E4M3FN, DT_FP8E5M2, DT_FP8E8M0, DT_INT4, DT_UINT4, DT_HF4, and DT_HF8, are not supported.<br>- **AI Core Kernel**: The Tile must reside in UB; the Tensor is a GM Tensor.<br>- **AI CPU Kernel** (mode="aicpu_kernel"): container supports only Tensor. Passing a Tile is rejected (the AI CPU Kernel does not support Tile programming and can only read and write GM Tensor directly). Only the function call form is supported. Tensor object method calls (such as `t.size()`) and other APIs that accept Tensor raise NotSupported at the parsing stage. DT_BF16 and DT_FP16 are not supported. When the container element type is DT_BF16 or DT_FP16, the frontend raises NotSupported at the parsing stage and locates the expression (only DT_FP32 is supported for floating-point types). For the overall constraints, see [Kernel Function Creation](../../../../guide/programming_guide/pro/aicpu_development/kernel_function.md). |
| offset | Input | Read position, expressed as a linear offset in elements. Supports an integer constant or a runtime integer scalar expression (including loop variables). The value range is 0 ≤ offset < total number of elements; out-of-range behavior is undefined. You can also use `container[i]` or `container[i, j, ...]` to read by coordinates. The compiler converts the indices to a linear offset. The number of indices must be consistent with the rank of the container. |

## Return Value

When the container element type is an integer type other than DT_UINT64, a scalar of type DT_INT64 is returned uniformly. In other scenarios, a scalar consistent with the container element type is returned.
The `container[i, j, ...]` read in the SIMD context also follows this rule.

In a SIMT entry function and its SIMT helper functions, when `container[i, j, ...]` is used to read an element, the returned scalar preserves the container element type without integer promotion, so that it can be used directly in SIMT operations that require exact type matching.
Explicit calls to pypto_pro.language.getval are not supported in SIMT functions. Use the index syntax described above instead.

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
