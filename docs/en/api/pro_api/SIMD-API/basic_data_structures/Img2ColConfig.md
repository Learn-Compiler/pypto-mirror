# pypto_pro.language.Img2ColConfig

<!-- md-trans-meta sourceCommit=3dbb471d23ee8afa1176ab955a4e37c1d38b076f translatedAt=2026-12-08T01:17:03.417Z pushedAt=2026-12-21T06:38:38.142Z nl=2 -->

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

A compile-time constant configuration class that describes the convolution window geometry used by [pypto_pro.language.img2col](../memory_data_movement/img2col.md). It describes the convolution kernel window (**kernel**), sliding stride (**stride**), dilation coefficient (**dilation**), boundary padding (**padding**), and out-of-bounds fill value (**pad_value**).

**kernel**, **stride**, **dilation**, and **pad_value** must be compile-time constants. They are validated and hardcoded into the img2col call at construction time. padding remains a list of length 4, but its elements are not required to be compile-time constants. Each element can be a non-negative integer constant or a runtime integer scalar (such as a loop variable or a kernel scalar input parameter). The runtime value is written to the img2col hardware fmatrix padding register when the operator executes.

The channel depth is not part of this configuration. The ``channelSize`` read by img2col is automatically derived from ``C1 × C0`` of the source tile (see the constraint description in [img2col](../memory_data_movement/img2col.md)).

## Prototype

```python
pypto_pro.language.Img2ColConfig(
    *,
    kernel: Shape,
    stride: Shape,
    dilation: Shape,
    padding: Shape,
    pad_value: int = 0,
) -> Any
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| kernel | Input | Convolution kernel height and width ``[Kh, Kw]``, a list of length 2, in the range [1, 255] (img2col hardware register bit width). |
| stride | Input | Sliding stride in the height and width directions ``[strideH, strideW]``, a list of length 2, in the range [1, 63]. |
| dilation | Input | Dilation coefficient in the height and width directions ``[dilationH, dilationW]``, a list of length 2, in the range [1, 63]. |
| padding | Input | Boundary padding ``[padTop, padBottom, padLeft, padRight]`` in the order of top, bottom, left, and right, a list of length 4. Each element is a non-negative integer constant (in the range [0, 255]) or a runtime integer scalar. The two types can be mixed in the same list. |
| pad_value | Input | Out-of-bounds fill value, an integer, defaulting to 0. When padding is used, window positions that fall outside the feature map boundary are filled with this value. |

## Constraints

- **kernel**, **stride**, **dilation**, and **pad_value** must be compile-time constants. Construction occurs during AST parsing, so runtime values (such as tensor shapes and loop variables) are not allowed.
- The length of each field of kernel/stride/dilation must match the requirement (all 2), and the length of padding must be 4. Elements must be integers. kernel/stride/dilation and constant-form padding must satisfy the ranges in the table above item by item.
- **padding** elements can be runtime integer scalars. Runtime values cannot be range-validated at compile time. The caller must ensure that the runtime value falls within [0, 255] (img2col hardware register bit width). Otherwise, it is truncated according to the hardware register bit width.
- The ``padding`` order is top, bottom, left, and right (user semantics). The code generated internally by img2col packs them in the ``{left, right, top, bottom}`` order of the hardware fmatrix register, which users do not need to be aware of.
- ``pad_value`` only needs to be an integer, with no type narrowing. The fill behavior writes according to the dtype of the source tile.
- The window geometry determines the destination matrix shape (``M = align16(Ho × Wo)``, ``K = C1 × Kh × Kw × C0``). See the function description in [img2col](../memory_data_movement/img2col.md) for the derivation formulas.

## Return Value

Returns the hardcoded ``Img2ColConfig`` configuration object, which is used only as the ``config`` input parameter of [pypto_pro.language.img2col](../memory_data_movement/img2col.md).

## Examples

```python
import pypto_pro.language as pl

# 3x3 convolution kernel, stride 1, no dilation, padding 1 on all sides, out-of-bounds fill 0 (default).
cfg = pl.Img2ColConfig(
    kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
    padding=[1, 1, 1, 1],
)

# 5x5 convolution kernel, stride 2, dilation 2.
cfg = pl.Img2ColConfig(
    kernel=[5, 5], stride=[2, 2], dilation=[2, 2],
    padding=[2, 2, 2, 2], pad_value=0,
)

# Runtime padding: padding comes from a loop variable (or another runtime integer scalar). Constants and runtime scalars can be mixed.
for pad in pl.range(0, 3, 1):
    cfg = pl.Img2ColConfig(
        kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
        padding=[pad, pad, 1, 1],
    )
```
