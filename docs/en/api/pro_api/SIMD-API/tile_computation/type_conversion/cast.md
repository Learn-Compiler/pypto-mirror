# pypto_pro.language.cast

<!-- md-trans-meta sourceCommit=51624a70fc09834a47919c6693137e680f98fda0 translatedAt=2026-12-08T01:33:38.131Z pushedAt=2026-12-21T06:38:38.159Z nl=2 -->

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

Performs element-by-element data type conversion on the elements within the valid region of the source Tile and writes the result to the corresponding positions of the target Tile. The target data type is determined by out.dtype:

$$
out_{i,j}=\operatorname{cast}_{mode}(src_{i,j})
$$

When the conversion may lose precision, the rounding mode can be specified through mode. The input value must be within the representable range of the target data type.

## Prototype

```python
pypto_pro.language.cast(
    out: Tile,
    src: Tile,
    *,
    mode: Optional[RoundMode] = None,
    satmode: Optional[SaturateMode] = None,
) -> None
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| out | Output | Target operand, which must be a UB Tile. The target data type is determined by out.dtype. out.valid_shape specifies the valid region of this conversion; src must contain the valid elements corresponding to this region, and the shapes and layouts of the source and target Tiles must satisfy the element-by-element correspondence access requirement. For supported data type combinations, see [Supported Data Type Conversions](#supported-data-type-conversions). After the call completes, the valid region of out is overwritten by the conversion result. |
| src | Input | Source operand, which must be a UB Tile. Its valid region must cover the conversion region specified by out.valid_shape, and each element within this region must be accessible at the same logical coordinates in out. The physical shapes and row strides of the source and target Tiles may differ, but both must provide sufficient storage space for the conversion region. |
| mode | Input | Optional, of the [pypto_pro.language.RoundMode](../../basic_data_structures/RoundMode.md) enum type, and must be a RoundMode enum value determinable at compile time. When defaulted (not passed or explicitly passed as None), the default rounding is taken according to the path: CAST_RINT for DT_FP32 -> DT_FP8E4M3FN/DT_FP8E5M2, and CAST_ROUND for the remaining paths. This parameter affects the result only when the conversion path involves rounding; for the semantics of each enum value, see RoundMode, and for the support status of different conversion paths, see [Rounding Mode](#rounding-mode) and [Supported Data Type Conversions](#supported-data-type-conversions). |
| satmode | Input | Optional, of the [pypto_pro.language.SaturateMode](../../Reg-API/basic_data_structures/SaturateMode.md) enum type, and must be a SaturateMode enum value determinable at compile time. When defaulted (not passed or explicitly passed as None), the default saturation mode is taken according to the path. This parameter affects the result only when the conversion may overflow the target type; for the semantics of each enum value, see SaturateMode, and for the default values of different conversion paths, see [Saturation Mode](#saturation-mode). |

## Constraints

### API Usage Constraints

- **The target data type is not passed in through a parameter**: This API has no dtype or target_type parameter. The target data type is determined by the pre-created out Tile.
- **The API does not return a new Tile**: The conversion result is written to out, and the API returns None. It cannot be written as dst = pypto_pro.language.cast(src, dtype) in the manner of the Tensor API.
- **Conversion of the same type is not a general copy API**: Currently only the DT_FP32 to DT_FP32 same-type conversion is supported. This path performs a rounding operation and is not a copy of the original value. Other same-type combinations are not supported.

### Rounding Mode

For the general semantics of each RoundMode enum value, see [pypto_pro.language.RoundMode](../../basic_data_structures/RoundMode.md). This API also has the following rules related to data type conversion paths:

- For type extension or integer narrowing paths that do not involve rounding, mode does not participate in the result calculation. CAST_NONE is recommended to express the intent.
- The DT_FP16/DT_FP32 -> DT_HF8 path always uses CAST_ROUND; passing in other mode values will not change the rounding behavior of this path.
- The DT_FP32 -> DT_FP8E4M3FN/DT_FP8E5M2 path always uses CAST_RINT, and is handled as CAST_RINT even when mode is not explicitly passed. The hardware conversion of this path only supports round to nearest even; passing in CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC, or CAST_ODD will report an error. CAST_NONE is equivalent to CAST_RINT.
- Except for DT_FP32 -> DT_FP16, passing CAST_ODD to other paths that accept CAST_ODD will not perform odd rounding, but will fall back to the default rule corresponding to CAST_NONE: floating-point to integer uses CAST_TRUNC, and other paths use CAST_RINT. The DT_FP32 -> DT_FP8E4M3FN/DT_FP8E5M2 path does not accept CAST_ODD (see the previous item).

### Saturation Mode

`satmode` affects the result only when the conversion may overflow the target type, that is, the following paths:

- Floating-point -> integer type (except DT_FP16 -> DT_INT32: this path will not overflow, and passing in `satmode` has no effect)
- Integer type -> narrower integer type (for example, DT_INT32 -> DT_INT16)
- DT_BF16 -> DT_FP16

Type extension (for example, DT_FP16 -> DT_FP32, DT_INT8 -> DT_INT32, including the signed-to-unsigned widening DT_INT16 -> DT_UINT32), integer-to-floating-point conversion, and same-type conversion will not exceed the representation range of the target type and have no saturable overflow. Such paths do not need `satmode` to be passed in.

The following floating-point -> floating-point conversions are not affected by `satmode`: DT_FP32 -> DT_FP16, DT_BF16, DT_FP8E4M3FN, DT_FP8E5M2, DT_HF8, and DT_FP16 -> DT_HF8. Among them, DT_FP32 -> DT_FP16, DT_BF16, and DT_FP8E5M2 output ±inf when the value exceeds the representation range of the target type, and NaN remains unchanged; DT_FP32 -> DT_FP8E4M3FN outputs NaN for values exceeding the range.

When defaulted (not passed), the default saturation mode is taken according to the conversion path: OFF (truncation) for DT_FP16 -> DT_UINT8/DT_INT8, DT_FP32 -> DT_INT16, DT_FP16 -> DT_INT16, DT_INT64 -> DT_INT32, and DT_INT32 -> DT_INT16; ON (saturation) for the remaining floating-point -> integer type paths, integer type -> narrower integer type paths, and DT_BF16 -> DT_FP16. When behavior different from the path default is needed, explicitly pass in `SaturateMode.ON` or `SaturateMode.OFF`.

### Supported Data Type Conversions

The supported source/target data type combinations are shown in the following table. Combinations not listed are not supported. In the table, "supported valid rounding modes" refers to the modes that can actually change the rounding result; CAST_NONE can be used for all listed conversions and is handled according to the rules described in the previous section. The API defaults to passing in CAST_ROUND, except for DT_FP32 -> DT_FP8E4M3FN/DT_FP8E5M2 (for its default rounding, see [Rounding Mode](#rounding-mode)).

| Source Data Type | Target Data Type | Supported Valid Rounding Modes | Special Description |
|---|---|---|---|
| DT_FP32 | DT_FP32 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | Same-type rounding, not a copy of the original value |
| DT_FP32 | DT_FP16 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC, CAST_ODD | - |
| DT_FP32 | DT_BF16 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | - |
| DT_FP32 | DT_INT16, DT_INT32, DT_INT64 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | CAST_NONE uses CAST_TRUNC |
| DT_FP32 | DT_FP8E4M3FN, DT_FP8E5M2 | CAST_RINT | The hardware of this path only supports round to nearest even (RNE); passing in other rounding modes will report an error |
| DT_FP32 | DT_HF8 | Fixed CAST_ROUND | Other mode values do not change the rounding behavior |
| DT_FP16 | DT_FP32 | Does not involve rounding | Type extension, mode does not affect the result |
| DT_FP16 | DT_INT8, DT_UINT8, DT_INT16, DT_INT32 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | CAST_NONE uses CAST_TRUNC |
| DT_FP16 | DT_HF8 | Fixed CAST_ROUND | Other mode values do not change the rounding behavior |
| DT_BF16 | DT_FP32 | Does not involve rounding | Type extension, mode does not affect the result |
| DT_BF16 | DT_INT32 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | CAST_NONE uses CAST_TRUNC |
| DT_BF16 | DT_FP16 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | - |
| DT_BF16 | DT_FP4E2M1, DT_FP4E1M2 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | FP4 is a packed type; two elements share one byte |
| DT_FP4E2M1, DT_FP4E1M2 | DT_BF16 | Does not involve rounding | Type extension, mode does not affect the result |
| DT_UINT8 | DT_FP16, DT_UINT16 | Does not involve rounding | Type extension, mode does not affect the result |
| DT_INT8 | DT_FP16, DT_INT16, DT_INT32 | Does not involve rounding | Type extension, mode does not affect the result |
| DT_INT16 | DT_FP16 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | - |
| DT_INT16 | DT_FP32, DT_UINT32, DT_INT32 | Does not involve rounding | Type extension, mode does not affect the result |
| DT_INT16 | DT_UINT8 | Does not involve rounding | Integer narrowing, mode does not affect the result |
| DT_INT32 | DT_FP32 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | - |
| DT_INT32 | DT_INT64 | Does not involve rounding | Type extension, mode does not affect the result |
| DT_INT32 | DT_UINT8, DT_INT16, DT_UINT16 | Does not involve rounding | Integer narrowing, mode does not affect the result |
| DT_UINT32 | DT_UINT8, DT_UINT16, DT_INT16 | Does not involve rounding | Integer narrowing, mode does not affect the result |
| DT_INT64 | DT_FP32 | CAST_RINT, CAST_ROUND, CAST_FLOOR, CAST_CEIL, CAST_TRUNC | - |
| DT_INT64 | DT_INT32 | Does not involve rounding | Integer narrowing, mode does not affect the result |
| DT_FP8E4M3FN, DT_FP8E5M2, DT_HF8 | DT_FP32 | Does not involve rounding | Type extension, mode does not affect the result |

### Other Constraints

- out and src must both be UB Tiles. The conversion range is determined by out.valid_shape, and the valid region of src must cover this range. The physical shapes and row strides of the source and target Tiles may differ, but the elements within the conversion region must be able to correspond element-by-element at the same logical coordinates. The API only defines the conversion result within the valid region of out, and the content outside this region should not be relied upon.
- DT_FP32 -> DT_FP16 supports in-place conversion where out and src use exactly the same UB start address. Except for this scenario, the conversion result is not guaranteed when the source and target storage regions partially or completely overlap. When using other data type combinations, non-overlapping UB storage regions should be allocated for out and src.
- For DT_FP4E2M1 and DT_FP4E1M2, the Tile shape is counted by logical elements, and two adjacent elements are packed in one byte. Therefore, the last dimension of the physical shape must be a multiple of 2. When performing DT_BF16 to FP4 conversion, the last dimension of valid_shape should also be an even number to ensure that all valid elements can form complete packed bytes.
- mode and satmode must be determined at compile time and cannot be dynamically selected using runtime Scalar or Tensor values.

## Return Value

None

## Examples

### FP16→FP32 Extension

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def cast_kernel(
    src: pl.Tensor[[64, 128], pl.DT_FP16],
    out: pl.Tensor[[64, 128], pl.DT_FP32],
):
    src_type = pl.TileType(
        shape=[64, 128],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec,
    )
    out_type = pl.TileType(
        shape=[64, 128],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    src_tile = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    out_tile = pl.make_tile_group(type=out_type, addrs=0x4000, mutex_ids=[1])

    with pl.section_vector():
        src_current = src_tile.current()
        out_current = out_tile.current()
        pl.load(src_current, src, [0, 0])
        pl.cast(out_current, src_current, mode=pl.RoundMode.CAST_NONE)
        pl.store(out, out_current, [0, 0])
```

The result is as follows:

<!-- pypto-doc-output:cast:start -->
```bash
Input data src: [[-4 -3.75 -3.5 -3.25 -3 -2.75 -2.5 -2.25 ...], [28 28.25 28.5 28.75 29 29.25 29.5 29.75 ...], [60 60.25 60.5 60.75 61 61.25 61.5 61.75 ...], [92 92.25 92.5 92.75 93 93.25 93.5 93.75 ...], ...]
Output data out: [[-4 -3.75 -3.5 -3.25 -3 -2.75 -2.5 -2.25 ...], [28 28.25 28.5 28.75 29 29.25 29.5 29.75 ...], [60 60.25 60.5 60.75 61 61.25 61.5 61.75 ...], [92 92.25 92.5 92.75 93 93.25 93.5 93.75 ...], ...]
```
<!-- pypto-doc-output:cast:end -->

### Rounding Mode

```python
# FP32 -> FP16: Round to the nearest value, with ties rounding to even.
pl.cast(dst_fp16, src_fp32, mode=pl.RoundMode.CAST_RINT)

# FP32 -> INT32: Round toward negative infinity.
# For example, 1.6 is converted to 1, and -1.6 is converted to -2.
pl.cast(dst_int32, src_fp32, mode=pl.RoundMode.CAST_FLOOR)

# FP16 -> FP32: Type extension, no rounding required.
pl.cast(dst_fp32, src_fp16, mode=pl.RoundMode.CAST_NONE)
```
