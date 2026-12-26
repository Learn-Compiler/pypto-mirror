# pypto_pro.language.store_tile

<!-- md-trans-meta sourceCommit=272aec31537f09cd57e12d2cca9996268c794140 translatedAt=2026-12-08T01:24:31.141Z pushedAt=2026-12-21T06:38:38.149Z nl=2 -->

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

Writes the Tile result in UB or L0C Buffer back to GM. Unlike [pypto_pro.language.store](store.md), the offset is expressed in Tile block indices. The API internally multiplies the block index by the Tile shape to convert it into absolute element coordinates. This API is the reverse operation of [pypto_pro.language.load_tile](load_tile.md).

For example, when the Tile shape is [64, 128], tile_offsets=[2, 2] is equivalent to the absolute offset [128, 256] of [pypto_pro.language.store](store.md).

The following figure uses a UB source Tile as an example to show the process of writing back to the GM Tensor by block index. The block index is first converted into an element offset, and then the landing position of the target block is determined. The source Tile in L0C Buffer is written back through Fixpipe.

![store_tile writes a Tile back to GM by block index](../../figures/store_tile_block_offset.svg "store_tile-writes-a-tile-back-to-GM-by-block-index")

## Prototype

```python
pypto_pro.language.store_tile(
    dst_tensor: Tensor,
    src_tile: Tile,
    /,
    tile_offsets: Sequence[int],
    *,
    relu_pre_mode: Optional[ReluPreMode] = None,
    scale: Optional[Union[int, float, Tile]] = None,
    order: Optional[List[int]] = None,
    atomic: AtomicType = AtomicType.AtomicNone,
    phase: Optional[STPhase] = None,
    ) -> None
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| dst_tensor | Output | Destination operand of tensor type, stored in GM. For supported data type and fractal combinations, see [Constraints](#constraints). |
| src_tile | Input | Source operand of Tile type, stored in UB or L0C Buffer.<br>- The start address of a UB Tile must be 32-byte aligned.<br>- The start address of an L0C Buffer Tile must be 64-byte aligned. |
| tile_offsets | Input | Tile block indices of each dimension of the destination Tensor, as an integer sequence (list or tuple). Each item can be an integer constant or a runtime integer scalar expression, and the length must equal the number of dimensions of the destination Tensor.<br>- Negative values are not supported.<br>- Dimensions selected by order are addressed by Tile block index. The corresponding index is multiplied by the size of the corresponding dimension in the source operand's Tile to obtain the absolute element coordinate.<br>- Dimensions not selected by order are addressed by absolute element coordinate.<br>- For a high-dimensional NZ Tensor, the last two items correspond to the M and N directions. |
| relu_pre_mode | Input | Optional. Whether to enable the in-line ReLU operation during L0C Buffer→GM movement, of type [pypto_pro.language.ReluPreMode](../basic_data_structures/ReluPreMode.md). |
| scale | Input | Optional. Whether to enable quantization and set the quantization parameters in quantization mode. When data is moved out of the L0C Buffer, Fixpipe multiplies it by this ratio and converts it to the destination data type. Different input forms affect the quantization granularity. The following types are supported:<br>- **Integer or floating-point constant**: First converted to a floating-point value by its numeric value, then encoded into the FP32 bit pattern (for example, scale = 2 and scale = 2.0 produce the same encoding result). Applies to using the same ratio for the entire tile.<br>- **Runtime scalar expression**: The quantization ratio is determined at runtime and must be passed by data type.<br>&nbsp;&nbsp;- DT_FP32: Pass the original ratio value directly (for example, 0.5).<br>&nbsp;&nbsp;- DT_INT32, DT_INT64: Pass the integer converted from the pre-encoded float32 bit pattern (for example, the bit pattern integer 0x3F000000 corresponding to 0.5).<br>- **Tile type**: Each column uses an independent ratio and must satisfy the following requirements:<br>&nbsp;&nbsp;- target_memory must be pl.MemorySpace.Scaling.<br>&nbsp;&nbsp;- shape is [1, N] (column quantization), where N must be a multiple of 16 and N ≤ 512.<br>&nbsp;&nbsp;- dtype is DT_INT64.<br>&nbsp;&nbsp;- When the Tile data type of the destination operand is DT_INT8, bit46 of each DT_INT64 element in the Scaling tile must be set to 1 to select signed quantization. If it is not set, negative values in the L0C Buffer are interpreted as unsigned.<br>&nbsp;&nbsp;- You must first move the ratio data from GM to the L1 Buffer, then to Scaling, and complete the MTE1→FIX synchronization. |
| order | Input | Optional. Dimension mapping of List[int] type, specifying the destination Tensor dimension corresponding to each dimension of the source Tile.<br>- Each dimension index must be within the dimension range of the destination Tensor and cannot be repeated.<br>- Only ascending order is supported.<br>- When omitted, it corresponds to the last two dimensions of the destination Tensor. When the GM fractal is NZ, it can only be specified as the last two dimensions of the destination Tensor.<br>- When the Tensor is 1-dimensional, passing the order parameter is not supported. |
| atomic | Input | Optional. Atomic write mode, of type [pypto_pro.language.AtomicType](../basic_data_structures/AtomicType.md).<br>- When configured as AtomicAdd, the destination Tensor data type supports only DT_INT8, DT_FP16, DT_BF16, DT_INT16, DT_FP32, and DT_INT32. |
| phase | Input | Optional. unitFlag mechanism, of type [pypto_pro.language.STPhase](../basic_data_structures/STPhase.md). |
| l2_cache_mode | Input | Optional. L2 Cache policy for this GM write, of type [pypto_pro.language.TStoreL2Hint](../basic_data_structures/TStoreL2Hint.md). NormalFirstVictim is used by default. |

## Constraints

- Data Type and Fractal Requirements

  | Source → Destination| Fractal Requirements| Data Type Requirements|
  |---|---|---|
  | UB → GM | The source and destination fractals must be the same. ND, DN, and NZ are supported.| The bit widths of the source and destination data types must be the same. DT_INT8, DT_UINT8, DT_FP16, DT_BF16, DT_INT16, DT_UINT16, DT_FP32, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_FP8E8M0, DT_FP8E4M3FN, DT_FP8E5M2, DT_HF8, DT_FP4E2M1, and DT_FP4E1M2 are supported.|
  | L0C Buffer → GM (with scale not configured)| NZ → ND and NZ → NZ.| DT_FP32 → DT_FP32/DT_FP16/DT_BF16 and DT_INT32 → DT_INT32/DT_FP16/DT_BF16 are supported.|
  | L0C Buffer → GM (with scale configured)| NZ → ND and NZ → NZ.| DT_FP32 → DT_INT8/DT_UINT8/DT_HF8/DT_FP8E4M3FN/DT_FP16/DT_BF16/DT_FP32 and DT_INT32 → DT_INT8/DT_UINT8/DT_FP16/DT_BF16 are supported.|

- GM NZ layout: For its physical arrangement, fractal axes, and shape constraints of the complete tensor, see [TensorLayout](../basic_data_structures/TensorLayout.md). store_tile must also meet the following NZ movement constraints:
    - The Tile shape and valid M/N must satisfy the alignment of M to 16 and N to the C0 corresponding to the destination tensor dtype. After tile_offsets are converted to absolute element offsets, the N direction must also be aligned to C0.
    - When a Tile in the L0C Buffer is written back to GM directly, if multiple N fractals are written at a time (valid N is greater than C0), the write-back range must cover the complete NZ physical M axis of the destination Tensor. If part of M spans multiple N fractals, move it to UB first and then write it back to GM from UB.

- The API does not automatically clear the destination Tensor. Before the first accumulation, you must initialize the target region to zero or to the expected initial accumulation value.

- When multiple cores accumulate to the same destination address simultaneously, each update is atomic. Because floating-point addition does not satisfy the associative law, the result may differ slightly when the update order varies.

## Return Value

None

## Examples

### Writing Back from UB to GM by Tile Block Index

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def store_tile_kernel(
    x: pl.Tensor[[64, 64], pl.DT_FP16],
    out: pl.Tensor[[256, 64], pl.DT_FP16],   # Four 64 × 64 blocks
):
    tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    tile_x = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])

    with pl.section_vector():
        cur_x = tile_x.current()
        pl.load(cur_x, x, [0, 0])
        for ti in pl.range(0, 4, 1):
            pl.store_tile(out, cur_x, [ti, 0])
```

### High-Dimensional Tensor Write-Back

```python
# Four-dimensional BSND Tensor: Tile corresponds to dimensions 1 and 3, and the remaining dimensions use absolute offsets.
pl.store_tile(p_buf, p_f16, [b_idx, qi * 2 + sub_id, n_idx, ki], order=[1, 3])
```
