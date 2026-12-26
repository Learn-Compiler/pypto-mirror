# pypto_pro.language.store

<!-- md-trans-meta sourceCommit=272aec31537f09cd57e12d2cca9996268c794140 translatedAt=2026-12-08T01:25:03.310Z pushedAt=2026-12-21T06:38:38.152Z nl=2 -->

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

Writes the Tile in a UB or L0C Buffer back to GM by absolute element coordinates, corresponding to [pypto_pro.language.load](load.md). During data movement, operations such as ReLU, quantization, or atomic accumulation along the path are supported.

When dst_tensor is annotated as **NCHW or NCDHW**, the Fixpipe convolution write-out path is used: the Acc cube is scatter-written out through the nz2dn of Fixpipe, and the output is arranged by annotation layout. See [Constraints](#constraints) for the convolution write-out constraints.

## Prototype

```python
pypto_pro.language.store(
    dst_tensor: Tensor,
    src_tile: Tile,
    /,
    offsets: Sequence[int],
    *,
    relu_pre_mode: Optional[ReluPreMode] = None,
    scale: Optional[Union[int, float, Tile]] = None,
    order: Optional[List[int]] = None,
    atomic: AtomicType = AtomicType.AtomicNone,
    phase: Optional[STPhase] = None,
    l2_cache_mode: Optional[TStoreL2Hint] = None,
) -> None
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| dst_tensor | Output | Destination operand, of tensor type, with GM as the storage space. For supported data type and fractal combinations, see [Constraints](#constraints). When annotated as NCHW (rank-4)/NCDHW (rank-5), the Fixpipe convolution write-out path is used. |
| src_tile | Input | Source operand, of tile type, with UB or L0C Buffer as the storage space.<br>- The start address of a UB Tile must be 32-byte aligned.<br>- The start address of an L0C Buffer Tile must be 64-byte aligned.<br>- When dst_tensor is annotated as NCHW/NCDHW, src_tile must be a rank-2 L0C Buffer (Acc) Tile. |
| offsets | Input | Absolute element coordinates of each dimension of the destination Tensor, an integer sequence (list or tuple). Each item can be an integer constant or a runtime integer scalar expression, and the length must be identical to the number of dimensions of the destination Tensor.<br>- Negative numbers are not supported.<br>- For a high-dimensional NZ Tensor, the last two items correspond to the M and N directions. |
| relu_pre_mode | Input | Optional. Whether to enable the ReLU operation along the path during L0C Buffer-to-GM movement, of [pypto_pro.language.ReluPreMode](../basic_data_structures/ReluPreMode.md) type. |
| scale | Input | Optional. Whether to enable quantization and set the quantization parameters in quantization mode. When data is moved out of the L0C Buffer, Fixpipe multiplies it by this ratio and converts it to the destination data type. Different input forms affect the quantization granularity. The following types are supported:<br>- **Integer or floating-point constant**: first converted to a floating-point value by value, then encoded into an FP32 bit pattern (for example, scale = 2 and scale = 2.0 produce the same encoding result). This applies when the entire tile uses the same ratio.<br>- **Runtime scalar expression**: the quantization ratio is determined at runtime and must be passed by data type.<br>&nbsp;&nbsp;- DT_FP32: pass the original ratio value directly (for example, 0.5).<br>&nbsp;&nbsp;- DT_INT32 and DT_INT64: pass the integer converted from the pre-encoded float32 bit pattern (for example, the bit pattern integer 0x3F000000 corresponding to 0.5).<br>- **Tile type**: each column uses an independent ratio and must satisfy the following requirements:<br>&nbsp;&nbsp;- target_memory must be pl.MemorySpace.Scaling.<br>&nbsp;&nbsp;- shape must be [1, N] (column quantization), where N must be a multiple of 16 and N ≤ 512.<br>&nbsp;&nbsp;- dtype must be DT_INT64.<br>&nbsp;&nbsp;- When the Tile data type of the destination operand is DT_INT8, bit46 of each DT_INT64 element in the Scaling tile must be set to 1 to select signed quantization. If it is not set, negative values in the L0C Buffer are interpreted as unsigned.<br>&nbsp;&nbsp;- You must first move the ratio data from GM to the L1 Buffer, then to Scaling, and complete the MTE1-to-FIX synchronization. |
| order | Input | Optional. Dimension mapping, of List[int] type, specifying the destination Tensor dimension corresponding to each dimension of the source Tile.<br>- Each dimension number must be within the dimension range of the destination Tensor and must not be repeated.<br>- Only ascending order is supported.<br>- When omitted, it corresponds to the last two dimensions of the destination Tensor. When the GM fractal is NZ, it can only be specified as the last two dimensions of the destination Tensor.<br>- When the Tensor is 1-dimensional, passing the order parameter is not supported. |
| atomic | Input | Optional. Atomic write mode, of [pypto_pro.language.AtomicType](../basic_data_structures/AtomicType.md) type.<br>- When configured as AtomicAdd, the data type of the destination Tensor supports only DT_INT8, DT_FP16, DT_BF16, DT_INT16, DT_FP32, and DT_INT32. |
| phase | Input | Optional. unitFlag mechanism, of [pypto_pro.language.STPhase](../basic_data_structures/STPhase.md) type. |
| l2_cache_mode | Input | Optional. L2 Cache policy for this GM write, of [pypto_pro.language.TStoreL2Hint](../basic_data_structures/TStoreL2Hint.md) type. NormalFirstVictim is used by default. |

## Constraints

- Convolution write-out constraints (when dst_tensor is annotated as NCHW/NCDHW):

  - src_tile must be a rank-2 Acc (L0C Buffer) Tile, corresponding to the pto-isa instructions TStoreAccNCHW and TStoreAccNCDHW: the Acc cube is scatter-written out through Fixpipe by annotation layout (nz2dn), with tile rows enumerated continuously along (N, H, W) and tile columns stepping along the C axis.
  - offsets gives the write-back start position by the element coordinates of each dimension of the destination Tensor. Each dimension must not exceed the size of that dimension.
  - order, scale, relu_pre_mode, phase, atomic, and l2_cache_mode are not supported, and an error is reported during configuration.

- Data type and fractal requirements

  | Source → Destination | Fractal requirement | Data type requirement |
  |---|---|---|
  | UB → GM | The source and destination fractals must be identical. ND, DN, and NZ are supported. | The source and destination data type bit widths must be identical. DT_INT8, DT_UINT8, DT_FP16, DT_BF16, DT_INT16, DT_UINT16, DT_FP32, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_FP8E8M0, DT_FP8E4M3FN, DT_FP8E5M2, DT_HF8, DT_FP4E2M1, and DT_FP4E1M2 are supported. |
  | L0C Buffer → GM (without scale) | NZ → ND, NZ → NZ. | DT_FP32 → DT_FP32/DT_FP16/DT_BF16, and DT_INT32 → DT_INT32/DT_FP16/DT_BF16 are supported. |
  | L0C Buffer → GM (with scale) | NZ → ND, NZ → NZ. | DT_FP32 → DT_INT8/DT_UINT8/DT_HF8/DT_FP8E4M3FN/DT_FP16/DT_BF16/DT_FP32, and DT_INT32 → DT_INT8/DT_UINT8/DT_FP16/DT_BF16 are supported. |

- GM NZ layout: for its physical arrangement, fractal axes, and the shape constraints of the complete Tensor, see [Layout](../basic_data_structures/Layout.md). store must also satisfy the following NZ movement constraints:
    - TileShape and valid M/N must satisfy M aligned by 16 and N aligned by the C0 corresponding to the destination Tensor dtype. The N-direction offset must also be aligned by C0.
    - When a Tile in the L0C Buffer is written back to GM directly, if multiple N fractals are written at once (valid N is greater than C0), the write-back range must cover the complete NZ physical M axis of the destination Tensor. If part of M spans multiple N fractals, it must first be moved to UB and then written back to GM from UB.

- The API does not automatically clear the destination Tensor. Before the first accumulation, you must initialize the destination region to zero or to the expected initial accumulation value.

- When multiple cores accumulate to the same destination address simultaneously, each update is atomic. Because floating-point addition does not satisfy the associative law, the result may differ slightly when the update order differs.

## Return Value

None

## Examples

### UB Write-back to GM

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def add_kernel(
    a: pl.Tensor[[64, 64], pl.DT_FP16],
    b: pl.Tensor[[64, 64], pl.DT_FP16],
    out: pl.Tensor[[64, 64], pl.DT_FP16],
):
    tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    tile_a = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_b = pl.make_tile_group(type=tt, addrs=0x4000, mutex_ids=[1])
    tile_out = pl.make_tile_group(type=tt, addrs=0x8000, mutex_ids=[2])

    with pl.section_vector():
        cur_a = tile_a.current()
        cur_b = tile_b.current()
        cur_out = tile_out.current()
        pl.load(cur_a, a, [0, 0])
        pl.load(cur_b, b, [0, 0])
        pl.add(cur_out, cur_a, cur_b)
        pl.store(out, cur_out, [0, 0])
```
