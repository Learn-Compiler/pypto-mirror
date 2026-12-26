# pypto_pro.language.TileType

<!-- md-trans-meta sourceCommit=6cfa62cf55e24690dbe4f825036781c95d5b2cdc translatedAt=2026-12-08T01:19:39.849Z pushedAt=2026-12-21T06:38:38.144Z nl=2 -->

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

Describes the specification of a tile, including its shape, data type, memory space, and layout mode. It cooperates with [pypto_pro.language.make_tile](../resource_management/make_tile.md) or [pypto_pro.language.make_tile_group](../resource_management/make_tile_group.md) to allocate the actual buffer.

TileType itself does not allocate memory; it is only a specification descriptor. The actual buffer is created through make_tile (single tile) or make_tile_group (multi-tile rotation).

## Prototype

```python
pypto_pro.language.TileType(
    *,
    shape: Sequence[int],
    dtype: DataType,
    target_memory: MemorySpace = pypto_pro.language.MemorySpace.Vec,
    valid_shape: Optional[Sequence[int]] = None,
    layout: Optional[Layout] = None,
    fractal: Optional[int] = None,
    pad: Optional[Union[TilePad, int]] = None,
    compact: Optional[int] = 1,
) -> TileType
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| shape | Input | Size of each dimension of the tile, for example, [64, 128]. A compile-time constant integer sequence (list or tuple) of length 2. The size of each dimension must be a positive integer. Only two-dimensional tiles are supported. Alignment and fractal layout constraints are checked by the specific API that uses this TileType. |
| dtype | Input | Data type of the elements, of the [pypto_pro.language.DataType](DataType.md) type. |
| target_memory | Input | Target memory space, an enumeration value of [pypto_pro.language.MemorySpace](MemorySpace.md), defaulting to UB. |
| valid_shape | Input | Optional. Valid shape (for tail block/non-full block scenarios). A compile-time constant integer sequence (list or tuple) or None (default).<br>- Specific integers (for example, [32, 64]): The valid shape is determined at compile time.<br>- None (default): Equivalent to [-1, -1] (dynamic mode).<br>- [-1, -1]: The valid shape is set dynamically at runtime, used with pypto_pro.language.set_validshape. |
| layout | Input | Optional. Layout mode, an enumeration value of [pypto_pro.language.Layout](Layout.md) or None (default). When not specified, the default value is taken by memory space (see [Constraints](#constraints) for details). When layout is not specified for an L1 Buffer, NZ is used, and ZN can also be explicitly specified. When the data type is DT_UINT64 or DT_INT64, ND can also be explicitly specified. A BiasTable Buffer defaults to and only supports ND. An L0A_MX Buffer only supports ZZ, and an L0B_MX Buffer only supports NN. The available layouts for UB are constrained by the specific Tile API. |
| fractal | Input | Optional. Fractal size, an integer or None (default). For FP32/INT32 tiles in an L0C Buffer, it is automatically set to 1024 when not specified. For DT_FP8E8M0 tiles with ZZ or NN layout in an L1 Buffer and tiles in L0A_MX Buffer/L0B_MX Buffer, fractal=32 is the default and only supported value. Other value requirements are determined by the specific Tile API. |
| pad | Input | Optional. Padding mode, supporting the [pypto_pro.language.TilePad](TilePad.md) type or the int type. When it is of the int type, the value range is [0, 3]:<br>- 0: No padding.<br>- 1: Pad with zeros.<br>- 2: Pad with the maximum value.<br>- 3: Pad with the minimum value.<br>An invalid value reports ValueError, and an invalid type reports TypeError. |
| compact | Input | Optional. Compact layout mode of the tile buffer, describing how the tile layout is interpreted in the copy, reorder, and matrix computation paths. It does not change the data type, nor does it replace valid_shape in describing the actually valid area. The values are as follows:<br>- **0**: Compact mode is not enabled. In this case, [move](../memory_data_movement/move.md) from L1 Buffer to L0A Buffer/L0B Buffer copies data entirely by the physical shape, and set_validshape does not take effect on this copy path.<br>- **1 (default)**: Normal compact mode is used. Data is laid out contiguously within the valid space where valid_shape is aligned upward to the fractal granularity, and the remaining space of the tile declaration is idle at the tail. For details, see [Data Layout in Normal Compact Mode](#data-layout-in-normal-compact-mode).<br>&nbsp;&nbsp;- Typically used in tail block scenarios, together with set_validshape.<br>&nbsp;&nbsp;- Whether it is configured on an L1 Buffer has no effect on the result.<br>&nbsp;&nbsp;- When used with phase, if a tail block exists, the L0C Buffer must be configured with compact=1; otherwise, the system may hang.<br>&nbsp;&nbsp;- compact does not fill the invalid area. When padding is required, use the pad parameter or fillpad.<br>&nbsp;&nbsp;- compact does not change the allocated size of the buffer; it only changes the data layout within the buffer. Therefore, when concatenating multiple tiles into a wider operand, pay special attention to the address offset. In this case, compact=0 must be explicitly configured. For details, see [Tail Block Concatenation Handling for Multiple Tiles](#tail-block-concatenation-handling-for-multiple-tiles).<br>- **2**: RowPlusOne compact mode is used. It is configured only in UB tiles to avoid bank conflicts when copying with this tile as the source. For details, see [Data Layout in RowPlusOne Compact Mode](#data-layout-in-rowplusone-compact-mode). In NZ format, one extra physical row is reserved for each fractal column, which serves only as a placeholder and does not participate in computation. Therefore, the physical shape requested for the tile must include this extra row, and the actual valid number of rows is configured through set_validshape when the data is used. The same applies to ZN format, where one extra column is reserved. |

## Constraints

### Default Layout Description

When layout is not specified, the default value is automatically taken by memory space:

| Memory Space | Default Layout |
|---|---|
| UB | No constraint |
| L1 Buffer | NZ |
| L0A Buffer | NZ |
| L0B Buffer | ZN |
| L0C Buffer | NZ |
| BiasTable Buffer | ND |
| Fixpipe Buffer | ND |
| L0A_MX Buffer | ZZ |
| L0B_MX Buffer | NN |

### Data Layout in Normal Compact Mode

```text
  Example: A tile in an L0A Buffer has physical shape=[64, 64], data type FP16, valid_shape=[8, 24], and NZ format. Therefore:
        1. Fractal granularity D = 16 rows x 16 columns, 512 bytes (0x200) in total.
        2. The valid space for the actually copied data is [ceil16(8), ceil16(24)] = [16, 32], 2 fractals in total.

  Explicitly configure compact=0: Data is laid out by shape=[64,64].

     0   16   32   48   64  <- column
   0 ┌────┬────┬────┬────┐
     | D1 | D2 |    |    |   D1, D2 = two valid data fractals
  16 ├────┼────┼────┼────┤
     |    |    |    |    |   Spacing between adjacent columns = 64 rows = 4 fractals = 0x800
  32 +----+----+----+----+   D1 start address 0x000, D2 start address 0x800
     │    │    │    │    │
  48 ├────┼────┼────┼────┤
     │    │    │    │    │
  64 └────┴────┴────┴────┘

  Configure compact=1: Data is laid out contiguously within the valid space [16,32].

     0   16   32
   0 +----+----+          Spacing between adjacent columns = 16 rows = 1 fractal = 0x200
     | D1 | D2 |          D1 start address 0x000, D2 start address 0x200
  16 └────┴────┘
     ┌─────────────────────┐
     | Remaining space of the declaration, idle |   <- The buffer is still allocated by shape.
     └─────────────────────┘
```

### Data Layout in RowPlusOne Compact Mode

```text
  Example: A UB tile has physical shape=[64, 64] and NZ format.

  Configure compact=1: Fractal columns are connected end to end.

     ┌────┬────┬────┐
     | D1 | D2 | D3 |   64 rows per column
     └────┴────┴────┘
       ↑    ↑    ↑
     Start address spacing = 64 rows, and the start of each column falls on the same bank.


  Configure compact=2: One extra row is reserved for each column.

     ┌─────┬─────┬─────┐
     | D1  | D2  | D3  |   64 rows of data per column
     | --- | --- | --- | <- One extra row at the end of each column (placeholder)
     └─────┴─────┴─────┘
       ↑     ↑     ↑
     Start address spacing = 65 rows, and the start of each column is offset by one row in turn, falling on different banks.
```

### Convolution Tile (ConvTile)

When shape is multi-dimensional (rank > 2) and layout is a convolution layout (NC1HWC0, NDC1HWC0, FRACTAL_Z, FRACTAL_Z_3D), the tile is a **convolution data tile (ConvTile)**: multi-dimensional, can only be placed in L1 (target_memory=MemorySpace.Mat), and its shape is determined by the layout.

| layout | shape (dimension semantics) | Constraint |
|---|---|---|
| NC1HWC0 | [N, C1, H, W, C0] (5D, fmap) | Last dimension C0 = 32B / sizeof(dtype) |
| NDC1HWC0 | [N, D, C1, H, W, C0] (6D, 3D fmap) | Last dimension C0 = 32B / sizeof(dtype) |
| FRACTAL_Z | [C1HW, N/16, 16, C0] (4D) or [C1, H, W, N, C0] (5D, weight) | Last dimension C0 is the same as above. In 4D, the second-to-last dimension is fixed to 16, and the third-to-last dimension is the packed N/16 quotient (must be filled in with upward rounding). In 5D, the second-to-last dimension N must be a multiple of 16. |
| FRACTAL_Z_3D | [C1DHW, N/16, 16, C0] (4D, 3D weight) | Second-to-last dimension is fixed to 16. Last dimension C0 is the same as above. |

Supported dtypes: DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FP8E4M3FN, DT_FP8E5M2, DT_FP16, DT_BF16, DT_FP32.

```python
import pypto_pro.language as pl

# fmap: NC1HWC0 = [N, C1, H, W, C0], C0 = 16 for FP16
fmap_type = pl.TileType(shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
# weight: FRACTAL_Z = [C1HW, N/16, 16, C0]
wgt_type = pl.TileType(shape=[64, 4, 16, 16], dtype=pl.DT_FP16,
                       target_memory=pl.MemorySpace.Mat, layout=pl.FRACTAL_Z)

# ConvTile can use make_tile_group for multi-buffer allocation (addresses are L1 byte offsets).
fmap_buf = pl.make_tile_group(type=fmap_type, addrs=0x00000, depth=2, mutex_ids="auto")
wgt_buf = pl.make_tile_group(type=wgt_type, addrs=0x20000, depth=2, mutex_ids="auto")
```

Constraints:

- ConvTile can **only** be declared in L1 (MemorySpace.Mat). Other memory spaces will report an error.
- ConvTile does not accept the fractal and pad parameters, and compact only accepts the default value (normal): fractal/pad/compact are concepts of 2-D tiles, and the pto::ConvTile template itself does not support them.
- **valid_shape (optional)**: Each dimension takes a compile-time positive integer (static valid dimension, not exceeding the corresponding dimension of shape) or -1 (dynamic valid dimension). Omitting valid_shape is equivalent to all -1 (dynamic mode), consistent with the default of 2-D tiles. In this case, ConvTile is constructed in fully dynamic valid shape mode, and each dimension is set at runtime through pypto_pro.language.set_validshape, with the value range of each dimension being (0, N] (N is the declared length of the corresponding dimension; ConvTile has no zero-width empty valid area semantics, unlike the fillpad scenario of 2-D tiles). When a dynamic dimension is not set, it falls back to the declared dimension (GetValidShape(i)==GetShape(i)), behaving the same as when no valid shape is set. When the declaration contains any static valid dimension, the tile cannot be set at runtime.
- **A multi-dimensional shape must be used with a convolution layout**: A multi-dimensional shape with a non-convolution layout will report an error (a normal 2-D tile has no multi-dimensional form).
- Multiple make_tile_group declarations can be made for the same layer of a ConvTile (the L1/Cube layer and the L0A/L0B/L0C layers are declared separately). Addresses are given as byte offsets in each memory space, and mutex_ids="auto" (requires `@pl.jit(auto_mutex=True)`) inserts same-core synchronization.
- This API only provides the **declaration and allocation** of ConvTile (including the declaration and runtime setting of valid_shape metadata). The data copy and expansion of ConvTile are completed by the supporting APIs: for convolution copy from GM to L1 (the valid copy range is determined by valid_shape), see [pypto_pro.language.load](../memory_data_movement/load.md); for im2col expansion of the feature map window, see [pypto_pro.language.img2col](../memory_data_movement/img2col.md); for convolution weight extraction, see [pypto_pro.language.move](../memory_data_movement/move.md); for writing out results, see [pypto_pro.language.store](../memory_data_movement/store.md).

## Return Value

Returns a Tile type description object. This object only stores the tile's shape, dtype, memory space, and layout attributes, and does not allocate on-chip memory. It must be passed to make_tile or make_tile_group to create the actual tile.

## Examples

TileType only describes the tile specification. The actual buffer is created by make_tile or make_tile_group.

### Default UB Tile

```python
import pypto_pro.language as pl

# target_memory defaults to MemorySpace.Vec.
vec_type = pl.TileType(shape=[64, 128], dtype=pl.DT_FP16)
```

### Tiles in Cube Memory Spaces

```python
import pypto_pro.language as pl

# Tile in L0A Buffer: The default layout of Left is NZ, which can also be explicitly specified.
left_type = pl.TileType(
    shape=[64, 128], dtype=pl.DT_FP16,
    target_memory=pl.MemorySpace.Left, layout=pl.NZ,
)

# Transposed fractal tile in L1 Buffer: Mat supports explicitly specifying ZN.
mat_zn_type = pl.TileType(
    shape=[128, 128], dtype=pl.DT_FP16,
    target_memory=pl.MemorySpace.Mat, layout=pl.ZN,
)

# Tile in L0C Buffer: FP32 Acc automatically takes 1024 when fractal is not specified.
acc_type = pl.TileType(
    shape=[64, 128], dtype=pl.DT_FP32,
    target_memory=pl.MemorySpace.Acc,
)
```

### Dynamic Tail Block Tile

```python
import pypto_pro.language as pl

# valid_shape=[-1, -1]: Set the actual valid shape at runtime through set_validshape.
# compact=1: Interpret the dynamic tail block compactly by the valid window in the load, move, and matmul paths.
tail_type = pl.TileType(
    shape=[64, 128], dtype=pl.DT_FP16,
    target_memory=pl.MemorySpace.Vec,
    valid_shape=[-1, -1], compact=1,
)
```

### compact = 1 Row-Direction Tail Block

```python
import os
import pypto_pro.language as pl
import torch

DEVICE = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
TILE = 128
M_TAIL = 72

@pl.jit(auto_mutex=True)
def matmul_m_tail(
    a: pl.Tensor[[TILE, TILE], pl.DT_FP16],
    b: pl.Tensor[[TILE, TILE], pl.DT_FP16],
    out: pl.Tensor[[M_TAIL, TILE], pl.DT_FP32],
):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ, valid_shape=[-1, -1],
        ),
        addrs=0x0,
        mutex_ids=[0],
    )
    b_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ
        ),
        addrs=0x10000,
        mutex_ids=[1],
    )
    # L0A Buffer: matmul always reads data by compact layout, and compact=1 makes move write with the same span.
    a_l0a = pl.make_tile_group(
        type=pl.TileType(
            shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left,
            layout=pl.NZ, valid_shape=[-1, -1], compact=1,
        ),
        addrs=0x0,
        mutex_ids=[2],
    )
    b_l0b = pl.make_tile_group(
        type=pl.TileType(
            shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN
        ),
        addrs=0x0,
        mutex_ids=[3],
    )
    # L0C Buffer: matmul always writes data by compact layout, and compact=1 makes store read with the same span.
    c_l0c = pl.make_tile_group(
        type=pl.TileType(
            shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ, fractal=1024, valid_shape=[-1, -1], compact=1,
        ),
        addrs=0x0,
        mutex_ids=[4],
    )
    with pl.section_cube():
        cur_a = a_l1.current()
        cur_b = b_l1.current()
        al = a_l0a.current()
        br = b_l0b.current()
        ac = c_l0c.current()
        pl.set_validshape(al, [M_TAIL, TILE])
        pl.set_validshape(ac, [M_TAIL, TILE])
        pl.load(cur_a, a, [0, 0])
        pl.load(cur_b, b, [0, 0])
        pl.move(al, cur_a)
        pl.move(br, cur_b)
        pl.matmul(ac, al, br)
        pl.store(out, ac, [0, 0])

if __name__ == "__main__":
    torch.npu.set_device(DEVICE)
    torch.manual_seed(42)
    a = torch.randn([TILE, TILE], device=DEVICE, dtype=torch.float16)
    b = torch.randn([TILE, TILE], device=DEVICE, dtype=torch.float16)
    out = torch.zeros([M_TAIL, TILE], device=DEVICE, dtype=torch.float32)

    matmul_m_tail(a, b, out)
    torch.npu.synchronize()

    ref = torch.matmul(a[:M_TAIL, :].float(), b.float())
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    print(f"max diff = {(out - ref).abs().max().item()}")
```

### Tail Block Concatenation Handling for Multiple Tiles

```python
import os
import pypto_pro.language as pl
import torch

@pl.jit(auto_mutex=True)
def matmul_wide_alias(
    x: pl.Tensor[[64, 128], pl.DT_FP16],
    y: pl.Tensor[[128, 128], pl.DT_FP16],
    out: pl.Tensor[[40, 128], pl.DT_FP32],
):
    x_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ
        ),
        addrs=0x00000,
        mutex_ids=[0],
    )
    y_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ
        ),
        addrs=0x10000,
        mutex_ids=[1],
    )
    x_l0a = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ, compact=0
        ),
        addrs=0x0000,
        mutex_ids=[2, 3],
    )
    # Alias: Same base address, used as the left operand of matmul.
    x_wide = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ
        ),
        addrs=0x0000,
        mutex_ids=[[2, 3]],
    )
    y_l0b = pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN
        ),
        addrs=0x0000,
        mutex_ids=[4],
    )
    c_l0c = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ, fractal=1024, valid_shape=[-1, -1], compact=0,
        ),
        addrs=0x0000,
        mutex_ids=[5],
    )

    with pl.section_cube():
        cur_x = x_l1.current()
        cur_y = y_l1.current()
        br = y_l0b.current()
        ac = c_l0c.current()

        pl.load(cur_x, x, [0, 0])
        pl.load(cur_y, y, [0, 0])
        pl.move(br, cur_y)

        # The two tiles in the L0A Buffer explicitly set compact=0 and do not call set_validshape. Data is copied in full to ensure that the data layout in the concatenated entire L0A Buffer is contiguous.
        al_1 = x_l0a.next()
        pl.move(al_1, cur_x, [0, 0])
        al_2 = x_l0a.next()
        pl.move(al_2, cur_x, [0, 64])

        al = x_wide.next()
        pl.matmul(ac, al, br)

        # The L0C Buffer explicitly sets compact=0, and store copies data in the matmul write format. set_validshape controls the amount of data copied.
        pl.set_validshape(ac, [40, 128])
        pl.store(out, ac, [0, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    torch.manual_seed(42)

    x = torch.randn([64, 128], device=device, dtype=torch.float16)
    y = torch.eye(128, device=device, dtype=torch.float16)
    out = torch.zeros([40, 128], device=device, dtype=torch.float32)

    matmul_wide_alias(x, y, out)
    torch.npu.synchronize()

    ref = x[:40, :].float()
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    print(f"wide alias matmul passed, max diff = {(out - ref).abs().max().item()}")
```
