# pypto_pro.language.fillpad

<!-- md-trans-meta sourceCommit=314425bec8cc20d3d4feb22a310b695ca0365a66 translatedAt=2026-12-08T01:33:24.532Z pushedAt=2026-12-21T06:38:38.158Z nl=2 -->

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

Retains valid data and fills the padding area of the Tile for tail block padding. For mode description, see [pypto_pro.language.FillPadMode](../basic_data_structures/FillPadMode.md).

## Prototype

```python
pypto_pro.language.fillpad(out: Tile, src: Tile, *, mode: FillPadMode=FillPadMode.NORMAL) -> None
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| out | Output | Destination tile, located in UB or L1 Buffer, supporting 4-, 8-, 16-, and 32-bit storage types. For specific constraints, see [Constraints](#constraints). |
| src | Input | Source Tile, which must be in the same Buffer as out, with the same element bit width as out. For specific constraints, see [Constraints](#constraints). |
| mode | Input| (Optional) [pypto_pro.language.FillPadMode](../basic_data_structures/FillPadMode.md) enumeration value. The default value is FillPadMode.NORMAL. It must be determined at compile time.|

## Return Value

None

## Constraints

### UB Tile

- **out.pad** must be configured to **TilePad.zero**, **TilePad.max**, or **TilePad.min**.
- Within the valid rows of **src**, pad to the end of the physical columns of **out**, and then fill all subsequent rows up to the valid row count of **out**.
- The valid row count of **src** must not exceed the valid row count of **out**. **NORMAL** and **INPLACE** require the same physical shape, and **INPLACE** also requires sharing the same address. **EXPAND** requires that the physical shape of each dimension of the target is not smaller than that of the source.

### L1 Buffer Tile

- Only **NORMAL** is supported, and the source and target Tile types must be consistent.
- **pad** only supports **TilePad.null** and **TilePad.zero**, both of which perform zero padding.
- Only performs in-place zero padding according to the valid shape of **out**, without copying **src**.
- Performs zero padding on the tail rows and right-side column blocks in 32-byte whole blocks, without clearing the padding within the last block of valid rows.

## Examples

### NORMAL Mode

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def fillpad_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 8], pl.DT_INT32],
):
    src_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    dst_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero)
    src = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst = pl.make_tile_group(type=dst_type, addrs=0x0100, mutex_ids=[1])
    with pl.section_vector():
        cur_src = src.current()
        cur_dst = dst.current()
        pl.set_validshape(cur_src, [5, 7])
        pl.load(cur_src, x, [0, 0])
        pl.fillpad(cur_dst, cur_src)
        pl.store(z, cur_dst, [0, 0])
```

### EXPAND Mode

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def fillpad_expand_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 16], pl.DT_INT32],
):
    src_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    dst_type = pl.TileType(shape=[8, 16], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero)
    src = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst = pl.make_tile_group(type=dst_type, addrs=0x0100, mutex_ids=[1])
    with pl.section_vector():
        cur_src = src.current()
        cur_dst = dst.current()
        pl.set_validshape(cur_src, [5, 7])
        pl.load(cur_src, x, [0, 0])
        pl.fillpad(cur_dst, cur_src, mode=pl.FillPadMode.EXPAND)
        pl.store(z, cur_dst, [0, 0])
```

### INPLACE Mode

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def fillpad_inplace_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 8], pl.DT_INT32],
):
    src_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec,
                           pad=pl.TilePad.zero, valid_shape=[-1, -1])
    dst_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero)
    src = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst = pl.make_tile_group(type=dst_type, addrs=0x0000, mutex_ids=[1])
    with pl.section_vector():
        cur_src = src.current()
        cur_dst = dst.current()
        pl.set_validshape(cur_src, [5, 7])
        pl.load(cur_src, x, [0, 0])
        pl.fillpad(cur_dst, cur_src, mode=pl.FillPadMode.INPLACE)
        pl.store(z, cur_dst, [0, 0])
```
