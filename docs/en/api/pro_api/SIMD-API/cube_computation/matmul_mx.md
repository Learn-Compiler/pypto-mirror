# pypto_pro.language.matmul_mx

<!-- md-trans-meta sourceCommit=73da53b27eb1d834015e7e52b69405d1a6ca2906 translatedAt=2026-12-08T01:24:38.350Z pushedAt=2026-12-21T06:38:38.149Z nl=2 -->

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

Performs cube multiplication with scaling coefficients:

$$
C_{M \times N} = \left(\mathrm{scale\_a}_{M \times (K/32)} \otimes A_{M \times K}\right) \times \left(\mathrm{scale\_b}_{(K/32) \times N} \otimes B_{K \times N}\right) + \mathrm{bias}_{1 \times N}
$$

Here, ⊗ indicates broadcast multiplication. A and B share one scaling coefficient from scale_a and scale_b respectively for every 32 contiguous elements along the K dimension. The bias is broadcast along the M dimension; when bias_tile is not passed, the bias term is 0.

## Prototype

```python
pypto_pro.language.matmul_mx(
    dst_tile: Tile,
    lhs_tile: Tile,
    rhs_tile: Tile,
    /,
    scale_a: Tile,
    scale_b: Tile,
    bias_tile: Optional[Tile] = None,
    *,
    phase: Optional[AccPhase] = None,
) -> None
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| dst_tile | Output | Destination operand of Tile type, stored in the L0C Buffer, with shape [M, N], data type DT_FP32, and layout NZ. |
| lhs_tile | Input | Source operand (A, left cube) of Tile type, stored in the L0A Buffer, with shape [M, K]. The supported data types are DT_FP8E4M3FN, DT_FP8E5M2, DT_FP4E2M1, and DT_FP4E1M2. The layout must be NZ. K must be consistent with the K dimension of rhs_tile and be a multiple of 64. |
| rhs_tile | Input | Source operand (B, right cube) of Tile type, stored in the L0B Buffer, with shape [K, N]. The supported data types are DT_FP8E4M3FN, DT_FP8E5M2, DT_FP4E2M1, and DT_FP4E1M2. The data type may differ from that of lhs_tile, but both must be selected from DT_FP8E4M3FN and DT_FP8E5M2, or both from DT_FP4E2M1 and DT_FP4E1M2. The layout must be ZN. K must be consistent with the K dimension of lhs_tile and be a multiple of 64. |
| scale_a | Input | Source operand (left scaling coefficient cube) of Tile type, stored in the L0A_MX Buffer, with data type DT_FP8E8M0 and shape [M, K/32]. The layout defaults to and only supports ZZ, and the fractal defaults to and only supports 32. Each scaling coefficient corresponds to 32 contiguous elements of the A cube along the K direction. |
| scale_b | Input | Source operand (right scaling coefficient cube) of Tile type, stored in the L0B_MX Buffer, with data type DT_FP8E8M0 and shape [K/32, N]. The layout defaults to and only supports NN, and the fractal defaults to and only supports 32. Each scaling coefficient corresponds to 32 contiguous elements of the B cube along the K direction. |
| bias_tile | Input | Source operand (optional bias) of Tile type, stored in the BiasTable Buffer, with data type DT_FP32 and shape [1, N]. The layout defaults to and only supports ND. The bias is broadcast along the M dimension. |
| phase | Input | K-dimension block accumulation phase of [pypto_pro.language.AccPhase](../basic_data_structures/AccPhase.md) type. Optional. Used to control the UnitFlag synchronization between the cube computation and the L0C Buffer data move-out. For how it works with [pypto_pro.language.STPhase](../basic_data_structures/STPhase.md), see [Advanced Cube Computation](../../../../guide/programming_guide/pro/development/advanced_programming/cube_computation_advanced_usage.md). |

## Constraints

- The scaling coefficient Tile and the A/B cube Tile must satisfy the following hardware address relationship:

  ```text
  addr(scale_a) = addr(lhs_tile) >> 4
  addr(scale_b) = addr(rhs_tile) >> 4
  ```

  The hardware locates scale_a/scale_b based on the first address of the A/B cube. If the address does not satisfy the above relationship, the computation result may be incorrect.

## Return Value

None

## Examples

### MXFP8 Matrix Multiplication

The following computation calculates C[128, 128] = A[128, 128] @ B[128, 128]. Both the K directions of A and B contain four scaling coefficient groups, so the logical shapes of the scale_a/scale_b Tiles are [128, 4] and [4, 128] respectively, and the physical shapes of the Tensors in GM are [128, 2, 2] and [2, 128, 2] respectively.

```python
import os
import pypto_pro.language as pl
import torch

TILE = 128
SCALE_K = TILE // 32


@pl.jit(auto_mutex=True)
def mxfp8_matmul_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP8E4M3FN],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP8E5M2],
    scale_a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, 2], pl.DT_FP8E8M0],
    scale_b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, 2], pl.DT_FP8E8M0],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP8E4M3FN,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x00000, mutex_ids=[0])
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP8E5M2,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x10000, mutex_ids=[1])
    scale_a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, SCALE_K], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.Mat, layout=pl.ZZ),
        addrs=0x20000, mutex_ids=[2])
    scale_b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[SCALE_K, TILE], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NN),
        addrs=0x21000, mutex_ids=[3])
    a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP8E4M3FN,
                         target_memory=pl.MemorySpace.Left, layout=pl.NZ),
        addrs=0x0000, mutex_ids=[4])
    b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP8E5M2,
                         target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0x0000, mutex_ids=[5])
    scale_a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, SCALE_K], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ),
        addrs=0x0000, mutex_ids=[6])
    scale_b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[SCALE_K, TILE], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN),
        addrs=0x0000, mutex_ids=[7])
    acc = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024),
        addrs=0x0000, mutex_ids=[8])

    with pl.section_cube():
        al1, bl1 = a_l1.current(), b_l1.current()
        sal1, sbl1 = scale_a_l1.current(), scale_b_l1.current()
        al0, bl0 = a_l0.current(), b_l0.current()
        sal0, sbl0 = scale_a_l0.current(), scale_b_l0.current()
        ac = acc.current()
        pl.load(al1, a, [0, 0])
        pl.load(bl1, b, [0, 0])
        pl.load(sal1, scale_a, [0, 0, 0], order=[0, 1])
        pl.load(sbl1, scale_b, [0, 0, 0], order=[0, 1])
        pl.move(al0, al1)
        pl.move(bl0, bl1)
        pl.move(sal0, sal1)
        pl.move(sbl0, sbl1)
        pl.matmul_mx(ac, al0, bl0, sal0, sbl0)
        pl.store(out, ac, [0, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)

    # E4M3 encoding 0x38 and E5M2 encoding 0x3C both indicate 1.0; E8M0 encoding 127 represents the scaling value 1.0.
    a = torch.full([TILE, TILE], 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn).to(device)
    b = torch.full([TILE, TILE], 0x3C, dtype=torch.uint8).view(torch.float8_e5m2).to(device)
    scale_a = torch.full([TILE, SCALE_K // 2, 2], 127, device=device, dtype=torch.uint8)
    scale_b = torch.full([SCALE_K // 2, TILE, 2], 127, device=device, dtype=torch.uint8)
    out = torch.zeros([TILE, TILE], device=device, dtype=torch.float32)

    mxfp8_matmul_kernel(a, b, scale_a, scale_b, out)
    torch.npu.synchronize()

    ref = torch.full([TILE, TILE], float(TILE), device=device, dtype=torch.float32)
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
    print(f"max diff = {(out - ref).abs().max().item()}")
```

### MXFP8 Matrix Multiplication with Bias

The following computation calculates C[64, 64] = A[64, 64] @ B[64, 64] + bias[1, 64]. The bias is moved in from GM to the L1 Buffer, and then moved in to the BiasTable Buffer to participate in the cube multiplication.

```python
import os
import pypto_pro.language as pl
import torch

TILE = 64
SCALE_K = TILE // 32


@pl.jit(auto_mutex=True)
def mxfp8_bias_kernel(
    a: pl.Tensor[[TILE, TILE], pl.DT_FP8E4M3FN],
    b: pl.Tensor[[TILE, TILE], pl.DT_FP8E5M2],
    scale_a: pl.Tensor[[TILE, SCALE_K // 2, 2], pl.DT_FP8E8M0],
    scale_b: pl.Tensor[[SCALE_K // 2, TILE, 2], pl.DT_FP8E8M0],
    bias: pl.Tensor[[1, TILE], pl.DT_FP32],
    out: pl.Tensor[[TILE, TILE], pl.DT_FP32],
):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP8E4M3FN,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x00000, mutex_ids=[0])
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP8E5M2,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x10000, mutex_ids=[1])
    scale_a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, SCALE_K], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.Mat, layout=pl.ZZ),
        addrs=0x20000, mutex_ids=[2])
    scale_b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[SCALE_K, TILE], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NN),
        addrs=0x21000, mutex_ids=[3])
    bias_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[1, TILE], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1),
        addrs=0x22000, mutex_ids=[4])
    a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP8E4M3FN,
                         target_memory=pl.MemorySpace.Left, layout=pl.NZ),
        addrs=0x0000, mutex_ids=[5])
    b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP8E5M2,
                         target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0x0000, mutex_ids=[6])
    scale_a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, SCALE_K], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ),
        addrs=0x0000, mutex_ids=[7])
    scale_b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[SCALE_K, TILE], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN),
        addrs=0x0000, mutex_ids=[8])
    bias_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[1, TILE], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Bias, layout=pl.ND, compact=1),
        addrs=0x0000, mutex_ids=[9])
    acc = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024),
        addrs=0x0000, mutex_ids=[10])

    with pl.section_cube():
        al1, bl1 = a_l1.current(), b_l1.current()
        sal1, sbl1 = scale_a_l1.current(), scale_b_l1.current()
        bias_mat = bias_l1.current()
        al0, bl0 = a_l0.current(), b_l0.current()
        sal0, sbl0 = scale_a_l0.current(), scale_b_l0.current()
        bias_tile = bias_l0.current()
        ac = acc.current()

        pl.load(al1, a, [0, 0])
        pl.load(bl1, b, [0, 0])
        pl.load(sal1, scale_a, [0, 0, 0], order=[0, 1])
        pl.load(sbl1, scale_b, [0, 0, 0], order=[0, 1])
        pl.load(bias_mat, bias, [0, 0])
        pl.move(al0, al1)
        pl.move(bl0, bl1)
        pl.move(sal0, sal1)
        pl.move(sbl0, sbl1)
        pl.move(bias_tile, bias_mat)
        pl.matmul_mx(ac, al0, bl0, sal0, sbl0, bias_tile)
        pl.store(out, ac, [0, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)

    # E4M3 encoding 0x38 and E5M2 encoding 0x3C both indicate 1.0; E8M0 encoding 127 represents the scaling value 1.0.
    a = torch.full([TILE, TILE], 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn).to(device)
    b = torch.full([TILE, TILE], 0x3C, dtype=torch.uint8).view(torch.float8_e5m2).to(device)
    scale_a = torch.full([TILE, SCALE_K // 2, 2], 127, device=device, dtype=torch.uint8)
    scale_b = torch.full([SCALE_K // 2, TILE, 2], 127, device=device, dtype=torch.uint8)
    bias = ((torch.arange(TILE, device=device, dtype=torch.float32) - 32) / 8).reshape(1, TILE)
    out = torch.zeros([TILE, TILE], device=device, dtype=torch.float32)

    mxfp8_bias_kernel(a, b, scale_a, scale_b, bias, out)
    torch.npu.synchronize()

    ref = torch.full([TILE, TILE], float(TILE), device=device, dtype=torch.float32) + bias
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
    print(f"max diff = {(out - ref).abs().max().item()}")
```

### MXFP4 Matrix Multiplication with Bias

The following computation calculates C[128, 128] = A[128, 128] @ B[128, 128] + bias[1, 128]. Both the K directions of A and B contain four scaling coefficient groups, so the logical shapes of the scale_a/scale_b Tiles are [128, 4] and [4, 128] respectively, and the physical shapes of the Tensors in GM are [128, 2, 2] and [2, 128, 2] respectively. The FP4 cube is stored as uint8 at runtime, with each byte packing two FP4 elements. The bias uses DT_FP32 and is moved in to the BiasTable Buffer.

```python
import os
import pypto_pro.language as pl
import torch

TILE = 128
SCALE_K = TILE // 32


@pl.jit(auto_mutex=True)
def mxfp4_bias_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP4E2M1],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP4E1M2],
    scale_a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, 2], pl.DT_FP8E8M0],
    scale_b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, 2], pl.DT_FP8E8M0],
    bias: pl.Tensor[[1, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP4E2M1,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x00000, mutex_ids=[0])
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP4E1M2,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x10000, mutex_ids=[1])
    scale_a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, SCALE_K], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.Mat, layout=pl.ZZ),
        addrs=0x20000, mutex_ids=[2])
    scale_b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[SCALE_K, TILE], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NN),
        addrs=0x21000, mutex_ids=[3])
    bias_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[1, TILE], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1),
        addrs=0x22000, mutex_ids=[4])
    a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP4E2M1,
                         target_memory=pl.MemorySpace.Left, layout=pl.NZ),
        addrs=0x0000, mutex_ids=[5])
    b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP4E1M2,
                         target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0x0000, mutex_ids=[6])
    scale_a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, SCALE_K], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ),
        addrs=0x0000, mutex_ids=[7])
    scale_b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[SCALE_K, TILE], dtype=pl.DT_FP8E8M0,
                         target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN),
        addrs=0x0000, mutex_ids=[8])
    bias_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[1, TILE], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Bias, layout=pl.ND, compact=1),
        addrs=0x0000, mutex_ids=[9])
    acc = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024),
        addrs=0x0000, mutex_ids=[10])

    with pl.section_cube():
        al1, bl1 = a_l1.current(), b_l1.current()
        sal1, sbl1 = scale_a_l1.current(), scale_b_l1.current()
        bias_mat = bias_l1.current()
        al0, bl0 = a_l0.current(), b_l0.current()
        sal0, sbl0 = scale_a_l0.current(), scale_b_l0.current()
        bias_tile = bias_l0.current()
        ac = acc.current()
        pl.load(al1, a, [0, 0])
        pl.load(bl1, b, [0, 0])
        pl.load(sal1, scale_a, [0, 0, 0], order=[0, 1])
        pl.load(sbl1, scale_b, [0, 0, 0], order=[0, 1])
        pl.load(bias_mat, bias, [0, 0])
        pl.move(al0, al1)
        pl.move(bl0, bl1)
        pl.move(sal0, sal1)
        pl.move(sbl0, sbl1)
        pl.move(bias_tile, bias_mat)
        pl.matmul_mx(ac, al0, bl0, sal0, sbl0, bias_tile)
        pl.store(out, ac, [0, 0])


def pack_fp4(codes: torch.Tensor) -> torch.Tensor:
    if codes.shape[-1] % 2 != 0:
        raise ValueError("FP4 packing requires an even last dimension")
    low = codes[..., 0::2] & 0x0F
    high = (codes[..., 1::2] & 0x0F) << 4
    return (low | high).contiguous()


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)

    # E2M1 encoding 0x2 and E1M2 encoding 0x4 both indicate 1.0; E8M0 encoding 127 represents the scaling value 1.0.
    a_codes = torch.full([TILE, TILE], 0x2, dtype=torch.uint8)
    b_codes = torch.full([TILE, TILE], 0x4, dtype=torch.uint8)
    a = pack_fp4(a_codes).to(device)
    b = pack_fp4(b_codes).to(device)
    scale_a = torch.full([TILE, SCALE_K // 2, 2], 127, device=device, dtype=torch.uint8)
    scale_b = torch.full([SCALE_K // 2, TILE, 2], 127, device=device, dtype=torch.uint8)
    bias = ((torch.arange(TILE, device=device, dtype=torch.float32) - 64) / 8).reshape(1, TILE)
    out = torch.zeros([TILE, TILE], device=device, dtype=torch.float32)

    mxfp4_bias_kernel(a, b, scale_a, scale_b, bias, out)
    torch.npu.synchronize()

    ref = torch.full([TILE, TILE], float(TILE), device=device, dtype=torch.float32) + bias
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
    print(f"max diff = {(out - ref).abs().max().item()}")
```
