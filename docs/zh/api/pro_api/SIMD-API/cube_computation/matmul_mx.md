# pypto_pro.language.matmul_mx

## 产品支持情况

<!-- npu="960" id5 -->
- Ascend 960DT系列产品：支持
<!-- end id5 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：不支持
<!-- end id3 -->

## 功能说明

完成带量化系数的矩阵乘法：

$$
C_{M \times N} = \left(\mathrm{scale\_a}_{M \times (K/32)} \otimes A_{M \times K}\right) \times \left(\mathrm{scale\_b}_{(K/32) \times N} \otimes B_{K \times N}\right) + \mathrm{bias}_{1 \times N}
$$

其中，⊗表示广播乘法。A、B沿K维度每连续32个元素分为一组，每组中的元素分别共享scale_a、scale_b中的一个量化系数，因此公式中量化系数矩阵的列数和行数为K/32。其他分组方式见[约束说明](#约束说明)。bias沿M维广播；未传入bias_tile时，bias项为0。

## 函数原型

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

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| dst_tile | 输出 | 目的操作数，Tile类型，存储空间为L0C Buffer，形状为[M, N]，数据类型为DT_FP32，layout必须为NZ。 |
| lhs_tile | 输入 | 源操作数（A，左矩阵），Tile类型，存储空间为L0A Buffer，形状为[M, K]，layout必须为NZ，K必须与rhs_tile的K维一致且为64的倍数。支持的数据类型组合因产品而异，详见[约束说明](#约束说明)。 |
| rhs_tile | 输入 | 源操作数（B，右矩阵），Tile类型，存储空间为L0B Buffer，形状为[K, N]，layout必须为ZN，K必须与lhs_tile的K维一致且为64的倍数。支持的数据类型组合因产品而异，详见[约束说明](#约束说明)。 |
| scale_a | 输入 | 源操作数（左量化系数矩阵），Tile类型，存储空间为L0A_MX Buffer，数据类型为DT_FP8E8M0，形状为[M, K/32]，layout默认且仅支持ZZ，fractal默认且仅支持32。每个量化系数对应A矩阵K方向连续32个元素。lhs_tile为DT_HF4时，量化系数Tile的数据类型为DT_UINT8、形状为[M, K/64×4]，详见[约束说明](#约束说明)。 |
| scale_b | 输入 | 源操作数（右量化系数矩阵），Tile类型，存储空间为L0B_MX Buffer，数据类型为DT_FP8E8M0，形状为[K/32, N]，layout默认且仅支持NN，fractal默认且仅支持32。每个量化系数对应B矩阵K方向连续32个元素。rhs_tile为DT_HF4时，量化系数Tile的数据类型为DT_UINT8、形状为[K/64×4, N]，详见[约束说明](#约束说明)。 |
| bias_tile | 输入 | 源操作数（可选偏置），Tile类型，存储空间为BiasTable Buffer，数据类型仅支持DT_FP32，形状为[1, N]，layout默认且仅支持ND。偏置沿M维广播。 |
| phase | 输入 | 可选，L0C Buffer写阶段的unitFlag模式，[pypto_pro.language.AccPhase](../basic_data_structures/AccPhase.md)类型；不传时由框架自动插入软件同步。用于控制矩阵计算与L0C Buffer数据搬出之间的unitFlag同步，与[pypto_pro.language.STPhase](../basic_data_structures/STPhase.md)的配合方式见[Cube计算进阶](../../../../guide/programming_guide/pro/development/advanced_programming/cube_computation_advanced_usage.md)。 |

## 约束说明

- lhs_tile/rhs_tile必须为整块L0A Buffer/L0B Buffer Tile：不支持传入子块切片（如`lhs_tile[0:16, 0:16]`）。子块可先用pypto_pro.language.move搬到整块L0 Buffer，再参与pypto_pro.language.matmul_mx。
- 数据类型约束：

  | lhs_tile（L0A Buffer） | rhs_tile（L0B Buffer） | dst_tile（L0C Buffer） |
  |---|---|---|
  | DT_FP8E4M3FN | DT_FP8E4M3FN | DT_FP32 |
  | DT_FP8E4M3FN | DT_FP8E5M2 | DT_FP32 |
  | DT_FP8E5M2 | DT_FP8E4M3FN | DT_FP32 |
  | DT_FP8E5M2 | DT_FP8E5M2 | DT_FP32 |
  | DT_FP4E2M1 | DT_FP4E2M1 | DT_FP32 |
  | DT_FP4E2M1 | DT_FP4E1M2 | DT_FP32 |
  | DT_FP4E1M2 | DT_FP4E2M1 | DT_FP32 |
  | DT_FP4E1M2 | DT_FP4E1M2 | DT_FP32 |

<!-- npu="960" id4 -->
- Ascend 960DT系列产品：除上表所列组合外，还支持以下数据类型组合：

  | lhs_tile（L0A Buffer） | rhs_tile（L0B Buffer） | dst_tile（L0C Buffer） |
  |---|---|---|
  | DT_FP16 | DT_FP4E2M1 | DT_FP32 |
  | DT_BF16 | DT_FP4E2M1 | DT_FP32 |
  | DT_FP8E4M3FN | DT_FP4E2M1 | DT_FP32 |
  | DT_FP8E4M3FN | DT_HF4 | DT_FP32 |
  | DT_FP16 | DT_HF4 | DT_FP32 |
  | DT_BF16 | DT_HF4 | DT_FP32 |
  | DT_HF4 | DT_HF4 | DT_FP32 |

  使用上述组合时，还须满足以下约束：

  lhs_tile或rhs_tile为DT_HF4时，每个HiFloat4量化系数对应K方向连续64个数据元素，由4个DT_UINT8元素组成（打包编码ea、eb、ec）；对应量化系数Tile的数据类型和形状如下表所示。未使用DT_HF4的一侧，量化系数的数据类型和形状与参数说明一致。

  | 条件 | 量化系数Tile | 数据类型 | 形状 |
  |---|---|---|---|
  | lhs_tile为DT_HF4 | scale_a | DT_UINT8 | [M, K/64×4] |
  | rhs_tile为DT_HF4 | scale_b | DT_UINT8 | [K/64×4, N] |

  DT_HF4_SCALE类型的量化系数从GM加载时，GM Tensor的layout和形状如下表所示。搬运约束见[pypto_pro.language.load](../memory_data_movement/load.md)、[pypto_pro.language.load_tile](../memory_data_movement/load_tile.md)和[pypto_pro.language.move](../memory_data_movement/move.md)。

  | 量化系数GM Tensor | layout | 形状 | 数据类型 |
  |---|---|---|---|
  | 左量化系数 | HIF4_SCALE_ND | [K/64, M] | DT_HF4_SCALE |
  | 右量化系数 | HIF4_SCALE_DN | [K/64, N] | DT_HF4_SCALE |
  | 左量化系数（uint8分形patch） | HIF4_A_ZZ | [M, K/64×4] | DT_UINT8 |
  | 右量化系数（uint8分形patch） | HIF4_B_NN | [K/64×4, N] | DT_UINT8 |

  - 两种编码搬到L1 Buffer后均得到uint8量化系数Tile（A侧ZZ、B侧NN，fractal=32）。
  - HIF4_B_NN的行维必须是K/64×4、列维为N，不能写成[N, K/64×4]，否则结果错误。
  - 四个HIF4_*布局均不支持通过降序order转置。
  - lhs_tile为DT_FP16或DT_BF16时，A侧不使用量化系数，scale_a不生效；接口仍要求传入scale_a，其数据类型须为DT_FP8E8M0、形状为[M, K/32]，元素值建议填E8M0编码127（单位缩放1.0）。
  - HiFloat4矩阵乘的M、N须为16的倍数；DT_HF4每字节打包两个4位元素。使用DT_HF4的一侧，Host侧缓冲按尾轴减半的uint8存储（lhs_tile为DT_HF4时A为[M, K/2]，rhs_tile为DT_HF4时B为[K, N/2]）；另一侧保持其自身数据类型和形状。Kernel参数仍声明为对应的数据类型及逻辑形状[M, K]、[K, N]。

<!-- end id4 -->

- 量化系数Tile与A/B矩阵Tile必须满足以下地址关系：

  ```text
  addr(scale_a) = addr(lhs_tile) >> 4
  addr(scale_b) = addr(rhs_tile) >> 4
  ```

  框架在A/B矩阵与量化系数Tile地址均为静态常量时校验上述关系；使用多组L0A Buffer/L0B Buffer Tile时，每组地址均需满足上述关系。地址不满足上述关系时计算结果可能错误。

## 返回值说明

无。

## 调用示例

### MXFP8矩阵乘

下面计算C[128, 128] = A[128, 128] @ B[128, 128]。A和B的K方向均包含4个量化系数分组，因此scale_a/scale_b Tile的逻辑形状分别为[128, 4]和[4, 128]，GM中Tensor的声明形状（含尾随物理phase轴2）分别为[128, 2, 2]和[2, 128, 2]。尾轴2为物理phase轴，搬运时不能出现在order中；示例中的order=[0, 1]表示选择phase轴之前的两个维度并保持升序，详见[pypto_pro.language.load](../memory_data_movement/load.md)。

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

    # E4M3编码0x38、E5M2编码0x3C均表示1.0；E8M0编码127表示缩放值1.0。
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

### 带Bias的MXFP8矩阵乘

下面计算C[64, 64] = A[64, 64] @ B[64, 64] + bias[1, 64]。bias从GM搬入L1 Buffer后，再搬入BiasTable Buffer并参与矩阵乘。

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

    # E4M3编码0x38、E5M2编码0x3C均表示1.0；E8M0编码127表示缩放值1.0。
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

### 带Bias的MXFP4矩阵乘

下面计算C[128, 128] = A[128, 128] @ B[128, 128] + bias[1, 128]。A和B的K方向均包含4个量化系数分组，因此scale_a/scale_b Tile的逻辑形状分别为[128, 4]和[4, 128]，GM中Tensor的声明形状（含尾随物理phase轴2）分别为[128, 2, 2]和[2, 128, 2]。FP4矩阵在运行时以uint8存储，每字节打包两个FP4元素；bias使用DT_FP32并搬入BiasTable Buffer。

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

    # E2M1编码0x2、E1M2编码0x4均表示1.0；E8M0编码127表示缩放值1.0。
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

<!-- npu="960" id6 -->

### HiFloat4矩阵乘（Ascend 960DT系列产品）

下面计算C[64, 64] = A[64, 64] @ B[64, 64]，展示DT_HF4的打包输入以及HIF4_SCALE_ND/HIF4_SCALE_DN量化系数布局。Host侧A/B缓冲为尾轴减半的uint8打包数据，scale_a/scale_b为DT_HF4_SCALE类型的Tensor，每个元素是一个4字节的量化系数。

```python
import os
import pypto_pro.language as pl
import torch

TILE = 64
HF4_SCALE_K = TILE // 64


@pl.jit(auto_mutex=True)
def hif4_matmul_kernel(
    a: pl.Tensor[[TILE, TILE], pl.DT_HF4],
    b: pl.Tensor[[TILE, TILE], pl.DT_HF4],
    scale_a: pl.Tensor[[HF4_SCALE_K, TILE], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_ND],
    scale_b: pl.Tensor[[HF4_SCALE_K, TILE], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_DN],
    out: pl.Tensor[[TILE, TILE], pl.DT_FP32],
):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_HF4,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x00000, mutex_ids=[0])
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_HF4,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x10000, mutex_ids=[1])
    scale_a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, HF4_SCALE_K * 4], dtype=pl.DT_UINT8,
                         target_memory=pl.MemorySpace.Mat, layout=pl.ZZ, fractal=32),
        addrs=0x20000, mutex_ids=[2])
    scale_b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[HF4_SCALE_K * 4, TILE], dtype=pl.DT_UINT8,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NN, fractal=32),
        addrs=0x21000, mutex_ids=[3])
    a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_HF4,
                         target_memory=pl.MemorySpace.Left, layout=pl.NZ),
        addrs=0x0000, mutex_ids=[4])
    b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_HF4,
                         target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0x0000, mutex_ids=[5])
    scale_a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, HF4_SCALE_K * 4], dtype=pl.DT_UINT8,
                         target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ),
        addrs=0x0000, mutex_ids=[6])
    scale_b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[HF4_SCALE_K * 4, TILE], dtype=pl.DT_UINT8,
                         target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN),
        addrs=0x0000, mutex_ids=[7])
    acc = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024),
        addrs=0x0000, mutex_ids=[8])

    with pl.section_cube():
        al1 = a_l1.current()
        bl1 = b_l1.current()
        sal1 = scale_a_l1.current()
        sbl1 = scale_b_l1.current()
        al0 = a_l0.current()
        bl0 = b_l0.current()
        sal0 = scale_a_l0.current()
        sbl0 = scale_b_l0.current()
        ac = acc.current()
        pl.load(al1, a, [0, 0])
        pl.load(bl1, b, [0, 0])
        pl.load(sal1, scale_a, [0, 0])
        pl.load(sbl1, scale_b, [0, 0])
        pl.move(al0, al1, offset=[0, 0])
        pl.move(bl0, bl1, offset=[0, 0])
        pl.move(sal0, sal1, offset=[0, 0])
        pl.move(sbl0, sbl1, offset=[0, 0])
        pl.matmul_mx(ac, al0, bl0, sal0, sbl0)
        pl.store(out, ac, [0, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)

    # 0x44表示两个HF4元素编码均为0x4（1.0）；scale word 0xFFFFFFB5的缩放因子为0.625。
    a = torch.full([TILE, TILE // 2], 0x44, dtype=torch.uint8, device=device)
    b = torch.full([TILE, TILE // 2], 0x44, dtype=torch.uint8, device=device)
    scale_a = torch.full([HF4_SCALE_K, TILE], -75, dtype=torch.int32, device=device)
    scale_b = torch.full([HF4_SCALE_K, TILE], -75, dtype=torch.int32, device=device)
    out = torch.zeros([TILE, TILE], dtype=torch.float32, device=device)

    hif4_matmul_kernel(a, b, scale_a, scale_b, out)
    torch.npu.synchronize()

    ref = torch.full([TILE, TILE], 25.0, dtype=torch.float32, device=device)
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
    print(f"max diff = {(out - ref).abs().max().item()}")
```
<!-- end id6 -->
