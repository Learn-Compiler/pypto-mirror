# pypto_pro.language.Layout

<!-- md-trans-meta sourceCommit=3557696a9143e0b14d504dfc20f7736d76564044 translatedAt=2026-12-08T01:17:44.011Z pushedAt=2026-12-21T06:38:38.144Z nl=2 -->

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

Data layout enumeration, used to describe the storage form of GM tensors and the data permutation form of tiles.

- **GM Tensor** supports ND and NZ, and uses ND by default.
- **Tile** supports ND, DN, NZ, ZN, NN, and ZZ. The default value is determined by the memory space.
- **Convolution Tile (ConvTile)** supports NC1HWC0, NDC1HWC0, FRACTAL_Z, and FRACTAL_Z_3D. It must be used on a multi-dimensional tile and can only be placed in L1. See [pypto_pro.language.TileType](TileType.md).
- **Convolution GM Tensor** supports NCHW and NCDHW: layout marks of framework-native convolution data on kernel parameters. [pypto_pro.language.load](../memory_data_movement/load.md) selects the convolution transfer path according to this mark, and [pypto_pro.language.store](../memory_data_movement/store.md) uses the Fixpipe convolution write-out path according to this mark.

## Prototype

```python
PYPTO_DECLARE_ENUM(
    Layout,
    ND,
    DN,
    NZ,
    ZN,
    NN,
    ZZ,
    NC1HWC0,
    NDC1HWC0,
    FRACTAL_Z,
    FRACTAL_Z_3D,
    NCHW,
    NCDHW
)
```

## Parameters

| Parameter Value | Description |
|---|---|
| ND | Non-fractal row-major order, with the last dimension contiguous. Supported for tensors and tiles. GM tensors use ND by default, typically for normal GM tensors, UB tiles, and Fixpipe buffers. |
| DN | Non-fractal column-major order. Only supports tiles, typically for [ROWS, 1] column vectors on UB, such as the reduction result and histogram indices. |
| NZ | NZ fractal permutation. Supported for tensors and tiles, typically for GM tensors, L1 Buffer, L0A Buffer, and L0C Buffer. |
| ZN | ZN fractal permutation. Only supports tiles, typically for L0B Buffer and L1 Buffer during transposed load-in. |
| ZZ | ZZ fractal permutation. Only supports tiles, used for the layout of the left quantization scale cube in L1 Buffer and L0A_MX Buffer in MX matrix multiplication. |
| NN | NN fractal permutation. Only supports tiles, used for the layout of the right quantization scale cube in L1 Buffer and L0B_MX Buffer in MX matrix multiplication. |
| NC1HWC0 | Convolution fmap layout, with the logical shape [N, C1, H, W, C0] (5 dimensions). **Only supports convolution tiles (ConvTile)** and must be in L1 (MemorySpace.Mat), with C0 = 32B / sizeof(dtype). |
| NDC1HWC0 | 3D convolution fmap layout, with the logical shape [N, D, C1, H, W, C0] (6 dimensions). **Only supports convolution tiles** and must be in L1, with C0 the same as above. |
| FRACTAL_Z | Convolution weight layout, with the logical shape [C1HW, N/16, 16, C0] (4 dimensions) or [C1, H, W, N, C0] (5 dimensions). **Only supports convolution tiles** and must be in L1. For the 4-dimensional form, the second-to-last dimension is fixed to 16. |
| FRACTAL_Z_3D | 3D convolution weight layout, with the logical shape [C1DHW, N/16, 16, C0] (4 dimensions). **Only supports convolution tiles** and must be in L1. The second-to-last dimension is fixed to 16. |
| NCHW | 2D convolution GM tensor layout, with the logical shape [N, C, H, W] (4 dimensions), contiguous in row-major order. Marks framework native convolution input/weight data on kernel parameters: [pypto_pro.language.load](../memory_data_movement/load.md) loads it into an NC1HWC0 or FRACTAL_Z ConvTile, and [pypto_pro.language.store](../memory_data_movement/store.md) writes out the Acc cube according to this layout. It cannot be used as the layout of TileType. |
| NCDHW | 3D convolution GM tensor layout, with the logical shape [N, C, D, H, W] (5 dimensions), contiguous in row-major order. The semantics are the same as NCHW: load loads it into an NDC1HWC0 or FRACTAL_Z_3D ConvTile, and store writes it out according to this layout. It cannot be used as the layout of TileType. |

## Constraints

- GM tensors only support ND (row-major order, default) and NZ (fractal layout).

- NC1HWC0, NDC1HWC0, FRACTAL_Z, and FRACTAL_Z_3D are **convolution layouts** and are valid only on convolution tiles (ConvTile): the tile must be multi-dimensional (rank > 2), and target_memory must be MemorySpace.Mat (L1). A multi-dimensional tile that uses a non-convolution layout reports an error. Normal tiles do not support multi-dimensional shapes.

- NCHW and NCDHW are **convolution GM tensor layouts** and are valid only on kernel parameter annotations (``pl.Tensor[[shape], dtype, pl.NCHW]``): NCHW requires rank-4, and NCDHW requires rank-5. The data must already be physically arranged according to this layout (the mark does not rearrange data). Using NCHW/NCDHW as the layout of TileType reports an error. **load** and **store** select the convolution path according to the parameter annotation. See the corresponding API documents.

- NZ only declares the layout of GM memory and does not automatically convert a normal ND buffer to NZ. Before the kernel is called, the input buffer must already be packed in NZ physical order. NZ output must also use a buffer allocated in NZ format. For a high-dimensional NZ tensor, the last two axes are fixed and interpreted as [M, N], and all leading axes are treated as batch axes. Specifying arbitrary fractal axes in the layout is not supported.

- NZ stores the logical [..., M, N] as [..., ceil(N/C0), ceil(M/16), 16, C0]. M/N do not need fractal alignment, but the actual storage space must be allocated with a capacity of align(M, 16) × align(N, C0) and use the NZ physical arrangement described above. Allocating only a compact buffer of M × N elements is not supported. The padding region is not part of the logical tensor content, and the framework does not automatically expand or pack the passed-in buffer. For DT_FP4E2M1 and DT_FP4E1M2, C0 is 64. For DT_INT8, DT_UINT8, DT_FP8E4M3FN, DT_FP8E5M2, DT_FP8E8M0, and DT_HF8, C0 is 32. For DT_FP16, DT_BF16, DT_INT16, and DT_UINT16, C0 is 16. For DT_FP32, DT_INT32, and DT_UINT32, C0 is 8. For DT_INT64 and DT_UINT64, C0 is 4. For 4-bit data types, M/N are also counted by logical elements, and the packed byte count is not used as the tensor shape.

- The E8M0 grouped scaling factors used in MX matrix computation are still declared as normal ND tensors in GM. See [matmul_mx](../cube_computation/matmul_mx.md) and [load](../memory_data_movement/load.md) for the physical shape and transfer constraints.

- See [pypto_pro.language.TileType](TileType.md) for the layout constraints of tiles.

## Examples

### GM Tensor Layout Declaration

```python
import pypto_pro.language as pl

x: pl.Tensor[[64, 128], pl.DT_FP16]                   # ND by default
x_nz: pl.Tensor[[64, 128], pl.DT_FP16, pl.NZ]         # Explicitly specify NZ
```

### ND and DN of UB Tiles

```python
import pypto_pro.language as pl

# Normal data tiles in UB use ND
tile_src = pl.TileType(shape=[32, 128], dtype=pl.DT_UINT16,
                       target_memory=pl.MemorySpace.Vec, layout=pl.ND)

# Single-column tiles in UB use DN, such as the reduction result
tile_red = pl.TileType(shape=[32, 1], dtype=pl.DT_FP32,
                       target_memory=pl.MemorySpace.Vec, layout=pl.DN)
```

### Cube Fractal Layout

L1 Buffer, L0A Buffer, L0B Buffer, and L0C Buffer involved in cube computation use different default fractal layouts. The following example explicitly writes out the default layout of each memory space:

```python
import pypto_pro.language as pl

# L1 Buffer and L0A Buffer use NZ by default
mat_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32,
                       target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
left_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Left, layout=pl.NZ)

# L0B Buffer uses ZN by default
right_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16,
                         target_memory=pl.MemorySpace.Right, layout=pl.ZN)

# L0C Buffer uses NZ by default
acc_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32,
                       target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
```

### ZZ and NN of MX Matrix Multiplication Quantization Scales

ZZ and NN are used for the left and right quantization scale cubes of MX matrix multiplication, respectively. The data type of the quantization scales is DT_FP8E8M0, and the logical shapes are [M, K/32] and [K/32, N], respectively. L1 Buffer uses NZ by default, so ZZ and NN must be explicitly specified for the left and right quantization scale tiles. L0A_MX Buffer and L0B_MX Buffer use the corresponding layouts by default.

```python
import pypto_pro.language as pl

M, K, N = 64, 128, 64
G = K // 32

# Left and right quantization scale tiles in L1 Buffer
scale_a_l1_type = pl.TileType(
    shape=[M, G], dtype=pl.DT_FP8E8M0,
    target_memory=pl.MemorySpace.Mat, layout=pl.ZZ,
)
scale_b_l1_type = pl.TileType(
    shape=[G, N], dtype=pl.DT_FP8E8M0,
    target_memory=pl.MemorySpace.Mat, layout=pl.NN,
)

# L0A_MX Buffer and L0B_MX Buffer use ZZ and NN by default, respectively, when no layout is specified
scale_a_type = pl.TileType(
    shape=[M, G], dtype=pl.DT_FP8E8M0,
    target_memory=pl.MemorySpace.ScaleLeft,
)
scale_b_type = pl.TileType(
    shape=[G, N], dtype=pl.DT_FP8E8M0,
    target_memory=pl.MemorySpace.ScaleRight,
)
```
