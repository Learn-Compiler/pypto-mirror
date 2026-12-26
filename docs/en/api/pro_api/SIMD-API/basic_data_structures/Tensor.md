# pypto_pro.language.Tensor

<!-- md-trans-meta sourceCommit=315754867d9a6731dd5a021a90d7b4f687db500b translatedAt=2026-12-08T01:18:58.180Z pushedAt=2026-12-21T06:38:38.143Z nl=2 -->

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

A multi-dimensional tensor type annotation in GM, mainly used for:

- Type declaration of GM tensor parameters in Kernel functions.
- Working with [pypto_pro.language.load](../memory_data_movement/load.md)/[pypto_pro.language.store](../memory_data_movement/store.md) to complete data movement between GM and L1 Buffer/UB/L0C Buffer.
- Creating an alias through assignment with the equal sign, which shares the same GM memory segment as the original tensor and does not produce data copy. Chained aliases are supported. Once an alias is created, its pointing is fixed. Rebinding the original variable name to another tensor afterward does not change the pointing of existing aliases.
- Reading the shape and stride of a tensor in a Kernel function, supporting both overall read and read by dimension subscript, without producing data movement.

## Prototype

```python
pypto_pro.language.Tensor.__init__(
    self,
    shape: Sequence[int | _ShapePolicy | EllipsisType] | None = None,
    dtype: DataType | None = None,
    expr: Expr | None = None,
    layout: Layout | None = None,
    memref: MemRef | None = None,
    _annotation_only: bool = False,
    direction: str | None = None,
)
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| shape | Input | Sequence of the size of each dimension (list or tuple).<br>- The representation is as follows:<br>&nbsp;&nbsp;- Fixed dimension: indicated by a positive integer, such as [64, 128]. The corresponding dimension must be equal to this integer when called.<br>&nbsp;&nbsp;- Dynamic dimension: indicated by pypto_pro.language.DYNAMIC. The actual dimension is read when called. The dimension value does not participate in the compile cache key, and different values reuse the same compile variant.<br>&nbsp;&nbsp;- Compile-time specialized dimension: indicated by pypto_pro.language.STATIC. The actual dimension is read when called, and the dimension value is fixed into the current compile variant. A new compile variant is generated when the value changes.<br>&nbsp;&nbsp;- Trailing ...: expands the remaining dimensions, each of which is processed as pypto_pro.language.STATIC.<br>&nbsp;&nbsp;- Different strategies can be mixed, such as [64, pl.DYNAMIC, pl.STATIC].<br>- In the Kernel, the corresponding dimension can be read through tensor.shape[i], and the return type is DT_INT64. |
| dtype | Input | Element data type, a [pypto_pro.language.DataType](DataType.md) enum value. |
| expr | Input | Optional. IR expression used internally by the framework to construct a runtime Tensor object associated with the underlying Expr. It cannot be configured together with shape or dtype, and you do not need to set it. |
| layout | Input | Optional. Memory layout, a [pypto_pro.language.Layout](Layout.md) enum value.<br>- ND and NZ are supported. ND is used when not specified.<br>- When configured as NZ, only the layout is declared, and no ND→NZ conversion is performed.<br>- Convolution data supports NCHW and NCDHW: NCHW requires a rank-4 shape [N, C, H, W], and NCDHW requires a rank-5 shape [N, C, D, H, W]. The data must already be physically arranged in that layout (the marker does not rearrange data). After marking, [pypto_pro.language.load](../memory_data_movement/load.md) and [pypto_pro.language.store](../memory_data_movement/store.md) process this parameter along the convolution path. |
| memref | Input | Optional. Explicit memory reference, a pypto_pro.language.MemRef instance. In the three-parameter form, when the third item is a MemRef instance, it is parsed as memref. Use the four-parameter form when both layout and memref need to be specified. |
| _annotation_only | Input | Framework internal parameter used to identify whether the current Tensor is used only as a type annotation. You do not need to set it. |
| direction | Input | For type annotation only. Optional. The direction of the Tensor parameter in Profiling metadata, with a value of pypto_pro.language.Input or pypto_pro.language.Output. It defaults to pypto_pro.language.Input when omitted. In the bracket form, it can be placed at any optional position after dtype. In the call form, it is only supported as the third positional parameter. |

## Constraints

- Each Tensor type annotation can declare at most one direction, whose value can only be `pl.Input` or `pl.Output`.
- For movement constraints, see [pypto_pro.language.load](../memory_data_movement/load.md) and [pypto_pro.language.store](../memory_data_movement/store.md).
- The following four ways of reading shape and stride are supported in a Kernel function. All of them only read type information and do not produce data movement:

  | Writing Style | Meaning |
  |---|---|
  | tensor.shape | Sequence of the size of each dimension, which can be directly used as the shape actual parameter of [pypto_pro.language.make_tensor](../resource_management/make_tensor.md) |
  | tensor.shape[i] | Size of the i-th dimension, with a return type of DT_INT64 |
  | tensor.stride | Sequence of the stride of each dimension, in elements, which can be directly used as the stride actual parameter of [pypto_pro.language.make_tensor](../resource_management/make_tensor.md) |
  | tensor.stride[i] | Stride of the i-th dimension, in elements |

  - The subscript must be a compile-time integer. Negative subscripts are supported, that is, tensor.shape[-1] and tensor.stride[-1] are the innermost dimension. An error is reported when the subscript exceeds the tensor rank.
  - A tensor declared by a type annotation has no explicit stride and is derived in ND contiguous row-major order: the stride of the innermost dimension is 1, and the stride of each other dimension is equal to the product of the sizes of all subsequent dimensions, with a return type of DT_INT64.
  - For a tensor view created by [pypto_pro.language.make_tensor](../resource_management/make_tensor.md), when stride is explicitly passed in, the passed-in expression itself is read back. When stride is omitted, it is also derived in row-major order.
  - Tensor supports only the ND and NZ layouts, of which only the ND layout has implicit row-major strides. An error is reported when reading the stride of an NZ-layout tensor. When reading is needed, use [pypto_pro.language.make_tensor](../resource_management/make_tensor.md) to explicitly specify stride to create a view, after which it can be read back. Reading shape is not restricted by layout.

## Return Value

None

## Examples

### Type Declaration

```python
import pypto_pro.language as pl

# Fixed integer dimension.
x: pl.Tensor[[64, 128], pl.DT_FP16]

# Tensor with layout.
y: pl.Tensor[[64, 128], pl.DT_FP16, pl.NZ]

# High-dimensional NZ: the last two axes 64/128 are M/N, and the first two axes are batch.
y_4d: pl.Tensor[[2, 4, 64, 128], pl.DT_FP16, pl.NZ]

# E8M0 group scaling factor of matrix A: logical shape is [M,G]=[64,4], and GM physical shape is [M,G/2,2]=[64,2,2].
scale_a: pl.Tensor[[64, 2, 2], pl.DT_FP8E8M0]

# Dynamic dimension declaration (for type annotation only).
dynamic_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]
```

### Tensor Parameter Input/Output Annotation

The Tensor type annotation of a Kernel formal parameter supports using the two enum values `pypto_pro.language.Input` and `pypto_pro.language.Output` to declare the direction of the parameter in Profiling metadata:

```python
import pypto_pro.language as pl

# Bracket form.
input_tensor: pl.Tensor[[64, 128], pl.DT_FP16, pl.Input]
output_tensor: pl.Tensor[[64, 128], pl.DT_FP16, pl.Output]

# direction can be combined with layout. It is recommended to place it at the end of the annotation.
nz_output: pl.Tensor[[64, 128], pl.DT_FP16, pl.NZ, pl.Output]

# The third parameter of the call form is direction.
call_style_output: pl.Tensor([64, 128], pl.DT_FP16, pl.Output)
```

`pl.Input` indicates input, and `pl.Output` indicates output. direction can be omitted, and `pl.Input` is used by default when not annotated. This annotation is used to set the Tensor input and output information in Profiling results and does not change the read/write semantics of the Kernel.

### Tensor Alias

```python
import pypto_pro.language as pl

# Both the first-level alias and the chained alias point to the first passed-in input_tensor.
original_input_alias = input_tensor
original_input_alias_chain = original_input_alias

# An alias can be used as a Tensor operand.
pl.load(input_tile, original_input_alias_chain, [0, 0])

# Rebinding the original variable does not change the pointing of existing aliases.
input_tensor = replacement_tensor
pl.load(input_tile, original_input_alias, [0, 0])   # Still read from the first passed-in input_tensor.
pl.load(replacement_tile, input_tensor, [0, 0])     # Read from replacement_tensor.
```

### Reading shape and stride

```python
import pypto_pro.language as pl

# x is a Kernel formal parameter, declared as pl.Tensor[[64, 128], pl.DT_FP16].

# The formal parameter tensor derives strides in ND row-major order; the stride of [64, 128] is [128, 1].
m = x.shape[0]              # 64
row_step = x.stride[0]      # 128, equal to x.shape[1].
last_step = x.stride[-1]    # 1

# The overall read can be directly used as the shape and stride actual parameters of make_tensor.
same_view = pl.make_tensor(x, x.shape, x.stride)

# A view with an explicitly specified stride reads back the passed-in value: leave 128 elements of padding between rows.
padded = pl.make_tensor(x, [64, 128], [256, 1])
padded_row_step = padded.stride[0]   # 256
```

### DYNAMIC Dynamic Dimension

```python
import os

import pypto_pro.language as pl
import torch


@pl.jit(auto_mutex=True)
def dynamic_tensor_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    tile_a_group = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_b_group = pl.make_tile_group(type=tt, addrs=0x4000, mutex_ids=[1])
    tile_out_group = pl.make_tile_group(type=tt, addrs=0x8000, mutex_ids=[2])
    with pl.section_vector():
        tile_a = tile_a_group.current()
        tile_b = tile_b_group.current()
        tile_out = tile_out_group.current()
        pl.load(tile_a, a, [0, 0])
        pl.load(tile_b, b, [0, 0])
        pl.add(tile_out, tile_a, tile_b)
        pl.store(out, tile_out, [0, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    torch.manual_seed(42)

    a = torch.randn([64, 64], device=device, dtype=torch.float32)
    b = torch.randn([64, 64], device=device, dtype=torch.float32)
    out = torch.zeros([64, 64], device=device, dtype=torch.float32)

    dynamic_tensor_kernel(a, b, out)
    torch.npu.synchronize()

    ref = a + b
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    print(f"max diff = {(out - ref).abs().max().item()}")
```

### STATIC Compile-time Specialized Dimension

```python
import os

import pypto_pro.language as pl
import torch

TILE_M = 128
TILE_N = 128


@pl.jit(auto_mutex=True)
def add_static(
    x: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_FP16],
    y: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_FP16],
    z: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_FP16],
):
    tile_type = pl.TileType(shape=[TILE_M, TILE_N], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    a_db = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0, 1])
    b_db = pl.make_tile_group(type=tile_type, addrs=0x10000, mutex_ids=[2, 3])
    c_db = pl.make_tile_group(type=tile_type, addrs=0x20000, mutex_ids=[4, 5])

    with pl.section_vector():
        num_cores = pl.get_block_num()
        core_id = pl.get_block_idx()
        m_tile_num = x.shape[0] // TILE_M
        n_tile_num = x.shape[1] // TILE_N

        for i in pl.range(core_id, m_tile_num, num_cores):
            for j in pl.range(0, n_tile_num, 1):
                tile_a = a_db.next()
                tile_b = b_db.next()
                tile_c = c_db.next()
                pl.load_tile(tile_a, x, [i, j])
                pl.load_tile(tile_b, y, [i, j])
                pl.add(tile_c, tile_a, tile_b)
                pl.store_tile(z, tile_c, [i, j])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    torch.manual_seed(42)

    # shape is STATIC. The first call with [256, 256] generates a compile variant.
    x = torch.randn([256, 256], device=device, dtype=torch.float16)
    y = torch.randn([256, 256], device=device, dtype=torch.float16)
    z = torch.zeros([256, 256], device=device, dtype=torch.float16)

    add_static[None, 8](x, y, z)
    torch.npu.synchronize()

    torch.testing.assert_close(z, x + y, rtol=1e-3, atol=1e-3)
    print(f"[256, 256] max diff = {(z - (x + y)).abs().max().item()}")
```
