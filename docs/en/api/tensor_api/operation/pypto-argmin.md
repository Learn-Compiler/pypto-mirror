# pypto.argmin

<!-- md-trans-meta sourceCommit=5bd282c297a2f973717f4c06f488ea2ed5a16818 translatedAt=2026-12-08T02:00:17.878Z pushedAt=2026-12-21T06:38:38.254Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->
<!-- npu="9030" id4 -->
- Kirin9030 processor products: not supported
<!-- end id4 -->
<!-- npu="x90" id5 -->
- KirinX90 processor products: not supported
<!-- end id5 -->
<!-- npu="9050" id6 -->
- Kirin9050 processor products: not supported
<!-- end id6 -->

## Function Description

A group of elements reduced along dim is called a reduction slice. Each reduction slice returns the index of a minimum value, with the index starting from 0. For a two-dimensional input, reduction is performed along columns when dim=0 and along rows when dim=1.

## Prototype

```python
argmin(input: Tensor, dim: int = -1, keepdim: bool = False, propagate_nan: bool = True) -> Tensor
```

## Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| input | Input | Input tensor, supporting DT_FP16, DT_BF16, and DT_FP32. The input must be a non-empty tensor of 1 to 4 dimensions, with the total number of elements not exceeding INT32_MAX. |
| dim | Input | Reduction dimension. Supports a single dimension and negative indices. The default value is -1, indicating the last dimension. |
| keepdim | Input | Whether to retain the reduction dimension. The default value is False. |
| propagate_nan | Input | Compile-time boolean constant. The default value is True. When True, NaN is propagated, and a reduction slice containing NaN returns the index of the first NaN. When False, NaN is ignored. |

## Return Value

Returns a DT_INT32 tensor.

- When keepdim=True, the dimension specified by dim is retained, with a length of 1 for this dimension, and the other dimensions are the same as those of the input tensor.
- When keepdim=False, the dimension specified by dim is removed, and TileShape still retains the original number of dimensions. Before calling other Operations, it is recommended that you reset TileShape according to the number of dimensions of the output tensor.

Returns the index of the first minimum value along dim. The handling of NaN depends on propagate_nan.

- When propagate_nan=False, NaN is ignored. When all elements in a reduction slice are NaN, 0 is returned.
- When propagate_nan=True, NaN is propagated. When a reduction slice contains NaN, the index of the first NaN is returned. For models where the last axis is not split, see [Constraints](#constraints).

## Constraints

- Before calling, set TileShape through set_vec_tile_shapes, with the number of dimensions consistent with the input tensor. If the length of TileShape on dim is less than the length of the input tensor on this dimension, the reduction axis is split.
- The input Tile does not exceed 64KB, and TileOpFormat.TILEOP_NZ is not supported. The UB row stride is aligned to 32 bytes, and the reduction axis length may not be aligned.

<!-- npu="A3,910b" id7 -->
- For Atlas A2 products and Atlas A3 products, when propagate_nan=True and the last axis is not split, a reduction slice containing NaN returns the index of the first NaN.
<!-- end id7 -->
<!-- npu="950" id8 -->
- For Ascend 950PR&950DT products, when propagate_nan=True and the last axis is not split, DT_FP16 input is converted to DT_FP32 for computation. The NaN index of DT_FP16 and DT_FP32 inputs depends on the last-axis reduction behavior of the PTO-ISA version in use. To guarantee that the index of the first NaN is returned, split the last axis.
<!-- end id8 -->

### UB Temporary Space

The UB peak of the input Tile, output Tile, intermediate tensors, and temporary space must be less than the available capacity. The following formulas calculate only the temporary space, in bytes. A(x) and B(x) represent alignment up to 32 and 256 bytes, respectively.

- **propagate_nan=True**. When the last axis is not split, each Tile uses `H * A(K * E)`. H is the length of the second-to-last dimension of the Tile, and it is 1 for a one-dimensional input. K is the reduction axis length. E is 2 for DT_BF16 input, and 4 for DT_FP32 input and DT_FP16 input converted to DT_FP32 for computation. When the last axis is split or the reduction is on a non-last axis, the temporary space is calculated as shown in the following table.
- **propagate_nan=False**. Regardless of whether the reduction axis is split, the temporary space is calculated as shown in the following table.
- **Cross-block merge**. When the reduction axis is split, the merge temporary space is additionally calculated.

The following table is calculated based on DT_FP32. H is the number of rows, and R is the number of row bytes aligned up to 32 bytes. For last-axis reduction, the reduction length of each Tile is used as the number of columns. For non-last-axis reduction, the reduction length of each Tile is used as the number of rows, and the dimensions after the reduction axis are merged into columns, where the last dimension of the input is first aligned to 32 bytes.

| Reduction Direction | Temporary Space per Tile |
| --- | --- |
| Last axis | `S + max(96*H + G + 32, 64*H + 224)` |
| Non-last axis | `S + R + 800` |

`S = H * (2*R + A(R / 32)) + B(R) - R`. When R does not exceed 256, G is `32*H`. When R is greater than 256 and does not exceed 512, G is `256*H`. When R is greater than 512, G is `256*H*floor(R / 512)`.

When merging, H and R are the number of rows and the aligned row bytes of the output slice, respectively. Each merge uses `H * (R + A(R / 32)) + 32`, and the space is increased under the following conditions.

- When R is greater than 256 and is not an integer multiple of 256, `2 * (H*R + B(R) - R)` is added.
- When propagate_nan=True and the last axis is split, if R is less than 256, `256 - R` is added for the last merge.

## Examples

```python
import pypto
import torch
import torch_npu  # Register the NPU device.


@pypto.frontend.jit()
def argmin_example(x: pypto.Tensor(), out: pypto.Tensor()):
    pypto.set_vec_tile_shapes(2, 2)
    out[:] = pypto.argmin(x, dim=-1, keepdim=True)


x = torch.tensor([[1, 4, 2, 0], [5, 2, 2, 1]], dtype=torch.float32, device="npu")
out = torch.empty((2, 1), dtype=torch.int32, device=x.device)
argmin_example(x, out)
print(out.cpu().tolist())
```

The result is as follows:

```text
[[3], [3]]
```
