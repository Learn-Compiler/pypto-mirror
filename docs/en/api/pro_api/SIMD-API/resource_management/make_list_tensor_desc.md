# pypto_pro.language.make_list_tensor_desc

<!-- md-trans-meta sourceCommit=c41c46f15e1350820521f16af97a0afd74b9a722 translatedAt=2026-12-08T01:30:52.966Z pushedAt=2026-12-21T07:06:02.149Z nl=2 -->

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

Implements the packing of multiple input tensors. The packed result is passed in as a pl.Ptr[dtype] parameter and decoded with [pypto_pro.language.dynamic_input_ptr](dynamic_input_ptr.md) and [pypto_pro.language.dynamic_input_dim](dynamic_input_dim.md).

## Prototype

```python
pypto_pro.language.make_list_tensor_desc(
    addrs: Sequence[int],
    shape: Sequence[int] | Sequence[Sequence[int]] | None = None,
) -> torch.Tensor
```

## Parameters

| Parameter | Input/Output | Description                                                                                                    |
| --------- | ------------ | -------------------------------------------------------------------------------------------------------------- |
| addrs     | Input        | Start address of each tensor, of the Sequence[int] type, containing at least one address.                      |
| shape     | Input        | Shape carried by each tensor, optional. `None` (default) constructs without shape information; a flat Sequence[int] is the same shape shared by all tensors; a nested Sequence[Sequence[int]] specifies the shape for each tensor, whose length must be consistent with addrs, and all tensors must have the same dimension. Each axis length must be a positive integer (0, negative numbers, and Boolean values are not accepted); shape cannot be an empty list, and the dim=0 form must omit the shape parameter instead of passing in `[]`, otherwise the validation reports an error. |

## Constraints

- When `shape=None`, the dim=0 form without shape information is constructed. The following diagram shows the packing of multiple tensors without shape information. For the implementation, see [Example](#examples):

  ```text
           ┌──────────────┐
      w[0] │      24      │  Byte offset of the address array (fixed at 24)
           ├──────────────┤
      w[1] │ dim | count  │  Low 32 bits are dim (=0), and high 32 bits are the number of tensors N
      w[2] │  0xFFFFFFFF  │  Reserved word
           ├──────────────┤
      w[3] │    addr_0    │  Start address of the 0th tensor
      w[4] │    addr_1    │  Start address of the 1st tensor
       ... │     ...      │  ...
    w[2+N] │  addr_{N-1}  │  Start address of the (N-1)th tensor
           └──────────────┘

  Taking N=2 and dim=0 as an example, the array is [24, (2 << 32) | 0, 0xFFFFFFFF, addr_0, addr_1].
  ```

- When `shape` is a non-empty list, the dim form containing shape information is constructed: for a flat list (for example, `[3, 5]`), dim=`len(shape)` and all tensors share the shape; for a nested list (for example, `[[33, 34, 35], [23, 24, 25]]`), each tensor carries its own axis length, but dim is globally unique and the struct stride is uniform, so all tensors must have the same dimension. The following diagram shows the packing of multiple tensors containing shape information:

  ```text
           ┌──────────────┐
      w[0] │    offset    │  Byte offset of the address array = (1 + 2N) * 8
           ├──────────────┤
      w[1] │ dim | count  │  Metadata word of the 0th structure: low 32 bits are dim (=1), and high 32 bits are N
      w[2] │    shape     │  Length of the 0th axis of the 0th tensor
      w[3] │      0       │  Metadata word of the 1st structure (filled with 0)
      w[4] │    shape     │  Length of the 0th axis of the 1st tensor
       ... │     ...      │  ...
           ├──────────────┤
   w[1+2N] │    addr_0    │  Start address of the 0th tensor
   w[2+2N] │    addr_1    │  Start address of the 1st tensor
       ... │     ...      │  ...
     w[3N] │  addr_{N-1}  │  Start address of the (N-1)th tensor
           └──────────────┘

  Taking N=2, dim=1, and shape=11 as an example, the array is [40, (2 << 32) | 1, 11, 0, 11, addr_0, addr_1].
  ```

## Return Value

Returns a `torch.Tensor` of the int64 type, whose content is the packing information of the dynamic input. It must be migrated to the device with `.to(device)` before the kernel is launched.

## Examples

```python
import os

import pypto_pro.language as pl
import torch

P = 256


@pl.jit(auto_mutex=True)
def dynamic_input_ptr_sum(
    desc: pl.Ptr[pl.DT_FP32],
    out: pl.Ptr[pl.DT_FP32],
):
    out_t = pl.make_tensor(out, [1, P], [P, 1], dtype=pl.DT_FP32)
    tt = pl.TileType(shape=[1, P], dtype=pl.DT_FP32,
                     target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    src_db = pl.make_tile_group(type=tt, addrs=[0x1000], mutex_ids=[0])
    acc_db = pl.make_tile_group(type=tt, addrs=[0x2000], mutex_ids=[1])
    with pl.section_vector():
        acc = acc_db.next()
        pl.set_validshape(acc, [1, P])
        # Get the address of the 0th tensor, wrap it into a Tensor view, and move it into UB.
        p0 = pl.dynamic_input_ptr(desc, 0)
        pl.load(acc, pl.make_tensor(p0, [1, P], [P, 1], dtype=pl.DT_FP32), [0, 0])
        # Get the address of the 1st tensor, move it into UB, and accumulate it onto the 0th tensor.
        t = src_db.next()
        pl.set_validshape(t, [1, P])
        p1 = pl.dynamic_input_ptr(desc, 1)
        pl.load(t, pl.make_tensor(p1, [1, P], [P, 1], dtype=pl.DT_FP32), [0, 0])
        pl.add(acc, acc, t)
        pl.store(out_t, acc, [0, 0])


def run():
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    torch.manual_seed(0)
    # The two tensors are allocated independently (addresses are not contiguous), and both are indexed by this parameter.
    tensors = [torch.randn(P, device=device, dtype=torch.float32) for _ in range(2)]
    desc = pl.make_list_tensor_desc([t.data_ptr() for t in tensors]).to(device)
    out = torch.full((1, P), -1.0, device=device, dtype=torch.float32)
    dynamic_input_ptr_sum[None, 1](desc, out)
    torch.npu.synchronize()
    ref = torch.stack(tensors).sum(0, keepdim=True)
    torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=1e-4, atol=1e-4)
    print("PASSED")


if __name__ == "__main__":
    run()
```
