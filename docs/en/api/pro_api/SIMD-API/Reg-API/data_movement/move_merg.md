# vf.move_merg

<!-- md-trans-meta sourceCommit=e60beaa188193954a51463840cac27ad37311a66 translatedAt=2026-12-08T01:29:55.334Z pushedAt=2026-12-21T06:38:38.155Z nl=2 -->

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

This API moves the elements in the source operand src to the corresponding positions in the target operand dst based on the mask preg.

Two register types are supported: reg_tensor and mask_reg.

- **reg_tensor mode**: dst is a [reg_tensor](../basic_data_structures/reg_tensor.md). For positions selected by preg, the corresponding elements in src are copied to dst. For positions not selected by preg, the old values of dst are retained.
- **mask_reg mode**: dst is a [mask_reg](../basic_data_structures/mask_reg.md). For bits selected by preg, the corresponding bits in src are copied to dst. For bits not selected by preg, the old values of dst are retained.

## Prototype

```python
move_merg(dst, src, preg, /, *, mode: Optional[MergeMode] = None) -> dst
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| dst | Input | Source operand of the old value (the dst value before this assignment), of type [reg_tensor](../basic_data_structures/reg_tensor.md) or [mask_reg](../basic_data_structures/mask_reg.md), which must be consistent with the type of src. The supported data types are consistent with the description in src. |
| src | Input | Source operand, of type [reg_tensor](../basic_data_structures/reg_tensor.md) or [mask_reg](../basic_data_structures/mask_reg.md), which must be consistent with the type of dst. Supported data types: DT_BOOL, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_FP16, DT_BF16, DT_INT32, DT_UINT32, DT_FP32, DT_INT64, DT_UINT64. |
| preg | Input | [mask_reg](../basic_data_structures/mask_reg.md), specifying which elements/bits participate in the copy.<br>- **reg_tensor mode**: For positions selected by preg, the corresponding elements in src are copied to dst. For positions not selected by preg, dst retains the old values.<br>- **mask_reg mode**: For bits selected by preg, the corresponding bits in src are copied to dst. For bits not selected by preg, dst retains the old values. |
| mode | Input | Optional, corresponding to the [MergeMode](../basic_data_structures/MergeMode.md) type.<br>- pypto_pro.language.MergeMode.MERGING (default): For elements not selected by preg, dst retains the old values.<br>- pypto_pro.language.MergeMode.ZEROING: Currently **not supported**. |

## Constraints

- dst is the source register of the old value for this move, typically taking the value of the assignment target variable at its previous binding. The API first initializes the new dst with this old value, and then overwrites the selected positions with src according to preg.

## Return Value

Returns the target operand dst, of type [reg_tensor](../basic_data_structures/reg_tensor.md) or [mask_reg](../basic_data_structures/mask_reg.md). The supported data types are consistent with the description in src.

## Examples

```python
import os
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
import torch
import torch_npu

@pl.vector_function
def example_vf(src_tile, dst_tile):
    preg_all = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_half = vf.update_mask(32, dtype=pl.DT_FP32)
    reg_src = vf.load_align(src_tile, 0)
    reg_old = vf.full(1.0, preg_all)
    reg_dst = vf.move_merg(reg_old, reg_src, preg_half)
    vf.store_align(dst_tile, reg_dst, preg_all)

@pl.jit()
def example_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    tf = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    in_a_grp = pl.make_tile_group(type=tf, addrs=0x0, mutex_ids=[0])
    in_a = in_a_grp.current()
    t_out_grp = pl.make_tile_group(type=tf, addrs=0x100, mutex_ids=[1])
    t_out = t_out_grp.current()
    with pl.section_vector():
        pl.load(in_a, a, [0, 0])
        example_vf(in_a, t_out)
        pl.store(out, t_out, [0, 0])

def test_example():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    device = f"npu:{device_id}"
    core_nums = 1
    torch.npu.set_device(device)
    a = torch.randn([1, 64], device=device, dtype=torch.float32)
    out = torch.empty([1, 64], device=device, dtype=torch.float32)
    example_kernel[None, core_nums](a, out)
    torch.npu.synchronize()
    expected = torch.ones_like(a)
    expected[:, :32] = a[:, :32]
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```
