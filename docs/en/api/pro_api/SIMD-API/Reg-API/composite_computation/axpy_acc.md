# vf.axpy_acc

<!-- md-trans-meta sourceCommit=398078a65b3e509b439213e2bdf35748be0b2043 translatedAt=2026-12-08T01:27:48.574Z pushedAt=2026-12-21T06:38:38.153Z nl=2 -->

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

This API performs element-wise multiply-accumulate operations on dst, src, and the scalar value according to preg, and writes the result to dst. The calculation formula is as follows:

$$
dst_i = scalar \times src_i + dst_i
$$

dst is passed as an explicit addend parameter, providing the old accumulated value for this accumulation. The backend copies it to the newly assigned dst register and then performs the vaxpy accumulation.

## Prototype

```python
axpy_acc(dst, src, scalar, preg, /, *, mode: Optional[MergeMode] = None) -> dst
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| dst | Input | Addend operand, [reg_tensor](../basic_data_structures/reg_tensor.md), the old accumulated value of the dst assigned in this operation. The supported data types are consistent with the description in src. |
| src | Input | Source operand, [reg_tensor](../basic_data_structures/reg_tensor.md). The data types of the source operand src and the destination operand dst must be consistent. Supported data types: DT_FP16, DT_FP32, DT_INT64, DT_UINT64. |
| scalar | Input | Scalar source operand. |
| preg | Input | [mask_reg](../basic_data_structures/mask_reg.md). - This API supports register overlap. |
| mode | Input | Optional, corresponds to the [MergeMode](../basic_data_structures/MergeMode.md) type.<br>- pypto_pro.language.MergeMode.ZEROING (default): elements not filtered by preg are set to 0 in dst.<br>- pypto_pro.language.MergeMode.MERGING is currently not supported. |

## Constraints

None

## Return Value

Returns the dst destination/accumulation operand, [reg_tensor](../basic_data_structures/reg_tensor.md), whose supported data types are consistent with the description in src. Before the calculation, it participates in the operation as an addend; after the calculation, it stores the result.

## Examples

```python
import os
import pypto_pro.language as pl
import torch
import torch_npu

@pl.vector_function
def example_vf(src_tile, dst_tile, out_tile):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    reg_a = vf.load_align(src_tile, 0)
    reg_out = vf.load_align(dst_tile, 0)
    reg_out = vf.axpy_acc(reg_out, reg_a, 2.0, preg)
    vf.store_align(out_tile, reg_out, preg)

@pl.jit()
def example_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    tf = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    in_a_grp = pl.make_tile_group(type=tf, addrs=0x0, mutex_ids=[0])
    in_a = in_a_grp.current()
    in_b_grp = pl.make_tile_group(type=tf, addrs=0x100, mutex_ids=[1])
    in_b = in_b_grp.current()
    t_out_grp = pl.make_tile_group(type=tf, addrs=0x200, mutex_ids=[2])
    t_out = t_out_grp.current()
    with pl.section_vector():
        pl.load(in_a, a, [0, 0])
        pl.load(in_b, b, [0, 0])
        example_vf(in_a, in_b, t_out)
        pl.store(out, t_out, [0, 0])

def test_example():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    device = f"npu:{device_id}"
    core_nums = 1
    torch.npu.set_device(device)
    a = torch.randn([1, 64], device=device, dtype=torch.float32)
    b = torch.randn([1, 64], device=device, dtype=torch.float32)
    out = torch.empty([1, 64], device=device, dtype=torch.float32)
    example_kernel[None, core_nums](a, b, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, 2.0 * a + b, rtol=1e-5, atol=1e-5)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```
