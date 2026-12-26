# pypto_pro.language.system.icache_preload

<!-- md-trans-meta sourceCommit=78224751f705ef506dddd8cdb0a6c71f1d9d7c0e translatedAt=2026-12-08T01:21:50.894Z pushedAt=2026-12-21T06:38:38.147Z nl=2 -->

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

Preloads the kernel instructions after the call site into the instruction cache (ICache) to reduce ICache misses during subsequent instruction execution.

This API can be used in the AIC or AIV code snippet. The preload scope starts after the call site, and the length is specified by prefetch_len.

## Prototype

```python
pypto_pro.language.system.icache_preload(prefetch_len: int) -> None
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| prefetch_len | Input | Integer constant or runtime integer scalar, indicating the preload length in units of 2 KiB. The value range is [0, 15] in the AIC code snippet and [0, 7] in the AIV code snippet. |

## Return Value

None

## Constraints

None

## Examples

```python
import os

import pypto_pro.language as pl
import torch
import torch_npu  # noqa: F401


@pl.jit(auto_mutex=True)
def icache_preload_kernel(
    x: pl.Tensor[[64, 64], pl.DT_FP32],
    out: pl.Tensor[[64, 64], pl.DT_FP32],
):
    tile_type = pl.TileType(
        shape=[64, 64],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_x = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])
    tile_out = pl.make_tile_group(type=tile_type, addrs=0x4000, mutex_ids=[1])

    with pl.section_vector():
        x_tile = tile_x.current()
        out_tile = tile_out.current()
        pl.system.icache_preload(2)
        pl.load(x_tile, x, [0, 0])
        pl.add(out_tile, x_tile, x_tile)
        pl.store(out, out_tile, [0, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    x = torch.randn((64, 64), device=device, dtype=torch.float32)
    out = torch.empty_like(x)

    icache_preload_kernel[None, 1](x, out)
    torch.npu.synchronize()

    torch.testing.assert_close(out, x + x, rtol=1e-4, atol=1e-4)
```
