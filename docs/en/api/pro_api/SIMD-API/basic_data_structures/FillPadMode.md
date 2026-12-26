# pypto_pro.language.FillPadMode

<!-- md-trans-meta sourceCommit=314425bec8cc20d3d4feb22a310b695ca0365a66 translatedAt=2026-12-08T01:16:46.444Z pushedAt=2026-12-21T06:38:38.142Z nl=2 -->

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

Fill mode enumeration used by the **pypto_pro.language.fillpad** API to select regular fill, extended fill, or in-place fill.

## Prototype

```python
class FillPadMode:
    NORMAL = 0   # Regular fill, which retains valid data and fills the padding area.
    EXPAND = 1   # Extended fill, which copies valid data and fills the remaining area of the target tile.
    INPLACE = 2  # In-place fill, which fills only the padding area without copying valid data.
```
