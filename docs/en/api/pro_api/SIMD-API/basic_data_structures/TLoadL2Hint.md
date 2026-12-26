# pypto_pro.language.TLoadL2Hint

<!-- md-trans-meta sourceCommit=f4f5108f06223f1afed94e79d732016e136301f6 translatedAt=2026-12-08T01:20:06.791Z pushedAt=2026-12-21T06:38:38.145Z nl=2 -->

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

L2 Cache policy enumeration for GM data reads, used by the load and load_tile APIs. This parameter affects only the cache policy and does not change the transfer result.

## Prototype

```python
PYPTO_DECLARE_ENUM(TLoadL2Hint,
    NormalFirstVictim,  # Enable L2 Cache and mark the allocated Cache Line as high replacement priority.
    NormalLastVictim,   # Enable L2 Cache and mark the allocated Cache Line as low replacement priority.
    NormalPersistent,   # Enable L2 Cache. A Cache Line marked as persistent can only be replaced by another Cache Line also marked as persistent.
    NotAllocKeep,       # Disable L2 Cache. Read directly from GM each time and keep the state of existing Cache Lines unchanged.
    NotAllocClean,      # Disable L2 Cache. If a cache with the same address already exists in L2 Cache, retain it and mark it as Clean, and discard it directly when evicted.
    NotAllocDrop        # Disable L2 Cache. If a cache with the same address already exists in L2 Cache, discard it directly.
)
```
