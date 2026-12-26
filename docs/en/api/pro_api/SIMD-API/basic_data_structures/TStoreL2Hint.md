# pypto_pro.language.TStoreL2Hint

<!-- md-trans-meta sourceCommit=f4f5108f06223f1afed94e79d732016e136301f6 translatedAt=2026-12-08T01:20:35.237Z pushedAt=2026-12-21T06:38:38.146Z nl=2 -->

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

L2 Cache policy enum for GM data writes, used for the store and store_tile APIs. This parameter affects only the cache policy and does not change the copy result.

## Prototype

```python
PYPTO_DECLARE_ENUM(TStoreL2Hint,
    NormalFirstVictim,  # Enable L2 Cache and mark the allocated Cache Line as high replacement priority.
    NormalLastVictim,   # Enable L2 Cache and mark the allocated Cache Line as low replacement priority.
    NormalPersistent,   # Enable L2 Cache. A Cache Line marked as resident mode can only be replaced by another Cache Line also marked as resident mode.
    NotAllocClean       # Do not enable L2 Cache. If a cache with the same address already exists in L2 Cache, retain it and mark it as Clean, and discard it directly when evicted.
)
```
