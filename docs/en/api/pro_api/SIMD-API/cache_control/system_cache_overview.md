# System Cache Overview

<!-- md-trans-meta sourceCommit=f4f5108f06223f1afed94e79d732016e136301f6 translatedAt=2026-12-08T01:22:26.009Z pushedAt=2026-12-21T06:38:38.148Z nl=2 -->

## Cache Types

The cache is located between the transfer unit or Scalar unit and GM. It is used for caching frequently accessed data and instructions, reducing access latency and reducing access to GM for repeated read/write operations. On a hit, the hardware obtains data or instructions directly from the cache. On a miss, the data or instructions are then loaded from GM and the corresponding cache is updated. The following table describes the cache types that can be configured or controlled in PyPTO Pro and their functions.

For the positional relationships between each cache type and GM, the transfer unit, and the compute unit, see Figure 1 in [SIMD Abstract Hardware Architecture](../../../../guide/programming_guide/pro/programming_paradigm/SIMD/abstract_hardware_architecture.md#overview).

| Cache Type | Description |
|---|---|
| L2 Cache | A level-2 cache used for caching frequently accessed data and instructions, reducing read/write access to GM.<br>- When MTE2 reads GM data, it reads from L2 Cache first; on a miss, the data is then loaded from GM and L2 Cache is updated.<br>- When Scalar reads GM data, it reads from DCache first; on a DCache miss, L2 Cache is accessed; if L2 Cache also misses, the data is then loaded from GM and both L2 Cache and DCache are updated.<br>- When reading instructions, ICache is read first; on an ICache miss, L2 Cache is accessed; if L2 Cache also misses, the instructions are then loaded from GM and both L2 Cache and ICache are updated. |
| Data Cache (DCache) | Used for caching data that Scalar may repeatedly access in the near future. When Scalar reads GM data, it reads from DCache first; on a DCache miss, L2 Cache is accessed; if L2 Cache also misses, the data is then loaded from GM and both L2 Cache and DCache are updated. |
| Instruction Cache (ICache) | Used for caching recently used or frequently used instructions. When reading instructions, ICache is read first; on an ICache miss, L2 Cache is accessed; if L2 Cache also misses, the instructions are then loaded from GM and both L2 Cache and ICache are updated. |

## Cache Control API Summary

| Cache Type | API or Parameter | Function Description |
|---|---|---|
| L2 Cache | l2_cache_mode of [load](../memory_data_movement/load.md) and [load_tile](../memory_data_movement/load_tile.md) | Configures the L2 Cache read policy when GM data is moved into UB or L1 Buffer. The type is [TLoadL2Hint](../basic_data_structures/TLoadL2Hint.md). |
| L2 Cache | l2_cache_mode of [store](../memory_data_movement/store.md) and [store_tile](../memory_data_movement/store_tile.md) | Configures the L2 Cache write policy when UB or L0C Buffer data is written back to GM. The type is [TStoreL2Hint](../basic_data_structures/TStoreL2Hint.md). |
| DCache | [dcci](dcci.md) | Cleans and invalidates the DCache corresponding to the specified address. |
| ICache | [icache_preload](icache_preload.md) | Preloads the Kernel instructions after the call location into ICache. |

For the specific L2 Cache policies supported in each data direction, refer to the **l2_cache_mode** parameter description of the corresponding API.
