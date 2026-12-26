# Advanced Cube Computation

<!-- md-trans-meta sourceCommit=190029905567a93ad68233d387bf4dfde019ac15 translatedAt=2026-12-08T01:17:17.189Z pushedAt=2026-12-21T06:39:04.349Z nl=2 -->

Conventional Cube computation relies on the framework to automatically handle pipeline synchronization. For scenarios that require fine-grained control over the synchronization between the Cube computation pipeline and the Fixpipe movement pipeline, such as K-dimension block accumulation and staged move-out of L0C Buffer results, the `phase` parameter can be used to complete synchronization through the hardware `unit_flag`. This section introduces the applicable scenarios, supported APIs, synchronization semantics, usage constraints, and code examples of this advanced mechanism.

## Phase Usage Scenarios

During Matmul computation, if the Cube computation pipeline writes results to the L0C Buffer and the data in the L0C Buffer subsequently needs to be moved to GM, UB, or L1 Buffer through Fixpipe, AccPhase and STPhase can be configured to use the hardware unit_flag to complete synchronization between Cube and Fixpipe.

Compared with the software synchronization inserted by the framework by default, configuring `phase` can reduce the software synchronization overhead between the Matmul computation pipeline and Fixpipe on the L0C Buffer, thereby improving pipeline parallelism.

Typical usage scenarios include:

- K-dimension block Matmul, where results of multiple computations are accumulated into the same block of L0C Buffer before being moved out.
- Matmul results need to be moved to UB for subsequent post-processing by the Vector core, such as the Softmax computation in Flash Attention.
- Other scenarios that require using the hardware **unit_flag** to complete synchronization between the Cube computation pipeline and the Fixpipe movement pipeline.

For a single Matmul computation, if there is no requirement to use the hardware `unit_flag` for pipeline synchronization, `phase` can be left unconfigured, and the framework will automatically insert software synchronization.

## Phase Mechanism

The `phase` parameter of the Matmul series API uses `pypto_pro.language.AccPhase`, and the `phase` parameter of the Fixpipe move-out API uses `pypto_pro.language.STPhase`.

The two jointly control the hardware **unit_flag** handshake between the Cube computation pipeline and the Fixpipe movement pipeline.

For descriptions of the related enums, see:

- [`pypto_pro.language.AccPhase`](../../../../../api/pro_api/SIMD-API/basic_data_structures/AccPhase.md)
- [`pypto_pro.language.STPhase`](../../../../../api/pro_api/SIMD-API/basic_data_structures/STPhase.md)

The APIs that support AccPhase configuration include:

- [`pypto_pro.language.matmul`](../../../../../api/pro_api/SIMD-API/cube_computation/matmul.md)
- [`pypto_pro.language.matmul_acc`](../../../../../api/pro_api/SIMD-API/cube_computation/matmul_acc.md)
- [`pypto_pro.language.matmul_mx`](../../../../../api/pro_api/SIMD-API/cube_computation/matmul_mx.md)
- [`pypto_pro.language.matmul_mx_acc`](../../../../../api/pro_api/SIMD-API/cube_computation/matmul_mx_acc.md)

The APIs that support STPhase configuration include:

- [`pypto_pro.language.store`](../../../../../api/pro_api/SIMD-API/memory_data_movement/store.md)
- [`pypto_pro.language.store_tile`](../../../../../api/pro_api/SIMD-API/memory_data_movement/store_tile.md)
- [`pypto_pro.language.move`](../../../../../api/pro_api/SIMD-API/memory_data_movement/move.md)
- [`pypto_pro.language.insert`](../../../../../api/pro_api/SIMD-API/memory_data_movement/insert.md)

### AccPhase

When the Matmul series API is configured with **pypto_pro.language.AccPhase.Partial** or **pypto_pro.language.AccPhase.Final**, the hardware **unit_flag** function is enabled.

For Cube writing data to the L0C Buffer:

- **unit_flag = 0**: The hardware is allowed to write to the L0C Buffer.
- **unit_flag = 1**: The write operation pauses until **unit_flag** becomes 0 again.

The behavior of Partial and Final is as follows.

| Mode | Check unit_flag | Set unit_flag |
| --- | --- | --- |
| Partial | Yes, wait for unit_flag = 0 before writing | No, does not change unit_flag |
| Final | Yes, wait for unit_flag = 0 before writing | Yes, set unit_flag to 1 after writing completes |

Therefore, in a multi-Matmul accumulation scenario, the intermediate computations typically use Partial, and the last computation that writes to the L0C Buffer uses Final to notify Fixpipe that it can begin reading data.

### STPhase

When the Fixpipe move-out API is configured with **pypto_pro.language.STPhase.Partial** or **pypto_pro.language.STPhase.Final**, the hardware **unit_flag** function is likewise enabled.

For Fixpipe reading data from the L0C Buffer:

- **unit_flag = 1**: The hardware is allowed to read the L0C Buffer.
- **unit_flag = 0**: The read operation pauses until **unit_flag** becomes 1.

The behavior of Partial and Final is as follows.

| Mode | Check unit_flag | Set unit_flag |
| --- | --- | --- |
| Partial | Yes, wait for unit_flag = 1 before reading | No, does not change **unit_flag** |
| Final | Yes, wait for unit_flag = 1 before reading | Yes, set **unit_flag** to 0 after reading completes |

After **STPhase.Final** completes reading, it restores **unit_flag** to **0**, allowing the same block of L0C Buffer to be used by subsequent Matmul computations.

### Relationship Between Phase and Automatic Synchronization

Whether `phase` is configured affects the synchronization method used by the framework between the Matmul computation pipeline and Fixpipe.

| Configuration | L0C Buffer Synchronization | Synchronization Mechanism |
| --- | --- | --- |
| `phase` configured | No software synchronization is inserted between the Matmul computation pipeline and Fixpipe | Synchronization between the Matmul computation pipeline and Fixpipe is completed through the hardware **unit_flag**; the automatic synchronization of other tiles such as L1 Buffer, L0A Buffer, and L0B Buffer is not affected |
| `phase` not configured | Software synchronization is inserted between the Matmul computation pipeline and Fixpipe | The framework ensures the execution order of the Matmul computation pipeline and Fixpipe through software synchronization |

Configuring `phase` only affects the synchronization between the Matmul computation pipeline and Fixpipe for the L0C Buffer, and does not affect the automatic synchronization mechanism of other Buffers.

## Phase Usage Constraints

Improper `phase` configuration may cause incorrect computation results or device hang. The following constraints must be satisfied when using it:

1. **AccPhase and STPhase need to be used together.**

   If the Matmul series API is configured with phase, the corresponding store, store_tile, move, or insert that reads data from that L0C Buffer must also be configured with phase correctly.

2. **The last write and read need to use the Final mode.**

   For the same block of L0C Buffer, the last write operation of the Matmul series API needs to use AccPhase.Final, and the corresponding last read operation of Fixpipe needs to use STPhase.Final.

## Phase Usage Examples

### Single Matmul (No K-Dimension Accumulation)

Without passing phase, the framework automatically inserts synchronization:

```python
pl.matmul(ac, al, br)
pl.store(out, ac, [0, 0])
```

### K-Dimension Block Accumulation (Multiple Blocks)

First block Partial, middle block Partial, last block Final, store uses STPhase.Final:

```python
with pl.section_cube():
    ac = acc.current()
    for k in pl.range(0, K_TOTAL, TILE_K):
        ...
        if k == 0:
            pl.matmul(ac, al, br, phase=pl.AccPhase.Partial)        # First block
        elif k < K_TOTAL - TILE_K:
            pl.matmul_acc(ac, ac, al, br, phase=pl.AccPhase.Partial) # Middle block
        else:
            pl.matmul_acc(ac, ac, al, br, phase=pl.AccPhase.Final)   # Last block
    pl.store(out, ac, [0, 0], phase=pl.STPhase.Final)                # Final wrap-up
```

### Flash Attention Example

When the matmul result requires post-processing by the Vector core (such as softmax), the accumulator data must be moved to UB through move. store can only write directly to GM and cannot perform subsequent computation on UB. Take the QK matmul of Flash Attention as an example:

```python
with pl.section_cube():
    ac = acc.current()
    for k in pl.range(0, K_TOTAL, TILE_K):
        ...
        if k == 0:
            pl.matmul(ac, q, k, phase=pl.AccPhase.Partial)
        else:
            pl.matmul_acc(ac, ac, q, k, phase=pl.AccPhase.Final)
    # Move to UB for the Vector core to perform softmax (store cannot do L0C→UB)
    pl.move(qk_vec, ac, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitN,
            phase=pl.STPhase.Final)
with pl.section_vector():
    # softmax: row max → sub → exp → sum → scale
    pl.maximum(reduce_max, qk_vec, tmp, dim=1)
    pl.expand_sub(tmp, qk_vec, reduce_max, dim=1)
    # ... exp / sum / scale ...
    pl.store(p_buf, qk_vec, [...])
```

## Common Phase Errors

### Error Case 1: matmul Without Final Causes Hang

```python
pl.matmul(ac, al, br, phase=pl.AccPhase.Partial)
pl.store(out, ac, [0, 0], phase=pl.STPhase.Final)
```

**Symptom**: Hang.

**Reason**: Matmul using Partial only checks **unit_flag** and does not set **unit_flag**, so **unit_flag** is always **0**. Store using Final waits for **unit_flag** to be set to **1** before it can read, but **unit_flag** is never set to **1**, so Fixpipe keeps waiting → hang.

### Error Case 2: store Without phase Configuration Causes Precision Issues

```python
for ki in pl.range(0, K_SQ, TILE_SQ):
    ...
    if ki == 0:
        pl.matmul(ac, al, br, phase=pl.AccPhase.Partial)
    else:
        pl.matmul_acc(ac, ac, al, br, phase=pl.AccPhase.Final)
pl.store(out, ac, [0, 0])
```

**Symptom**: Precision issue.

**Reason**:

- **From the software synchronization perspective**: store is not configured with phase, so the framework automatically inserts Fixpipe synchronization; however, matmul is configured with phase, so the Matmul computation pipeline synchronization is not automatically inserted. The two synchronization mechanisms do not match.
- **From the hardware unit_flag perspective**: store is not configured with phase, so it is not affected by the hardware unit_flag value, and Fixpipe does not wait for unit_flag.

In both cases above, Fixpipe moving L0C Buffer data does not strictly wait for the Matmul computation to complete, causing incomplete data to be read.

### Error Case 3: matmul Hang After store(Final) in a Loop

```python
for ki in pl.range(0, K_SQ, TILE_SQ):
    ...
    pl.matmul(ac, al, br, phase=pl.AccPhase.Final)
    pl.store(out, ac, [0, 0], phase=pl.STPhase.Partial)
```

**Symptom**: Hang.

**Reason**:

- First loop iteration: **matmul(Final)** sets **unit_flag** to **1**, and **store(Partial)** can move the L0C Buffer data out, but does not change the value of **unit_flag** (still 1).
- Second loop iteration: Because the same block of L0C Buffer is shared, **matmul** waits for **unit_flag** to change to **0**, but **unit_flag** is always 1 → hang.
