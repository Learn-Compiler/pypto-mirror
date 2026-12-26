# Anomaly Detection Tool

<!-- md-trans-meta sourceCommit=5705e20979dc41afea2c30b9a9e8bba6e2590930 translatedAt=2026-12-08T01:15:30.709Z pushedAt=2026-12-21T06:39:04.347Z nl=2 -->

## Function Description

Anomalies that occur while a kernel runs on a device usually do not immediately cause an error on the host side. Anomalies fall into three categories: memory access anomalies (GM/tile out-of-bounds, scalar out-of-bounds access, on-chip address overlap, view declaration exceeding source), synchronization and mutex pairing anomalies (mutex lock/unlock, sync_src/sync_dst), and phase usage anomalies (AccPhase/STPhase and K chain structure errors, where a K chain refers to the entire K-loop write between two stores on the same Acc tile). Their manifestations are mostly incorrect results, occasional errors, or kernel hangs, which incur high manual troubleshooting costs. The anomaly detection tool (sanitizer) is enabled by setting sanitizer=True in @pypto_pro.language.jit(): the framework automatically instruments GM/tile access points, mutex call points, phase call points (AccPhase/STPhase), and sync call points (sync_src/sync_dst), and performs unified detection and gives a conclusion after each kernel startup completes.

## Constraints

- For debugging only: instrumentation and detection change the kernel execution overhead. Before performance measurement, remove sanitizer=True from @pypto_pro.language.jit().
- Each kernel startup allocates a log buffer of about 1 GB on GM. Defects of the same type at the same location (with the same identity key) are aggregated into one entry and counted; entries with different identity keys are reported separately.
- pypto_pro.language.Ptr carries only an address and not the size of the memory it points to. A view whose source is a pointer cannot know the source size, so no check is performed for a declared shape exceeding the source.
- sync pairing detection does not yet support cross-core detection. Pairing checks are performed within a single execution core (region). sync_src and sync_dst located in different cores are not paired, and each side is judged as a missing pairing and reported.
- Detection covers accesses and declarations within the Kernel body. GM/tile scalar accesses and atomic operations within SIMT thread blocks are also instrumented and detected.

## Procedure

### Enabling the Anomaly Detection Tool

Set `@pypto_pro.language.jit(sanitizer=True)` on the kernel function decorator:

```python
import pypto_pro.language as pl

@pl.jit(sanitizer=True, auto_mutex=True)
def kernel(x: pl.Tensor[[64, 64], pl.DT_FP16]):
    ...
```

**sanitizer** defaults to **False**. When it is not enabled, the compilation and execution behavior of the kernel remains completely unchanged. After it is enabled, detection runs automatically at each kernel startup and passes silently if no issue is found. When an issue is detected, the result is written in append mode to `pypto_sanitizer_report.txt` under the build output directory of that kernel (in the same directory as the raw record file `sanitizer_report.<launch_id>.bin` of that startup, with a path like `./build/<kernel_name>__<arch>/tk_none/`). Results from multiple startups of the same kernel are aggregated in the same file.

### Detection Report Description

In the report file, each result block begins with a kernel label line. The kernel name and launch identifier uniquely mark that startup. The parenthesized content is the build output directory of the kernel used for that startup, such as `launch 9b3f1c2e` and `(./build/view_over_source_kernel__3510__d0/tk_none)`. When multiple compilation instances exist for the same kernel name (different TilingKey, data type, or device), this directory is used to distinguish which instance the detection result comes from. This directory also contains the detection result file `pypto_sanitizer_report.txt` and the raw record file `sanitizer_report.<launch_id>.bin` of that startup (the launch identifier is the unique hexadecimal UUID of that startup, abbreviated in the examples in this document).

Each result block first gives the number of detected items, then lists the detected items one by one. Taking GM out-of-bounds access as an example:

```text
===== kernel 'oob_kernel' launch 6e0b31f4 (./build/oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] GM_OUT_OF_BOUNDS: offsets [32, 0] + valid_shape [64, 64] exceed tensor shape (64, 64) — dim0: offset 32 + valid_shape 64 = 96 > 64 (over by 32) at demo.py:68
      Hint: The tile valid_shape plus the loop offsets must stay inside the tensor logical shape on every dimension
```

Each detected item consists of a type, a message, a source location, and a Hint. The message describes the violation fact (including access parameters and per-dimension out-of-bounds determination). The source location is the source file and line number corresponding to the detected item, which can directly locate the problematic statement. The Hint is a fix suggestion for that type of issue. Defects of the same type at the same location (for example, out-of-bounds in every iteration of a loop) are aggregated into one entry and marked with `same defect hit N times at this location`; entries with different identity keys (region, Acc tile address, mutex_id, event_id, etc.) are reported separately.

The detection types and their levels are as follows. **ERROR** indicates a deterministic error that must be resolved; **WARNING** indicates a suspicious issue that requires manual confirmation of whether it needs to be handled:

| Detection Type | Level | Detection Content |
|---|---|---|
| GM_OUT_OF_BOUNDS | ERROR | GM out-of-bounds access: offsets + tile valid_shape exceed the tensor shape (up to 5 dimensions, including getval/setval scalar access and make_tensor declared shape exceeding the source tensor). |
| TILE_OUT_OF_BOUNDS | ERROR | tile out-of-bounds access: offset + valid_shape exceed the TileType declared dimension (move/insert, set_validshape, tile scalar access). |
| TILE_OVERLAP | WARNING | The address ranges of two tiles overlap in the same memory space. |
| MUTEX_UNLOCK_BEFORE_LOCK / UNPAIRED_MUTEX_LOCK | ERROR | mutex_lock/mutex_unlock are not strictly alternately paired with the same (region, mutex_id, pipe) (unlock without lock, locked but not unlocked). |
| PHASE_MISMATCH | ERROR | Phase (AccPhase/STPhase, hardware unit_flag synchronization) usage error: the dst and acc of matmul_acc/matmul_mx_acc are not the same Tile (in-place contract); reads and writes with and without phase are mixed on the same Acc tile (hardware handshake and software synchronization do not order each other); K chain structure error (chain head mistakenly uses matmul_acc to accumulate to a residual value, matmul/matmul_bias appears in the middle of the chain to overwrite or clear the partial sum). |
| PHASE_DEADLOCK | ERROR | Phase state machine deadlock: no Final read consumes after a Final write (flag hanging), a read with STPhase waits for a flag that is never set, a write waits for a flag that is not cleared. |
| SYNC_UNPAIRED_SRC | ERROR | No paired sync_dst waits after sync_src is issued, causing a data race. |
| SYNC_EVENT_REUSE | ERROR | Before sync_dst completes the wait, the same event_id is set again by sync_src (a dangling flag is overwritten). |
| GM/TILE_OUT_OF_BOUNDS (SIMT) | ERROR | Scalar out-of-bounds access within a SIMT thread block (data[tid], etc., determined by runtime thread coordinates). |
| TILE_SLICE_UNALIGNED | ERROR | The Mat-space tile slice start point is not aligned to a 32-byte boundary (ND/DN) or an inner block of the fractal (NZ/ZN). |

### Disabling the Anomaly Detection Tool

After the issue is fixed, remove sanitizer=True from @pypto_pro.language.jit() and restore the production configuration. Re-run regression over all target Shapes, data types, TilingKeys, and block_dim to confirm that the issue is gone and performance is back to normal.

## Detection Examples

### GM Out-of-Bounds Access

GM out-of-bounds access includes three types: block out-of-bounds access, scalar out-of-bounds access, and make_tensor declared shape exceeding the source tensor.

#### Block Out-of-Bounds Access

Example description: row offset 32 plus tile valid window 64 exceeds the tensor row count 64.

```python
@pypto_pro.language.jit(sanitizer=True, auto_mutex=True)
def oob_kernel(x: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP16], z: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP16]):
    tt = pypto_pro.language.TileType(shape=[64, 64], dtype=pypto_pro.language.DT_FP16, target_memory=pypto_pro.language.MemorySpace.Vec)
    a_group = pypto_pro.language.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    with pypto_pro.language.section_vector():
        a = a_group.current()
        # Row offset 32: 32 + 64 = 96 > 64
        pypto_pro.language.load(a, x, [32, 0])
        pypto_pro.language.store(z, a, [0, 0])
```

```text
===== kernel 'oob_kernel' launch 6e0b31f4 (./build/oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] GM_OUT_OF_BOUNDS: offsets [32, 0] + valid_shape [64, 64] exceed tensor shape (64, 64) — dim0: offset 32 + valid_shape 64 = 96 > 64 (over by 32) at demo.py:68
      Hint: The tile valid_shape plus the loop offsets must stay inside the tensor logical shape on every dimension
```

Field interpretation:

- **offsets**: the start position of this access in each dimension of the tensor (for example, the third parameter of load).
- **valid_shape**: the tile valid window used by the access.

Conclusion: the load at line 68 of **demo.py** accesses a [64, 64] tensor with offset [32, 0]. In the row direction, 32 + 64 = 96 exceeds 64 by 32 elements. This can be located as a loop offset not capped by the tensor row count. The loop boundary or offset calculation needs to be checked.

#### Scalar Out-of-Bounds Access

Example description: the linear offset 64 of **setval** exceeds the 64 elements of the tensor.

```python
@pypto_pro.language.jit(sanitizer=True, auto_mutex=True)
def gm_scalar_oob_kernel(out: pypto_pro.language.Tensor[[64], pypto_pro.language.DT_INT32]):
    with pypto_pro.language.section_vector():
        # Linear offset 64: exceeds 64 elements
        pypto_pro.language.setval(out, 64, 1)
```

```text
===== kernel 'gm_scalar_oob_kernel' launch 1c94f7a2 (./build/gm_scalar_oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] GM_OUT_OF_BOUNDS: scalar access at linear offset 64 exceeds 64 elements at demo.py:17
      Hint: getval/setval offsets must stay inside the tensor element count
```

Field interpretation:

- **linear offset**: the element index on the tensor.

Conclusion: the **setval** at line 17 of **demo.py** writes index 64 on a tensor of 64 elements (the last valid index is 63). This can be located as a scalar write position out of bounds. The upper bound of this offset needs to be checked.

#### make_tensor Declared Shape Exceeding the Source Tensor

Example description: make_tensor declares a [200, 200] view on a [128, 128] source tensor. Shared storage causes the declaration to exceed the source capacity, and it is detected at declaration time.

```python
# Source x is [128, 128], declared [200, 200]
t2 = pypto_pro.language.make_tensor(x, [200, 200])
```

```text
===== kernel 'view_over_source_kernel' launch 9b3f1c2e (./build/view_over_source_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] GM_OUT_OF_BOUNDS: make_tensor view [200, 200] covers 80000 bytes, source tensor [128, 128] holds 32768 bytes at demo.py:1255
      Hint: A view shares its source's storage; keep its shape/stride size within the source
```

Field interpretation:

- Bracket after the make_tensor view: the declared shape.
- **covers**: the number of bytes actually covered after expansion by shape and stride.
- **holds**: the byte capacity of the source tensor.

Conclusion: the view declaration [200, 200] (covering 80000 bytes) at line 1255 of **demo.py** is attached to a [128, 128] (32768 bytes) source tensor. This can be located as a declaration exceeding the source capacity. The view shape and the actual size of the source tensor need to be verified.

### Tile Out-of-Bounds Access

Tile out-of-bounds access includes four types: move offset out of bounds, insert offset out of bounds, dynamic **set_validshape** window out of bounds, and scalar access out-of-bounds.

#### Move Offset Out of Bounds

Example description: move accesses a tile declared as [64, 64] with offset [32, 0]. The offset plus window exceeds the declared dimension.

```python
# tile declared as [64, 64], offset 32 + window 64 = 96 > 64
pypto_pro.language.move(a_l0a, cur_a, offset=[32, 0])
```

```text
===== kernel 'tile_move_offset_oob_kernel' launch 4d2a80be (./build/tile_move_offset_oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] TILE_OUT_OF_BOUNDS: offsets [32, 0] + valid_shape [64, 64] exceed tile shape [64, 64] — dim0: offset 32 + valid_shape 64 = 96 > 64 (over by 32) at demo.py:227
      Hint: Keep the tile's valid shape within the declared TileType dims
```

Field interpretation:

- Bracket after **exceed tile shape**: the TileShape declared by TileType (the corresponding position in GM out-of-bounds access is the tensor shape).

Conclusion: the move at line 227 of **demo.py** accesses a tile declared as [64, 64] with offset [32, 0]. In the row direction, 32 + 64 = 96 exceeds 64 by 32 elements. This can be located as an in-tile offset exceeding the declared dimension. The copy offset needs to be checked, or a larger tile should be used.

#### Insert Offset Out of Bounds

Example description: insert writes a [64, 64] src to offset [96, 0] of a dst declared as [128, 64]. The write offset plus window exceeds the declared dimension.

```python
# dst declared as [128, 64], src window [64, 64], write offset 96: 96 + 64 = 160 > 128
pypto_pro.language.insert(dst, src, offset=[96, 0])
```

```text
===== kernel 'insert_oob_kernel' launch 7f51c39d (./build/insert_oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] TILE_OUT_OF_BOUNDS: offsets [96, 0] + valid_shape [64, 64] exceed tile shape [128, 64] — dim0: offset 96 + valid_shape 64 = 160 > 128 (over by 32) at demo.py:64
      Hint: Keep the tile's valid shape within the declared TileType dims
```

Field interpretation:

- Bracket after **exceed tile shape**: the declared dimension of the destination tile (dst).
- **offsets** and **valid_shape**: the write offset and the valid window of **src**. Their sum must not exceed the declared dimension of **dst**.

Conclusion: the **insert** at line 64 of **demo.py** writes a [64, 64] src to offset [96, 0] of a [128, 64] dst. In the row direction, 96 + 64 = 160 exceeds 128 by 32 elements. This can be located as an insufficient declared dimension of the destination tile or an excessively large write offset.

#### Dynamic set_validshape Window Out-of-Bounds

Example description: The dynamic window **m** set by **set_validshape** is **65** at runtime, which exceeds the tile's declared dimension of 64. The window-setting statement itself reports **TILE_OUT_OF_BOUNDS**, and subsequent accesses through the over-limit window additionally report **GM_OUT_OF_BOUNDS**.

```python
# The tile is declared as [64, 64], and the dynamic window m is 65 at runtime (not capped with min)
pypto_pro.language.set_validshape(t, [m, 64])
pypto_pro.language.load(t, a, [0, 0])
pypto_pro.language.store(out, t, [0, 0])
```

```text
===== kernel 'validshape_oob_kernel' launch 2a8e64cf (./build/validshape_oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 3 issue(s) detected
[1/3] GM_OUT_OF_BOUNDS: offsets [0, 0] + valid_shape [65, 64] exceed tensor shape (64, 64) — dim0: offset 0 + valid_shape 65 = 65 > 64 (over by 1) at demo.py:46
      Hint: The tile valid_shape plus the loop offsets must stay inside the tensor logical shape on every dimension
[2/3] GM_OUT_OF_BOUNDS: offsets [0, 0] + valid_shape [65, 64] exceed tensor shape (64, 64) — dim0: offset 0 + valid_shape 65 = 65 > 64 (over by 1) at demo.py:47
      Hint: The tile valid_shape plus the loop offsets must stay inside the tensor logical shape on every dimension
[3/3] TILE_OUT_OF_BOUNDS: offsets [0, 0] + valid_shape [65, 64] exceed tile shape [64, 64] — dim0: offset 0 + valid_shape 65 = 65 > 64 (over by 1) at demo.py:45
      Hint: Keep the tile's valid shape within the declared TileType dims
```

Field interpretation:

- [3/3]: Out-of-bounds of the window-setting statement itself (the window [65, 64] set by **set_validshape** on line 45 of **demo.py** exceeds the tile declaration [64, 64]).
- [1/3] and [2/3]: Consequential errors reported when subsequent load/store accesses the tensor through the over-limit window.

Conclusion: The dynamic window is not capped by the tile's declared dimension. The upper bound of the window must be limited using min or similar means.

#### Scalar Out-of-Bounds Access

Example description: The linear offset 4096 of **getval** exceeds the 4096 elements of the [64, 64] tile.

```python
# The tile is declared as [64, 64] (4096 elements), and the linear offset 4096 exceeds the range
pypto_pro.language.setval(out, 0, pypto_pro.language.getval(t, 4096))
```

```text
===== kernel 'tile_scalar_oob_kernel' launch 5c0d97b1 (./build/tile_scalar_oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] TILE_OUT_OF_BOUNDS: scalar tile access at linear offset 4096 exceeds 4096 elements (dims [64,64]) at demo.py:31
      Hint: getval/setval offsets must stay inside the tile element count
```

Field interpretation:

- Brackets after dims: the tile's declared dimension.

Conclusion: The **getval** on line 31 of **demo.py** reads index 4096 (the last valid index is 4095) on the [64, 64] tile (4096 elements). This can be located as a scalar out-of-bounds access on the tile, and the calculation of the offset needs to be checked.

### Tile Address Overlap

Example description: The address ranges of two tiles on UB intersect, and a WARNING is reported (this may be an intentional reuse arrangement or an address planning error).

```python
ta_group = pypto_pro.language.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
tb_group = pypto_pro.language.make_tile_group(type=tt, addrs=0x1000, mutex_ids=[1])  # The address intersects with ta_group
ta = ta_group.current()
tb = tb_group.current()
```

```text
===== kernel 'overlap_kernel' launch 3b7e05d8 (./build/overlap_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] TILE_OVERLAP: tile range [Vec 0x0, 0x2000) overlaps another tile [Vec 0x1000, 0x3000) at demo.py:124
      Hint: Two tiles must not share on-chip address space
```

Field interpretation:

- Brackets after tile range: the memory space and address range (left-closed, right-open) of the tile where the detected item resides.
- Brackets after overlaps another tile: the range of the other tile that intersects with it.
- Same memory space: both fall on Vec (UB).

Conclusion: The two tiles on line 124 of **demo.py** occupy [0x0, 0x2000) and [0x1000, 0x3000) on UB respectively, overlapping by 0x1000 bytes starting from 0x1000. The addr planning of the two tiles needs to be verified, or it should be confirmed whether the reuse is intentional.

### Mutex Pairing Error

Mutex pairing errors fall into two categories: unlock without lock and locked but not unlocked. Defects of the same type at the same location are aggregated only when (execution core, mutex_id, pipe) are all identical; they are output separately if any field differs.

#### Unlock Without Lock

Example description: **mutex_unlock** is not paired with a **mutex_lock** of the same (region, mutex_id, pipe).

```python
# Unlock without a preceding lock
pypto_pro.language.system.mutex_unlock(mutex_id=7, pipe=pypto_pro.language.PipeType.MTE2)
```

```text
===== kernel 'mutex_unlock_before_lock_kernel' launch e9120fa4 (./build/mutex_unlock_before_lock_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] MUTEX_UNLOCK_BEFORE_LOCK: mutex_unlock(mutex_id=7, pipe=MTE2, region=1) without a preceding mutex_lock at demo.py:705
      Hint: Every mutex_unlock must be paired with a mutex_lock on the same (region, mutex_id, pipe)
```

Field interpretation:

- **region**: the execution core number (the mutex hardware slots of different execution cores are independent, and pairing is distinguished by region).
- **mutex_id**: the lock number.
- **pipe**: the pipeline protected by the lock.

Conclusion: The **mutex_unlock** on line 705 of **demo.py** unlocks the lock with **mutex_id** 7 and pipe MTE2 on region 1, but there is no corresponding **mutex_lock** before it. This can be located as an unlock lacking a paired lock; the lock needs to be added or the redundant unlock removed.

#### Locked but Not Unlocked

When a **mutex_lock** is executed and no paired **mutex_unlock** occurs until the end of the kernel, **UNPAIRED_MUTEX_LOCK** is reported, and the report location is anchored at the dangling **mutex_lock** statement.

### Phase (AccPhase/STPhase) Error

Phase detection targets the AccPhase of matmul and the STPhase of store/move/insert (hardware unit_flag synchronization). Defects of the same type at the same location are aggregated only when (execution core, Acc tile address) are all identical; violations on different cores or different Acc tiles are reported separately. Detection includes two types: **PHASE_MISMATCH** (in-place contract violation, mixed use of synchronization mechanisms, and chain structure error) and **PHASE_DEADLOCK** (flag state machine deadlock). The in-place contract means that the dst and acc of **matmul_acc**/**matmul_mx_acc** must be the same tile, that is, in-place accumulation. The following examples are all cube-segment matmul scenarios and do not cover the in-place contract violation subtype.

#### Matmul with Phase, Store Missing Phase

Example description: Matmul has declared the hardware **unit_flag** handshake with **AccPhase.Final**, but the **store** that consumes it is not paired with **STPhase**, resulting in mixed use of two synchronization mechanisms. Fixpipe may read the data before matmul completes (**PHASE_MISMATCH**).

```python
@pypto_pro.language.jit(sanitizer=True, auto_mutex=True)
def phase_mixed_sync_kernel(a: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP16], b: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP16], out: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP32]):
    mat_a = pypto_pro.language.make_tile_group(type=pypto_pro.language.TileType(shape=[64, 64], dtype=pypto_pro.language.DT_FP16, target_memory=pypto_pro.language.MemorySpace.Mat), addrs=0x0000, mutex_ids=[0])
    mat_b = pypto_pro.language.make_tile_group(type=pypto_pro.language.TileType(shape=[64, 64], dtype=pypto_pro.language.DT_FP16, target_memory=pypto_pro.language.MemorySpace.Mat), addrs=0x8000, mutex_ids=[1])
    left_g = pypto_pro.language.make_tile_group(type=pypto_pro.language.TileType(shape=[64, 64], dtype=pypto_pro.language.DT_FP16, target_memory=pypto_pro.language.MemorySpace.Left), addrs=0x0000, mutex_ids=[2])
    right_g = pypto_pro.language.make_tile_group(type=pypto_pro.language.TileType(shape=[64, 64], dtype=pypto_pro.language.DT_FP16, target_memory=pypto_pro.language.MemorySpace.Right), addrs=0x0000, mutex_ids=[3])
    acc_g = pypto_pro.language.make_tile_group(type=pypto_pro.language.TileType(shape=[64, 64], dtype=pypto_pro.language.DT_FP32, target_memory=pypto_pro.language.MemorySpace.Acc), addrs=0x0000, mutex_ids=[4])
    with pypto_pro.language.section_cube():
        ma = mat_a.current()
        mb = mat_b.current()
        pypto_pro.language.load(ma, a, [0, 0])
        pypto_pro.language.load(mb, b, [0, 0])
        al = left_g.current()
        br = right_g.current()
        pypto_pro.language.move(al, ma)
        pypto_pro.language.move(br, mb)
        ac = acc_g.current()
        pypto_pro.language.matmul(ac, al, br, phase=pypto_pro.language.AccPhase.Final)
        # Violation point: Matmul carries a phase, but the store that consumes it is not paired with STPhase
        pypto_pro.language.store(out, ac, [0, 0])
```

```text
===== kernel 'phase_mixed_sync_kernel' launch 3e7f1a2b (./build/phase_mixed_sync_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 2 issue(s) detected
[1/2] PHASE_DEADLOCK: region 0, Acc tile 0x0 ends with the unit_flag still set: the Final write has no Final read to consume it at demo.py:82
      Hint: A Final write must be followed by a Final read (store/move) in the same chain
[2/2] PHASE_MISMATCH: region 0, Acc tile 0x0: matmul uses phase (hardware unit_flag sync) while a store/move on the same block omits STPhase (software sync) -- the two mechanisms mix and Fixpipe may read data before the matmul finishes at demo.py:82
      Hint: When any matmul of a chain uses phase, the consuming store/move must use STPhase as well
```

Field interpretation:

- **region** / **Acc tile**: the phase state is tracked independently by (execution core, Acc tile address), and the report is anchored at the statement where the mixed use occurs.
- Two synchronization mechanisms: the write of Matmul with a phase is ordered by the hardware **unit_flag** handshake, while the read of store without **STPhase** is ordered by software synchronization; no ordering relationship is constituted between the two.

Conclusion: The store on line 82 of **demo.py** consumes the Matmul result with **AccPhase.Final**, but it does not carry **STPhase.Final** itself, so Fixpipe may read the data before Matmul completes. The store needs to be supplemented with **phase=STPhase.Final**, or the phase should be removed from both sides simultaneously.

#### No Read Consumption After Final Write

Example description: After the last block of the K chain completes its write with **AccPhase.Final**, no store/move with **STPhase.Final** consumes it, and the flag of that Acc tile is still in the set state at the end of the kernel. This startup can complete, but the next write to the same Acc tile will wait for the flag to be cleared to zero and deadlock (**PHASE_DEADLOCK**).

```python
    # Tile declaration and loading as in the previous example
    with pypto_pro.language.section_cube():
        ...
        # Violation point: the store is missing after the Final write, and this Final has no consumer
        pypto_pro.language.matmul(ac, al, br, phase=pypto_pro.language.AccPhase.Final)
```

```text
===== kernel 'phase_dangling_final_kernel' launch 7c21d0e8 (./build/phase_dangling_final_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] PHASE_DEADLOCK: region 0, Acc tile 0x0 ends with the unit_flag still set: the Final write has no Final read to consume it at demo.py:95
      Hint: A Final write must be followed by a Final read (store/move) in the same chain
```

Field interpretation:

- **ends with the unit_flag still set**: when replaying to the end of the kernel, the **unit_flag** of this (region, Acc tile) is still set by the Final write and is not cleared to zero by a Final read.
- Report location: anchored at the Final write statement that set the flag.

Conclusion: The Matmul on line 95 of **demo.py** writes the Acc tile with **AccPhase.Final**, and there is no Final read consumption until the end of the kernel, leaving the flag dangling. The missing store needs to be added, or, if no data needs to be moved out, the phase should be removed and software synchronization used instead.

#### Misuse of matmul_acc at the Head of the K Chain

Example description: When the same Acc tile is reused by tiling along the M dimension, the head block of the chain in the second round of the loop misuses **matmul_acc** (the middle-segment code was copied without modification). The partial sum is accumulated to the residual value from the previous round, producing a silent error in the result (**PHASE_MISMATCH**).

```python
    # Tile declaration and loading as in the previous example, where a is [128, 128] and out is [128, 64]
    with pypto_pro.language.section_cube():
        ac = acc_g.current()
        for i in pypto_pro.language.range(0, 128, 64):
            for k in pypto_pro.language.range(0, 128, 64):
                # al/br: load the operands of this round by [i, k] (as in the previous example)
                if k == 0:
                    if i == 0:
                        pypto_pro.language.matmul(ac, al, br, phase=pypto_pro.language.AccPhase.Partial)
                    else:
                        # Violation point: the head of the chain in the second round misuses matmul_acc, accumulating to the partial sum left over from the previous round
                        pypto_pro.language.matmul_acc(ac, ac, al, br, phase=pypto_pro.language.AccPhase.Partial)
                else:
                    pypto_pro.language.matmul_acc(ac, ac, al, br, phase=pypto_pro.language.AccPhase.Final)
            pypto_pro.language.store(out, ac, [i, 0], phase=pypto_pro.language.STPhase.Final)
```

```text
===== kernel 'phase_acc_chain_head_kernel' launch 41ab09f7 (./build/phase_acc_chain_head_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 2 issue(s) detected
[1/2] PHASE_MISMATCH: matmul_acc is the first write of a chain on region 0, Acc tile 0x0: it accumulates onto leftover or uninitialized L0C data instead of overwriting it at demo.py:118
      Hint: Start an in-place chain with matmul (overwrite), not matmul_acc
[2/2] PHASE_DEADLOCK: store/move read on region 0, Acc tile 0x0 waits for the unit_flag to be set, but no Final write has set it at demo.py:120
      Hint: The last matmul of the chain must use AccPhase.Final before an STPhase read
```

Field interpretation:

- K chain: the entire segment of K-loop writes between two stores (Final reads) on the same Acc tile. The head of the chain must use an overwrite write (matmul or matmul_bias) to establish the base value, while the middle segment and the last block use **matmul_acc**.
- **is the first write of a chain**: the first write of the new chain in the second round of the i loop is **matmul_acc**, which does not overwrite first but directly accumulates to the partial sum left over from the previous round.

Conclusion: The **matmul_acc** on line 118 of **demo.py** is the first write of a new K chain, but its accumulation semantics treat the residual value from the previous round as the base value, making the output silently too large. The head of the chain must be changed back to matmul (or matmul_bias) for an overwrite write. Symmetrically, matmul appearing in the middle of the chain will overwrite and discard the existing partial sum; matmul_bias appearing in the middle of the chain will perform L0C Buffer initialization and clear the existing partial sum to zero. These belong to the same type of K chain structure error.

### Sync Pairing Errors

Sync detection covers pairing errors of **sync_src**/**sync_dst**. A pair is formed only when the four parameters region, **set_pipe**, **wait_pipe**, and **event_id** of **sync_src** and **sync_dst** are completely identical. Pairing errors fall into two categories: **SYNC_UNPAIRED_SRC** (no matching dst waits after src is issued, causing a data race) and **SYNC_EVENT_REUSE** (the same **event_id** is set again before dst completes waiting).

When errors of the same type occur repeatedly at the same source location, diagnostics are merged and annotated with a hit count only when the four fields **region**, **event_id**, **set_pipe**, and **wait_pipe** are all identical; output separately if any field differs.

#### Missing sync_dst

Example description: After the MTE2 copy, only **sync_src** is issued and the paired **sync_dst** is omitted. The V-side computation does not form an order with the copy, resulting in a data race (**SYNC_UNPAIRED_SRC**).

```python
@pypto_pro.language.jit(sanitizer=True)
def sync_missing_dst_kernel(a: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP32], b: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP32], out: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP32]):
    tt = pypto_pro.language.TileType(shape=[64, 64], dtype=pypto_pro.language.DT_FP32, target_memory=pypto_pro.language.MemorySpace.Vec)
    ta = pypto_pro.language.make_tile(tt, addr=0x0000)
    tb = pypto_pro.language.make_tile(tt, addr=0x4000)
    tc = pypto_pro.language.make_tile(tt, addr=0x8000)
    with pypto_pro.language.section_vector():
        pypto_pro.language.load(ta, a, [0, 0])
        pypto_pro.language.load(tb, b, [0, 0])
        # Violation point: sync_dst(set_pipe=MTE2, wait_pipe=V, event_id=0) is missing
        pypto_pro.language.system.sync_src(set_pipe=pypto_pro.language.PipeType.MTE2, wait_pipe=pypto_pro.language.PipeType.V, event_id=0)
        pypto_pro.language.add(tc, ta, tb)
        pypto_pro.language.store(out, tc, [0, 0])
```

```text
===== kernel 'sync_missing_dst_kernel' launch 8d40e6b2 (./build/sync_missing_dst_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] SYNC_UNPAIRED_SRC: sync_src on region=0, event_id=0, set_pipe=MTE2, wait_pipe=V sets a flag no sync_dst waits for (data race: the consumer runs unordered against the producer) at demo.py:217
      Hint: Every sync_src must be followed by a matching sync_dst with the same set_pipe, wait_pipe and event_id
```

Field interpretation:

- **region** / **set_pipe** / **wait_pipe** / **event_id**: the four elements of the pairing key, namely the execution core, the set pipeline, the wait pipeline, and the event number. A pair is formed only when all four are completely identical.
- **data race**: no one waits for this flag, and there is no order guarantee between the V-side add/store and the MTE2 copy.

Conclusion: The **sync_src** at line 217 of **demo.py** sets event 0 but no **sync_dst** waits for it. A **sync_dst(set_pipe=MTE2, wait_pipe=V, event_id=0)** must be added immediately after it to ensure that the copy is complete when add executes.

#### Reusing an Event Before It Is Consumed

Example description: The **sync_src** of the same **event_id** is set again before the paired **sync_dst** completes waiting.

```python
# Double-buffered copy reuses event 0, but the second-round set occurs before sync_dst waits
for i in pypto_pro.language.range(0, 2):
    pypto_pro.language.load(ta, a, [i * 64, 0])
    # Violation point: the sync_src at i=1 sets event 0 again before sync_dst waits for it
    pypto_pro.language.system.sync_src(set_pipe=pypto_pro.language.PipeType.MTE2, wait_pipe=pypto_pro.language.PipeType.V, event_id=0)
pypto_pro.language.system.sync_dst(set_pipe=pypto_pro.language.PipeType.MTE2, wait_pipe=pypto_pro.language.PipeType.V, event_id=0)
```

```text
===== kernel 'sync_event_reuse_kernel' launch 6a3b5c7e (./build/sync_event_reuse_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] SYNC_EVENT_REUSE: sync_src on region=0, event_id=0, set_pipe=MTE2, wait_pipe=V fires again before the previous sync_dst consumed the event (the pending flag is overwritten) at demo.py:232
      Hint: The same event_id may only be reused after its sync_dst has completed the wait
```

Field interpretation:

- **fires again before the previous sync_dst consumed the event**: when the second **sync_src** occurs, no **sync_dst** has yet waited for the previously set event 0.
- **the pending flag is overwritten**: the hardware flag has only one bit, so the second set overwrites the first, and the waiting side cannot distinguish which set it is waiting for.

Conclusion: The **sync_src** at line 232 of **demo.py** (round i=1) sets the same event again before **sync_dst** waits for event 0. Before reusing the same **event_id**, the paired **sync_dst** must first complete waiting, or a new **event_id** must be used for the new round of copy.

### SIMT Scalar Out-of-Bounds Access

GM scalar access (data[tid]) and atomic operations (pl.simt.atomic_add, etc.) within a SIMT thread block (@pypto_pro.language.vector_function(mode="simt")) are likewise instrumented. Thread coordinates are evaluated at runtime, and out-of-bounds accesses are recorded in the report in the form of thread coordinates. The detected type shares **GM_OUT_OF_BOUNDS** or **TILE_OUT_OF_BOUNDS** with the kernel body.

#### SIMT Scalar Out-of-Bounds Access

Example description: Within the SIMT thread block, the thread coordinate tid of data[tid] exceeds the 64 elements of the tensor (a 64-thread launch accesses a tensor of [64], and tid=64 is out of bounds).

```python
@pypto_pro.language.jit(sanitizer=True, auto_mutex=False)
def simt_oob_kernel(data: pypto_pro.language.Tensor[[64], pypto_pro.language.DT_INT32]):
    @pypto_pro.language.vector_function(mode="simt", max_threads=128)
    def read_thread(data):
        tid = pypto_pro.language.simt.linear_thread_idx()
        _value = data[tid]
    with pypto_pro.language.section_vector():
        read_thread[128](data)
```

```text
===== kernel 'simt_oob_kernel' launch a1b2c3d4 (./build/simt_oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] GM_OUT_OF_BOUNDS: scalar access dim0: index 64 is outside [0, 64) of Tensor logical shape; this is a logical bound, not the backing allocation size  (same defect hit 64 times at this location) at demo.py:12
      Hint: Keep scalar index for dim0 within the Tensor logical shape
```

Field interpretation:

- **index**: the out-of-bounds thread coordinate (the first reported thread, here tid=64).
- **same defect hit 64 times**: among the 128 threads, the 64 threads with tid in [64,128) all trigger the out-of-bounds access at the same location, aggregated into one entry and annotated with the hit count.
- **logical bound**: the logical boundary (the declared tensor shape), not the underlying allocated size.

Conclusion: For data[tid] at line 12 of **demo.py**, **tid** can reach 127 under 128 threads, while the tensor has only 64 elements. The thread coordinate must be truncated to the tensor size, or a smaller **max_threads** must be used.

### Tile Slice Out-of-Bounds and Unaligned Start Point

Tile slice operations (tile[r:r+h, c:c+w]) on UB, L1 Buffer, and L0C Buffer detect two types of issues at runtime: the slice window exceeds the parent tile's runtime **valid_shape** (**TILE_OUT_OF_BOUNDS**), and the slice start point is not aligned to the boundary required by the physical layout (**TILE_SLICE_UNALIGNED**). The slice start point, window, and the parent tile's runtime **valid_shape** are all recorded as runtime expressions and evaluated by the device before the slice executes. Dynamic offsets (such as a start point computed from a loop variable) are likewise covered.

#### Slice Window Out-of-Bounds

Example description: The parent tile is declared as [64, 64] with valid_shape set to [51, 99]. The slice takes [16:48, 40:107], and in the column direction 40 + 67 = 107 exceeds the runtime valid_shape of 99.

```python
@pypto_pro.language.jit(sanitizer=True, auto_mutex=False)
def slice_oob_kernel(a: pypto_pro.language.Tensor[[64, 128], pypto_pro.language.DT_FP16]):
    tile = pypto_pro.language.make_tile(pypto_pro.language.TileType(
        shape=[64, 128], dtype=pypto_pro.language.DT_FP16,
        target_memory=pypto_pro.language.MemorySpace.Mat, layout=pypto_pro.language.ND), addr=0x8000)
    with pypto_pro.language.section_cube():
        pypto_pro.language.set_validshape(tile, [51, 99])
        # Violation point: column start 40 + window 67 = 107 > runtime valid_shape 99
        view = tile[16:48, 40:107]
```

```text
===== kernel 'slice_oob_kernel' launch b2c3d4e5 (./build/slice_oob_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] TILE_OUT_OF_BOUNDS: Tile slice window [32, 67] at offsets [16, 40] is invalid for the parent Tile's runtime valid_shape [51, 99] — dim1: offset 40 + valid_shape 67 = 107 > 99 (over by 8) at demo.py:18
      Hint: Keep the slice within the parent Tile's runtime valid_shape
```

Field interpretation:

- Brackets after **Tile slice window**: the row and column window size of the slice (end point minus start point).
- Brackets after **at offsets**: the slice start point coordinates.
- Brackets after **parent Tile's runtime valid_shape**: the runtime valid shape of the parent tile at the moment the slice executes.
- **dim1: offset 40 + valid_shape 67 = 107 > 99**: in the column direction, 40 (start point) plus 67 (window) exceeds 99 (runtime bound) by 8 elements.

Conclusion: The slice at line 18 of **demo.py** is out of bounds in the column direction. The column window of 67 plus the start point of 40 exceeds the parent tile's runtime **valid_shape** of 99. The column window must be reduced or the start point lowered so that it falls within the runtime valid range.

#### Unaligned Slice Start Point (ND/DN 32-Byte Alignment)

Example description: The slice start point of a Mat-space tile in ND layout does not fall on a 32-byte boundary. Under the FP16 dtype, the column start point must be a multiple of 16 to ensure that the slice's first address is 32-byte aligned.

```python
# ND layout, FP16, tile base address 0x8000 (already aligned), column start 30: 30×16bit=480bit=60 bytes, not a multiple of 32
view = tile[16:48, 30:46]
```

```text
===== kernel 'slice_unaligned_kernel' launch c3d4e5f6 (./build/slice_unaligned_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] TILE_SLICE_UNALIGNED: Tile ND slice start [16, 30] bit address 295392 is not 32-byte (256-bit) aligned at demo.py:22
      Hint: Align the slice start address to 32 bytes, including sub-byte element offsets
```

Field interpretation:

- **bit address**: the absolute address of the first element of the slice (in bits), computed from the parent tile's current address, the physical layout stride, and the dtype bit width.
- **is not 32-byte (256-bit) aligned**: this address is not divisible by 256 (32 bytes = 256 bits).
- **sub-byte element offsets**: odd element offsets of half-byte dtypes such as FP4 fall in the middle of a byte, and recording in bits allows precise determination.

Conclusion: The column start point of 30 in the slice at line 22 of **demo.py** produces the address 283104 under FP16, which is not divisible by 256 (295392 mod 256 = 224). The column start point must be adjusted to a multiple of 16 (for example, change 30 to 32).

#### Unaligned Slice Start Point (NZ/ZN Fractal Inner Block Alignment)

Example description: The slice start point of a Mat-space tile in NZ layout does not fall on a fractal inner block boundary. Under FP16, the NZ inner block is (16, 16), so both the row and column start points must be multiples of 16.

```python
# NZ layout, FP16, inner block (16, 16), row start 8: 8 mod 16 ≠ 0
view = tile[8:24, 16:32]
```

```text
===== kernel 'slice_nz_unaligned_kernel' launch d4e5f6a7 (./build/slice_nz_unaligned_kernel__3510__d0/tk_none) =====
PyPTO Sanitizer: 1 issue(s) detected
[1/1] TILE_SLICE_UNALIGNED: Tile NZ slice start [8, 16] is unaligned to the [16, 16] fractal inner block at demo.py:25
      Hint: Start fractal slices at multiples of the inner block, as the static slice contract requires
```

Field interpretation:

- **is unaligned to the [16, 16] fractal inner block**: in the start point [8, 16], the row direction value **8** is not a multiple of the inner block row count 16 (the column direction value **16** is already aligned).
- **fractal inner block**: computed from the tile's fractal, without distinguishing memory space. When fractal=1024, it is (16, 16); when fractal=512, NZ is (16, 256/dtype.bit), and the row and column meanings of ZN are transposed.

Conclusion: The row start point of 8 in the slice at line 25 of **demo.py** is not aligned to the row boundary 16 of the NZ inner block. The row start point must be adjusted to a multiple of 16 (for example, change 8 to 16), or switch to ND layout (which requires only 32-byte address alignment).
