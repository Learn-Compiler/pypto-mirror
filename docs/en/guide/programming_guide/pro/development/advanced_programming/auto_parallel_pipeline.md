# Automatic CV Parallel Pipeline

<!-- md-trans-meta sourceCommit=96d4c021dca1aa8310d3032f313db51320700faf translatedAt=2026-12-08T01:17:16.942Z pushedAt=2026-12-21T06:39:04.348Z nl=2 -->

## Function Description

In a CV fusion operator, the Cube and Vector computations depend on each other. If they are executed as a serial pipeline, one core can only be idle while the other core is working. To improve the parallelism between CV, the upstream core computes several iterations in advance, while the downstream core processes the data of earlier iterations that the upstream core has already computed. The two cores work simultaneously at staggered paces, thereby hiding each other's waiting time.

Automatic CV parallel pipeline is a compile-time transformation of **pypto_pro.language.jit**, which provides two capabilities:

- **Automatic pipeline scheduling**: automatically rewrites the hand-written serial pipeline kernel code of a CV fusion operator into a parallel pipeline version to improve performance.
- **Automatic inter-core synchronization**: the serial version developed by the user does not need to hand-write any CV inter-core synchronization instructions; the parallel pipeline version inserts all required inter-core synchronization.

The following figure compares the execution graphs of the same operator (4 stages, with Cube/Vector alternating) under the serial pipeline and the parallel pipeline (Cube executes 2 iterations in advance):

**Figure 1 Comparison of execution rhythms between the serial pipeline and the parallel pipeline**

![Comparison of execution rhythms between the serial pipeline and the parallel pipeline](../../../../figures/pro/pro_parallel_pipeline_serial_vs_parallel.svg "Comparison of execution rhythms between the serial pipeline and the parallel pipeline")

In the figure, `sN·iM` indicates that stage N is currently processing the data of iteration M, and the width of each cell represents the time cost of that stage (the time cost of each stage differs, and the values in the figure are illustrative).

It should be noted that the upper bound of the pipelining benefit is determined by the **slower core**: in the figure, the time cost of a single iteration on the Vector side is higher than that on the Cube side, so the steady-state rhythm is determined by the Vector side, and the Cube side has waiting gaps. The more balanced the stage partition (the closer the time costs of the two cores), the fuller the pipeline is filled and the higher the benefit. In addition, the establishment and draining of the pipeline each require several beats; the more iterations there are, the lower the proportion of this overhead.

## Usage

The usage constraints of the automatic CV parallel pipeline are listed in the "Note" after each usage step below, and should be checked against the corresponding step during development.

### Writing Stage Functions

The user needs to partition the operator into several computation flows, each corresponding to a stage function, which is identified by the **@pypto_pro.language.pipeline.stage** decorator.

```python
import pypto_pro.language as pl

@pl.pipeline.stage
def stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db):
    """Cube: mm1 = A_i @ B"""
    cur_a = a_l1_db.next()
    pl.load(cur_a, a, [ki * TILE, 0])
    ...  # Ordinary Tile/Buffer operations, no synchronization needs to be written
```

> [!NOTE] Note
>
> - A stage function cannot be nested within another stage, and cannot have a return value; an ordinary function called by a stage cannot return a Tile or Tile Group.
> - The parameters of a stage function support scalars (integer, floating-point, Boolean), fixed-length one-dimensional scalar arrays, Tensor, Tile, Tile Group, ordinary tuples, the return value of `pypto_pro.language.make_tuple()`, and structures declared by `pypto_pro.language.struct()`. The fields of a structure support only scalars and fixed-length one-dimensional scalar arrays. `pypto_pro.language.struct_array()` is not supported. The values in `pypto_pro.language.make_tuple()` and ordinary tuples need to be determined outside the pipeline loop and do not change with iterations inside the loop.

### Declaring Cross-Core Shared Buffers

A cross-core shared Buffer can only use the UB or L1 Buffer private to each core, and is declared through the make_tile_group interface. **Using GM (workspace) for data handoff is not supported**. In this section, each position used in round-robin is collectively referred to as a slot, and a slot is one block of tile in the buffer.

`mutex_ids` and `fwd_ids`/`bwd_ids` act on different scopes: `mutex_ids` is used to manage the pipeline synchronization and address reuse of Tiles within a core; `fwd_ids` and `bwd_ids` are used for data handoff between Cube and Vector. Only when `fwd_ids` or `bwd_ids` is declared and the Buffer is used by a Cube stage and a Vector stage respectively does the framework recognize it as a cross-core shared Buffer and insert the corresponding inter-core synchronization.

The count of `fwd_ids` and `bwd_ids` is not required to always be consistent with the number of slots: one id can be configured for each slot respectively, or only one id shared by all slots can be configured. Sharing one inter-core synchronization id serializes the handoff between different slots, which can reduce the occupation of synchronization ids but may lower the pipeline parallelism.

`fwd_ids` is forward synchronization (the producer notifies the consumer after writing), where a set is inserted after the producer stage and a wait is inserted before the consumer stage; `bwd_ids` is backward synchronization (the consumer notifies the producer that it can overwrite after finishing), where a set is inserted after the consumer stage and a wait is inserted before the producer stage. When only `fwd_ids` is configured, it only ensures that the consumer reads the data written by the producer, and does not ensure that the consumer has finished reading when the producer overwrites in the next round. The slot used in each iteration rotates by the number of slots; the inter-core synchronization id rotates by `ids[iteration number % len(ids)]`, so the rotation periods of the two can differ.

The producer and the consumer are located on two cores, each holding a slot cursor of the Buffer, and each stage advances by one step in each iteration from its first execution. Therefore, the cursor values of the two cores are both equal to the task number currently processed by that stage: the slot written by the producer for a task is automatically consistent with the slot retrieved by the consumer when processing that task. Simply use `group.next()` to retrieve the slot, with no need to compute the index.

> [!NOTE] Note
>
> - Cross-core Buffers and intra-core Buffers need to be declared inside the kernel function body and outside all loops, and can also be returned by an ordinary function called inside the kernel function body; they cannot be written inside a stage, nor inside an ordinary function called by a stage.
> - The declared return value must be bound to a variable in the kernel function body, and cannot be directly passed in as an argument to a call.
> - Each Buffer uses a different variable name, and duplicate names are not allowed even in different sections.
> - The automatic pipeline only recognizes cross-core shared Buffers declared by make_tile_group. The tensor view on GM created by [pypto_pro.language.make_tensor](../../../../../api/pro_api/SIMD-API/resource_management/make_tensor.md) is not a cross-core shared Buffer, and the framework will not insert any inter-core synchronization when Cube and Vector hand off data through it; data that needs cross-core handoff must be placed in a UB or L1 Buffer.
> - The automatic pipeline does not scan tiles declared by [pypto_pro.language.make_tile](../../../../../api/pro_api/SIMD-API/resource_management/make_tile.md), and will not insert any synchronization for ops that access it. The framework also does not check its address; when its address range overlaps with a cross-core Buffer (or a Buffer that reuses the address of a cross-core Buffer), it will not report an error, but it also will not insert synchronization, and the developer must ensure that the addresses do not conflict. For Buffers participating in the pipeline, it is recommended to declare them uniformly with make_tile_group; when round-robin and automatic synchronization are not needed, simply configure `depth` without configuring `mutex_ids`.
> - A cross-core Buffer needs to be used by exactly two adjacent stages, which are located on Cube and Vector respectively and form a one-to-one producer and consumer relationship. When data needs to be sent to a later stage, it should be handed off stage by stage.
> - The value range of `fwd_ids` and `bwd_ids` is 0 to 15. They can only be written directly as a compile-time constant integer list, or use a variable bound to an integer list outside the kernel; expressions such as slicing, concatenation, and function calls are not supported. The number of IDs needs to be equal to the number of slots or equal to 1; when it is 1, all slots share the same synchronization ID, which may reduce performance.
> - The same cross-core Buffer is allowed to retrieve only one slot in each iteration, and the retrieval order must cycle sequentially by slot number. Taking `depth=3` as an example, the retrieval sequence is slot0, slot1, slot2, slot0, slot1... The starting slot can be selected arbitrarily, but skipping an intermediate slot is not allowed, nor is retrieving the same slot repeatedly in adjacent iterations. When using `group.next()` to retrieve the slot, this order is automatically satisfied; when using the index to retrieve the slot, the index must be written in the form of `(loop variable + compile-time constant) % depth`, for example `g[i % 3]` and `g[(i + 1) % 3]`.
> - For a cross-core Buffer, stages are numbered by their writing order in the main loop (regardless of whether the first stage is on Cube or Vector). When the number of the stage that writes the Buffer is odd, at least 2 slots are required; when it is even, at least `preload` slots are required. A compile-time error is reported when the count is insufficient, and the required minimum number of slots is indicated. For the lower bound of the slot count of an intra-core Buffer, see [Declaring Intra-Core Buffers](#declaring-intra-core-buffers).
> - When space is sufficient, more slots than the lower bound can be allocated, and whether there is a performance benefit can be determined based on measured results. When adjusting the number of slots, the counts of `fwd_ids` and `bwd_ids` and the space occupied by the Buffer need to be adjusted accordingly; the exception is when the inter-core synchronization ID is configured as a single ID shared by all slots.

`mutex_ids` needs to configure one ID for each tile in the Buffer, so its count is consistent with the number of Tiles. `target_memory` only declares the physical storage space where the Buffer is located, and does not indicate whether it is cross-core; cross-core shared Buffers support UB and L1 Buffer. The following `mm1_vec_db` is an example where the Cube stage hands the computation result over to the Vector stage; in the complete example later, `p_mat_db` is written by the Vector stage and then handed over to the Cube stage for reading. The cross-core relationship of both is determined by the producer/consumer relationship of the stages and by `fwd_ids` and `bwd_ids`.

```python
import pypto_pro.language as pl

mm1_vec_db = pl.make_tile_group(
    type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
    addrs=0x0000,
    mutex_ids=[12, 13],
    fwd_ids=[0, 1],
    bwd_ids=[2, 3],
)
```

> [!NOTE] Note
>
> - When reusing an address, at most two Buffers are allowed to reuse it, and the number of Tiles and `mutex_ids` of both must be consistent; different `mutex_ids` cannot form address mutual exclusion.
> - When adjusting the number of Tiles, the count of `mutex_ids` and the address space occupied by the Buffer also need to be adjusted accordingly.

### Declaring Intra-Core Buffers

A Buffer without `fwd_ids` and `bwd_ids` configured is an intra-core Buffer. Its pipeline synchronization and address reuse are completed by `mutex_ids` together with `auto_mutex`, and no inter-core synchronization is involved. An intra-core Buffer is not required to be used by exactly two adjacent stages: multiple stages on the same core can all use the same intra-core Buffer, and other stages can be interleaved between these stages. An intra-core Buffer cannot be used by a Cube stage and a Vector stage simultaneously; the framework will not insert inter-core synchronization for it, nor will it report an error.

#### Two Slot Retrieval Notations

An intra-core Buffer has two slot retrieval notations, which determine what data flow the Buffer can express and how the lower bound of the slot count is computed.

- **Cursor notation**: `group.next()`, `group.current()`, `group.previous()`. The cursor is a runtime counter with one copy per core. `next()` advances it by one step, and `current()` reads its current position. The slot is determined by the position of the cursor when this code is executed.
- **Index notation**: `group[index]`, which does not change the cursor, and the slot is directly determined by the index. When used for pipelining, the index must be written in the form of `(loop variable + compile-time constant) % depth`, where the loop variable is the variable corresponding to the task processed by this stage in the current beat, that is, the input parameter of the stage, for example `g[i % 3]` and `g[(i + 1) % 3]`.

Do not mix these two notations for the same intra-core Buffer.

#### Form 1: Retrieved and Exhausted Within the Same Stage

The tile retrieved in one iteration is written and read within this stage, and is not handed over to other stages. This form can use the cursor notation.

When multiple stages on the core each retrieve a slot once, the cursor advances multiple times in one iteration, and the slots retrieved by the stages differ by a fixed number of steps. Therefore, as long as the number of slots is not less than the number of slot retrievals in one iteration, the slots retrieved by the stages are different from each other, regardless of the value of `preload`.

The lower bound of the correctness of the slot count is 1. In this case, the multiple stages on the core retrieve the same block of Tile, and `auto_mutex` inserts a wait before the later stage writes this Tile until the earlier stage finishes reading it. The instructions of the two stages therefore cannot execute simultaneously and degrade to serial execution, but the computation result is still correct.

It is recommended to configure the number of slots as an integer multiple of the "number of slot retrievals in one iteration". At 1 times the number of slot retrievals, each stage on the core exclusively occupies one block of Tile, and the above waiting between stages no longer exists, so they can execute simultaneously; at 2 times, each stage exclusively occupies two blocks of Tile, and the same stage uses one of them in each of two adjacent iterations, so the write in the next iteration does not need to wait for the read of the previous iteration to complete.

#### Form 2: Written in One Stage and Read by a Later Stage on the Same Core

The data written in one iteration is handed over to a later stage on the same core for reading. This form **must use the index notation**, and the writing and reading stages each compute the index using the loop variable corresponding to the task of the current beat, so that they fall on the same slot.

The lower bound of the slot count is computed based on the interval "from writing to the last read". On the core where the Buffer is located, only the stages **of that core** are numbered by their writing order in the main loop (the 1st, the 2nd, ..., and stages of the other core are not counted); two adjacent stages on the same core differ by `preload` beats in the pipeline. Suppose the writing stage is the a-th stage of the core and the last reading stage is the b-th stage, then at least `(b - a) × preload + 1` slots are required.

When the Buffer is written multiple times in one iteration, each write to the last read before its next write is counted as one segment, and the maximum of the results of all segments is taken. A compile-time error is reported when the count is insufficient, and the required minimum number of slots is indicated.

### Writing the Main Loop

Inside the main loop, stage functions are written in dependency order, and the stages must alternate between Cube and Vector.

```python
import pypto_pro.language as pl

for ki in pl.range(0, N_ITER):
    with pl.section_cube():
        stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db)
    with pl.section_vector():
        stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db)
    with pl.section_cube():
        stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db)
    with pl.section_vector():
        stage4(ki, sub_id, out, out_vec_db)
```

A kernel can contain multiple independent for loops. Each loop undergoes pipeline transformation independently without affecting the others. The multiple loops execute sequentially in source code order, and preload can be configured per loop (see the next section). The all-core synchronization between two adjacent pipelines is automatically inserted by the framework, with no need to hand-write it.

```python
import pypto_pro.language as pl

for ki in pl.range(0, N_ITER):        # First pipeline
    with pl.section_cube():
        stage1(ki, ...)
    with pl.section_vector():
        stage2(ki, ...)

# The all-core synchronization here is automatically inserted by the framework, with no need to hand-write it

for kj in pl.range(0, M_ITER):        # Second pipeline
    with pl.section_cube():
        stage3(kj, ...)
    with pl.section_vector():
        stage4(kj, ...)
```

> [!NOTE] Note
>
> - Stage calls of the same pipeline must be placed in the same for loop. The loop step must be positive, and reverse-order iteration is not supported. Each `section_cube()` or `section_vector()` block can contain only one stage call, and the stages must be arranged in strict Cube, Vector alternation. No other statements can be inserted between the first stage and the last stage.
> - Inside the pipeline loop body, cross-core Buffers and intra-core Buffers that reuse the address of a cross-core Buffer cannot be directly obtained or operated on. These operations should be placed in stage functions. The same stage function can be called only once in one pipeline, and different stage functions cannot have duplicate names.
> - An **if** statement can be used to control whether a stage executes, but the condition must be a compile-time constant. When calling `group.next()` outside the pipeline loop to retrieve a Tile, a separate assignment statement is required and it cannot be embedded in other expressions. The same variable can retrieve a Tile only once; when multiple Tiles are needed, multiple variables should be used.
> - A kernel can contain multiple independent pipeline loops, but these loops cannot be nested in the same outer loop. The all-core synchronization between loops is automatically inserted by the framework. Do not use framework-reserved variable names starting with `_pl_` inside the kernel.
> - SIMT is not supported inside the kernel: the kernel cannot be a SIMT kernel defined by @pypto_pro.language.jit(mode="simt"), nor can it call a SIMT function declared by @pypto_pro.language.vector_function(mode="simt", max_threads=N).

### Enabling Pipeline Transformation

Configure it through the **PipelineConfig** parameter in the **pypto_pro.language.jit** API:

| Parameter | Meaning                                                                                                                                                                                                      |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| preload   | Indicates the number of iterations by which the upstream core advances in advance. The type is int or list[int]. When a single integer is passed in, all pipeline loops in the kernel share this value. When a list is passed in, each pipeline loop is configured separately in source code order. A loop with a value of 0 is not rewritten as a pipeline; only inter-core synchronization is inserted into the original serial loop. |

**Suggested process**: First configure **preload=0** and execute to confirm that the serial version is accurate, then gradually increase preload to enable the pipeline. When increasing preload, check whether the Tile count of each cross-core Buffer is sufficient according to the description following [Declaring Cross-Core Shared Buffers](#declaring-cross-core-shared-buffers), and check whether the Tile count of each intra-core Buffer is sufficient according to [Declaring Intra-Core Buffers](#declaring-intra-core-buffers). When there are multiple pipeline loops, only one of them can be set to 0 (for example, preload=[0, 2]) to verify the serial accuracy of that pipeline separately.

During tuning, observe the impact of both `preload` and the Buffer Tile count on performance. If performance does not improve after increasing `preload` or adding Tiles, reduce the Tile count to the minimum value corresponding to the current `preload` to save on-chip storage space. After the reduction, the lower bound of the slot count in the description following [Declaring Cross-Core Shared Buffers](#declaring-cross-core-shared-buffers) and in [Declaring Intra-Core Buffers](#declaring-intra-core-buffers) must still be satisfied, and accuracy and performance must be re-verified.

> [!NOTE] Note
>
> - `preload` must be greater than or equal to 0. When a list is passed in, the list length must be consistent with the number of pipeline loops in the kernel.

```python
import pypto_pro.language as pl

@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=0))
def pipeline_demo_kernel(...):
    ...
```

```python
import pypto_pro.language as pl

@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=2))
def pipeline_demo_kernel(...):
    ...
```

```python
import pypto_pro.language as pl

# The kernel has two pipeline loops: the first has preload=1, and the second has preload=2
@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=[1, 2]))
def pipeline_demo_kernel(...):
    ...
```

### Viewing the Generated Code

The parallel pipeline code automatically generated by the framework is saved in the compilation output directory under the file name pipeline_generated.py. Users can continue to modify and debug based on this code.

## Example

```python
import os

import pypto_pro.language as pl
import pytest
import torch
import torch_npu

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

TILE = 64
TILE_HALF = TILE // 2  # dual mode splits along M, and each AIV processes half
N_ITER = 4


@pl.pipeline.stage
def stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db):
    """Cube: mm1 = A_i @ B"""
    cur_a = a_l1_db.next()
    pl.load(cur_a, a, [ki * TILE, 0])
    b_slot = b_l1.current()
    left = left_db.next()
    right = right_db.next()
    acc = acc_db.next()
    pl.move(left, cur_a)
    pl.move(right, b_slot)
    pl.matmul(acc, left, right)
    mm1_vec = mm1_vec_db.next()
    # DualModeSplitM: the acc of [TILE, TILE] is split along M, and each AIV takes [TILE_HALF, TILE]
    pl.move(mm1_vec, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


@pl.pipeline.stage
def stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db):
    """Vector: apply relu to the half of this AIV, convert to NZ, and insert back into the L1 Buffer by row offset"""
    mm1_vec = mm1_vec_db.next()
    relu_vec = relu_vec_db.next()
    pl.relu(relu_vec, mm1_vec)
    relu_nz = relu_nz_db.next()
    pl.move(relu_nz, relu_vec)  # ND -> NZ, insert requires the source Tile to be NZ
    p_mat = p_mat_db.next()
    pl.insert(p_mat, relu_nz, [sub_id * TILE_HALF, 0])


@pl.pipeline.stage
def stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db):
    """Cube: mm2 = relu(mm1) @ D"""
    d_slot = d_l1.current()
    p_mat = p_mat_db.next()
    left = left_db.next()
    right = right_db.next()
    acc = acc_db.next()
    pl.move(left, p_mat)
    pl.move(right, d_slot)
    pl.matmul(acc, left, right)
    out_vec = out_vec_db.next()
    pl.move(out_vec, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


@pl.pipeline.stage
def stage4(ki, sub_id, out, out_vec_db):
    """Vector: each AIV writes back half of the result of this iteration"""
    out_vec = out_vec_db.next()
    pl.store(out, out_vec, [ki * TILE + sub_id * TILE_HALF, 0])


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=2))
def pipeline_demo_kernel(
    a: pl.Tensor[[N_ITER * TILE, TILE], pl.DT_FP32],
    b: pl.Tensor[[TILE, TILE], pl.DT_FP32],
    d: pl.Tensor[[TILE, TILE], pl.DT_FP32],
    out: pl.Tensor[[N_ITER * TILE, TILE], pl.DT_FP32],
):
    # ===== Cross-core shared Buffer: declare fwd_ids/bwd_ids, and the framework automatically inserts synchronization based on them =====
    mm1_vec_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0x0000, mutex_ids=[12, 13], fwd_ids=[0, 1], bwd_ids=[2, 3],
    )
    p_mat_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x8000, mutex_ids=[14, 15], fwd_ids=[4, 5], bwd_ids=[6, 7],
    )
    out_vec_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0x10000, mutex_ids=[16, 17], fwd_ids=[8, 9], bwd_ids=[10, 11],
    )

    # ===== Local Buffer on the Cube side =====
    with pl.section_cube():
        a_l1_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0000, mutex_ids=[0, 1],
        )
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x10000, mutex_ids=[2],
        )
        d_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x14000, mutex_ids=[3],
        )
        left_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0000, mutex_ids=[4, 5],
        )
        right_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0000, mutex_ids=[6, 7],
        )
        acc_db = pl.make_tile_group(
            type=pl.TileType(
                shape=[TILE, TILE], dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024,
            ),
            addrs=0x0000, mutex_ids=[8, 9, 10, 11],
        )
        # B and D are loaded once outside the loop and reused throughout
        b_slot = b_l1.current()
        d_slot = d_l1.current()
        pl.load(b_slot, b, [0, 0])
        pl.load(d_slot, d, [0, 0])

    # ===== Local Buffer on the Vector side =====
    with pl.section_vector():
        sub_id = pl.get_subblock_idx()
        relu_vec_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=0x8000, mutex_ids=[18, 19],
        )
        relu_nz_db = pl.make_tile_group(
            type=pl.TileType(
                shape=[TILE_HALF, TILE], dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec, layout=pl.NZ,
            ),
            addrs=0x18000, mutex_ids=[20, 21],
        )

    # ===== Pipeline loop: call the 4 stages in Cube/Vector alternation =====
    for ki in pl.range(0, N_ITER):
        with pl.section_cube():
            stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db)
        with pl.section_vector():
            stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db)
        with pl.section_cube():
            stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db)
        with pl.section_vector():
            stage4(ki, sub_id, out, out_vec_db)


@pytest.mark.soc("950")
def test_pipeline_demo_kernel():
    device = ST_DEVICE
    torch.npu.set_device(device)
    torch.manual_seed(0)
    a = torch.randn(N_ITER * TILE, TILE, device=device, dtype=torch.float32)
    b = torch.randn(TILE, TILE, device=device, dtype=torch.float32)
    d = torch.randn(TILE, TILE, device=device, dtype=torch.float32)
    out = torch.zeros(N_ITER * TILE, TILE, device=device, dtype=torch.float32)

    pipeline_demo_kernel[None, 1](a, b, d, out)
    torch.npu.synchronize()

    ref = torch.relu(a @ b) @ d
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
```

### Pipeline and Synchronization Relationship of the Complete Example

The following figure corresponds to the `N_ITER=4` and `preload=2` configuration of the complete example above. `sN·iM` indicates that stage N is currently processing the M-th iteration. The two AIVs execute the same Vector stage and each processes half of the M direction, so they are merged into one Vector lane in the figure. The box widths and gaps are used to illustrate the time cost and wait relationship of each stage and do not indicate real execution cycles.

Cross-core synchronization IDs rotate according to the Buffer slot corresponding to the logical iteration, and are not assigned by AIV number. Taking `mm1_vec_db` as an example, `stage1(i0)` notifies `stage2(i0)` through Forward ID 0, and `stage1(i1)` notifies `stage2(i1)` through Forward ID 1. Later, `i2` and `i3` reuse slot 0 and slot 1 respectively. When the two AIVs execute the same Vector stage iteration, they use the same cross-core event corresponding to that iteration. The default `INTRA_BLOCK` synchronization mode handles the handoff between the AIC and the two AIVs.

**Figure 2** Execution order and synchronization relationship of the complete example when preload=2

![Pipeline and synchronization relationship of the complete example of automatic CV parallel pipeline](../../../../figures/pro/pro_auto_parallel_pipeline_example.svg "Pipeline and synchronization relationship of the complete example of automatic CV parallel pipeline")

- **Parallel preload**: In the fill phase, the preceding stages first process two iterations. After entering the steady state, the Cube side alternately executes `stage1(i+2)` and `stage3(i)`, and the Vector side alternately executes `stage2(i+2)` and `stage4(i)`. The AIC and AIVs simultaneously process data of different iterations. After the main loop ends, the compiler continues to drain the `stage3` and `stage4` tasks that have already entered the pipeline.
- **Inter-core synchronization**: The compiler automatically inserts `set_cross_core` and `wait_cross_core` according to the `fwd_ids` and `bwd_ids` of the cross-core Buffers. `mm1_vec_db` uses Forward ID 0/1 and Backward ID 2/3, `p_mat_db` uses Forward ID 4/5 and Backward ID 6/7, and `out_vec_db` uses Forward ID 8/9 and Backward ID 10/11. Forward events ensure the consumer waits for the data to be written, and Backward events ensure the producer waits for the consumer to finish using the data before overwriting the corresponding slot.
- **Intra-core synchronization**: `auto_mutex=True` manages, according to the `mutex_ids` of each Tile Group, the read/write of Tiles, slot rotation, and address reuse by different pipeline units within the same AIC or AIV. `mutex_ids` handles intra-core synchronization, while `fwd_ids` and `bwd_ids` handle the data handoff between the AIC and AIVs. The two have different scopes.

In this example, `mm1_vec_db` and `out_vec_db` are written by the odd-numbered stage1 and stage3 respectively, so at least 2 Tiles are required. `p_mat_db` is written by the even-numbered stage2, and its Tile count cannot be less than `preload`. Since `preload=2` currently, all three cross-core Buffers are configured with 2 Tiles.

> [!NOTE] Note
>
> - This example is designed for a single 1:2 CV execution group, so `block_dim` is set to 1. When extending to multiple execution groups, use `pypto_pro.language.get_block_idx()` to partition the GM data and output range processed by each execution group. For the complete description of `block_dim`, see [Kernel Function](../kernel_function.md#meaning-and-setting-of-blockdim).
