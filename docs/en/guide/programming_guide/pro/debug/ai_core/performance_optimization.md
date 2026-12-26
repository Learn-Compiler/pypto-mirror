# Performance Tuning

<!-- md-trans-meta sourceCommit=190029905567a93ad68233d387bf4dfde019ac15 translatedAt=2026-12-08T01:16:15.192Z pushedAt=2026-12-21T06:39:04.346Z nl=2 -->

The performance of PyPTO Pro operators is affected by factors such as multi-core task partitioning, data movement efficiency, on-chip data reuse, and the parallelism of computation and data movement pipelines. Performance tuning should be based on collected data: first analyze the kernel time consumption, AI Core pipeline, memory access, and task timeline to determine the bottleneck, and then select the corresponding optimization method.

Performance optimization should be based on the premise of correct functionality and precision. After each adjustment of TileShape, synchronization relationship, or multi-core partitioning, precision regression must be passed first, and then the performance benefit is verified.

## Performance Tools and Applicable Scenarios

| Tool | Applicable Scenario | Main Output or Analysis Content |
|---|---|---|
| torch_npu.profiler | Controls the collection scope in Python code, suitable for collecting the performance data of PyPTO Pro kernel. | Kernel time consumption, AI Core pipeline metrics, and task timeline. |
| [msOpProf](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md) | On-board performance analysis of a single operator and intra-core pipeline collection. | Operator time consumption, AI Core pipeline, memory, Cache, resource conflict, and intra-core pipeline chart. |

`msOpProf` is provided by the `msopprof` executable program in the CANN package, and its command API is consistent with `msprof op`. The following uses the `msprof op` command for illustration.

## Establishing a Performance Baseline

Comparable performance data must come from the same operating conditions. Before collection, fix the input Shape, data type, TilingKey, `block_dim`, Stream, and synchronization position, and complete JIT preheating. When measuring pure kernel time consumption, do not include input allocation, random number generation, host-to-device copy, and result verification. Use the same collection configuration before and after optimization, and exclude accidental fluctuations through multiple measurements.

Time consumption under different measurement criteria cannot be directly compared. When recording results, the measurement criterion must be noted, and the end-to-end performance of the actual call chain must be verified before operator delivery.

## Collecting with torch_npu.profiler

`torch_npu.profiler` can collect the time consumption and AI Core pipeline metrics of PyPTO Pro kernel in Python code. The following example assumes that the script under test has already defined `kernel`, `block_dim`, and `args`:

```python
import torch
import torch_npu


profiler_output = "./profiling_output"
experimental_config = torch_npu.profiler._ExperimentalConfig(
    export_type=[torch_npu.profiler.ExportType.Text],
    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
)

# Complete JIT preheating before formal collection.
kernel[None, block_dim](*args)
torch.npu.synchronize()

with torch_npu.profiler.profile(
    activities=[torch_npu.profiler.ProfilerActivity.NPU],
    with_stack=False,
    record_shapes=False,
    profile_memory=False,
    experimental_config=experimental_config,
    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
        profiler_output, analyse_flag=True
    ),
):
    kernel[None, block_dim](*args)
    torch.npu.synchronize()
```

| File | Check Content |
|---|---|
| kernel_details.csv | Locate the target kernel in the **Name** or **Type** column, and view Duration(us), Block Dim, and AI Core pipeline metrics. |
| trace_view.json or trace_result.json | View the time relationship among the application layer, CANN layer, and NPU tasks. |

## Collecting with msOpProf

Use the `msprof op` command to perform on-board performance collection for the operators in the PyPTO Pro test script:

```bash
msprof op python3 test_example.py
```

Before formal collection, complete JIT preheating in the test script first. Select the required AI Core metrics through `--aic-metrics`; when collecting multiple groups of metrics, the input and operating conditions should remain unchanged. For the collection command and parameter configuration of the intra-core pipeline, see [msOpProf User Guide](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md). The commonly used metrics are as follows:

| Metric | Main Check Content | Problems that Can Be Located |
|---|---|---|
| PipeUtilization | Time consumption or proportion of the Cube, Vector, Scalar, and data movement pipelines. | Dominant pipeline, pipeline idle, and insufficient overlap. |
| ArithmeticUtilization | Execution of Cube and Vector computation instructions. | Redundant computation or insufficient utilization of computation units. |
| Memory, MemoryL0, MemoryUB | Read/write bandwidth of storage layers such as GM, L1 Buffer, L0A Buffer, L0B Buffer, L0C Buffer, and UB. | Data movement limitation, insufficient effective bandwidth, or insufficient on-chip reuse. |
| L2Cache | L2 Cache access and hit scenario. | Insufficient Cache reuse caused by unreasonable data partitioning or access order. |
| ResourceConflictRatio | UB bank conflict, bank group, and other resource conflicts. | On-chip data layout or concurrent access conflict. |

Collection results are saved in the `OPPROF_*` directory. The output files depend on the `--aic-metrics` configuration. The commonly used files are as follows:

| File | Check Content |
|---|---|
| OpBasicInfo.csv | Basic information such as operator name, type, Task Duration(us), Block Dim, Device ID, and AI Core frequency. |
| PipeUtilization.csv | Time consumption and proportion of the computation and data movement pipelines on each Core. |
| ArithmeticUtilization.csv | Time consumption and proportion of Cube and Vector computation instructions. |
| Memory.csv, MemoryL0.csv, MemoryUB.csv | Read/write bandwidth of GM and on-chip storage at all levels. |
| L2Cache.csv | L2 Cache hit scenario. |
| ResourceConflictRatio.csv | UB bank conflict, bank group, and other resource conflicts. |
| trace.json | Instruction-level timeline of pipelines such as Scalar, MTE, Cube, Vector, and Fixpipe within each Core. After opening with Trace Viewer or MindStudio Insight, pipeline gaps, dependency relationships, and parallel scenarios can be checked. |
| visualize_data.bin | Visualization data file used by MindStudio Insight. |
| dump/ | Intermediate files such as raw data and kernel binary generated during collection, which usually do not need to be viewed directly. |

## Performance Data and Pipeline Chart Analysis

After collection is completed, locate the bottleneck in the following order:

1. Confirm the target kernel from `kernel_details.csv` or `OpBasicInfo.csv`, and compare the kernel time consumption across multiple samples. Performance conclusions are based on independent and stable multi-round measurement results.
2. Compare the time consumption and proportion of the Cube, Vector, and data movement pipelines to identify the dominant pipeline. The pipeline proportion can only reflect the time coverage; when determining computation efficiency and bandwidth utilization, instruction throughput, bandwidth, and blocking metrics must also be considered.
3. Estimate the theoretical time consumption according to the computation amount, data movement amount, and target hardware specifications, and then compare it with the measured result to determine whether the bottleneck comes from the workload itself or from insufficient hardware utilization.
4. Use `trace.json` to check whether the critical pipelines are continuous, and whether data movement, Vector, and Cube can overlap effectively.
5. Select the optimization direction according to the analysis result, for example, multi-core partitioning, TileShape, on-chip reuse, or multi-buffering. Adjust only one type of critical factor in each round, and after completing precision regression, retest under the same criterion.

The goal of pipeline optimization is to make the main pipeline that determines kernel performance execute continuously in the steady state, and to hide the overhead of other pipelines in the main pipeline as much as possible. When the total time consumption is mainly limited by a certain computation or data movement pipeline, the Kernel reaches the bound state of that pipeline. Cube computation Kernels usually target Cube bound; vector computation or data movement intensive Kernels may reach Vector bound or MTE bound respectively. Determining bound cannot rely only on the cumulative proportion; it is also necessary to confirm whether the main pipeline is continuous in the main execution interval, and whether other pipelines overlap with it sufficiently.

In Figure 1, the Cube and Vector pipelines both have obvious gaps, and the computation tasks fail to execute continuously. At this point, the kernel has not yet reached a stable computation bound, and the focus should be on checking tile granularity, data dependency, synchronization waiting, and the overlap method between data movement and computation.

**Figure 1 Gaps exist in the Cube and Vector pipelines**

![Cube and Vector pipelines both have obvious gaps](../../../../figures/pro/pro_pipeline_with_gaps.png "Cube and Vector pipelines both have obvious gaps")

In Figure 2, the Cube pipeline remains continuous in the steady state, and MTE, Fixpipe, and Vector tasks execute in parallel with Cube computation. At this point, the Kernel reaches Cube bound, that is, the performance upper limit of the Cube pipeline.

**Figure 2 Cube pipeline reaches the bound state**

![Cube pipeline executes continuously and forms Cube bound](../../../../figures/pro/pro_pipeline_cube_bound.png "Cube pipeline executes continuously and forms Cube bound")

## Multi-Core Partitioning Optimization

PyPTO Pro uses [`pypto_pro.language.get_block_idx()`](../../../../../api/pro_api/SIMD-API/system_variables/get_block_idx.md) and [`pypto_pro.language.get_block_num()`](../../../../../api/pro_api/SIMD-API/system_variables/get_block_num.md) to partition multi-core tasks. The partitioning scheme must fully cover the computation scope, avoid multiple cores repeatedly writing to the same output region, and ensure load balancing among cores.

- `block_dim` should not exceed the number of tasks that can be executed in parallel; otherwise, idle work units are generated. For constraints on the logical core count value, see [kernel function](../../development/kernel_function.md#meaning-and-setting-of-blockdim).
- The workload of each core should be as close as possible, and tail blocks or high-overhead branches should be avoided from being concentrated on a few cores.
- Regular two-dimensional tiles can be linearly numbered first, and then allocated in a strided manner by core number to reduce the tail load difference.
- The output region should be written by a unique core; when cross-core reduction is required, a clear and supported synchronization and reduction scheme should be used.
- The core count should be selected separately for small shapes and large shapes; a single `block_dim` usually cannot cover the optimal configuration for all scenarios.

Using `block_dim=1` in the debugging stage helps verify the logic, but the target core count must be restored for performance testing.

## Tile and On-Chip Memory Optimization

TileShape simultaneously affects the single computation amount, on-chip memory occupation, loop count, tail block proportion, and data movement efficiency. The following factors must be considered comprehensively when selecting a tile:

- The capacity limits of various on-chip buffers.
- The actual byte count determined jointly by the data type and TileShape.
- The alignment requirements of data movement and computation instructions.
- The tail block proportion and the padding overhead beyond valid data.
- The reuse count of the same input data on-chip.
- The multiplication of total memory occupation after multi-buffering.

A larger tile can reduce the loop count and instruction issue count, but it occupies more on-chip memory, may be unable to enable double buffering, and may even reduce parallelism. A smaller tile has lower resource occupation, but it increases the loop count, data movement count, and tail block processing overhead. The final configuration should be determined by actual measurement according to the target shape.

GM access should remain continuous and aligned, and should be merged into large-granularity data movement as much as possible. Data that needs to be reused should reside on-chip when capacity permits, to avoid repeated loading from GM; intermediate results that can be directly consumed by subsequent computation should not be written back to GM and then reloaded.

## Pipeline and Multi-Buffering Optimization

[`pypto_pro.language.make_tile_group`](../../../../../api/pro_api/SIMD-API/resource_management/make_tile_group.md) allocates multiple rotating tiles for the same logical data: `current()` returns the current tile, and `next()` switches to the next one. After enabling `@pypto_pro.language.jit(auto_mutex=True)`, the compiler inserts intra-core synchronization according to the tile's mutex information, thereby constructing a double buffering or N-buffering pipeline.

The following should be checked in focus during optimization:

- Whether loading the next block of data can overlap with the Vector or Cube computation of the current block.
- Whether the write-back of the current result can overlap with subsequent computation.
- Whether each rotating tile uses an independent and non-conflicting mutex number.
- Whether the call count and position of `next()` are consistent with the production and consumption order of data.
- Whether manual synchronization is correctly paired, and whether it repeatedly protects the same dependency as the automatic mutex.
- Whether the end of the pipeline is correctly drained, and whether the last result completes write-back.

Increasing the buffer quantity will increase on-chip memory occupation and scheduling overhead. Only when double buffering still cannot hide the critical latency should increasing the buffer level be considered, and the benefit should be confirmed through Profiling.

## Cube and Vector Collaborative Optimization

Cube computation describes Cube tasks through [`pypto_pro.language.section_cube()`](../../../../../api/pro_api/SIMD-API/controlflow/section_cube.md), and vector computation describes Vector tasks through [`pypto_pro.language.section_vector()`](../../../../../api/pro_api/SIMD-API/controlflow/section_vector.md). For mixed kernels, Cube computation, Vector pre/post-processing, and DMA data movement should be overlapped as much as possible, and unnecessary data format conversion and cross-storage-layer data movement should be reduced.

- For Cube computation, the TileShape in the M, N, and K directions, the left and right matrix layouts, the transpose method, and the L0A Buffer/L0B Buffer loading format should be checked.
- When the reduction length is large, block accumulation should be completed in the L0C Buffer, and then converted and written back as needed.
- Vector pre/post-processing should overlap with the Cube pipeline as much as possible, to avoid forming a global serial stage.
- When multiple fine-grained Vector operations are executed continuously and the additional overhead is obvious, Vector Function can be used to express register-level computation after the bottleneck is confirmed, to reduce intermediate tile read/write.
- After adjusting the parallel relationship between Cube and Vector, the mutex and actual data dependency must be rechecked, and synchronization cannot be eliminated at the cost of breaking correctness.

## TilingKey and Compile-Time Specialization

TilingKey is used to distinguish compile-time configurations with a limited quantity and obvious execution path differences. For example, dedicated kernels can be generated separately for aligned and unaligned paths, different algorithm modes, or a small number of fixed layouts, to eliminate ineffective branches in the hot loop.

Do not expand runtime shapes with a large value range into TilingKeys one by one. An excessive number of keys will increase the binary size, compilation time, cache occupation, and test cost. Only when the specialization benefit is clear and the candidate set is controllable is it appropriate to add a new TilingKey.

For commonly used shapes, a regular, branch-free main path can be designed, with tail blocks and low-frequency scenarios placed in independent branches. In the hot loop, branches that depend on runtime data should be reduced, while necessary boundary checks are retained.

## Result Verification and Delivery Check

After tuning is completed, the following checks should be performed:

- All target shapes, data types, layouts, TilingKeys, and `block_dim` pass the precision test.
- Boundary scenarios such as the minimum shape, unaligned shape, tail block, idle core, and maximum resource occupation are covered.
- The baseline and optimized versions are compared under the same measurement conditions, and multi-round results are saved.
- Profiling data can explain the performance change, and accidental fluctuations are not used as optimization conclusions.
- Debug APIs and additional synchronization used only for problem positioning have been removed.
- Both the JIT direct call and the actual aclnn call path complete performance verification.
- The binary size, TilingKey quantity, and first compilation time remain within an acceptable range.
