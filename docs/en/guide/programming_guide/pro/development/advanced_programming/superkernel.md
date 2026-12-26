# SuperKernel

<!-- md-trans-meta sourceCommit=315754867d9a6731dd5a021a90d7b4f687db500b translatedAt=2026-12-08T01:27:26.763Z pushedAt=2026-12-21T06:39:04.350Z nl=2 -->

## Function Description

SuperKernel is an operator binary fusion technology: during the graph compilation phase, multiple compiled subcore functions are fused into a single super kernel function, reducing task scheduling and delivery overhead. After fusion, the subcores share a single delivery, and adjacent subcores complete dependency handover through inter-core synchronization events.

PyPTO Pro declares the SK capability of a kernel through the **sk_cap** parameter of **pypto_pro.language.jit**. After it is set, JIT additionally generates the `__sk__` entry and `SK_BIND` records in the host-side Launcher, and appends SK-related header file paths and compilation macros during the compilation phase. The content of **kernel.cpp** is consistent with a normal build. Whether a kernel is fused is determined by the graph layer: when it is not fused, it runs as a normal Kernel, and the early start API has no effect.

## Usage

### Declaring the SK Capability (sk_cap)

In **pypto_pro.language.jit**, declare the flag bits through **sk_cap**. The value is a member of **pypto_pro.language.SkCap** or its bitwise OR combination. Only enum members are accepted, and bare integers are not accepted. For the bit value and meaning of each flag bit, see [JIT Compilation: JIT Decorator Parameters](../compilation_and_execution/JIT_compilation.md#jit-decorator-parameters).

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True, sk_cap=pl.SkCap.CAP_4_DISABLE_DCCI_ALL)
def exp_tile_kernel(input_tensor, output_tensor):
    ...
```

### Enabling SuperKernel in torch.compile <a id="enable-superkernel"></a>

The graph compilation side also needs to enable the SuperKernel optimization. When compiling through the **npugraph_ex** backend, set **super_kernel_optimize=True** in the options of **torch.compile**:

```python
model = torch.compile(
    module,
    backend="npugraph_ex",
    options={"super_kernel_optimize": True},
)
```

If the fusion scope needs to be controlled, use the paired APIs **torch.npu.super_kernel_scope_begin** and **torch.npu.super_kernel_scope_end** to mark the subgraphs participating in fusion: the two APIs are used in pairs with a consistent scope identifier, and the operators marked as the same scope between them participate in SuperKernel as one fusion scope.

```python
class Model(torch.nn.Module):
    def forward(self, x):
        torch.npu.super_kernel_scope_begin("sk_scope")
        y = exp_tile_op(x)  # PyPTO Pro subcore participating in fusion
        y = y + 1.0         # torch operators within the same scope also participate in fusion
        torch.npu.super_kernel_scope_end("sk_scope")
        return y


model = torch.compile(
    Model(),
    backend="npugraph_ex",
    options={"super_kernel_optimize": True},
)
```

### Early-Start Interaction <a id="early-start"></a>

When there is an overlappable dependency between adjacent subcores, use the paired early start APIs to make instructions at specified positions run in parallel with adjacent subcores:

| API                                          | Description                                                             |
| ----------------------------------------------- | ------------------------------------------------------------------ |
| pypto_pro.language.system.wait_pre_task_end   | Instructions before the call point can run in parallel with the preceding subcore, used in conjunction with **CAP_1_EARLY_START_WAIT** |
| pypto_pro.language.system.set_next_task_start | Instructions after the call point can run in parallel with the subsequent subcore, used in conjunction with **CAP_2_EARLY_START_SET**  |

- The two APIs act on the two sides of the same inter-subcore boundary and should be used in conjunction with adjacent subcores: the preceding subcore calls **set_next_task_start**, and the subsequent subcore calls **wait_pre_task_end**. SK graph compilation generates synchronization tasks by pairing adjacent subcores. When they are not paired, the synchronization task degrades to an empty synchronization and does not produce an overlap effect.
- Each core and each TilingKey branch must call them exactly once, and calls under different conditions in runtime if/for must be avoided. All TilingKey branches that may run should call them; otherwise, a mismatch in the number of synchronization instructions may cause a hang.
- The force parameter is a compile-time bool constant and defaults to **True**. In the SK subcore context, the non-forced form will be optimized away by compilation.

For details, see [pypto_pro.language.system.wait_pre_task_end](../../../../../api/pro_api/SIMD-API/synchronization/wait_pre_task_end.md) and [pypto_pro.language.system.set_next_task_start](../../../../../api/pro_api/SIMD-API/synchronization/set_next_task_start.md).

### Scheduling Mode (schedmode)

When **schedmode=1**, JIT generates the `__schedmode__(1)` qualifier (batch mode) at the `__global__` entry. When **pypto_pro.language.system.sync_all()** is used within the kernel and multiple streams run concurrently, it is recommended to set it to **1** to reduce the risk of deadlock. For an operator that does not actually call full-core synchronization but sets **schedmode=1**, if it needs to be fused with an operator that has a larger startup core count, **CAP_8_DISABLE_BATCHMODE_CHECK** must be set to skip the schedmode check.

### Core Count Extension by Container

After **CAP_16_BLOCKDIM_SCALE_UP** is set, the kernel starts with the core count of the fusion container. Within the kernel, **pypto_pro.language.get_block_num()** must be used to dynamically determine the actual core count, and it must not be assumed that the core count equals its own configured value. The operator must guarantee that it still executes correctly when the actual startup core count is greater than its original core count.

### SIMT VF Adaptation <a id="simt-vf-adaptation"></a>

When SIMD calls SIMT VF from the outer layer, the VF must not read `pypto_pro.language.simt.grid_dim()` or `pypto_pro.language.simt.block_idx()`. The outer SIMD should use `pypto_pro.language.get_block_num() * pypto_pro.language.get_subblock_num()` and `pypto_pro.language.get_block_idx()` to compute the core count and core index, and pass them into the VF as scalar parameters. The helper call chain needs to continue passing these parameters.

### Relationship Between AI CPU Kernel and SuperKernel

SuperKernel fuses the binaries compiled from AI Core subcore functions: the container kernel runs on the AI Core and integrates each subcore as a subfunction call through the `SK_BIND` records. The AI CPU Kernel (mode="aicpu_kernel") runs on the SoC control CPU, is delivered as an independent task, and does not participate in SuperKernel fusion:

- The AI CPU toolchain has no SK binding infrastructure: the `__sk__` entry and `SK_BIND` records are AI Core compilation products, and AI CPU compilation does not generate the corresponding constructs. The mechanisms that each **sk_cap** flag bit (DCCI, early start synchronization, core count extension) depends on are all AI Core hardware mechanisms and do not exist on the control CPU.
- Under mode="aicpu_kernel", the decorator rejects **sk_cap** and schedmode (throwing **NotSupported**). See [JIT Compilation](../compilation_and_execution/JIT_compilation.md#jit-decorator-parameters).
- At the graph scheduling level, the AI CPU node is a natural fusion boundary: after the SuperKernel optimization is enabled, graph compilation only places fusable AI Core nodes into the container, and the container breaks at the AI CPU node. The execution order is guaranteed by normal Stream/graph task dependencies, and the early start handshake only occurs between adjacent AI Core subcores within the container.
- Data handover relies on GM and cache coherence: the AI CPU writes GM directly on the control CPU (without going through the AI Core DCache). When subcores within the container consume data through scalar read APIs such as **GetValue**, SK compilation automatically inserts a single-cache-line **DataCacheCleanAndInvalid** to guarantee that the value just written by the AI CPU is read.
- The container startup core count is the maximum startup core count of all AI Core subcores within the container. AI CPU tasks are not counted, and no flag bit declaration is required.

Typical collaboration form: the AI CPU kernel generates scheduling information such as tiling core splitting and offsets, and the downstream AI Core kernel (which can participate in fusion) performs computation based on it.

## Constraints

- When SIMD calls SIMT VF from the outer layer, the VF must not retain cross-core reads of `pypto_pro.language.simt.grid_dim()`/`pypto_pro.language.simt.block_idx()`; otherwise, under the SK container, the container-level core count or core index may be used.
- A pure SIMT kernel does not support direct participation in SuperKernel fusion: after fusion, the subcore starts on the container grid, and the values read within the kernel through `pypto_pro.language.simt.grid_dim()`/`pypto_pro.language.simt.block_idx()` are the container-level thread block count and index, which are unreliable (possibly causing precision errors or out-of-bounds). If fusion is needed, it should be rewritten to the SIMD-calls-SIMT-VF mode (see the [SIMT VF Adaptation](#simt-vf-adaptation) section).
- The graph compilation side needs to enable the SuperKernel optimization for fusion to actually occur (see the [Enabling SuperKernel in torch.compile](#enable-superkernel) section).
- The two early start APIs should be used in conjunction with adjacent subcores. For details, see the [Early-Start Interaction](#early-start) section.
- **sk_cap** must be a member of **pypto_pro.language.SkCap** or its bitwise OR combination. Passing a bare integer or an illegal bit will be rejected by the frontend.
- The AI CPU kernel does not participate in SuperKernel fusion. Under mode="aicpu_kernel", passing **sk_cap** or schedmode throws **NotSupported** at decoration time. For details, see [Relationship Between AI CPU Kernel and SuperKernel](#relationship-between-ai-cpu-kernel-and-superkernel).
