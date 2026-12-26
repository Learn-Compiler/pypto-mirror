# Metadata Operator Quick Start (AI CPU)

<!-- md-trans-meta sourceCommit=160cb7c14d28c230161184d248d94c4535be0b80 translatedAt=2026-12-08T01:40:30.697Z pushedAt=2026-12-21T06:39:04.367Z nl=2 -->

## Tasks and Objectives

This section describes how to implement a Metadata operator using the PyPTO Pro AI CPU programming paradigm and verify the result through test cases. It explains how to declare a kernel that runs on the control CPU, read and write tensors in GM through scalar APIs, report parameter errors through return values, and deliver tasks asynchronously.

The AI CPU kernel is suitable for tasks with intensive control flow, strong serial dependencies, and small computation workloads (such as generating the multi-core split table for an attention operator). For data-intensive computation, use the SIMD or SIMT paradigm. For details, see [Softmax Operator Quick Start (SIMD)](softmax_simd.md) and [Softmax Operator Quick Start (SIMT)](softmax_simt.md).

## Operator Design Specification

**Table 1** Metadata operator design specification

| Name                              | Dhape             | Data Type | Format |
| --------------------------------- | ----------------- | --------- | ------ |
| **inputs (input)** seq_lens | (batch,) dynamic     | int32     | ND     |
| **outputs (output)** plan    | (2 * batch,) dynamic | int32     | ND     |

* Computation logic

  For each batch b: `plan[2 * b] = sum(seq_lens[0:b])` (row offset), `plan[2 * b + 1] = seq_lens[b]` (row count).
* Main APIs used

  Tensor declaration and scalar read/write APIs: **pypto_pro.language.Tensor**, **pypto_pro.language.DYNAMIC**, **pypto_pro.language.numel**, **pypto_pro.language.getval**, **pypto_pro.language.setval**

## Importing PyPTO Pro Modules

```python
import pypto_pro.language as pl
import torch
import torch_npu
```

## Core Code Logic

1. Declare the kernel with mode="aicpu_kernel": the input and output are dynamic-length tensors, and the function body reads and writes scalars item by item in batch order.
2. When a parameter is invalid, `return 1` reports **KERNEL_STATUS_PARAM_INVALID**; the normal path ends with a bare `return` (KERNEL_STATUS_OK).
3. On the host side, the task is delivered with `kernel(...)` or `kernel[stream](...)`, and the result is read after synchronization.

```python
@pl.jit(mode="aicpu_kernel")
def batch_row_plan(
    seq_lens: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Input],
    plan: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Output],
):
    n = pl.numel(seq_lens)
    if n <= 0:
        return 1  # KERNEL_STATUS_PARAM_INVALID
    offset = 0
    for b in pl.range(0, n):
        rows = pl.getval(seq_lens, b)
        pl.setval(plan, 2 * b, offset)
        pl.setval(plan, 2 * b + 1, rows)
        offset = offset + rows
    return  # KERNEL_STATUS_OK
```

Differences from the AI Core kernel:

- The AI CPU kernel performs scalar computation directly on GM, and the computation result is output directly to GM;
- Only options such as **arch**, **name**, **compile_timeout**, and **max_threads** are supported; AI Core options such as **sk_cap** and **schedmode** are not supported;

## Test Cases

Save the complete example code as `metadata_aicpu.py`. Construct the input with a PyTorch Tensor and compare the Kernel output with the expected value:

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.jit(mode="aicpu_kernel")
def batch_row_plan(
    seq_lens: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Input],
    plan: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Output],
):
    n = pl.numel(seq_lens)
    if n <= 0:
        return 1
    offset = 0
    for b in pl.range(0, n):
        rows = pl.getval(seq_lens, b)
        pl.setval(plan, 2 * b, offset)
        pl.setval(plan, 2 * b + 1, rows)
        offset = offset + rows
    return


def main():
    torch.npu.set_device(0)
    seq_lens = torch.tensor([8, 16, 32], dtype=torch.int32, device="npu")
    plan = torch.zeros(6, dtype=torch.int32, device="npu")

    batch_row_plan(seq_lens, plan)  # or batch_row_plan[stream](seq_lens, plan)
    torch.npu.synchronize()

    expected = [0, 8, 8, 16, 24, 32]
    assert plan.cpu().tolist() == expected
    print("PASS:", plan.cpu().tolist())


if __name__ == "__main__":
    main()
```

## Compilation and Execution

Run the following in an environment where PyPTO Pro is installed:

```bash
# Configure the CANN environment variables
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Set the device ID
export TILE_FWK_DEVICE_ID=0

# Execute the script
python3 metadata_aicpu.py
```

The first call triggers JIT compilation: `{op}_aicpu.cpp` (Kernel TU) and `{op}_aicpu_host.cpp` (Host TU) are generated, and a `.so` is produced through BiSheng cross-compilation. For details, see [JIT Compilation](../../programming_guide/pro/development/compilation_and_execution/JIT_compilation.md#compilation-artifacts).

After the program is executed successfully, the following information is displayed:

```text
PASS: [0, 8, 8, 16, 24, 32]
```
