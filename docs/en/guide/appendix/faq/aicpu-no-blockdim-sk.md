# Why Does the AI CPU Kernel Have No block_dim, sk_cap, and schedmode?

<!-- md-trans-meta sourceCommit=315754867d9a6731dd5a021a90d7b4f687db500b translatedAt=2026-12-08T01:06:01.544Z pushedAt=2026-12-21T06:39:04.333Z nl=2 -->

## Symptom

When `@pypto_pro.language.jit(mode="aicpu_kernel")` is used:

- The `kernel[stream, block_dim]` start form is rejected, and the error contains `block_dim has no effect`:

```text
pypto_pro._errors.InvalidArgument: [jit.py:2695][PRO_RUNTIME]:ErrCode: F0000E! Enum: ExternalError::INVALID_ARGUMENT. Expected kernel[stream] for an aicpu kernel; a block_dim has no effect (the shim always launches <<<1>>>)
```

- When **sk_cap**, **schedmode**, or options such as **pipeline**, **tiling_key**, **datatype**, and **sanitizer** are passed in, **NotSupported** is thrown, and the error message names each item (when multiple unsupported options are passed in at the same time, all of them are listed):

```text
pypto_pro._errors.NotSupported: [jit.py:2362][PRO_RUNTIME]:ErrCode: F00005! Enum: ExternalError::NOT_IMPLEMENTED_ERROR. jit() accepts no options for aicpu kernels (got: sk_cap)
```

## Possible Cause

The AI CPU kernel runs on the SoC control CPU, and its execution model differs from that of the AI Core kernel:

- **No start scale configuration**: The AI CPU kernel executes a single task serially (delivery is fixed to `<<<1>>>`), and there is no multi-core partitioning, so **block_dim** has no semantics. If it were allowed to be passed in, it would be silently discarded after validation. Therefore, the frontend rejects it directly to avoid the misunderstanding that it "has taken effect".
- **sk_cap depends on the SK infrastructure of the AI Core**: The objects of SuperKernel fusion are the binaries of AI Core sub-kernel functions. The `__sk__` entry and the `SK_BIND` record are AI Core compilation products. The DCCI, early-start synchronization, and core expansion corresponding to the cap bit are all AI Core hardware mechanisms. The AI CPU toolchain has no corresponding facilities. AI CPU tasks are connected to the SK container as independent tasks through Stream dependencies and do not participate in fusion. For details, see [SuperKernel](../../programming_guide/pro/development/advanced_programming/superkernel.md#relationship-between-ai-cpu-kernel-and-superkernel).
- **schedmode is an AI Core entry qualifier**: `__schedmode__` is written into the `__global__` entry of the AI Core Kernel to control the batch delivery mode. The delivery of AI CPU tasks is managed by the AI CPU runtime, and there is no corresponding qualifier.
- **pipeline, tiling_key, datatype, and sanitizer are Tile/SIMT-specific mechanisms**: The AI CPU kernel has no tile or multi-core execution domain, and it does not support sanitizer device-side exception detection. **NotSupported** is thrown directly during decoration.

## Solution

- Call `kernel(...)` (current stream) or `kernel[stream](...)` (explicit stream) to start the AI CPU kernel;
- Delete the options listed in the error message from the decorator. The AI CPU mode accepts only **arch**, **name**, **compile_timeout**, and **max_threads**. For the complete capability boundary, see the API description in [AI CPU Programming Overview](../../programming_guide/pro/programming_paradigm/AICPU/programming_paradigm.md);
- Place computations that require multi-core parallelism, SuperKernel fusion, or batch scheduling in the AI Core kernel (SIMD/SIMT), and let the AI CPU kernel handle serial logic such as tiling core partitioning and offset calculation.
