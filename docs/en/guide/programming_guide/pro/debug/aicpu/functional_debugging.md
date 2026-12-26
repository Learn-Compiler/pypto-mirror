# Function Debugging

<!-- md-trans-meta sourceCommit=8e9307333c00255332911df53837847f14a8fc6a translatedAt=2026-12-08T01:14:10.569Z pushedAt=2026-12-21T06:39:04.344Z nl=2 -->

Issues with AI CPU kernel fall into two categories: compilation (first startup) errors and task execution failures. The kernel call itself returns normally, and a task failure is reported as an error during stream synchronization. When locating an issue, first determine whether the failure occurs in the compilation phase or the execution phase, and then troubleshoot along the corresponding path.

## Debugging Path Overview

| Symptom                                                    | Locating Path                                                     |
| ------------------------------------------------------------- | ----------------------------------------------------------------- |
| Frontend exceptions such as **NotSupported** and **InvalidType** are thrown on the first call | Compilation error: Check whether the kernel declaration and function body exceed the supported API scope of AI CPU |
| The call returns normally, but a stream synchronization failure is thrown when `torch.npu.synchronize()` is called | Task execution failure: Locate which verification branch is triggered |

AI CPU kernel does not support the debugging mechanism on the AI Core side: the decorator option sanitizer is rejected, the AI Core error exception dump does not apply to control CPU tasks, and the memory detection and exception reproduction tools in [Functional Debugging](../ai_core/functional_debugging.md) do not cover AI CPU kernel.

## Compilation Errors

### Frontend Verification Interception

When the function body or decorator options exceed the supported API scope of AI CPU, a **NotSupported** exception is thrown during the frontend parsing phase at first startup. The detailed scope is as follows:

- Decorator options: only **arch**, **name**, **compile_timeout**, and **max_threads** are supported; options such as **pipeline**, **tiling_key**, **datatype**, **sanitizer**, **sk_cap**, and **schedmode** are not supported;
- **auto_mutex**: forcibly disabled. AI CPU kernel tasks execute serially, and there is no device-side mutex locking mechanism;
- Supported tensor operations: only [pypto_pro.language.numel](../../../../../api/pro_api/AICPU-API/numel.md), **pypto_pro.language.getval**, **pypto_pro.language.setval**, and `is None`/`is not None` checks are supported; Tensor object method calls (such as `t.size()`), Tile APIs, VF/SIMT functions, and synchronization system APIs are not supported;
- Parameter types: TILING parameters are rejected during the parameter verification phase.

For the API scope and capability boundaries, see [AI CPU Programming Overview](../../programming_paradigm/AICPU/programming_paradigm.md).

## Locating Task Execution Failures

A task execution failure throws related exception information, with an error report such as `ACL_ERROR_RT_STREAM_TASK_FAILED`.

For the phenomena, causes, and handling steps of common errors (stream synchronization errors, startup-form errors, NPU tensor verification, etc.), see the AI CPU kernel entries in [FAQ](../../../../appendix/faq/index.md).
