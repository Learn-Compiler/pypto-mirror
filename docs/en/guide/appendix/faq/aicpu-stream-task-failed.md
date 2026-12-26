# AI CPU Kernel Task Failure

<!-- md-trans-meta sourceCommit=315754867d9a6731dd5a021a90d7b4f687db500b translatedAt=2026-12-08T01:06:37.110Z pushedAt=2026-12-21T06:39:04.335Z nl=2 -->

## Symptom

The AI CPU kernel call itself returns normally, but a **RuntimeError** (stream error) is thrown during `torch.npu.synchronize()` (or stream synchronization). The **device_id**, **stream_id**, **task_id**, and **retcode** in the reported error are subject to the actual environment; the key characteristic is that no exception occurs at the call site, while the failure occurs at the synchronization point.

```text
RuntimeError: NPU error: ACL_ERROR_RT_STREAM_TASK_FAILED
Error async task report, device_id:1, stream_id:xxx, task_id:xxx, retcode:0x...
```

## Possible Cause

- The kernel returns a non-zero value: `return 1` in the function body indicates **KERNEL_STATUS_PARAM_INVALID**, and the AI CPU runtime marks the task as failed, reporting the error only when the host performs synchronization. A common trigger condition is that a parameter validation branch in the kernel is hit (for example, the number of rows or cores exceeds the valid range).
- The input data does not satisfy the kernel's parameter validation conditions, and the kernel returns a failure status (the shape-type data on the device is inconsistent with the host's expectation).

## Solution

1. Check the trigger conditions of all `return 1` branches in the kernel function body, and confirm that the Scalar parameters and Tensor contents passed from the host side satisfy the constraints.
2. A failed task contaminates the device context of the initiating process: subsequent device operations in the same process may keep reporting errors. When verifying the failure path, it is recommended to run it in a separately started child process. After the child process exits, the device context is destroyed accordingly and does not affect the main test process.
3. When a specific validation branch needs to be located, write the suspicious intermediate values into the reserved words of the output tensor (for debugging), or reduce the input scale in a child process to reproduce the issue.
