# AI CPU Kernel Startup Error Message

<!-- md-trans-meta sourceCommit=190029905567a93ad68233d387bf4dfde019ac15 translatedAt=2026-12-08T01:05:27.917Z pushedAt=2026-12-21T06:39:04.333Z nl=2 -->

## Symptom

When a kernel is called, **InvalidType** is thrown, and the error message contains `AICPU launch requires NPU tensors`.

```text
pypto_pro._errors.InvalidType: [jit.py:769][PRO_RUNTIME]:ErrCode: F00001! Enum: ExternalError::INVALID_TYPE. arg[0] 'x_0': AICPU launch requires NPU tensors, got a tensor on 'cpu'
```

## Possible Cause

The AI CPU kernel directly reads and writes device memory, while the actual tensor is located on the CPU or another device.

## Solution

Migrate the tensor to the NPU (`tensor.to("npu")` or specify `device="npu"` at creation) and retry.
