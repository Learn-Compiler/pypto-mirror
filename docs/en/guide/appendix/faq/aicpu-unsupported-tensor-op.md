# AI CPU Kernel Parsing Error: Tensor/Tile Operation Not Supported

<!-- md-trans-meta sourceCommit=315754867d9a6731dd5a021a90d7b4f687db500b translatedAt=2026-12-08T01:06:23.109Z pushedAt=2026-12-21T06:39:04.334Z nl=2 -->

## Symptom

During the compilation (first startup) phase, **NotSupported** is thrown, for example, `pl.xxx() on a Tensor is not supported in aicpu kernels`, `pl.xxx() on a Tile is not supported in aicpu kernels`, or `Unsupported operation call`. The error message includes a hint that lists the tensor operations supported by the AI CPU kernel: `The aicpu tensor surface is: tensor is None / is not None, pl.numel, pl.getval, pl.setval`.

```text
pypto_pro._errors.NotSupported: [_call_parser.py:767][PRO_PARSER]:ErrCode: F00005! Enum: ExternalError::NOT_IMPLEMENTED_ERROR. Unsupported operation call: x.size()
```

```text
pypto_pro._errors.NotSupported: [_call_parser.py:802][PRO_PARSER]:ErrCode: F00005! Enum: ExternalError::NOT_IMPLEMENTED_ERROR. pl.abs() on a Tensor is not supported in aicpu kernels
```

## Possible Cause

The tensor operations supported by the AI CPU kernel are limited to **pypto_pro.language.numel**, **pypto_pro.language.getval**, **pypto_pro.language.setval**, and the `is None`/`is not None` determination. Tensor object method calls (such as `t.size()`), the Tile API, VF/SIMT functions, and synchronous system APIs are not supported.

## Solution

1. Rewrite the function body according to the APIs supported by the AI CPU (only [numel](../../../api/pro_api/AICPU-API/numel.md), [getval](../../../api/pro_api/SIMD-API/transpose_and_element_access/getval.md), [setval](../../../api/pro_api/SIMD-API/transpose_and_element_access/setval.md), and the determination of whether a tensor is passed in are supported): change tensor object method calls to function call form, and change tile computation to element-by-element processing using **getval**/**setval**.
2. Split data-intensive computation to the AI Core kernel, and keep only serial logic such as tiling core allocation and offset computation in the AI CPU kernel.
