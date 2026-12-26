# pypto_pro.language.simt.cos

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:42:34.157Z pushedAt=2026-12-21T06:38:38.181Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->

## Function Description

Computes the cosine of the source operand. The computation formula is as follows:

$$result = \cos(value)$$

## Prototype

```python
pypto_pro.language.simt.cos(
    value: float,
) -> Scalar
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| value | Input| Source operand, which can be a floating-point constant or a runtime floating-point scalar expression. It indicates the angle to be computed, in radians. The supported data types are DT_FP16, DT_BF16, and DT_FP32. The tensor or tile element needs to be accessed by subscript before being passed.|

## Constraints

This API can only be called in the SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

Returns the cosine of the source operand. The data type is the same as that of the input.

## Examples

```python
import pypto_pro.language as pl

@pl.vector_function(mode="simt", max_threads=256)
def cosine_wave(
    phase,
    output,
    offset,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.cos(phase[0, tid] + offset)


@pl.jit()
def simt_cos_kernel(
    phase: pl.Tensor[[1, 256], pl.DT_FP32],
    output: pl.Tensor[[1, 256], pl.DT_FP32],
    offset: pl.DT_FP32,
):
    with pl.section_vector():
        cosine_wave[256](phase, output, offset)
```
