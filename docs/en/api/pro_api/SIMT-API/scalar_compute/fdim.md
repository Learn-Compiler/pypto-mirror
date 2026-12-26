# pypto_pro.language.simt.fdim

<!-- md-trans-meta sourceCommit=f136a3d012117f4bb8c90acd06e085f408e309dc translatedAt=2026-12-08T01:44:01.526Z pushedAt=2026-12-21T06:38:38.191Z nl=2 -->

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

Computes the positive difference between two floating-point numbers. The computation rule is as follows:

$$result = \begin{cases}lhs-rhs,&lhs>rhs\\+0,&lhs\le rhs\end{cases}$$

## Prototype

```python
pypto_pro.language.simt.fdim(
    lhs: Scalar,
    rhs: Scalar,
) -> Scalar
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| lhs | Input| Source operand of the scalar type. Only DT_FP32 is supported. The tensor or tile element needs to be accessed by subscript before being passed.|
| rhs | Input| Source operand of the scalar type. Only DT_FP32 is supported. The tensor or tile element needs to be accessed by subscript before being passed.|

## Constraints

This API can only be called in the SIMT kernel, SIMT vector function, or SIMT helper.

## Return Value

If lhs is greater than rhs, the difference between them is returned. Otherwise, positive zero is returned. The data type is DT_FP32. If either input is NaN, NaN is returned.

## Examples

```python
import pypto_pro.language as pl


@pl.vector_function(mode="simt", max_threads=64)
def fdim_example(
    lhs,
    rhs,
    output,
):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = pl.simt.fdim(lhs[0, tid], rhs[0, tid])


@pl.jit()
def fdim_kernel(
    lhs: pl.Tensor[[1, 64], pl.DT_FP32],
    rhs: pl.Tensor[[1, 64], pl.DT_FP32],
    output: pl.Tensor[[1, 64], pl.DT_FP32],
):
    with pl.section_vector():
        fdim_example[64](lhs, rhs, output)
```
