# Tensor Creation and Operations

<!-- md-trans-meta sourceCommit=b0d1574f26eb610317ac25862c15c38f7e2d1e6e translatedAt=2026-12-08T01:12:23.752Z pushedAt=2026-12-21T06:39:04.342Z nl=2 -->

AI CPU kernel does not support tile programming. The function body uses scalar APIs to describe serial logic, and data reads and writes act directly on GM Tensors.

## Tensor Declaration

Use [pypto_pro.language.Tensor](../../../../api/pro_api/SIMD-API/basic_data_structures/Tensor.md) to declare tensor parameters. The dynamic dimension **pypto_pro.language.DYNAMIC** is supported, and the input/output annotations (**pypto_pro.language.Input** and **pypto_pro.language.Output**) are consistent with AI Core kernel:

```python
import pypto_pro.language as pl


@pl.jit(mode="aicpu_kernel")
def batch_row_plan(
    seq_lens: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Input],
    plan: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Output],
):
    ...
```

For the complete type syntax and constraints, see [pypto_pro.language.Tensor](../../../../api/pro_api/SIMD-API/basic_data_structures/Tensor.md).

## Tensor Operations

In the function body, a tensor only supports the following operations (in function call form):

| API                                                                                           | Description                                     |
| ---------------------------------------------------------------------------------------------- | ---------------------------------------- |
| [pypto_pro.language.numel](../../../../api/pro_api/AICPU-API/numel.md)(t)         | Returns the total number of elements in the tensor.                     |
| [pypto_pro.language.getval](../../../../api/pro_api/SIMD-API/transpose_and_element_access/getval.md)(t, i)    | Reads the scalar value of the i-th element in GM.              |
| [pypto_pro.language.setval](../../../../api/pro_api/SIMD-API/transpose_and_element_access/setval.md)(t, i, v) | Writes the scalar value v to the i-th element in GM.             |
| `t is None` / `t is not None`                                                              | Determines whether a tensor is passed in; a None argument is packed as a null pointer at runtime. |

**getval**/**setval** do not support the DT_BF16 and DT_FP16 element types (floating-point types in AI CPU Kernel only support DT_FP32): the frontend throws **NotSupported** during the parsing phase. For details, see [Kernel Function Creation](kernel_function.md#parameters). Low-precision storage-only types such as DT_FP4, DT_FP8, and DT_INT4 are not supported on either AI Core kernel or AI CPU kernel.

The following forms are not supported:

- Tensor object method calls (such as `t.size()` and `t.numel()`): only the function call forms in the table above are supported;
- Any other API that accepts a tensor (view and data movement APIs, etc.): **NotSupported** is thrown during the parsing phase. Exception: [pypto_pro.language.make_ptr](../../../../api/pro_api/SIMD-API/resource_management/make_ptr.md)(t) and [pypto_pro.language.make_tensor](../../../../api/pro_api/SIMD-API/resource_management/make_tensor.md)(t, shape, stride) can accept a tensor, and their semantics are consistent with AI Core kernel — they extract the data pointer / reinterpret the data with a new shape and stride, without moving data or changing the physical memory layout;
- Passing a tile object to **numel**/**getval**/**setval** is also rejected.

## Scalar Parameters and Control Flow

- Scalar parameters are declared with data type annotations (such as **DT_INT32** and **DT_INT64** in [pypto_pro.language.DataType](../../../../api/pro_api/SIMD-API/basic_data_structures/DataType.md)) and are passed by value at runtime. **DT_BF16** and **DT_FP16** scalar formal parameters are not supported (floating-point types only support **DT_FP32**), and the frontend throws **NotSupported** during the parsing phase. For details, see [Kernel Function Creation](kernel_function.md#parameters). Declare floating-point scalars as **DT_FP32**, or carry the value in a one-element tensor;
- Scalar operations support arithmetic, comparison, and logical operations (including integer division and modulo) and type conversion via [pypto_pro.language.astype](../../../../api/pro_api/Utils-API/python_syntax_sugar/astype.md);
- Control flow supports Python conditional branches (**if**/**elif**/**else**), **while** loops, and [pypto_pro.language.range](../../../../api/pro_api/SIMD-API/controlflow/range.md) loops.
