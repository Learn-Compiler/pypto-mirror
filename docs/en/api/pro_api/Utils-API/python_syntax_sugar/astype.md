# pypto_pro.language.astype

<!-- md-trans-meta sourceCommit=f9739cdfe450ea07e7b5499d7c358bb54c5ed7c6 translatedAt=2026-12-08T01:54:51.360Z pushedAt=2026-12-21T06:38:38.247Z nl=2 -->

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

Converts the result of a scalar expression to a specified data type. Because some APIs accept only scalars of a specific dtype, and some APIs require scalars of the same dtype, scalar type conversion is required.
Ordinary scalar arithmetic, comparison, and min/max support implicit type promotion between integers and floating-point numbers: when mixed, the operands on both sides are converted to DT_FP32 before calculation. The `/` operator between integers is also automatically converted to DT_FP32, and `//` is used for integer division.

## Prototype

```python
result = pypto_pro.language.astype(x, dtype, /)
```

## Parameters

| Parameter | Input/Output | Description |
| ------ | --------- | ---------------------------------------- |
| x      | Input      | Source scalar expression, of the Scalar type, passed by position. |
| dtype  | Input      | Target data type, of the DataType type, passed by position. Supports DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64, DT_FP16, DT_BF16, DT_FP32, and DT_BOOL. |

## Constraints

- For ordinary Scalar runtime DT_BF16 arithmetic, the operands are first exactly extended to DT_FP32, and then the result of each operation is rounded to DT_BF16.
- The current frontend constant folding uses Python floating-point precision and does not yet round step by step according to FP16/BF16/FP32, so a constant expression may differ from a runtime expression.
  For example, the BF16 constant expression `1.0 % 0.1` folds to approximately `0.1`, while the runtime BF16 calculation result for the same input is `0.09912109375`.

## Return Value

Returns a Scalar of the dtype data type.

## Examples

```python
import pypto_pro.language as pl

# Convert an INT32 scalar to INT64.
source = pl.const(1, pl.DT_INT32)
converted = pl.astype(source, pl.DT_INT64)

# Explicitly unify the scalar types of the two branches of the control flow.
if flag:
    value = pl.astype(lhs, pl.DT_INT64)
else:
    value = pl.astype(rhs, pl.DT_INT64)
```
