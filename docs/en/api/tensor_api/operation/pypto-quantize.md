# pypto.quantize

<!-- md-trans-meta sourceCommit=f44a5cf4e5a646ce2813c5e02b5d826e6e0ad198 translatedAt=2026-12-08T02:12:19.334Z pushedAt=2026-12-21T06:38:38.264Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->
<!-- npu="9030" id4 -->
- Kirin9030 processor products: not supported
<!-- end id4 -->
<!-- npu="x90" id5 -->
- KirinX90 processor products: not supported
<!-- end id5 -->
<!-- npu="9050" id6 -->
- Kirin9050 processor products: not supported
<!-- end id6 -->

## Function Description

Converts high-precision floating-point data to a low-precision format. Currently supported:

- Converts an input DT_FP32 tensor to a DT_INT8 tensor through symmetric quantization.
  $$
  \text{dst} = round(\text{input} * \text{scale})
  $$
- Converts an input DT_FP32 tensor to a DT_UINT8 tensor through asymmetric quantization.
  $$
  \text{dst} = round(\text{input} * \text{scale} + \text{zero\_points})
  $$

## Prototype

```python
quantize(input: Tensor, scale: Tensor, otype: DataType, axis: int, zero_points: Tensor) -> Tensor
```

## Parameters

| Parameter | Input/Output | Description                                                                 |
|-----------|--------------|-----------------------------------------------------------------------------|
| input  | Input      | Source operand.<br>Supported type: Tensor.<br>Supported tensor data type: DT_FP32.<br>Empty tensors are not supported. Shape supports only 1 to 4 dimensions. Shape size must not exceed 2147483647 (INT32_MAX).<br>The shape is denoted as [..., row, col]. |
| scale  | Input      | Scale factor.<br>Supported type: Tensor.<br>The tensor data type is consistent with input, supporting DT_FP32.<br>Empty tensors are not supported.<br>The shape has one fewer dimension than input, supporting only 1 to 3 dimensions.<br>Shape size must not exceed 2147483647 (INT32_MAX).<br>When axis = -1 or input.shape.size() -1, shape = [..., row].<br>When axis = -2 or input.shape.size() -2, shape = [..., col]. |
| otype  | Input      | Numeric type of the return value.<br>Currently supports int8 and uint8, corresponding to symmetric quantization and asymmetric quantization, respectively. |
| axis  | Input      | Axis for quantization compression.<br>Currently supports the last two axes, that is, -1/-2 or input.shape.size() -1/input.shape.size()-2.<br>**When input is 1D, only -1 is supported.** |
| zero_points  | Input      | Optional offset factor for asymmetric quantization.<br>Supported type: Tensor.<br>The tensor data type is consistent with input, supporting DT_FP32.<br>Empty tensors are supported.<br>The shape has one fewer dimension than input, supporting only 1 to 3 dimensions, and must be consistent with scale ([..., row] when axis = -1, [..., col] when axis = -2). Otherwise, the error `zero_points shape should be the same as scale` is reported.<br>Shape size must not exceed 2147483647 (INT32_MAX).<br>When axis = -1 or input.shape.size() -1, shape = [..., row].<br>When axis = -2 or input.shape.size() -2, shape = [..., col]. |

## Return Value

Returns the output tensor. The tensor data type is specified by otype, and the shape is the same as input.

## Constraints

- Tensor inputs do not support the `TileOpFormat.TILEOP_NZ` format.
- Because temporary memory is used, when setting TileShape, ensure that the total usage of the input tile, output tile, and temporary space is less than the available UB. Denote the second-to-last axis of TileShape as H (or 1 if it does not exist) and the last axis as W. H and W are aligned upward to 8 and denoted as HAlign and WAlign, respectively. The temporary space (DT_INT32 type) size requirements are as follows:
   <!-- npu="950" id7 -->
   - Ascend 950PR&950DT products: When axis = -1 or input.shape.size\(\)-1, no temporary space is required. When axis = -2 or input.shape.size\(\)-2, the size is `2 * HAlign * WAlign * sizeof(DT_INT32)` bytes.
   <!-- end id7 -->
   <!-- npu="A3" id8 -->
   - Atlas A3 products: When axis = -1 or input.shape.size\(\)-1, the size is `(2 * HAlign * WAlign + HAlign * 8) * sizeof(DT_INT32)` bytes. When axis = -2 or input.shape.size\(\)-2, the size is `2 * HAlign * WAlign * sizeof(DT_INT32)` bytes.
   <!-- end id8 -->
   <!-- npu="910b" id9 -->
   - Atlas A2 products: When axis = -1 or input.shape.size\(\)-1, the size is `(2 * HAlign * WAlign + HAlign * 8) * sizeof(DT_INT32)` bytes. When axis = -2 or input.shape.size\(\)-2, the size is `2 * HAlign * WAlign * sizeof(DT_INT32)` bytes.
   <!-- end id9 -->

## Examples

### TileShape Setting Example

Note: Before calling this operation API, set TileShape through set_vec_tile_shapes.

The TileShape dimensions must be consistent with the output.

Example 1: If the input shape is [m, n] and the output is [m, n], set TileShape to [m1, n1], where m1 and n1 are used to split the m and n axes, respectively.

```python
pypto.set_vec_tile_shapes(4, 16)
```

### API Call Example

```python
x = pypto.tensor([3, 4], pypto.DT_FP32)
scale = pypto.tensor([3], pypto.DT_FP32)
zero_points = pypto.tensor([3], pypto.DT_FP32)

# fp32 -> int8 symmetric quantization
y1 = pypto.quantize(x, scale, pypto.DT_INT8, -1, None)
# fp32 -> uint8 asymmetric quantization
y2 = pypto.quantize(x, scale, pypto.DT_UINT8, -1, zero_points)
```

The result is as follows:

```python
Input  x:[[1.1, -2.2, 3.3, -4.4], [1.1, -2.2, 3.3, -4.4], [1.1, -2.2, 3.3, -4.4]]
Input  scale:[1.0, 1.0, 1.0]
Input zero_points:[-5.0, -5.0, -5.0]
Output y1:[[1, -2, 3, -4], [1, -2, 3, -4], [1, -2, 3, -4]]
Output y2:[[6, 3, 8, 1], [6, 3, 8, 1], [6, 3, 8, 1]]
```
