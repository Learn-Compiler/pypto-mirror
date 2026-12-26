# pypto.divmod

<!-- md-trans-meta sourceCommit=943ba0e3ad09c25c3498b903b7729b010eaae252 translatedAt=2026-12-08T02:05:14.532Z pushedAt=2026-12-21T06:38:38.259Z nl=2 -->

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
<!-- npu="9030" id10 -->
- Kirin9030 processor products: not supported
<!-- end id10 -->
<!-- npu="x90" id11 -->
- KirinX90 processor products: not supported
<!-- end id11 -->
<!-- npu="9050" id12 -->
- Kirin9050 processor products: not supported
<!-- end id12 -->

## Function Description

Divides each element of input by the element at the corresponding position in other, rounds down to obtain the quotient, and computes the remainder as `r = input - q * other`:

$$
q_i = \left\lfloor \frac{input_i}{other_i} \right\rfloor, \qquad
r_i = input_i - q_i \cdot other_i
$$

For a non-zero divisor, the remainder $r_i$ has the same sign as the divisor $other_i$ (or is 0), consistent with the integer semantics of `numpy.divmod`. Only integer inputs are supported; floating-point types are not supported, and no data type promotion is performed. input and other support broadcasting to the same Shape.

Compared with [pypto.floor_div](pypto-floor_div.md) and [pypto.remainder](pypto-remainder.md), this API returns the quotient and remainder in a single call, avoiding the repeated division and intermediate result movement caused by calling the two APIs separately. When both the quotient and remainder are needed in a single computation, use this API preferentially.

## Prototype

```python
divmod(
    input: Tensor,
    other: Tensor,
    precision_type: PrecisionType = PrecisionType.INTRINSIC
) -> Tuple[Tensor, Tensor]
```

## Parameters

| Parameter | Input/Output | Description                                                                 |
|--------|-----------|----------------------------------------------------------------------|
| input  | Input      | Source operand.<br>Supported type: Tensor.<br>The supported data types of Tensor vary by model. For details, see [Constraints](#constraints).<br>Empty Tensor is not supported. Shape supports only 1 to 4 dimensions and supports multi-dimensional broadcasting to the same shape. Shape Size should not be greater than 2147483647 (that is, INT32_MAX). |
| other  | Input      | Source operand.<br>Supported type: Tensor.<br>The data type of Tensor must be the same as input. The supported data types vary by model. For details, see [Constraints](#constraints).<br>Empty Tensor is not supported. Shape supports only 1 to 4 dimensions and supports multi-dimensional broadcasting to the same shape. Shape Size should not be greater than 2147483647 (that is, INT32_MAX).<br>A divisor of 0 is undefined behavior, and the quotient and remainder results are not guaranteed. The caller must ensure that all elements of other are non-zero. |
| precision_type | Input | Reserved parameter, not used by the integer implementation.<br>Defaults to INTRINSIC (instruction mode). For the definition, see [PrecisionType](../datatype/PrecisionType.md). |

The Tensor inputs input and other do not support the `TileOpFormat.TILEOP_NZ` format.

## Return Value

Returns two Tensors, quotient and remainder, whose data type is the same as input and whose Shape is the size after broadcasting input and other.

## Constraints

- Tensor data type description:
   <!-- npu="950" id4 -->
   - Ascend 950PR&950DT products: DT_INT8, DT_UINT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT16, DT_UINT32, DT_UINT64; DT_UINT16 uses the native unsigned path.
   <!-- end id4 -->
   <!-- npu="A3" id5 -->
   - Atlas A3 products: DT_INT8, DT_UINT8, DT_INT16, DT_INT32, DT_UINT16; DT_UINT16 uses an equivalent exact simulation path; DT_INT64, DT_UINT32, and DT_UINT64 are not supported.
   <!-- end id5 -->
   <!-- npu="910b" id6 -->
   - Atlas A2 products: DT_INT8, DT_UINT8, DT_INT16, DT_INT32, DT_UINT16; DT_UINT16 uses an equivalent exact simulation path; DT_INT64, DT_UINT32, and DT_UINT64 are not supported.
   <!-- end id6 -->
- Multi-dimensional broadcasting is supported. A phase error is reported when broadcasting is not possible.
- Integer overflow can occur only in the INT_MIN / -1 case: the quotient is processed according to the wraparound semantics of the target data type (for example, INT8_MIN / -1 yields INT8_MIN), and the remainder is 0, with no additional error reported, consistent with the integer semantics of NumPy.
- Because temporary memory is used, when setting TileShape, ensure that the total usage of the input tile, output tile, and temporary space is less than the available UB; otherwise, a compilation phase error is reported. Let the last dimension of TileShape be W, the product of the remaining dimension sizes be H (for a one-dimensional TileShape, H is 1), the output data type be dstType, and align be max(32/sizeof(dstType), 8). Let WAlign be W aligned to align. Then the temporary space is `PlaneCount * H * WAlign * sizeof(TmpType)` bytes, where TmpType is DT_INT64 when dstType is DT_INT64, and DT_FP32 in other cases. The values of PlaneCount are as follows:
   <!-- npu="950" id7 -->
   - Ascend 950PR&950DT products: DT_UINT16, DT_UINT32, and DT_UINT64 are 2; DT_INT16 is 3; DT_INT8 and DT_UINT8 are 5; DT_INT32 and DT_INT64 are 4.
   <!-- end id7 -->
   <!-- npu="A3" id8 -->
   - Atlas A3 products: DT_INT16 is 3; DT_INT32 and DT_UINT16 are 6; DT_INT8 and DT_UINT8 are 5.
   <!-- end id8 -->
   <!-- npu="910b" id9 -->
   - Atlas A2 products: DT_INT16 is 3; DT_INT32 and DT_UINT16 are 6; DT_INT8 and DT_UINT8 are 5.
   <!-- end id9 -->

## Examples

### TileShape Setting Example

Before calling this operation API, set **TileShape** through **set_vec_tile_shapes**.

The **TileShape** dimension should be consistent with the output.

For a non-broadcast example, the Shapes of input and other are both [n], the output is [n], and TileShape is set to [n1], where n1 is used to split the n axis. n1 should not be greater than n and should be selected based on the UB capacity.

```python
pypto.set_vec_tile_shapes(16)
```

For a broadcast example, the Shape of input is [m, n], the Shape of other is [m, 1], the output is [m, n], and TileShape is set to [m1, n1], where m1 and n1 are used to split the m and n axes respectively. m1 should not be greater than m, and n1 should not be greater than n.

```python
pypto.set_vec_tile_shapes(4, 16)
```

### API Call Examples

#### Basic Example

```python
a = pypto.tensor([2, 3], pypto.DT_INT32)
b = pypto.tensor([2, 3], pypto.DT_INT32)
q, r = pypto.divmod(a, b)
```

When the caller provides the following input data, the result examples are as follows:

```python
Input data a:    [[7, 8, 9], [-7, -8, -9]]
Input data b:    [[3, 3, 3], [3, 3, 3]]
Output data q:    [[2, 2, 3], [-3, -3, -3]]
Output data r:    [[1, 2, 0], [2, 1, 0]]
```

#### Broadcast Example

```python
a = pypto.tensor([2, 3], pypto.DT_INT32)
b = pypto.tensor([3], pypto.DT_INT32)
q, r = pypto.divmod(a, b)
```

#### Unsigned Example

```python
a = pypto.tensor([2, 3], pypto.DT_UINT16)   # Ascend 950PR&950DT products use the native path, and Atlas A3 products and Atlas A2 products use the exact simulation path
b = pypto.tensor([2, 3], pypto.DT_UINT16)
q, r = pypto.divmod(a, b)
```

#### Operator Call Example

```python
a = pypto.tensor([2, 3], pypto.DT_INT32)
b = pypto.tensor([2, 3], pypto.DT_INT32)
q, r = divmod(a, b)
```
