# DequantScaleRoundingMode

<!-- md-trans-meta sourceCommit=5bb3c792e4d43a80a27b4c73b72e226bf70af974 translatedAt=2026-12-08T01:59:04.094Z pushedAt=2026-12-21T06:38:38.253Z nl=2 -->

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
<!-- npu="9030" id4 -->
- Kirin9030 processor products: Not supported
<!-- end id4 -->
<!-- npu="x90" id5 -->
- KirinX90 processor products: Not supported
<!-- end id5 -->
<!-- npu="9050" id6 -->
- Kirin9050 processor products: Not supported
<!-- end id6 -->

## Function Description

**DequantScaleRoundingMode** defines the rounding mode of the shared exponent during MX quantization. It is used to specify the mode parameter of [pypto.quant_mx](../operation/pypto-quant_mx.md) and select the algorithm for computing the scale factor. For the product support of the API, see the corresponding API document.

## Prototype

```python
class DequantScaleRoundingMode(enum.Enum):
    ROUND_UP = ...    # Use the NV algorithm to compute the scale factor.
    ROUND_DOWN = ...  # Use the OCP algorithm to compute the scale factor. This is the default mode of quant_mx.
```
