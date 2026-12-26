# Using an Uninitialized Tensor

<!-- md-trans-meta sourceCommit=ba44147c3a28dcf10131e6d7605b8730a4c3448a translatedAt=2026-12-08T01:08:58.908Z pushedAt=2026-12-21T06:39:04.338Z nl=2 -->

## Symptoms

A tensor is declared using `pypto.tensor`, and it is mistakenly assumed to be similar to `torch.empty`, which allocates a block of uninitialized memory. Reading it directly before writing (for example, using `view`) can cause framework validation errors or precision issues.

## Possible Causes

In PyPTO, in addition to using `pypto.full`, `pypto.zeros`, and other tensor declarations that explicitly include initialization behavior, you can also use `pypto.tensor` to declare a tensor, but this API does not include initialization behavior. In PyPTO, every tensor must be written before being read, meaning there must be a producer before a consumer. An uninitialized tensor does not allocate memory. The framework typically checks for direct use of a tensor without a producer and reports an error, but sometimes, due to a missed check, this may lead to on-device precision errors.

## Solution

Avoid using uninitialized tensors.
