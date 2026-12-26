# Scalar Atomic Operation Overview

<!-- md-trans-meta sourceCommit=827a253162ca51b13bb43b3b4d1211acf1c023c8 translatedAt=2026-12-08T01:13:14.851Z pushedAt=2026-12-21T06:38:38.138Z nl=2 -->

A scalar atomic operation performs an atomic read-modify-write on a single element in Global Memory and returns the old value before the update. When multiple cores update the same address simultaneously, they do not overwrite each other. This is suitable for scenarios such as multi-core accumulation of statistics and maintaining shared counters.

Unlike atomic operations within a SIMT core, these APIs are called directly in a SIMD kernel (`with pypto_pro.language.section_vector():` or `with pypto_pro.language.section_cube():`), and the target element is specified by the linear subscript `offset`, consistent with the addressing method of [getval](../transpose_and_element_access/getval.md) and [setval](../transpose_and_element_access/setval.md). These APIs are PIPE_S scalar instructions and can execute on both the AI Core (AIC, Cube section) and the AI Vector Core (AIV, Vector section).

## Common Constraints

- `tensor` must be a GM Tensor (a kernel parameter or a `pypto_pro.language.tensor_view`/`pypto_pro.language.make_tensor` view). UB Tile is not supported. For UB atomic operations within a SIMT function, use `pypto_pro.language.simt.atomic_*`.
- Scalar atomic operations bypass the DCache. When mixed with ordinary scalar read/write, call [pypto_pro.language.system.dcci](../cache_control/dcci.md) to guarantee consistency.
- [atomic_store](atomic_store.md) is a posted write at the underlying level and does not issue `dsb` to drain the write buffer. The caller must explicitly insert `dsb` or a synchronization API to establish ordering for subsequent memory accesses on the same core or for cross-core visibility.
- When different cores perform ordinary scalar writes to different elements in the same Cache Line, they overwrite each other. Multi-core results should be published via atomic operations, or it must be guaranteed that the same Cache Line is written by only one core.
- Atomic operations are PIPE_S scalar instructions and do not guarantee the access order with MTE transfers or accesses from other cores. Explicit synchronization must be inserted when needed.
- The API return value is consistent with the element type of `tensor`.
- It can be called as a standalone statement to discard the old value.

## Polling Delay: NOP

[pypto_pro.language.system.nop](../synchronization/nop.md) (SIMD kernel, available on both AIC and AIV) and [pypto_pro.language.simt.nop](../../SIMT-API/synchronization/nop.md) (SIMT function) request a delay of approximately `n` periods, where `n` must be a compile-time non-negative integer constant and must not exceed `INT32_MAX` (2147483647).

NOP is mainly used to control instruction execution timing, reduce access pressure in polling loops, and help avoid potential deadlock when multiple SIMT threads or multiple AiCores concurrently read/write the same address. NOP is **not** a synchronization or memory ordering primitive: it provides no visibility or order guarantee, and cannot replace `PipeBarrier`, `set_flag`/`wait_flag`, `dsb`, or `dcci`.

When spin-waiting on a flag, atomic value, or queue state in GM, NOP can be inserted in the loop body to reduce the frequency of repeated accesses:

```python
while pl.atomic_load(flag, 0) != expected:
    pl.system.nop(16)
```

The equivalent form within a SIMT function is `pypto_pro.language.simt.nop(16)`. For both APIs, `n` represents the requested number of delay periods.

| Scenario | Recommendation |
| --- | --- |
| Contention and potential deadlock avoidance when multiple SIMT threads read/write the same address | Recommended |
| Spin-wait/polling loop (flag, atomic value, CQ, etc.) | Recommended |
| Controlled delay in performance experiments | General |
| Fixed delay with explicit timing requirements | Conditional |
| Memory visibility/access order | Not available; use `dcci`/`dsb` or a synchronization API instead |
| Pipeline synchronization | Not available; use `PipeBarrier`, `set_flag`/`wait_flag` instead |

A fixed number of NOPs may not be optimal for both short and long waits. `n` should be adjusted as needed.
