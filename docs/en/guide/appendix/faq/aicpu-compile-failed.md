# AI CPU Kernel Compilation Failure

<!-- md-trans-meta sourceCommit=190029905567a93ad68233d387bf4dfde019ac15 translatedAt=2026-12-08T01:04:31.940Z pushedAt=2026-12-21T06:39:04.332Z nl=2 -->

## Symptom

A **RuntimeFailure** is thrown, with the error message containing `AICPU kernel compile failed`, `AICPU host compile failed`, or `AICPU link failed`, along with the complete BiSheng command and **stderr** attached.

The compilation step fails (with the complete command and compiler output attached):

```text
pypto_pro._errors.RuntimeFailure: AICPU kernel compile failed for kernel 'batch_row_plan' (rc=1)
command: /usr/local/Ascend/ascend-toolkit/latest/bin/bisheng -O2 -c -std=c++17 ... -x aicpu .../batch_row_plan_aicpu.cpp
stdout:
stderr:
.../batch_row_plan_aicpu.cpp:xx:xx: error: ...
```

Environment prerequisites are not met (thrown before the compile command is executed):

```text
pypto_pro._errors.RuntimeFailure: AICPU build needs ASCEND_HOME_PATH with a CANN install (no <prefix>-linux directory found)
```

```text
pypto_pro._errors.RuntimeFailure: AICPU build needs the hcc toolchain under '${ASCEND_HOME_PATH}/toolkit/toolchain/hcc' (not found)
```

## Possible Cause

- `ASCEND_HOME_PATH` is not set or points to an incomplete CANN installation (missing the `<prefix>-linux` directory or the `toolkit/toolchain/hcc` toolchain).
- The BiSheng compiler is missing or its version does not match.
- The kernel function body uses a construct that is not accepted by the AI CPU toolchain (the specific compile error is visible in the **stderr**).

## Solution

1. Verify the environment variable: `ASCEND_HOME_PATH` points to the CANN toolkit installation root directory (containing **bin/bisheng**).
2. Check the BiSheng command and **stderr** attached in the error to determine whether the issue is environment-related or source code-related.
3. Check the generated source code `{op}_aicpu.cpp` and `{op}_aicpu_host.cpp` in the artifact directory to verify the failure location. For details about the artifacts, see [JIT Compilation](../../programming_guide/pro/development/compilation_and_execution/JIT_compilation.md#compilation-artifacts).
