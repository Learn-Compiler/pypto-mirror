# Function Debugging

<!-- md-trans-meta sourceCommit=190029905567a93ad68233d387bf4dfde019ac15 translatedAt=2026-12-08T01:12:36.253Z pushedAt=2026-12-21T06:39:04.343Z nl=2 -->

When a functional issue occurs in a PyPTO Pro kernel, first fix the reproducible input Shape, data type, TilingKey, and `block_dim`, and then select a location path based on the symptom: if a compilation error is reported on the first call, check the frontend exception and error code; if the kernel executes normally but the result is incorrect, locate the precision issue; if an AI Core error, timeout, or hang occurs during execution, collect the device-side exception site. The exception detection tool (sanitizer) is used to troubleshoot runtime issues such as memory access, synchronization and mutual exclusion pairing, and phase usage, and can be enabled as needed for the latter two types of issues.

After the issue is fixed, disable the exception detection tool and remove temporary debugging prints, recompile with the production configuration, and run regression tests covering the original failed test case and the related Shape, data type, TilingKey, and `block_dim`.

## Compilation Error

A kernel decorated with `@pypto_pro.language.jit()` completes parameter binding, frontend parsing and validation, code generation, and compilation in sequence when a new compilation instance needs to be generated. First check the user source code location, error description, and call stack in the exception to determine the failing stage. If parameter binding, Python frontend parsing, or IR validation fails, focus on checking the API parameters, Shape, data type, memory space, and compile-time constraints.

If the error report carries a PyPTO error code, refer to the [error code reference](../../../../appendix/trouble_shooting/) to determine the component and check the handling recommendation. The error location and error description remain the direct basis for locating the user code issue. If code generation or toolchain compilation fails, also check the complete compilation log and the generated code.

JIT compilation artifacts are located in the `build` directory under the current working directory by default. After `ASCEND_WORK_PATH` is set, they are located in the `${ASCEND_WORK_PATH}/PYPTO_PRO/build` directory. The following files can be checked with priority:

| File | Purpose |
| --- | --- |
| `kernel.cpp` | Compiler-generated device-side kernel source code, which can be used to check parameter types, control flow, address calculation, and data transfer. |
| `pipeline_generated.py` | The automatic inter-core pipeline layout code generated after enabling [automatic CV parallel pipeline](../../development/advanced_programming/auto_parallel_pipeline.md), which can be used to check stage layout, preload, and inter-core synchronization. |

The files above are all compiler-generated diagnostic artifacts. After the issue is located, modify the original Python kernel and recompile it. Do not directly modify the generated files.

## Precision Error

When the kernel executes normally but the output differs from the reference implementation, first confirm that the input, Shape, data type, layout, and comparison threshold are consistent, and read the result after device synchronization. Fix the failed test case, and then follow the process provided by the [pypto-pro-precision-debug Skill](https://gitcode.com/cann/pypto-gym/blob/master/cannbot-skills/ops/pypto-pro-precision-debug/SKILL.md) to locate the first failing stage along the actual data path.

When multi-core partitioning, loop boundaries, runtime parameters, or transfer offsets need to be checked, use [`pypto_pro.language.printf`](../../../../../api/pro_api/Utils-API/debugging/printf.md) to print scalar information such as the Core number, offset, Shape, and branch flag. In multi-core scenarios, it is recommended to use `pypto_pro.language.get_block_idx()` to restrict the printing Core to avoid heavy interleaving of logs. This API introduces runtime overhead and is intended only for functional debugging, not for performance testing.

If the result is disordered, errors occur intermittently, or GM/Tile out-of-bounds access, Tile memory range overlap, incorrect mutex or sync pairing, or incorrect phase usage is suspected, set `@pypto_pro.language.jit(sanitizer=True)` on the kernel function decorator and use the [exception detection tool](sanitizer.md) to assist in locating the issue. When an issue is detected, the result is written to a report file. The coverage and usage constraints of the tool are described in that document. Exception detection introduces additional runtime overhead and should be disabled after troubleshooting is complete.

## AI Core Error

Kernel dispatch is an asynchronous operation. During debugging, synchronize the stream after startup so that the device-side exception is exposed at the current call point, and retain the complete error report and runtime log:

```python
kernel[None, block_dim](*args)
torch.npu.synchronize()
```

After an AI Core error such as out-of-bounds read/write or deadlock timeout is triggered on the device, the site can be restored through the exception dump and offline reproduction tool, and the error PC can be located to the kernel source code line. Before executing the test case, set a writable working directory:

```bash
export ASCEND_WORK_PATH=./wk
```

Before collection, ensure that `NPU_COLLECT_PATH` is not set. If it is already set, run `unset NPU_COLLECT_PATH` to cancel it; otherwise, the data files required for offline reproduction cannot be generated. It is recommended to run the problematic test case in a separate subprocess to ensure that the exception data is generated completely.

After the exception occurs, the related files are saved in the following directory:

```text
${ASCEND_WORK_PATH}/extra-info/data-dump/<device_id>/
```

The main contents are as follows:

| Artifact | Purpose |
| --- | --- |
| dump data file | Saves the Shape, data type, and raw data of the input, output, and workspace tensors. |
| `<kernel>_launch_args.json` | Saves the kernel name, `block_dim`, and the complete pointer and scalar startup parameters. |
| `<kernel>_call_kernel.so` | The kernel executable with debugging information, used for offline reproduction and source code line location. |
| `call_kernel_<digest>.so` | A copy of the original JIT artifact, used for comparison and high-fidelity reproduction. |
| `kernel.cpp`, `call_kernel.cpp`, and related header files | Source code copies corresponding to the exceptional kernel. |

Use the following command to parse the dump and reproduce the exception:

```bash
python tools/scripts/debug_aicore_error_pro_repro.py \
    -p <dump_dir> \
    [-d <device_id>] \
    [-out <output_dir>] \
    [-t <seconds>]
```

Here, `-p` points to the `extra-info/data-dump/<device_id>` directory; `-d` is used to override the device ID parsed from the directory name; `-out` specifies the report output directory; and `-t` sets the timeout for a single reproduction, with a default value of 600 seconds.

The tool restores the tensor data and kernel startup parameters, generates and executes a single-operator reproduction script, and then extracts the error PC from the plog of this run. The main outputs include:

- `test_single_op.py`: A single-operator reproduction script that can be executed independently.
- `reproduction_report.txt`: The reproduction result, the failing core, error PC, symbol, source code line, inline call chain, and source code context.
- `reproduction_report--singlecommit.txt`: The singlecommit diagnosis result for timeout-type faults. It is generated only for timeout-type faults.

For timeout-type faults, the tool automatically reruns in singlecommit mode. If execution succeeds in singlecommit mode, the issue is related to inter-core concurrency or synchronization timing. If it still fails, continue troubleshooting based on the stuck core and source code location in the report.

If the report indicates `Error PC not found in plog`, check whether CANN generated the symbol locator log and the log directory configuration. If the report indicates that the source code line cannot be resolved, check whether `ASCEND_HOME_PATH` and the BiSheng toolchain are available. When an old dump lacks `<kernel>_launch_args.json`, the tool falls back `block_dim` to `1`, and issues that depend on multi-core concurrency may not be reproduced at the original site.

If memory access, synchronization and mutual exclusion pairing, or phase usage issues are suspected based on the exception location, try enabling the [exception detection tool](sanitizer.md) to assist in troubleshooting. If the tool detects no issue, continue checking synchronization, address calculation, and the kernel source code in combination with the exception report.
