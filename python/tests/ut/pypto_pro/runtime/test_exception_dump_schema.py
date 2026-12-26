"""Exception dump schema: tensor DT_* codes, scalar JSON values and replay metadata."""

import ctypes
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

_REPRO_SCRIPTS = Path(__file__).resolve().parents[5] / "tools" / "scripts"
sys.path.insert(0, str(_REPRO_SCRIPTS))

import debug_aicore_error_pro_repro as repro  # noqa: E402
from pypto_pro.ir import DataType  # noqa: E402
from pypto_pro.language.typing.direction import TensorDirection  # noqa: E402
from pypto_pro.runtime import exception_dump as dump  # noqa: E402
from pypto_pro.runtime.jit import CompiledKernel, ParamKind, ParamSpec, _build_launch_entry  # noqa: E402
from test_common import make_launch_param  # noqa: E402


def _report_npu_tensors(monkeypatch):
    """UT has no NPU: route tensors through the attribute path and report NPU 0 for every device."""
    monkeypatch.setattr(torch.Tensor, "__dlpack_c_exchange_api__", None, raising=False)
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _tensor: SimpleNamespace(type="npu", index=0)))


def test_simd_dump_uses_ir_name_and_dynamic_slots(monkeypatch, tmp_path, simd_library):
    lib = ctypes.CDLL(None)  # pypto._loader loads libtile_fwk_interface with RTLD_GLOBAL.
    callback = getattr(lib, "pro_test_exception_dump_callback_with_runtime_info", None)
    if callback is None:
        pytest.skip("Requires the ENABLE_TESTS dump callback")
    monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path))
    _report_npu_tensors(monkeypatch)
    specs = [
        ParamSpec("x", ParamKind.TENSOR, DataType.FP32, ["M", 128]),
        ParamSpec("scale", ParamKind.SCALAR, DataType.FP32, None),
        ParamSpec("delta", ParamKind.SCALAR, DataType.INT8, None),
        ParamSpec("limit", ParamKind.SCALAR, DataType.UINT64, None),
        ParamSpec("flag", ParamKind.SCALAR, DataType.BOOL, None),
        ParamSpec("out", ParamKind.TENSOR, DataType.FP32, ["M", "N"], TensorDirection.OUTPUT),
    ]
    # x contributes one dynamic axis and out two; each axis owns one packet tail slot.
    packet = (ctypes.c_uint64 * (len(specs) + 3))()

    @ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
    def record(blocks, stream, words):
        packet[:] = words[:len(packet)]
        return 7

    name = "dynamic_dump_slots"
    params = make_launch_param(specs, name=name)
    compiled = CompiledKernel(simd_library(record), params, build_dir=str(tmp_path))
    compiled.debug_cmd = dump._build_debug_compile_cmd(compiled)
    entry = _build_launch_entry(compiled)
    x, out = torch.empty(3, 128), torch.empty(3, 5)
    max_uint64 = (1 << 64) - 1
    stream = SimpleNamespace(device=torch.device("cpu:0"), _as_parameter_=None)
    assert entry((x, 2.0, -2, max_uint64, True, out), 0, stream) == 7
    assert list(packet) == [x.data_ptr(), 0x40000000, max_uint64 - 1, max_uint64, 1, out.data_ptr(), 3, 3, 5]
    # The asynchronous callback must retain its launch parameters after the entry is gone.
    del entry, compiled, params
    assert callback(name.encode(), packet, ctypes.sizeof(packet), None, 0, 0,
                    None, None, None, None, 0, None, None, 1, None) == 0
    path = tmp_path / "extra-info/data-dump/0" / f"{name}_launch_args.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(meta) == ["abi", "block_dim", "kernel_name"] and meta["block_dim"] == 7
    src, scale, delta, limit, flag, dst = meta["abi"]
    assert (src["shape"], src["size"], src["direction"]) == ([3, 128], 1536, "input")
    assert src["dynamic_slots"] == [6, -1]
    assert (scale["value"], delta["value"], limit["value"]) == (2.0, -2, max_uint64)
    assert flag["value"] is True
    assert (dst["shape"], dst["size"], dst["direction"]) == ([3, 5], 60, "output")
    assert dst["dynamic_slots"] == [6, 7]


@pytest.mark.parametrize("dtype,shape", [
    (DataType.FP16, [1] * 9), (DataType.UINT4, [16]),
])
def test_invalid_dump_metadata_does_not_block_launch(monkeypatch, tmp_path, simd_library, dtype, shape):
    _report_npu_tensors(monkeypatch)
    specs = [ParamSpec("workspace", ParamKind.PTR, DataType.UINT8, None),
             ParamSpec("x", ParamKind.TENSOR, dtype, shape)]
    ptr = torch.empty(8, dtype=torch.uint8)
    reads = []
    monkeypatch.setattr(torch.Tensor, "nbytes", property(lambda t: reads.append(t) or 8))

    @ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
    def record(blocks, stream, words):
        return blocks

    params = make_launch_param(specs, name="invalid_dump")
    compiled = CompiledKernel(simd_library(record), params,
                              kernel_name="invalid_dump", build_dir=str(tmp_path))
    compiled.debug_cmd = dump._build_debug_compile_cmd(compiled)
    entry = _build_launch_entry(compiled)
    stream = SimpleNamespace(device=torch.device("cpu:0"), _as_parameter_=None)
    for blocks in (1, 2):
        assert entry((ptr, None), blocks, stream) == blocks
    assert not reads  # Discard the entire schema, including any earlier Ptr size indices.


def test_debug_command_carries_directory_placeholder(monkeypatch, tmp_path):
    compiled = CompiledKernel(lib_path="", kernel_name="k", launch_param=make_launch_param(),
                              build_dir=str(tmp_path), target=MagicMock())
    (tmp_path / "call_kernel.cpp").write_text("int x;")
    monkeypatch.setenv("ASCEND_HOME_PATH", "/opt/ascend")
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", "/opt/ascend")
    import shutil
    jit_mod = importlib.import_module("pypto_pro.runtime.jit")
    cfg_mod = importlib.import_module("pypto_pro.runtime.compile_config")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bisheng")
    monkeypatch.setattr(jit_mod, "get_current_arch", lambda: "3510")
    cfg = MagicMock()
    cfg.build_bisheng_flags.return_value = []
    cfg.build_llvm_args.return_value = []
    cfg.runtime_link_args.return_value = []
    monkeypatch.setattr(cfg_mod, "get_jit_compile_config", lambda: cfg)
    cmd = dump._build_debug_compile_cmd(compiled)
    assert "__PYPTO_DUMP_DIR__" in cmd
    assert "TILE_FWK_DEVICE_ID" not in cmd


# ---- offline replay tool -------------------------------------------------

def _write_dump(path, header_tensors):
    header = "".join(header_tensors).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))
    return path


def test_tool_prefers_sidecar_dtype_over_mislabelled_header(tmp_path):
    """Old dumps labelled fp16 as DT_FLOAT; the sidecar name is authoritative."""
    dump_file = _write_dump(tmp_path / "k.1.0.0.2026", [
        "type=input; index=0; shape=[8]; format=NCHW; dtype=DT_FLOAT; address=0x1000; size=16 bytes\n"])
    meta = {"abi": [{"name": "a_0", "kind": "ptr", "dtype": "fp16", "addr": 0x1000, "size": 16, "shape": [8]}]}
    _, tensors = repro._parse_dump_file(str(dump_file), meta)
    assert tensors[0].dtype_str == "float16"


def test_tool_restores_output_direction_from_sidecar(tmp_path):
    dump_file = _write_dump(tmp_path / "k.1.0.0.2026", [
        "type=input; index=0; shape=[8]; format=NCHW; dtype=DT_FLOAT16; address=0x1000; size=16 bytes\n"])
    meta = {"abi": [{"name": "out_0", "kind": "ptr", "dtype": "fp16", "addr": 0x1000, "size": 16, "shape": [8],
                     "direction": "output"}]}
    _, tensors = repro._parse_dump_file(str(dump_file), meta)
    assert tensors[0].io_type == "output"


def test_tool_sidecar_dtype_is_not_overridden_by_size_heuristic(tmp_path):
    """int32 is 4 bytes; the old heuristic would have rewritten it as float32."""
    dump_file = _write_dump(tmp_path / "k.1.0.0.2026", [
        "type=input; index=0; shape=[4]; format=NCHW; dtype=DT_INT8; address=0x1000; size=16 bytes\n"])
    meta = {"abi": [{"name": "a_0", "kind": "ptr", "dtype": "int32", "addr": 0x1000, "size": 16, "shape": [4]}]}
    _, tensors = repro._parse_dump_file(str(dump_file), meta)
    assert tensors[0].dtype_str == "int32"


def test_tool_header_name_used_when_sidecar_has_no_dtype(tmp_path):
    dump_file = _write_dump(tmp_path / "k.1.0.0.2026", [
        "type=input; index=0; shape=[4]; format=NCHW; dtype=DT_INT32; address=0x1000; size=16 bytes\n"])
    _, tensors = repro._parse_dump_file(str(dump_file), {"abi": []})
    assert tensors[0].dtype_str == "int32"


def test_tool_dyn_args_follow_sidecar_dynamic_slots():
    meta = {"abi": [{"name": "a_0", "kind": "ptr", "dtype": "fp16", "addr": 0x1000, "size": 32, "shape": [2, 8],
                     "dynamic_slots": [2, 3]},
                    {"name": "b_0", "kind": "ptr", "dtype": "fp16", "addr": 0x2000, "size": 4, "shape": [2],
                     "dynamic_slots": [-1]}]}
    arg_names = ["a_0", "b_0", "__pypto_dyn_a_0", "__pypto_dyn_a_1"]
    arg_ctypes = ["ctypes.c_void_p"] * 2 + ["ctypes.c_int64"] * 2
    tensors = [repro.TensorInfo(0x1000, 32, "float16", (2, 8), "input", 0),
               repro.TensorInfo(0x2000, 4, "float16", (2,), "input", 1)]
    launch, dynamic = repro._bind_launch_arguments(arg_names, arg_ctypes, tensors, meta)
    assert dynamic == ["2", "8"]
    assert launch == ["ctypes.c_void_p(t_input_0.data_ptr())", "ctypes.c_void_p(t_input_1.data_ptr())"]


def test_tool_rejects_inconsistent_dynamic_slots():
    meta = {"abi": [{"name": "a_0", "kind": "ptr", "dtype": "fp16", "addr": 0x1000, "size": 32, "shape": [2, 8],
                     "dynamic_slots": [2]}]}
    arg_names = ["a_0", "__pypto_dyn_a_0", "__pypto_dyn_a_1"]
    arg_ctypes = ["ctypes.c_void_p", "ctypes.c_int64", "ctypes.c_int64"]
    tensors = [repro.TensorInfo(0x1000, 32, "float16", (2, 8), "input", 0)]
    with pytest.raises(ValueError, match="dynamic_slots do not match"):
        repro._bind_launch_arguments(arg_names, arg_ctypes, tensors, meta)
