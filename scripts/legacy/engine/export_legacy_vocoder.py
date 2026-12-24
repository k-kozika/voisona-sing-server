"""Convert both legacy Beta TFLite vocoders and compare actual RunNV output.

The converter supplies tensorflow-cpu, tf2onnx, onnx and onnxruntime.
Wine and winegcc are used only to collect reference fixtures, never at inference.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from export_legacy_ffnn import (
    compare,
    fnv1a,
    options,
    portable,
    read_json,
    sha256,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT
PROBE = Path(__file__).with_name("probe_legacy_vocoder.c")
TFLITE_HASHES = {
    30: "a366e0f69c3d7836946ffc8269d2138ac32887bf9640eb93c1228a9a5bf541aa",
    31: "00b7ab41eacfbd8159b37ff4b4f3abfd4d80cef3ec967a0389abc0f36af13a67",
}
NV_ATOL = 2e-4
NV_RTOL = 2e-5


def compare_vocoder(actual: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    """Measure waveform differences, retaining the stricter feature check too.

    Native TFLite and ONNX CPU kernels accumulate long convolution/gating chains
    differently. Keep a separate explicit waveform tolerance; never change the
    FFNN/CNN feature tolerance or conceal a failure of that stricter threshold.
    """
    result = compare(actual, expected)
    result["allclose_1e-4_2e-5"] = result["strict_passed"]
    result["atol"], result["rtol"] = NV_ATOL, NV_RTOL
    result["strict_passed"] = bool(
        result["finite"] and np.allclose(actual, expected, atol=NV_ATOL, rtol=NV_RTOL)
    )
    return result


def export(index: int, directory: Path, executable: Path) -> dict[str, Any]:
    """Bind converted models to original DLL/TFLite bytes and native fixtures."""
    import tensorflow as tf

    row = read_json(ROOT / "engine/legacy-dll-inventory-evidence.json")["rows"][
        index - 1
    ]
    dll = ROOT / row["path"]
    if sha256(dll) != row["sha256"]:
        raise ValueError("DLL hash changed")
    tflite = (
        SERVER
        / "output/recovered-legacy"
        / dll.parent.parent.name
        / dll.parent.name
        / "vocoder.tflite"
    )
    tflite.parent.mkdir(parents=True, exist_ok=True)
    with dll.open("rb") as stream:
        stream.seek({30: 0xE946400, 31: 0xF1D7800}[index])
        tflite.write_bytes(stream.read(355612))
    if sha256(tflite) != TFLITE_HASHES[index]:
        raise ValueError("original extracted TFLite hash changed")
    # Also prove the exact extracted bytes occur in the identified original DLL.
    import mmap

    with (
        dll.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as pe,
    ):
        if pe.find(tflite.read_bytes()) < 0:
            raise ValueError("TFLite bytes not found in paired DLL")
    directory.mkdir(parents=True, exist_ok=True)
    native_dir = directory / "vocoder-native"
    native_dir.mkdir(exist_ok=True)
    command = [str(executable), "Z:" + str(dll).replace("/", "\\"), str(native_dir)]
    execution = subprocess.run(
        command,
        capture_output=True,
        check=True,
        env={**os.environ, "WINEDEBUG": "-all"},
    )
    (native_dir / "probe.stdout.json").write_bytes(execution.stdout)
    (native_dir / "probe.stderr").write_bytes(execution.stderr)
    native = json.loads(execution.stdout)
    if (
        native["segment_length"] != 226
        or native["frame_period"] != 240
        or len(native["cases"]) != 4
    ):
        raise ValueError("native vocoder contract mismatch")
    onnx_path, raw_path, ort_path = (
        directory / "vocoder.onnx",
        directory / "vocoder-tf2onnx.onnx",
        directory / "vocoder.ort",
    )
    conversion = subprocess.run(
        [
            sys.executable,
            "-m",
            "tf2onnx.convert",
            "--tflite",
            str(tflite),
            "--opset",
            "18",
            "--output",
            str(raw_path),
        ],
        capture_output=True,
        check=True,
        env={
            **os.environ,
            "TF_NUM_INTRAOP_THREADS": "2",
            "TF_NUM_INTEROP_THREADS": "1",
        },
    )
    (directory / "vocoder-convert.log").write_bytes(
        conversion.stdout + conversion.stderr
    )
    model = onnx.load(raw_path)
    contracts = {
        "sample_nv_feats": [1, 54240, 1],
        "frame_nv_feats": [1, 226, 40],
        "Identity": [1, 48000, 1],
    }
    for tensor in [*model.graph.input, *model.graph.output]:
        dimensions = tensor.type.tensor_type.shape.dim
        if len(dimensions) != 3:
            raise ValueError("unexpected TFLite conversion rank")
        for dimension, expected in zip(dimensions, contracts[tensor.name], strict=True):
            if dimension.HasField("dim_value") and dimension.dim_value != expected:
                raise ValueError("TFLite converted dimensions differ")
            dimension.dim_value = expected
    if any(n.domain not in ("", "ai.onnx") for n in model.graph.node):
        raise ValueError("converted vocoder has custom operators")
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    interpreter = tf.lite.Interpreter(model_path=str(tflite), num_threads=2)
    interpreter.allocate_tensors()
    details = {d["name"]: d for d in interpreter.get_input_details()}
    cases = []
    for case in native["cases"]:
        if (
            not all(case[k] for k in ("ok", "guards", "input_unchanged"))
            or case["finite"] != 48000
        ):
            raise ValueError("native vocoder failed guards/finiteness")
        inputs = []
        arrays = {}
        for role, name in (
            ("samples", "sample_nv_feats"),
            ("frames", "frame_nv_feats"),
        ):
            path = native_dir / f"case{case['case']}-{role}.f32"
            array = np.fromfile(path, dtype="<f4").reshape(contracts[name])
            arrays[name] = array
            interpreter.set_tensor(details[name]["index"], array)
            inputs.append(
                {
                    "name": name,
                    "file": portable(path),
                    "sha256": sha256(path),
                    "shape": contracts[name],
                }
            )
        path = native_dir / f"case{case['case']}-output.f32"
        payload = path.read_bytes()
        if fnv1a(payload) != case["output_fnv1a"]:
            raise ValueError("native output FNV mismatch")
        expected = np.frombuffer(payload, dtype="<f4")
        interpreter.invoke()
        actual = interpreter.get_tensor(
            interpreter.get_output_details()[0]["index"]
        ).reshape(-1)
        result = compare_vocoder(actual, expected)
        if not result["strict_passed"]:
            raise ValueError(f"TFLite and RunNV differ: {result}")
        cases.append(
            {
                "case": case["case"],
                "inputs": inputs,
                "output_file": portable(path),
                "output_sha256": sha256(path),
                "native_fnv1a": case["output_fnv1a"],
                "native_guards": True,
                "tflite_vs_native": result,
            }
        )
    checks = []
    for kind, optimized in (
        ("onnx", False),
        ("ort", False),
        ("onnx", True),
        ("ort", True),
    ):
        settings = options(2, optimized)
        if kind == "onnx" and not optimized:
            settings.optimized_model_filepath = str(ort_path)
            settings.add_session_config_entry("session.save_model_format", "ORT")
        session = ort.InferenceSession(
            str(onnx_path if kind == "onnx" else ort_path),
            sess_options=settings,
            providers=["CPUExecutionProvider"],
        )
        for case in cases:
            arrays = {
                i["name"]: np.fromfile(ROOT / i["file"], dtype="<f4").reshape(
                    i["shape"]
                )
                for i in case["inputs"]
            }
            expected = np.fromfile(ROOT / case["output_file"], dtype="<f4")
            actual = session.run(None, arrays)[0].reshape(-1)
            result = compare_vocoder(actual, expected)
            if not result["strict_passed"]:
                raise ValueError(
                    f"converted vocoder differs from RunNV: {case['case']}: {kind}: {result}"
                )
            checks.append(
                {"case": case["case"], "format": kind, "optimized": optimized, **result}
            )
    receipt = {
        "inventory_index": index,
        "dll": row["path"],
        "dll_sha256": row["sha256"],
        "tflite": portable(tflite),
        "tflite_sha256": sha256(tflite),
        "onnx": portable(onnx_path),
        "onnx_sha256": sha256(onnx_path),
        "ort": portable(ort_path),
        "ort_sha256": sha256(ort_path),
        "native_validated": True,
        "comparison": {"atol": NV_ATOL, "rtol": NV_RTOL, "finite_required": True},
        "cases": cases,
        "checks": checks,
        "native_probe_sha256": sha256(PROBE),
        "native_probe_binary_sha256": sha256(Path(str(executable) + ".so")),
        "native_manifest_sha256": sha256(native_dir / "probe.stdout.json"),
        "exporter_sha256": sha256(Path(__file__)),
        "versions": {
            name: version(name)
            for name in ("tf2onnx", "tensorflow-cpu", "onnx", "onnxruntime", "numpy")
        },
    }
    write_json(directory / "vocoder-validation.json", receipt)
    return receipt


def main() -> None:
    """Build the native fixture probe and export both original Beta vocoders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indices", type=int, choices=(30, 31), nargs="+", default=[30, 31]
    )
    parser.add_argument(
        "--output", type=Path, default=SERVER / "output/repacked-legacy"
    )
    args = parser.parse_args()
    executable = ROOT / "nv.exe"
    subprocess.run(
        ["winegcc", "-m64", "-O2", str(PROBE), "-o", str(executable), "-lm"], check=True
    )
    for index in args.indices:
        receipt = export(index, args.output / f"{index:02d}", executable)
        print(
            f"{index}: vocoder ONNX/ORT native validated; {len(receipt['checks'])} checks",
            flush=True,
        )


if __name__ == "__main__":
    main()
