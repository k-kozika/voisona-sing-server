"""Export the 32 recovered legacy FFNNs and validate saved ONNX/ORT artifacts.

Uses the existing, hash-bound recovery evidence and native four-case corpus.
Requires numpy, capstone, onnx and onnxruntime. No DLL execution is needed here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "engine"
RECOVERY = DOCS / "legacy-dll-all-ffnn.py"
EVIDENCE = DOCS / "legacy-dll-all-ffnn-evidence.json"
INVENTORY = DOCS / "legacy-dll-inventory-evidence.json"
PROBE = DOCS / "legacy-dll-all-ffnn-probe.c"
DEFAULT_OUTPUT = ROOT / "output/legacy-dll-ffnn-export"
INPUT_NAME = "ffnn_in"
OUTPUT_NAME = "ffnn_out"
ATOL = 1e-4
RTOL = 2e-5
LOGGER = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    """Hash a file without copying its complete contents into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    """Read one UTF-8 JSON artifact."""
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    """Publish a complete report atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def portable(path: Path) -> str:
    """Use workspace-relative artifact paths when possible."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def load_recovery() -> ModuleType:
    """Load the unchanged discovery and NumPy reference implementation."""
    spec = importlib.util.spec_from_file_location("legacy_ffnn_recovery", RECOVERY)
    if spec is None or spec.loader is None:
        raise RuntimeError("FFNN recovery module unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Builder:
    """Build standard ONNX operators and record every PE-backed initializer."""

    def __init__(self, recovery: ModuleType, row: dict[str, Any]) -> None:
        self.recovery = recovery
        self.row = row
        self.nodes: list[onnx.NodeProto] = []
        self.constants: list[onnx.TensorProto] = []
        self.parameters: list[dict[str, Any]] = []
        self.counter = 0

    def constant(self, name: str, value: Any, dtype: str = "<f4") -> str:
        """Embed a scalar or tensor, preserving its exact dtype and payload."""
        array = np.asarray(value, dtype=dtype)
        self.constants.append(numpy_helper.from_array(array, name))
        return name

    def parameter(self, name: str, va: str, shape: tuple[int, ...]) -> str:
        """Read a hash-identified DLL's file-backed float32 parameter."""
        array = self.recovery.floats(
            self.row, int(va, 16), int(np.prod(shape))
        ).reshape(shape)
        self.constant(name, array)
        self.parameters.append(
            {
                "name": name,
                "va": va,
                "shape": list(shape),
                "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            }
        )
        return name

    def op(
        self, kind: str, inputs: list[str], output: str | None = None, **attrs: Any
    ) -> str:
        """Append a pure standard-domain operator."""
        self.counter += 1
        output = output or f"prefix_{self.counter}"
        self.nodes.append(helper.make_node(kind, inputs, [output], **attrs))
        return output

    def channels(self, source: str, begin: int, end: int) -> str:
        """Select a contiguous channel range while retaining rank three."""
        name = f"slice_{self.counter + 1}"
        args = [
            self.constant(name + suffix, value, "<i8")
            for suffix, value in (
                ("_start", [begin]),
                ("_end", [end]),
                ("_axis", [2]),
                ("_step", [1]),
            )
        ]
        return self.op("Slice", [source, *args])

    def clip(self, source: str, low: str, high: str) -> str:
        """Preserve the source prefix's min-then-max ordering."""
        return self.op("Max", [low, self.op("Min", [high, source])])

    def model(
        self, output: str, input_width: int, output_width: int
    ) -> onnx.ModelProto:
        """Create a self-contained static [1,50,channels] FFNN model."""
        graph = helper.make_graph(
            self.nodes,
            "recovered_legacy_ffnn",
            [
                helper.make_tensor_value_info(
                    INPUT_NAME, TensorProto.FLOAT, [1, 50, input_width]
                )
            ],
            [
                helper.make_tensor_value_info(
                    output, TensorProto.FLOAT, [1, 50, output_width]
                )
            ],
            initializer=self.constants,
        )
        return helper.make_model(
            graph,
            producer_name="voisona-legacy-ffnn-export",
            opset_imports=[helper.make_opsetid("", 13)],
            ir_version=8,
        )


def build_model(
    recovery: ModuleType,
    row: dict[str, Any],
    graph: dict[str, Any],
) -> tuple[onnx.ModelProto, onnx.ModelProto | None, list[dict[str, Any]]]:
    """Export Dense layers plus the reviewed ordinary/Beta prefix semantics."""
    builder = Builder(recovery, row)
    width = graph["layers"][0]["input"]
    previous = INPUT_NAME
    prefix_model = None
    mode = graph["preprocess"]
    if mode not in ("identity", "beta20", "beta21"):
        raise ValueError(f"unsupported prefix: {mode}")
    if mode != "identity":
        delta = 2 if mode == "beta21" else 0
        upper = builder.parameter(
            "prefix_upper", graph["clip_upper_va"], (width - delta,)
        )
        lower = builder.parameter(
            "prefix_lower", graph["clip_lower_va"], (width - delta,)
        )
        scalars = {
            scalar["register"]: builder.parameter(
                "prefix_scalar_" + scalar["register"],
                scalar["va"],
                (),
            )
            for scalar in graph["prefix_scalars"]
        }
        zero = builder.constant("prefix_zero", np.float32(0))
        one = scalars["xmm0"]
        low, high = scalars["xmm2"], scalars["xmm1"]
        body = builder.channels(INPUT_NAME, delta, width) if delta else INPUT_NAME
        body = builder.clip(body, lower, upper)
        if delta:
            body = builder.op(
                "Concat", [builder.channels(INPUT_NAME, 0, delta), body], axis=2
            )

        def clipped(index: int, lo: str, hi: str) -> str:
            return builder.clip(builder.channels(INPUT_NAME, index, index + 1), lo, hi)

        def inverted(index: int, lo: str, hi: str) -> str:
            return builder.op("Sub", [one, clipped(index, lo, hi)])

        overrides = {}
        if mode == "beta20":
            for target, lo, hi, gate, gate_lo, gate_hi in (
                (654, low, high, 653, zero, one),
                (671, zero, one, 670, low, high),
                (743, zero, one, 742, zero, one),
            ):
                base, factor = clipped(target, lo, hi), inverted(gate, gate_lo, gate_hi)
                # Original float32 order: (base * factor) * factor, not base * (factor * factor).
                overrides[target] = builder.op(
                    "Mul", [builder.op("Mul", [base, factor]), factor]
                )
        else:
            for target, lo, hi, gate in (
                (671, low, high, 670),
                (687, low, high, 686),
                (754, zero, scalars["xmm3"], 753),
                (756, zero, scalars["xmm4"], 755),
                (758, low, high, 757),
            ):
                overrides[target] = builder.op(
                    "Mul", [clipped(target, lo, hi), inverted(gate, zero, one)]
                )
            for target in (755, 757):
                overrides[target] = clipped(target, zero, one)
        chunks, begin = [], 0
        for index, value in sorted(overrides.items()):
            if begin < index:
                chunks.append(builder.channels(body, begin, index))
            chunks.append(value)
            begin = index + 1
        if begin < width:
            chunks.append(builder.channels(body, begin, width))
        previous = builder.op("Concat", chunks, "ffnn_preprocessed", axis=2)
        prefix_model = builder.model(previous, width, width)
        onnx.checker.check_model(prefix_model, full_check=True)

    for index, layer in enumerate(graph["layers"]):
        if (
            layer["batch"] != 50
            or layer["transpose_a"]
            or layer["transpose_b"]
            or layer["activation"] != "Relu"
        ):
            raise ValueError("unsupported Dense ABI/activation")
        weight = builder.parameter(
            f"dense{index}_weight",
            layer["weight_va"],
            (layer["input"], layer["output"]),
        )
        bias = builder.parameter(
            f"dense{index}_bias", layer["bias_va"], (layer["output"],)
        )
        value = builder.op("Add", [builder.op("MatMul", [previous, weight]), bias])
        output = (
            OUTPUT_NAME if index + 1 == len(graph["layers"]) else f"dense{index}_out"
        )
        previous = builder.op("Relu", [value], output)
    model = builder.model(OUTPUT_NAME, width, graph["layers"][-1]["output"])
    helper.set_model_props(
        model,
        {
            "source_dll_sha256": row["sha256"],
            "source_dll": row["path"],
            "source_function_va": graph["compiled_function_va"],
            "prefix_semantics": mode,
            "scope": "FFNN only; no replacement voice/model",
        },
    )
    onnx.checker.check_model(model, full_check=True)
    return model, prefix_model, builder.parameters


def input_case(case: int, width: int) -> np.ndarray:
    """Regenerate the original C probe's four inputs, including uint32 wrapping."""
    count = 50 * width
    if case < 2:
        data = np.full(count, (0.0, 0.25)[case], dtype="<f4")
    elif case == 2:
        data = np.empty(count, dtype="<f4")
        state = 0x12345678
        for index in range(count):
            state = (state ^ (state << 13)) & 0xFFFFFFFF
            state = (state ^ (state >> 17)) & 0xFFFFFFFF
            state = (state ^ (state << 5)) & 0xFFFFFFFF
            data[index] = (state & 65535) / 16384.0 - 2.0
    else:
        data = np.where(np.arange(count) % 2, 100.0, -100.0).astype("<f4")
    return data.reshape(1, 50, width)


def fnv1a(payload: bytes) -> str:
    """Match the original native probe's saved-output identity."""
    value = 14695981039346656037
    for byte in payload:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def native_cases(
    graph: dict[str, Any],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Verify native guards/counts, output FNV identities and regenerated inputs."""
    directory = ROOT / graph["oracle_directory"]
    native = read_json(directory / "oracle.json")
    module = native["modules"][0]
    width = graph["layers"][0]["input"]
    output_width = graph["layers"][-1]["output"]
    if not (
        native["initialize"] == 1
        and module["role"] == "RunFFNN"
        and module["inputs"] == 50 * width
        and module["outputs"] == 50 * output_width
        and len(module["cases"]) == 4
        and {c["case"] for c in module["cases"]} == {0, 1, 2, 3}
    ):
        raise ValueError("native oracle identity/shape mismatch")
    cases, records = [], []
    for case in sorted(module["cases"], key=lambda c: c["case"]):
        index = case["case"]
        if not (
            case["ok"]
            and case["guards"]
            and case["finite"] == case["count"] == module["outputs"]
        ):
            raise ValueError("native API did not pass guards/finiteness")
        inputs = input_case(index, width)
        input_path = directory / f"input-{index}.f32"
        if index >= 2 and input_path.read_bytes() != inputs.tobytes():
            raise ValueError(
                f"native input case {index} differs from C probe generator"
            )
        output_path = directory / f"RunFFNN-{index}.f32"
        payload = output_path.read_bytes()
        if len(payload) != 50 * output_width * 4 or fnv1a(payload) != case["fnv1a"]:
            raise ValueError(f"native output case {index} changed")
        expected = np.frombuffer(payload, dtype="<f4").reshape(1, 50, output_width)
        if not np.isfinite(expected).all():
            raise ValueError("non-finite native output")
        cases.append((inputs, expected))
        records.append(
            {
                "case": index,
                "input_sha256": hashlib.sha256(inputs.tobytes()).hexdigest(),
                "output_file": portable(output_path),
                "output_sha256": sha256(output_path),
                "native_fnv1a": case["fnv1a"],
                "guards": True,
            }
        )
    return cases, {
        "directory": portable(directory),
        "manifest_sha256": sha256(directory / "oracle.json"),
        "cases": records,
    }


def options(threads: int, optimize: bool = False) -> ort.SessionOptions:
    """Match CPU inference with explicit optimization and thread settings."""
    result = ort.SessionOptions()
    result.intra_op_num_threads = threads
    result.inter_op_num_threads = 1
    result.log_severity_level = 3
    result.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if optimize
        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    return result


def compare(actual: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    """Apply the existing mixed FFNN tolerance without accepting NaN/Inf."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("output shape/dtype mismatch")
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "outputs": int(actual.size),
        "finite": bool(np.isfinite(actual).all()),
        "max_abs_error": float(np.abs(delta).max()),
        "rms_error": float(np.sqrt(np.mean(delta * delta))),
        "strict_passed": bool(
            np.isfinite(actual).all()
            and np.allclose(actual, expected, atol=ATOL, rtol=RTOL)
        ),
    }


def export_one(
    index: int,
    row: dict[str, Any],
    graph: dict[str, Any],
    recovery: ModuleType,
    output: Path,
    threads: int,
) -> dict[str, Any]:
    """Discover again, export, reload both formats and compare every native case."""
    source = ROOT / row["path"]
    if sha256(source) != row["sha256"] or graph["dll_sha256"] != row["sha256"]:
        raise ValueError("DLL changed or recovery belongs to another DLL")
    fresh = recovery.recover(row)
    for key in (
        "layers",
        "preprocess",
        "clip_upper_va",
        "clip_lower_va",
        "prefix_scalars",
        "compiled_function_va",
        "code_template_sha256",
    ):
        if fresh[key] != graph[key]:
            raise ValueError(f"fresh recovery differs: {key}")
    cases, native = native_cases(graph)
    directory = output / f"{index:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    model, prefix, parameters = build_model(recovery, row, graph)
    onnx_path, ort_path = directory / "FFNN.onnx", directory / "FFNN.ort"
    onnx.save_model(model, onnx_path)
    stored = onnx.load(onnx_path, load_external_data=False)
    onnx.checker.check_model(stored, full_check=True)
    if (
        [i.name for i in stored.graph.input] != [INPUT_NAME]
        or [o.name for o in stored.graph.output] != [OUTPUT_NAME]
        or any(
            i.external_data or i.data_location == TensorProto.EXTERNAL
            for i in stored.graph.initializer
        )
        or any(node.domain not in ("", "ai.onnx") for node in stored.graph.node)
    ):
        raise ValueError("model is not self-contained standard ONNX")
    constants = {item.name: item for item in stored.graph.initializer}
    for parameter in parameters:
        actual = numpy_helper.to_array(constants[parameter["name"]])
        raw = recovery.floats(
            row, int(parameter["va"], 16), int(np.prod(parameter["shape"]))
        )
        expected = raw.reshape(parameter["shape"])
        if actual.shape != expected.shape or not np.array_equal(
            actual.view("<u4"), expected.view("<u4")
        ):
            raise ValueError(f"serialized PE parameter differs: {parameter['name']}")

    prefix_checks = []
    if prefix is not None:
        session = ort.InferenceSession(
            prefix.SerializeToString(),
            sess_options=options(threads),
            providers=["CPUExecutionProvider"],
        )
        for case, (inputs, _) in enumerate(cases):
            expected = recovery.preprocess(inputs.reshape(50, -1), row, graph).reshape(
                inputs.shape
            )
            actual = session.run(None, {INPUT_NAME: inputs})[0]
            equal = bool(np.array_equal(actual.view("<u4"), expected.view("<u4")))
            if not equal:
                raise ValueError(
                    f"Beta prefix differs from recovered semantics in case {case}"
                )
            prefix_checks.append(
                {"case": case, "bitwise_equal_to_recovered_prefix": equal}
            )
        del session

    checks = []
    for kind, optimize in (
        ("onnx", False),
        ("ort", False),
        ("onnx", True),
        ("ort", True),
    ):
        settings = options(threads, optimize)
        if kind == "onnx" and not optimize:
            settings.optimized_model_filepath = str(ort_path)
            settings.add_session_config_entry("session.save_model_format", "ORT")
        path = onnx_path if kind == "onnx" else ort_path
        session = ort.InferenceSession(
            str(path), sess_options=settings, providers=["CPUExecutionProvider"]
        )
        for case, (inputs, expected) in enumerate(cases):
            actual = session.run(None, {INPUT_NAME: inputs})[0]
            check = {
                "case": case,
                "format": kind,
                "optimization": "all" if optimize else "disabled",
                **compare(actual, expected),
            }
            checks.append(check)
            if not check["strict_passed"]:
                raise ValueError(f"native comparison failed: {check}")
        del session
    blob = ort_path.read_bytes()
    if blob[4:8] != b"ORTM":
        raise ValueError("ORT serialization identifier missing")
    from onnxruntime.tools.ort_format_model.ort_flatbuffers_py.fbs.InferenceSession import (
        InferenceSession,
    )

    ort_version = (
        InferenceSession.GetRootAsInferenceSession(blob, 0).OrtVersion().decode()
    )
    if sha256(source) != row["sha256"]:
        raise ValueError("DLL changed during export")
    result = {
        "inventory_index": index,
        "dll": row["path"],
        "dll_sha256": row["sha256"],
        "status": "onnx_and_ort_native_validated",
        "preprocess": graph["preprocess"],
        "input_name": INPUT_NAME,
        "output_name": OUTPUT_NAME,
        "input_shape": [1, 50, graph["layers"][0]["input"]],
        "output_shape": [1, 50, graph["layers"][-1]["output"]],
        "dense_layers": len(graph["layers"]),
        "pe_parameters_bitwise_checked": parameters,
        "onnx": portable(onnx_path),
        "onnx_sha256": sha256(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "ort": portable(ort_path),
        "ort_sha256": sha256(ort_path),
        "ort_bytes": ort_path.stat().st_size,
        "ort_format_version": ort_version,
        "ir_version": stored.ir_version,
        "opset": 13,
        "beta_prefix_checks": prefix_checks,
        "native_oracle": native,
        "checks": checks,
        "native_oracle_used_at_runtime": False,
        "external_inputs": [INPUT_NAME],
        "exporter_sha256": sha256(Path(__file__)),
        "recovery_source_sha256": sha256(RECOVERY),
    }
    write_json(directory / "FFNN-validation.json", result)
    return result


def main() -> None:
    """Convert selected inventoried FFNNs; any failure produces exit status one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        choices=range(1, 33),
        default=list(range(1, 33)),
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or len(set(args.indices)) != len(args.indices):
        parser.error("threads must be 1..64 and indices must be distinct")
    inventory = read_json(INVENTORY)["rows"]
    evidence = read_json(EVIDENCE)
    if len(inventory) != 32 or len(evidence["results"]) != len(args.indices):
        raise ValueError("incorrect number of FFNN records")
    if evidence["recovery_source_sha256"] != sha256(RECOVERY) or evidence[
        "probe_source_sha256"
    ] != sha256(PROBE):
        raise ValueError("recovery/probe source changed since native validation")
    graphs = {graph["dll"]: graph for graph in evidence["results"]}
    recovery = load_recovery()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "scope": "FFNN export only; not a complete voice package or CNN/vocoder conversion",
        "requested_indices": args.indices,
        "inventory_sha256": sha256(INVENTORY),
        "recovery_evidence_sha256": sha256(EVIDENCE),
        "probe_source_sha256": sha256(PROBE),
        "exporter_sha256": sha256(Path(__file__)),
        "recovery_source_sha256": sha256(RECOVERY),
        "versions": {
            "numpy": np.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "capstone": __import__("capstone").__version__,
        },
        "comparison": {
            "atol": ATOL,
            "rtol": RTOL,
            "provider": "CPUExecutionProvider",
            "threads": args.threads,
        },
        "rows": [],
    }
    for index in args.indices:
        row = inventory[index - 1]
        try:
            graph = graphs[row["path"]]
            if graph["status"] != "oracle_validated":
                raise ValueError("recovery was not native-validated")
            result = export_one(index, row, graph, recovery, output, args.threads)
        except Exception as error:
            LOGGER.exception("FFNN export failed for inventory index %s", index)
            result = {
                "inventory_index": index,
                "dll": row["path"],
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        report["rows"].append(result)
        counts = Counter(item["status"] for item in report["rows"])
        report["summary"] = {
            "requested": len(args.indices),
            "processed": len(report["rows"]),
            "status_counts": dict(counts),
            "validated_models": counts["onnx_and_ort_native_validated"],
            "native_cases": sum(
                len(item.get("native_oracle", {}).get("cases", []))
                for item in report["rows"]
            ),
            "format_optimization_case_checks": sum(
                len(item.get("checks", [])) for item in report["rows"]
            ),
            "all_passed": len(args.indices)
            == len(report["rows"])
            == counts["onnx_and_ort_native_validated"],
        }
        report["updated_at"] = datetime.now(UTC).isoformat()
        write_json(output / "manifest.json", report)
        print(
            index,
            result["status"],
            result.get(
                "error",
                max(c["max_abs_error"] for c in result["checks"])
                if result.get("checks")
                else "",
            ),
            flush=True,
        )
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    if any(row["status"] == "failed" for row in report["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
