"""Repack recovered legacy Song networks into self-contained v1 ORT voices.

Requires numpy, onnx and onnxruntime. Keeps original acoustic settings,
questions and HMM bytes. Original files are never overwritten. Each published
voice is decoded again and its embedded networks checked against native DLL
fixtures. Neural vocoders require a separately validated conversion receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import struct
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import voice_v1 as container
from export_legacy_ffnn import (
    compare,
    input_case,
    options,
    portable,
    read_json,
    sha256,
    write_json,
)
from export_legacy_vocoder import compare_vocoder
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "engine"
SERVER = ROOT
DEFAULT_OUTPUT = SERVER / "output/repacked-legacy"
LOGGER = logging.getLogger(__name__)


def checked_file(path: Path, expected: str) -> bytes:
    """Read only artifacts matching their recorded SHA-256."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"artifact hash differs: {path}")
    return data


def shape(config: dict[str, str], role: str, direction: str) -> list[int]:
    """Derive the model contract from the original per-voice configuration."""
    return [
        1,
        int(config[f"{role}_SEGMENT_LENGTH"]),
        int(config[f"{role}_NUM_{direction}_DIMENSIONS"]),
    ]


def cnn_cases(
    index: int, role: str, evidence: dict[str, Any]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hash-check unhooked-equivalent native root input/output fixtures."""
    manifest_path = ROOT / evidence["native_manifest"]
    native = json.loads(checked_file(manifest_path, evidence["native_sha256"]))
    if native["inventory_index"] != index or native["model"] != role:
        raise ValueError("CNN oracle identity mismatch")
    cases = []
    for row, previous in zip(native["cases"], evidence["cases"], strict=True):
        if not all(
            row[k]
            for k in ("ok", "guards", "input_unchanged", "unhooked_bitwise_identical")
        ):
            raise ValueError("native CNN oracle did not pass its guards")
        tensors = {t["which"]: t for t in row["tensors"] if t["kind"] == "api"}
        arrays = []
        for direction in ("input", "output"):
            tensor = tensors[direction]
            payload = checked_file(ROOT / tensor["file"], tensor["sha256"])
            key = "input_sha256" if direction == "input" else "expected_sha256"
            if tensor["sha256"] != previous[key]:
                raise ValueError("CNN validation and native fixtures disagree")
            arrays.append(np.frombuffer(payload, dtype="<f4"))
        cases.append(tuple(arrays))
    if len(cases) != 4:
        raise ValueError("expected four native CNN cases")
    return cases


def wrap_cnn(
    index: int, role: str, config: dict[str, str], dll_hash: str, directory: Path
) -> dict[str, Any]:
    """Add only rank-three boundary reshapes, then serialize and check ORT."""
    source_dir = (
        SERVER / f"output/legacy-dll-cnn-generic/independent/{index:02d}/{role}"
    )
    evidence_path = source_dir / f"{role}-validation.json"
    evidence = read_json(evidence_path)
    if evidence["dll_sha256"] != dll_hash or not evidence["complete_graph"]:
        raise ValueError("CNN source identity/completeness mismatch")
    source = source_dir / f"{role}.onnx"
    source_bytes = checked_file(source, evidence["onnx_sha256"])
    in_shape, out_shape = shape(config, role, "INPUT"), shape(config, role, "OUTPUT")
    if (
        np.prod(in_shape) != evidence["input_count"]
        or np.prod(out_shape) != evidence["output_count"]
    ):
        raise ValueError("CNN configuration does not match recovered graph")
    inputs = config.get(f"{role}_INPUT_NODE", role.lower() + "_in")
    outputs = config.get(f"{role}_OUTPUT_NODE", role.lower() + "_out")
    onnx_path, ort_path = directory / f"{role}.onnx", directory / f"{role}.ort"
    receipt_path = directory / f"{role}-validation.json"
    binding = {
        "source_onnx_sha256": evidence["onnx_sha256"],
        "source_validation_sha256": sha256(evidence_path),
        "dll_sha256": dll_hash,
        "input_shape": in_shape,
        "output_shape": out_shape,
        "input_name": inputs,
        "output_name": outputs,
        "writer_sha256": sha256(Path(__file__)),
    }
    # Resume only an artifact bound to these exact sources and this writer.
    if receipt_path.exists():
        prior = read_json(receipt_path)
        if all(prior.get(k) == v for k, v in binding.items()):
            checked_file(onnx_path, prior["onnx_sha256"])
            checked_file(ort_path, prior["ort_sha256"])
            return prior
    model = onnx.load_from_string(source_bytes)
    if [v.name for v in model.graph.input] != ["root_input"] or [
        v.name for v in model.graph.output
    ] != ["final_output"]:
        raise ValueError("unexpected recovered CNN interface")
    existing = {i.name for i in model.graph.initializer} | {
        x for n in model.graph.node for x in n.output
    }
    if any(
        x in existing
        for x in (inputs, outputs, "package_flat_shape", "package_output_shape")
    ):
        raise ValueError("CNN boundary name collision")
    prefix = helper.make_node("Reshape", [inputs, "package_flat_shape"], ["root_input"])
    model.graph.node.insert(0, prefix)
    model.graph.node.append(
        helper.make_node("Reshape", ["final_output", "package_output_shape"], [outputs])
    )
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(
                np.array([evidence["input_count"]], dtype="<i8"), "package_flat_shape"
            ),
            numpy_helper.from_array(
                np.array(out_shape, dtype="<i8"), "package_output_shape"
            ),
        ]
    )
    del model.graph.input[:]
    del model.graph.output[:]
    model.graph.input.append(
        helper.make_tensor_value_info(inputs, TensorProto.FLOAT, in_shape)
    )
    model.graph.output.append(
        helper.make_tensor_value_info(outputs, TensorProto.FLOAT, out_shape)
    )
    onnx.checker.check_model(model)
    onnx.save_model(model, onnx_path)
    del source_bytes, model
    settings = options(2)
    settings.optimized_model_filepath = str(ort_path)
    settings.add_session_config_entry("session.save_model_format", "ORT")
    session = ort.InferenceSession(
        str(onnx_path), sess_options=settings, providers=["CPUExecutionProvider"]
    )
    cases = cnn_cases(index, role, evidence)
    checks = []
    for case, (array, expected) in enumerate(cases):
        actual = session.run(None, {inputs: array.reshape(in_shape)})[0]
        result = compare(actual.reshape(-1), expected)
        if not result["strict_passed"]:
            raise ValueError(f"wrapped CNN differs from native: {case}: {result}")
        checks.append({"case": case, **result})
    del session
    blob = ort_path.read_bytes()
    if blob[4:8] != b"ORTM":
        raise ValueError("missing ORTM identifier")
    receipt = {
        **binding,
        "onnx": portable(onnx_path),
        "onnx_sha256": sha256(onnx_path),
        "ort": portable(ort_path),
        "ort_sha256": sha256(ort_path),
        "checks": checks,
    }
    write_json(receipt_path, receipt)
    return receipt


def write_config(config: dict[str, str]) -> bytes:
    """Encode a counted Configuration without normalizing its string values."""
    parts = [struct.pack("<Q", len(config))]
    for pair in config.items():
        for text in pair:
            value = text.encode("utf-8")
            parts.extend((struct.pack("<I", len(value)), value))
    return b"".join(parts)


def model_set(blob: bytes | None) -> bytes:
    """Encode a real OnnxRuntimeModelSet, including the empty DURNN slot."""
    config = write_config({"NUM_THREADS": "4"})
    if blob is None:
        return config + b"\0"
    if blob[4:8] != b"ORTM":
        raise ValueError("model set requires ORT bytes")
    return config + b"\1" + struct.pack("<Q", len(blob)) + blob


def encode_block(data: bytes) -> bytes:
    """Invert the observed per-block rotation and front/back permutation."""
    interleaved = bytearray(len(data))
    for phase, shift in enumerate((4, 5, 3)):
        table = bytes(
            (((~x & 255) << shift) | ((~x & 255) >> (8 - shift))) & 255
            for x in range(256)
        )
        interleaved[phase::3] = data[phase::3].translate(table)
    return bytes(interleaved[::2] + interleaved[1::2][::-1])


def write_voice(path: Path, payload: bytes) -> None:
    """Write v1 stream blocks atomically, with an exact independent round trip."""
    temporary = path.with_suffix(".tsnvoice.tmp")
    with temporary.open("wb") as stream:
        stream.write(struct.pack("<IIB", 1, 0, 0))
        for start in range(0, len(payload), 1 << 20):
            block = encode_block(payload[start : start + (1 << 20)])
            stream.write(struct.pack("<I", len(block)))
            stream.write(block)
    recovered, _ = container.decode_stream_blocks(temporary.read_bytes(), 9)
    if recovered != payload:
        raise ValueError("package codec round trip failed")
    temporary.replace(path)


def validate_embedded(
    blob: bytes, name: str, cases: list[tuple[np.ndarray, np.ndarray]]
) -> list[dict[str, Any]]:
    """Run the bytes extracted from the new package against all native cases."""
    session = ort.InferenceSession(
        blob, sess_options=options(2, True), providers=["CPUExecutionProvider"]
    )
    contract = session.get_inputs()
    if len(contract) != 1 or contract[0].name != name:
        raise ValueError("embedded network input contract mismatch")
    checks = []
    for case, (array, expected) in enumerate(cases):
        actual = session.run(None, {name: array.reshape(contract[0].shape)})[0]
        result = compare(actual.reshape(-1), expected.reshape(-1))
        if not result["strict_passed"]:
            raise ValueError(
                f"embedded network native comparison failed: {case}: {result}"
            )
        checks.append({"case": case, **result})
    return checks


def repack(
    index: int, row: dict[str, Any], original: dict[str, Any], output: Path
) -> dict[str, Any]:
    """Publish and independently read one complete voice, preserving its assets."""
    source = ROOT / original["path"]
    raw = checked_file(source, original["sha256"])
    metadata = container.inspect(source)
    decoded, _ = container.decode_stream_blocks(raw, 9)
    config = dict(metadata["config"]["pairs"])
    if (
        config != original["primary_config"]
        or "LANGUAGE" in config
        or metadata["networks"]
    ):
        raise ValueError("unsupported or changed legacy source configuration")
    dll = ROOT / row["path"]
    if sha256(dll) != row["sha256"] or dll.stem != config["LIBRARY_NAME"]:
        raise ValueError("paired DLL identity mismatch")
    directory = output / f"{index:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    ffnn_dir = SERVER / f"output/legacy-dll-ffnn-export/{index:02d}"
    ffnn = read_json(ffnn_dir / "FFNN-validation.json")
    if (
        ffnn["dll_sha256"] != row["sha256"]
        or ffnn["status"] != "onnx_and_ort_native_validated"
    ):
        raise ValueError("FFNN identity/validation mismatch")
    if ffnn["input_shape"] != shape(config, "FFNN", "INPUT") or ffnn[
        "output_shape"
    ] != shape(config, "FFNN", "OUTPUT"):
        raise ValueError("FFNN configuration mismatch")
    blobs = {"FFNN": checked_file(ffnn_dir / "FFNN.ort", ffnn["ort_sha256"])}
    receipts = {"FFNN": portable(ffnn_dir / "FFNN-validation.json")}
    for role in ("CNN1", "CNN2"):
        receipt = wrap_cnn(index, role, config, row["sha256"], directory)
        blobs[role] = checked_file(ROOT / receipt["ort"], receipt["ort_sha256"])
        receipts[role] = portable(directory / f"{role}-validation.json")
    config.pop("LIBRARY_NAME")
    config["RUNTIME_TYPE"] = "onnxruntime"
    if config.get("USE_DURNN_QUESTION", "0") != "0":
        raise ValueError(
            "separate duration questions require an explicit section writer"
        )
    label = metadata["labels"][0]
    questions = decoded[label["length_offset"] : label["end"]]
    hmm = metadata["opaque_sections"][0]
    hmm_end = hmm["blobs"][-1]["end"] if hmm["count"] else hmm["count_offset"] + 1
    hmm_section = decoded[hmm["count_offset"] : hmm_end]
    payload = write_config(config) + questions
    payload += (
        b"".join(model_set(blobs[role]) for role in ("FFNN", "CNN1", "CNN2"))
        + model_set(None)
        + hmm_section
    )
    nv_receipt = None
    if metadata["auxiliary"]:
        vocoder = dict(metadata["auxiliary"][0]["pairs"])
        if int(vocoder.get("NEURAL_VOCODER_TYPE", "0")):
            nv_path = directory / "vocoder-validation.json"
            nv_receipt = read_json(nv_path)
            if (
                nv_receipt["dll_sha256"] != row["sha256"]
                or not nv_receipt["native_validated"]
            ):
                raise ValueError("vocoder conversion not independently validated")
            blobs["vocoder"] = checked_file(
                ROOT / nv_receipt["ort"], nv_receipt["ort_sha256"]
            )
            receipts["vocoder"] = portable(nv_path)
            vocoder.pop("LIBRARY_NAME")
            vocoder["RUNTIME_TYPE"] = "onnxruntime"
            payload += write_config(vocoder) + model_set(blobs["vocoder"])
        else:
            payload += write_config(vocoder)
    path = directory / source.name
    candidate = directory / (source.name + ".candidate")
    write_voice(candidate, payload)
    stored = container.inspect(candidate)
    restored, _ = container.decode_stream_blocks(candidate.read_bytes(), 9)
    if stored["config"]["pairs"] != config or len(stored["labels"]) != 1:
        raise ValueError("new package configuration mismatch")
    if (
        restored[stored["labels"][0]["length_offset"] : stored["labels"][0]["end"]]
        != questions
    ):
        raise ValueError("questions changed")
    new_hmm = stored["opaque_sections"][0]
    new_hmm_end = (
        new_hmm["blobs"][-1]["end"] if new_hmm["count"] else new_hmm["count_offset"] + 1
    )
    if restored[new_hmm["count_offset"] : new_hmm_end] != hmm_section:
        raise ValueError("HMM set changed")
    expected_roles = ["FFNN", "CNN1", "CNN2", "DURNN"] + (
        ["vocoder"] if nv_receipt else []
    )
    if [n["role"] for n in stored["networks"]] != expected_roles:
        raise ValueError("unexpected network set order")
    checks = {}
    for network in stored["networks"]:
        role = network["role"]
        if role == "DURNN":
            if network["count"] != 0:
                raise ValueError(
                    "DURNN must remain empty: legacy exports are stubs or absent"
                )
            continue
        if network["count"] != 1:
            raise ValueError("expected exactly one network per nonempty role")
        model = network["models"][0]
        blob = restored[model["offset"] : model["end"]]
        if blob != blobs[role]:
            raise ValueError("embedded model bytes changed")
        if role == "vocoder":
            checks[role] = validate_vocoder(blob, nv_receipt)
        elif role == "FFNN":
            cases = []
            for case in ffnn["native_oracle"]["cases"]:
                array = input_case(case["case"], ffnn["input_shape"][2])
                if hashlib.sha256(array.tobytes()).hexdigest() != case["input_sha256"]:
                    raise ValueError("FFNN input fixture changed")
                expected = np.frombuffer(
                    checked_file(ROOT / case["output_file"], case["output_sha256"]),
                    dtype="<f4",
                )
                cases.append((array, expected))
            checks[role] = validate_embedded(blob, ffnn["input_name"], cases)
        else:
            evidence = read_json(
                SERVER
                / f"output/legacy-dll-cnn-generic/independent/{index:02d}/{role}/{role}-validation.json"
            )
            checks[role] = validate_embedded(
                blob, config[f"{role}_INPUT_NODE"], cnn_cases(index, role, evidence)
            )
    candidate.replace(path)
    result = {
        "inventory_index": index,
        "source": portable(source),
        "source_sha256": original["sha256"],
        "dll": row["path"],
        "dll_sha256": row["sha256"],
        "package": portable(path),
        "package_sha256": sha256(path),
        "package_bytes": path.stat().st_size,
        "status": "packed_and_native_validated",
        "outer_version": 1,
        "configuration_changes": {
            "removed": ["LIBRARY_NAME"],
            "added": {"RUNTIME_TYPE": "onnxruntime"},
        },
        "questions_sha256": hashlib.sha256(questions).hexdigest(),
        "hmm_section_sha256": hashlib.sha256(hmm_section).hexdigest(),
        "hmm_count": hmm["count"],
        "duration": "original HMM set; no replacement DURNN",
        "networks": receipts,
        "embedded_native_checks": checks,
        "exact_eof": stored["exact_eof"],
        "writer_sha256": sha256(Path(__file__)),
    }
    write_json(directory / "package-validation.json", result)
    return result


def validate_vocoder(blob: bytes, receipt: dict[str, Any]) -> list[dict[str, Any]]:
    """Check an embedded two-input vocoder against saved native outputs."""
    session = ort.InferenceSession(
        blob, sess_options=options(2, True), providers=["CPUExecutionProvider"]
    )
    checks = []
    for case in receipt["cases"]:
        inputs = {
            item["name"]: np.frombuffer(
                checked_file(ROOT / item["file"], item["sha256"]), dtype="<f4"
            ).reshape(item["shape"])
            for item in case["inputs"]
        }
        expected = np.frombuffer(
            checked_file(ROOT / case["output_file"], case["output_sha256"]), dtype="<f4"
        )
        actual = session.run(None, inputs)[0].reshape(-1)
        result = compare_vocoder(actual, expected)
        if not result["strict_passed"]:
            raise ValueError(f"embedded vocoder differs from native: {result}")
        checks.append({"case": case["case"], **result})
    return checks


def main() -> None:
    """Convert selected inventory entries and retain explicit per-model failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", type=int, nargs="+", default=list(range(1, 33)))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if len(set(args.indices)) != len(args.indices) or any(
        i not in range(1, 33) for i in args.indices
    ):
        parser.error("indices must be distinct values between 1 and 32")
    inventory = read_json(DOCS / "legacy-dll-inventory-evidence.json")["rows"]
    originals = read_json(DOCS / "model-compatibility-legacy-model-evidence.json")[
        "rows"
    ]
    paired = {
        (Path(m["path"]).parent.parent.name, Path(m["path"]).parent.name): m
        for m in originals
    }
    manifest: dict[str, Any] = {
        "requested_indices": args.indices,
        "writer_sha256": sha256(Path(__file__)),
        "updated_at": datetime.now(UTC).isoformat(),
        "versions": {
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
        "comparison": {"atol": 1e-4, "rtol": 2e-5, "finite_required": True},
        "vocoder_comparison": {"atol": 2e-4, "rtol": 2e-5, "finite_required": True},
        "rows": [],
    }
    for index in args.indices:
        row = inventory[index - 1]
        dll = Path(row["path"])
        try:
            result = repack(
                index,
                row,
                paired[(dll.parent.parent.name, dll.parent.name)],
                args.output,
            )
        except Exception as error:
            LOGGER.exception("model %02d failed", index)
            result = {"inventory_index": index, "status": "failed", "error": str(error)}
        manifest["rows"].append(result)
        manifest["summary"] = {
            "requested": len(args.indices),
            "passed": sum(
                r["status"] == "packed_and_native_validated" for r in manifest["rows"]
            ),
            "failed": sum(r["status"] == "failed" for r in manifest["rows"]),
        }
        write_json(args.output / "manifest.json", manifest)
        print(f"{index:02d}: {result['status']}", flush=True)
    if manifest["summary"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
