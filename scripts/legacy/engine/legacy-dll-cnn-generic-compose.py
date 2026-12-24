"""Compose a model/role-selected trace into an independent standard ONNX CNN.

Selection, dimensions, NN counts, weights and head come from per-root evidence.
There is no voice-specific address/shape/head table in this composer.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
spec = importlib.util.spec_from_file_location(
    "old_cnn_builder", DOCS / "legacy-dll-cnn1-compose.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def absolute(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def portable(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def compare(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(("output shape mismatch", actual.shape, expected.shape))
    d = actual.astype("f8") - expected.astype("f8")
    return {
        "values": int(actual.size),
        "finite": bool(np.isfinite(actual).all()),
        "max_abs_error": float(np.abs(d).max()),
        "rms_error": float(np.sqrt(np.mean(d * d))),
        "allclose_1e-4_2e-5": bool(np.allclose(actual, expected, atol=1e-4, rtol=2e-5)),
        "allclose_1e-3_2e-5": bool(np.allclose(actual, expected, atol=1e-3, rtol=2e-5)),
        "allclose_1e-2_2e-5": bool(np.allclose(actual, expected, atol=1e-2, rtol=2e-5)),
    }


class Builder(old.Builder):
    def __init__(self, input_count, output_count):
        super().__init__()
        self.counts = {"root_input": input_count}
        self.input_count = input_count
        self.output_count = output_count

    def conv(self, descriptor, inventory, index):
        if descriptor.get("kernel_va") is not None:
            return super().conv(descriptor, inventory, index)
        kernel_path = descriptor.get("recovered_kernel_path") or descriptor.get(
            "kernel_file"
        )
        if not kernel_path or not descriptor.get("kernel_proven_constant"):
            raise ValueError(
                "Generated kernel requires a proven input-independent tensor"
            )
        path = absolute(kernel_path)
        shape = tuple(descriptor["kernel_hwio"])
        raw = (
            np.load(path)
            if path.suffix == ".npy"
            else np.fromfile(path, "<f4").reshape(shape)
        )
        if raw.shape != shape or not np.isfinite(raw).all():
            raise ValueError("Bad recovered kernel")
        if descriptor.get("kernel_sha256") and sha(path) != descriptor["kernel_sha256"]:
            raise ValueError("Recovered kernel hash mismatch")
        # Share the exact standard Conv/lhs-dilation lowering of static kernels.
        # The generated constant was independently validated by the trace.
        a = descriptor["args5_to24"]
        p = f"c{index}_"
        source = f"conv_{index}_input"
        target = f"conv_{index}"
        self.const(p + "weights", np.ascontiguousarray(raw.transpose(3, 2, 0, 1)))
        y = self.node(
            "Reshape",
            [source, self.const(p + "shape", descriptor["input_nhwc"], "<i8")],
            p + "nhwc",
        )
        if a[16:18] != [1, 1]:
            raise ValueError("Generated dilated kernel lowering not yet implemented")
        y = self.node("Transpose", [y], p + "nchw", perm=[0, 3, 1, 2])
        y = self.node(
            "Conv",
            [y, p + "weights"],
            p + "out",
            kernel_shape=a[4:6],
            strides=a[10:12],
            pads=[a[12], a[14], a[13], a[15]],
            dilations=a[18:20],
            group=1,
        )
        y = self.node("Transpose", [y], p + "out_nhwc", perm=[0, 2, 3, 1])
        self.node("Reshape", [y, self.const(p + "flat", [-1], "<i8")], target)
        self.counts[target] = int(np.prod(descriptor["output_nhwc"]))
        self.component_hashes[portable(path)] = sha(path)
        self.debug.extend(
            [
                (source, self.counts[source], "conv", index, "input"),
                (target, self.counts[target], "conv", index, "output"),
            ]
        )

    def model(self, debug=False, check=True):
        outputs = (
            self.debug + [("final_output", self.output_count, "api", 0, "output")]
            if debug
            else [("final_output", self.output_count, "api", 0, "output")]
        )
        used = {n for node in self.nodes for n in node.input}
        model = helper.make_model(
            helper.make_graph(
                self.nodes,
                "recovered_legacy_CNN",
                [
                    helper.make_tensor_value_info(
                        "root_input", TensorProto.FLOAT, [self.input_count]
                    )
                ],
                [
                    helper.make_tensor_value_info(n, TensorProto.FLOAT, [c])
                    for n, c, *_ in outputs
                ],
                [t for t in self.initializers if t.name in used],
            ),
            opset_imports=[helper.make_opsetid("", self.opset)],
            producer_name="voisona-generic-CNN-recovery",
        )
        model.ir_version = 10
        if check:
            onnx.checker.check_model(model)
        return model, outputs


def compose(args):
    trace = json.loads(args.manifest.read_text())
    native = json.loads(args.native.read_text())
    index = int(trace.get("inventory_index", native["inventory_index"]))
    role = trace.get("role", trace.get("model", native["model"]))
    row = json.loads((DOCS / "legacy-dll-all-cnn-evidence.json").read_text())["rows"][
        index - 1
    ]
    if row["path"] != native["dll"] or row["dll_sha256"] != native["dll_sha256"]:
        raise ValueError("Native profile differs from selected inventory")
    if trace["dll"] != row["path"] or trace["dll_sha256"] != row["dll_sha256"]:
        raise ValueError("Trace profile differs from inventory")
    inventory = next(
        r
        for r in json.loads((DOCS / "legacy-dll-inventory-evidence.json").read_text())[
            "rows"
        ]
        if r["path"] == row["path"]
    )
    if sha(ROOT / row["path"]) != row["dll_sha256"]:
        raise ValueError("DLL changed")
    root = next(m for m in row["models"] if m["name"] == role)
    n_in = int(row["config"][role + "_NUM_INPUT_DIMENSIONS"]) * int(
        row["config"][role + "_SEGMENT_LENGTH"]
    )
    n_out = int(row["config"][role + "_NUM_OUTPUT_DIMENSIONS"]) * int(
        row["config"][role + "_SEGMENT_LENGTH"]
    )
    if (
        native["states"][0]["api"]["input_bytes"] != n_in * 4
        or native["states"][0]["api"]["output_bytes"] != n_out * 4
    ):
        raise ValueError("Config and measured native counts differ")
    calls = trace["calls"]
    expected = [
        c for c in root["calls"] if c.get("kind") in ("conv", "matmul_candidate")
    ]
    if len(calls) != len(expected):
        raise ValueError(f"Incomplete graph {len(calls)}/{len(expected)} calls")
    b = Builder(n_in, n_out)
    nn_counts = Counter()
    for ordinal, (c, static) in enumerate(zip(calls, expected)):
        kind = c["kind"]
        index_nn = c["index"]
        canonical = "conv" if static["kind"] == "conv" else "mm"
        if (
            kind != canonical
            or index_nn != nn_counts[kind]
            or c["call_va"] != static["call_va"]
        ):
            raise ValueError(f"NN order/site mismatch {ordinal}")
        if sha(absolute(c["onnx_path"])) != c["sha256"]:
            raise ValueError("Recipe changed")
        descriptor = copy.deepcopy(c.get("descriptor", static))
        if c.get("generated_kernel"):
            generated = c["generated_kernel"]
            if (
                not generated.get("native_bitwise_equal")
                or generated.get("provenance")
                != "constant-only construction tracked from PE/store origins"
            ):
                raise ValueError(
                    "Generated kernel lacks independent constancy/native verification"
                )
            descriptor.update(
                recovered_kernel_path=str(absolute(generated["file"])),
                kernel_proven_constant=True,
                kernel_sha256=generated["sha256"],
            )
        count = c["input_count"]
        target = f"{kind}_{index_nn}_input"
        b.component(absolute(c["onnx_path"]), f"pw_{kind}{index_nn}_", target, count)
        if kind == "conv":
            b.conv(descriptor, inventory, index_nn)
        else:
            b.matmul(descriptor, inventory, index_nn)
        nn_counts[kind] += 1
    head = trace.get("final", trace.get("head"))
    head_path = args.head or (absolute(head["onnx_path"]) if head else None)
    if head_path is None:
        raise ValueError("Final output graph has not been extracted")
    if head and head.get("sha256") and sha(head_path) != head["sha256"]:
        raise ValueError("Head changed")
    b.component(head_path, "head_", "final_output", n_out)
    args.output.mkdir(parents=True, exist_ok=True)
    # Large duplicated scalar graphs can exceed protobuf's serialization limit.
    # Share them before invoking the checker, which serializes the whole model.
    model, outputs = b.model(check=False)
    sharing = None
    if args.exact_cse or len(model.graph.node) > 50_000:
        cs = importlib.util.spec_from_file_location(
            "generic_exact_sharing", DOCS / "legacy-dll-cnn-generic-cse.py"
        )
        cm = importlib.util.module_from_spec(cs)
        cs.loader.exec_module(cm)
        model, sharing = cm.optimize(model)
    else:
        onnx.checker.check_model(model)
    path = args.output / (role + ".onnx")
    onnx.save(model, path)
    result = {
        "inventory_index": index,
        "dll": row["path"],
        "dll_sha256": row["dll_sha256"],
        "model": role,
        "input_count": n_in,
        "output_count": n_out,
        "nn_counts": dict(nn_counts),
        "complete_graph": True,
        "native_oracle_used_at_runtime": False,
        "external_inputs": ["root_input"],
        "head_recovery": "explicit_override" if args.head else "dynamic_executed_tail",
        "source_sha256": sha(__file__),
        "builder_sha256": sha(DOCS / "legacy-dll-cnn1-compose.py"),
        "trace_manifest": portable(args.manifest),
        "trace_sha256": sha(args.manifest),
        "native_manifest": portable(args.native),
        "native_sha256": sha(args.native),
        "component_hashes": b.component_hashes,
        "onnx_file": portable(path),
        "onnx_sha256": sha(path),
        "node_count": len(model.graph.node),
        "operators": dict(Counter(n.op_type for n in model.graph.node)),
        "exact_sharing": sharing,
        "versions": {
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
        "cases": [],
    }
    producers = {o: n for n in model.graph.node for o in n.output}
    pending = ["final_output"]
    seen = set()
    live = Counter()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in producers:
            node = producers[name]
            live[node.op_type] += 1
            pending.extend(node.input)
    result["live_operators"] = dict(live)
    if live["Conv"] != nn_counts["conv"] or live["MatMul"] != nn_counts["mm"]:
        raise ValueError("Some executed NN is disconnected from the final graph")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    start = time.perf_counter()
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    result["load_seconds"] = time.perf_counter() - start
    folder = absolute(native["directory"])
    for case in [int(c) for c in args.cases.split(",")]:
        source = folder / f"case{case}-api-000-input.f32"
        target = folder / f"case{case}-api-000-output.f32"
        x = np.fromfile(source, "<f4")
        expected = np.fromfile(target, "<f4")
        start = time.perf_counter()
        actual = session.run(None, {"root_input": x})[0]
        elapsed = time.perf_counter() - start
        result["cases"].append(
            {
                "case": case,
                **compare(actual, expected),
                "seconds": elapsed,
                "input_sha256": sha(source),
                "expected_sha256": sha(target),
            }
        )
    result["strict_passed"] = all(
        c["finite"] and c["allclose_1e-4_2e-5"] for c in result["cases"]
    )
    result["float_1e-3_passed"] = all(
        c["finite"] and c["allclose_1e-3_2e-5"] for c in result["cases"]
    )
    if args.emit_ort:
        dest = args.output / (role + ".ort")
        options.optimized_model_filepath = str(dest)
        options.add_session_config_entry("session.save_model_format", "ORT")
        ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        restored = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
        result["ort_file"] = portable(dest)
        result["ort_sha256"] = sha(dest)
        result["ort_cases"] = []
        for c in result["cases"]:
            case = c["case"]
            x = np.fromfile(folder / f"case{case}-api-000-input.f32", "<f4")
            expected = np.fromfile(folder / f"case{case}-api-000-output.f32", "<f4")
            result["ort_cases"].append(
                {
                    "case": case,
                    **compare(restored.run(None, {"root_input": x})[0], expected),
                }
            )
    if args.debug:
        dm, outputs = b.model(True)
        dp = args.output / (role + "-debug.onnx")
        onnx.save(dm, dp)
        ds = ort.InferenceSession(str(dp), providers=["CPUExecutionProvider"])
        ys = ds.run(
            None, {"root_input": np.fromfile(folder / "case0-api-000-input.f32", "<f4")}
        )
        checks = []
        for (name, count, kind, i, which), y in zip(outputs, ys):
            f = folder / f"case0-{kind}-{i:03d}-{which}.f32"
            if f.exists():
                checks.append({"tensor": name, **compare(y, np.fromfile(f, "<f4"))})
        result["debug_case0"] = checks
    evidence = args.output / (role + "-validation.json")
    evidence.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        index,
        role,
        "strict",
        result["strict_passed"],
        "1e-3",
        result["float_1e-3_passed"],
        [(c["case"], c["max_abs_error"]) for c in result["cases"]],
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--head", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", default="0,1,2,3")
    p.add_argument("--emit-ort", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument(
        "--exact-cse",
        action="store_true",
        help="share exact scalar expressions; automatic above 50000 nodes; NN calls stay separate",
    )
    compose(p.parse_args())


if __name__ == "__main__":
    main()
