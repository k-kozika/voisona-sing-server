"""Compose recovered CNN1 recipes and actual NN weights into independent ONNX.

Only root_input is external. Native intermediate dumps are used for validation,
never as graph initializers or graph inputs. A complete model requires every
MatMul/Conv input recipe and the independently recovered final head.
"""

import copy
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
BASE = 0x180000000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_floats(inventory, va, shape):
    size = int(np.prod(shape)) * 4
    for s in inventory["sections"]:
        d = va - BASE - s["va"]
        if 0 <= d and d + size <= s["raw_size"]:
            return np.memmap(
                ROOT / inventory["path"],
                "<f4",
                "r",
                offset=s["raw_offset"] + d,
                shape=shape,
            )
    raise ValueError(f"Non-file-backed parameter: {va:#x}+{size}")


class Builder:
    def __init__(self):
        self.nodes, self.initializers = [], []
        self.counts = {"root_input": 1030000}
        self.debug = []
        self.opset = 17
        self.component_hashes = {}

    def const(self, name, value, dtype=None):
        self.initializers.append(
            numpy_helper.from_array(np.asarray(value, dtype=dtype), name)
        )
        return name

    def node(self, op, inputs, output, **attrs):
        self.nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
        return output

    def component(self, path, prefix, destination, count):
        path = absolute(path)
        model = onnx.load(path)
        onnx.checker.check_model(model)
        if model.functions or any(
            op.domain not in ("", "ai.onnx") for op in model.opset_import
        ):
            raise ValueError(f"Non-standard component {path}")
        self.opset = max(self.opset, *(op.version for op in model.opset_import))
        graph = model.graph
        if len(graph.output) != 1:
            raise ValueError(f"Expected one output: {path}")
        external = {v.name for v in graph.input}
        for v in graph.input:
            if v.name not in self.counts:
                raise ValueError(f"Unresolved producer {v.name} in {path}")
            dims = [d.dim_value for d in v.type.tensor_type.shape.dim]
            if not dims or int(np.prod(dims)) != self.counts[v.name]:
                raise ValueError(f"Source shape mismatch {v.name}: {dims}")

        def name(n):
            return n if not n or n in external else prefix + n

        for init in graph.initializer:
            c = copy.deepcopy(init)
            c.name = name(init.name)
            self.initializers.append(c)
        for node in graph.node:
            if node.domain not in ("", "ai.onnx") or any(
                a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                for a in node.attribute
            ):
                raise ValueError(f"Unsupported component node {node.op_type}")
            c = copy.deepcopy(node)
            c.name = prefix + (node.name or node.output[0])
            for i, n in enumerate(c.input):
                c.input[i] = name(n)
            for i, n in enumerate(c.output):
                c.output[i] = name(n)
            self.nodes.append(c)
        self.node("Identity", [name(graph.output[0].name)], destination)
        self.counts[destination] = count
        self.component_hashes[str(path.relative_to(ROOT))] = sha(path)
        return destination

    def conv(self, descriptor, inventory, index):
        a = descriptor["args5_to24"]
        p = f"c{index}_"
        source, target = f"conv_{index}_input", f"conv_{index}"
        shape = list(descriptor["input_nhwc"])
        if a[16] != 1:
            raise ValueError("Height lhs dilation not implemented in this scoped model")
        if descriptor.get("kernel_va") is None:
            raise ValueError(
                "Generated kernels require independently recovered parameters"
            )
        raw = read_floats(
            inventory,
            int(descriptor["kernel_va"], 16),
            tuple(descriptor["kernel_hwio"]),
        )
        weights = np.ascontiguousarray(raw.transpose(3, 2, 0, 1))
        w = self.const(p + "weights", weights)
        nhwc = self.node(
            "Reshape", [source, self.const(p + "shape", shape, "<i8")], p + "nhwc"
        )
        if a[17] != 1:
            # Insert real zeros between samples, then trim trailing zeros.
            # This matches XLA lhs dilation independently of transpose-conv phases.
            d = a[17]
            z5 = self.node(
                "Unsqueeze", [nhwc, self.const(p + "axis", [3], "<i8")], p + "expanded"
            )
            pads = [0, 0, 0, 0, 0, 0, 0, 0, d - 1, 0]
            padded = self.node(
                "Pad",
                [
                    z5,
                    self.const(p + "insert_pads", pads, "<i8"),
                    self.const(p + "zero", 0, np.float32),
                ],
                p + "zero_padded",
                mode="constant",
            )
            merged = self.node(
                "Reshape",
                [
                    padded,
                    self.const(
                        p + "dilated_shape",
                        [shape[0], shape[1], shape[2] * d, shape[3]],
                        "<i8",
                    ),
                ],
                p + "dilated",
            )
            nhwc = self.node(
                "Slice",
                [
                    merged,
                    self.const(p + "start", [0], "<i8"),
                    self.const(p + "end", [(shape[2] - 1) * d + 1], "<i8"),
                    self.const(p + "slice_axis", [2], "<i8"),
                ],
                p + "trimmed",
            )
        nchw = self.node("Transpose", [nhwc], p + "nchw", perm=[0, 3, 1, 2])
        y = self.node(
            "Conv",
            [nchw, w],
            p + "result_nchw",
            kernel_shape=a[4:6],
            strides=a[10:12],
            pads=[a[12], a[14], a[13], a[15]],
            dilations=a[18:20],
            group=1,
        )
        y = self.node("Transpose", [y], p + "result_nhwc", perm=[0, 2, 3, 1])
        self.node("Reshape", [y, self.const(p + "flat", [-1], "<i8")], target)
        self.counts[target] = int(np.prod(descriptor["output_nhwc"]))
        self.debug.append((source, self.counts[source], "conv", index, "input"))
        self.debug.append((target, self.counts[target], "conv", index, "output"))

    def matmul(self, descriptor, inventory, index):
        m, n, k, ta, tb = descriptor["args5_to9"]
        if ta or tb:
            raise ValueError("Transposed MatMul not implemented for this profile")
        p = f"m{index}_"
        source, target = f"mm_{index}_input", f"mm_{index}"
        raw = read_floats(inventory, int(descriptor["kernel_va"], 16), (k, m))
        w = self.const(p + "weights", np.asarray(raw))
        x = self.node(
            "Reshape", [source, self.const(p + "shape", [n, k], "<i8")], p + "matrix"
        )
        y = self.node("MatMul", [x, w], p + "result")
        self.node("Reshape", [y, self.const(p + "flat", [-1], "<i8")], target)
        self.counts[target] = n * m
        self.debug.append((source, self.counts[source], "matmul", index, "rhs"))
        self.debug.append((target, self.counts[target], "matmul", index, "output"))

    def model(self, final_name, debug=False):
        outputs = (
            self.debug + [("final_output", 6000, "api", 0, "output")]
            if debug and final_name == "final_output"
            else self.debug
            if debug
            else [(final_name, self.counts[final_name], "model", 0, "output")]
        )
        used = {n for node in self.nodes for n in node.input}
        initializers = [v for v in self.initializers if v.name in used]
        model = helper.make_model(
            helper.make_graph(
                self.nodes,
                "recovered_ChisA_JP_1_0_CNN1",
                [
                    helper.make_tensor_value_info(
                        "root_input", TensorProto.FLOAT, [1030000]
                    )
                ],
                [
                    helper.make_tensor_value_info(n, TensorProto.FLOAT, [c])
                    for n, c, *_ in outputs
                ],
                initializers,
            ),
            opset_imports=[helper.make_opsetid("", self.opset)],
            producer_name="voisona-full-cnn1-recovery",
        )
        model.ir_version = 10
        onnx.checker.check_model(model)
        return model, outputs
