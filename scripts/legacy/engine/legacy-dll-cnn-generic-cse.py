"""Exact ONNX sharing after composition; no arithmetic reassociation.

Only constant integer indexing and constant Gather are folded. Float arithmetic
is untouched. Conv/MatMul calls remain separate for recovery-count auditing.
"""

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

PURE_OPS = frozenset(
    [
        "Abs",
        "Add",
        "And",
        "Cast",
        "Ceil",
        "Concat",
        "Constant",
        "Div",
        "Equal",
        "Expand",
        "Floor",
        "Gather",
        "Greater",
        "GreaterOrEqual",
        "Identity",
        "Less",
        "LessOrEqual",
        "Max",
        "Min",
        "Mod",
        "Mul",
        "Neg",
        "Not",
        "Or",
        "Pad",
        "Pow",
        "Range",
        "Reshape",
        "ScatterND",
        "Shape",
        "Size",
        "Slice",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Tile",
        "Transpose",
        "Unsqueeze",
        "Where",
        "Xor",
    ]
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def optimize(model):
    if {v.name for v in model.graph.input} & {v.name for v in model.graph.initializer}:
        raise ValueError(
            "Expected immutable inference initializers, not overridable defaults"
        )
    before = Counter(n.op_type for n in model.graph.node)
    aliases = {}
    initializers = {}
    tensor_keys = {}
    known = {}
    nodes = []
    operations = {}
    folded = Counter()
    shared = Counter()

    def resolve(name):
        while name in aliases and aliases[name] != name:
            name = aliases[name]
        return name

    def install(tensor):
        raw = tensor.raw_data or numpy_helper.to_array(tensor).tobytes()
        key = (tensor.data_type, tuple(tensor.dims), hashlib.sha256(raw).digest())
        old = tensor_keys.get(key)
        if old is not None:
            aliases[tensor.name] = old
            return old
        tensor_keys[key] = tensor.name
        initializers[tensor.name] = tensor
        return tensor.name

    for tensor in model.graph.initializer:
        install(tensor)

    def constant(name):
        name = resolve(name)
        if name not in initializers:
            return None
        if name not in known:
            known[name] = numpy_helper.to_array(initializers[name])
        return known[name]

    def integer(array):
        return array is not None and array.dtype.kind in "iu"

    for node in model.graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = resolve(name)
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        value = None
        # Array indexing preserves float payload bits, including -0 and NaNs.
        if node.domain in ("", "ai.onnx") and len(node.output) == 1:
            kind = node.op_type
            if kind == "Gather" and len(node.input) == 2:
                data, index = map(constant, node.input)
                if data is not None and integer(index):
                    value = np.take(data, index, axis=attrs.get("axis", 0))
            elif kind == "Range" and len(node.input) == 3:
                args = [constant(n) for n in node.input]
                if all(integer(a) and a.size == 1 for a in args):
                    start, limit, delta = [int(a.item()) for a in args]
                    if delta and len(range(start, limit, delta)) <= 8_000_000:
                        value = np.arange(start, limit, delta, dtype=args[0].dtype)
            elif kind == "Tile" and len(node.input) == 2:
                data, repeats = map(constant, node.input)
                if (
                    integer(data)
                    and integer(repeats)
                    and data.size * int(np.prod(repeats)) <= 8_000_000
                ):
                    value = np.tile(data, repeats.tolist())
            elif (
                kind == "Reshape"
                and len(node.input) == 2
                and not attrs.get("allowzero", 0)
            ):
                data, shape = map(constant, node.input)
                if integer(data) and integer(shape):
                    dims = [
                        data.shape[i] if d == 0 else int(d) for i, d in enumerate(shape)
                    ]
                    value = data.reshape(dims)
            elif kind == "Concat":
                args = [constant(n) for n in node.input]
                if args and all(integer(a) for a in args):
                    value = np.concatenate(args, axis=attrs["axis"])
            elif kind == "Unsqueeze" and len(node.input) == 2:
                data, axes = map(constant, node.input)
                if integer(data) and integer(axes):
                    value = np.expand_dims(data, tuple(int(a) for a in axes))
        if value is not None:
            install(numpy_helper.from_array(np.asarray(value), node.output[0]))
            folded[node.op_type] += 1
            continue
        if node.op_type == "Identity" and len(node.input) == len(node.output) == 1:
            aliases[node.output[0]] = node.input[0]
            shared["Identity"] += 1
            continue
        # Keep operands in machine order and include every semantic attribute.
        key = (
            node.domain,
            node.op_type,
            tuple(node.input),
            tuple(sorted((a.name, a.SerializeToString()) for a in node.attribute)),
        )
        eligible = (
            node.domain in ("", "ai.onnx")
            and len(node.output) == 1
            and node.op_type in PURE_OPS
        )
        if eligible and key in operations:
            aliases[node.output[0]] = operations[key]
            shared[node.op_type] += 1
            continue
        if eligible:
            operations[key] = node.output[0]
        nodes.append(node)
    for output in model.graph.output:
        source = resolve(output.name)
        if source != output.name:
            nodes.append(helper.make_node("Identity", [source], [output.name]))
    producers = {name: node for node in nodes for name in node.output}
    pending = [o.name for o in model.graph.output]
    live = set()
    used_nodes = set()
    while pending:
        name = pending.pop()
        if name in live:
            continue
        live.add(name)
        if name in producers:
            node = producers[name]
            used_nodes.add(id(node))
            pending.extend(node.input)
    nodes = [n for n in nodes if id(n) in used_nodes]
    tensors = [t for name, t in initializers.items() if name in live]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(tensors)
    del model.graph.value_info[:]
    after = Counter(n.op_type for n in nodes)
    for kind in ("Conv", "MatMul"):
        if before[kind] != after[kind]:
            raise ValueError(f"{kind} recovery call count changed")
    onnx.checker.check_model(model)
    return model, {
        "policy": __doc__,
        "operators_before": dict(before),
        "operators_after": dict(after),
        "folded": dict(folded),
        "shared": dict(shared),
        "nodes_before": sum(before.values()),
        "nodes_after": sum(after.values()),
        "initializers_after": len(tensors),
        "source_sha256": digest(__file__),
    }
