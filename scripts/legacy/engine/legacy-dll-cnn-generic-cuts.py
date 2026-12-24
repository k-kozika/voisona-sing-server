"""Materialize high-fanout scalar SSA subexpressions inside one standard ONNX recipe.

No model/voice paths, addresses, dimensions, algebraic reassociation or reduction
replacement occur in the reusable export path. Cuts preserve each ordered op.
"""

from __future__ import annotations

import copy
import hashlib
import tempfile
import time
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx import helper as h


def _discover(roots, threshold):
    raw = {}
    order = {}
    fan = Counter(id(root) for root in roots)
    todo = list(reversed(roots))
    while todo:
        expr = todo.pop()
        key = id(expr)
        if key in raw:
            continue
        if not isinstance(expr, tuple) or not expr or not isinstance(expr[0], str):
            raise ValueError("unknown expression at shared cut discovery")
        raw[key] = expr
        order[key] = len(order)
        if expr[0] != "leaf":
            for child in expr[1:]:
                fan[id(child)] += 1
            todo.extend(reversed(expr[1:]))
    selected = {
        key: expr
        for key, expr in raw.items()
        if expr[0] != "leaf" and fan[key] >= threshold
    }
    return (
        selected,
        {key: order[key] for key in selected},
        {key: fan[key] for key in selected},
        len(raw),
    )


def _levels(selected, order):
    deps = {}
    for key, root in selected.items():
        found = set()
        seen = set()
        todo = list(root[1:])
        while todo:
            expr = todo.pop()
            node = id(expr)
            if node in seen:
                continue
            seen.add(node)
            if node in selected:
                found.add(node)
            elif expr[0] != "leaf":
                todo.extend(expr[1:])
        deps[key] = found
    remaining = set(selected)
    done = set()
    levels = []
    while remaining:
        level = sorted((key for key in remaining if deps[key] <= done), key=order.get)
        if not level:
            raise ValueError("cyclic scalar SSA cut dependencies")
        levels.append(level)
        done.update(level)
        remaining.difference_update(level)
    return levels


def _substitute(root, replacements, skip=None):
    memo = {}
    stack = [(root, False)]
    while stack:
        expr, ready = stack.pop()
        key = id(expr)
        if key in memo:
            continue
        if key != skip and key in replacements:
            memo[key] = replacements[key]
        elif expr[0] == "leaf":
            memo[key] = expr
        elif ready:
            memo[key] = (expr[0], *(memo[id(child)] for child in expr[1:]))
        else:
            stack.append((expr, True))
            stack.extend(
                (child, False) for child in reversed(expr[1:]) if id(child) not in memo
            )
    return memo[id(root)]


def _merge(stages, path, original_counts, count):
    nodes = []
    initializers = []
    opset = 18
    for i, (label, component) in enumerate(stages):
        model = onnx.load(component)
        onnx.checker.check_model(model)
        if model.functions or any(
            op.domain not in ("", "ai.onnx") for op in model.opset_import
        ):
            raise ValueError("non-standard cut component")
        opset = max(opset, *(op.version for op in model.opset_import))
        external = {v.name for v in model.graph.input}
        prefix = f"ssa_cut_{i}_"

        def rename(name, external=external, prefix=prefix):
            return name if name in external else prefix + name

        for initializer in model.graph.initializer:
            value = copy.deepcopy(initializer)
            value.name = rename(value.name)
            initializers.append(value)
        for source in model.graph.node:
            if source.domain not in ("", "ai.onnx") or any(
                a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                for a in source.attribute
            ):
                raise ValueError("unsupported cut component node")
            node = copy.deepcopy(source)
            node.name = prefix + (node.name or node.output[0])
            for j, name in enumerate(node.input):
                node.input[j] = rename(name)
            for j, name in enumerate(node.output):
                node.output[j] = rename(name)
            nodes.append(node)
        nodes.append(
            h.make_node("Identity", [rename(model.graph.output[0].name)], [label])
        )
    produced = {name for node in nodes for name in node.output} | {
        value.name for value in initializers
    }
    required = {
        name for node in nodes for name in node.input if name and name not in produced
    }
    if not required <= original_counts.keys():
        raise ValueError("temporary cut source escaped into external inputs")
    inputs = {name: original_counts[name] for name in sorted(required)}
    model = h.make_model(
        h.make_graph(
            nodes,
            "ordered_scalar_SSA_with_shared_cuts",
            [
                h.make_tensor_value_info(name, T.FLOAT, [size])
                for name, size in inputs.items()
            ],
            [h.make_tensor_value_info("final_output", T.FLOAT, [count])],
            initializers,
        ),
        opset_imports=[h.make_opsetid("", opset)],
        producer_name="generic ordered scalar SSA cuts",
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return inputs, Counter(node.op_type for node in nodes), len(nodes)


def export(shadow, addr, count, path, head, normalizer, *, fanout_threshold=16):
    """Return JSON-safe export summary including `inputs`; cuts stay internal.

    Compatible with the generic tracer's export_input. The source shadow and its
    memory cells are never modified. Ordinary recipes keep the existing exporter.
    """
    if fanout_threshold < 2:
        raise ValueError("cut fanout threshold must be at least two")
    path = Path(path)
    started = time.perf_counter()
    original_counts = dict(shadow.source_counts)
    roots = [shadow.get_mem(addr + i * 4, 4)[0] for i in range(count)]
    probe_indices = sorted(
        {
            i
            for start in (0, max(0, count // 2 - 32), max(0, count - 64))
            for i in range(start, min(count, start + 64))
        }
    )
    probe, _, _, probe_nodes = _discover(
        [roots[i] for i in probe_indices], fanout_threshold
    )

    def ordinary(reason):
        groups = normalizer.output(shadow, addr, count)
        used = {
            leaf[1]
            for group in groups
            for leaf in normalizer.leaf_templates(group["template"])
            if leaf[1] != "constants"
        }
        if not used <= original_counts.keys():
            raise ValueError("unproven external source")
        inputs = {name: original_counts[name] for name in sorted(used)}
        result = normalizer.metadata(head.export(shadow, groups, count, path, inputs))
        result.update(
            inputs=inputs,
            shared_cuts={
                "enabled": False,
                "reason": reason,
                "fanout_threshold": fanout_threshold,
                "probe_nodes": probe_nodes,
            },
        )
        return result

    if not probe:
        return ordinary("no high-fanout nonleaf expression in bounded probe")
    selected, order, fan, raw_nodes = _discover(roots, fanout_threshold)
    if not selected:
        return ordinary("no high-fanout nonleaf expression")
    levels = _levels(selected, order)
    replacements = {}
    source_counts = dict(original_counts)
    stages = []
    summaries = []

    class StageShadow:
        def __init__(self, exprs):
            self.exprs = exprs
            self.constants = shadow.constants
            self.approximation_pcs = shadow.approximation_pcs
            self.source_counts = source_counts

        def get_mem(self, index, size):
            if size != 4 or index % 4:
                raise ValueError("invalid cut-stage scalar read")
            return (self.exprs[index // 4],)

    with tempfile.TemporaryDirectory(
        prefix="legacy-cnn-ssa-cuts-", dir=path.parent
    ) as temporary:
        temporary = Path(temporary)

        def stage(label, exprs):
            fake = StageShadow(exprs)
            begin = time.perf_counter()
            groups = normalizer.output(fake, 0, len(exprs))
            normalized = time.perf_counter() - begin
            used = {
                leaf[1]
                for group in groups
                for leaf in normalizer.leaf_templates(group["template"])
                if leaf[1] != "constants"
            }
            if not used <= source_counts.keys():
                raise ValueError("unproven cut-stage source")
            component = temporary / (label + ".onnx")
            begin = time.perf_counter()
            summary = normalizer.metadata(
                head.export(
                    fake,
                    groups,
                    len(exprs),
                    component,
                    {name: source_counts[name] for name in sorted(used)},
                )
            )
            exported = time.perf_counter() - begin
            summaries.append(
                {
                    "name": label,
                    "outputs": len(exprs),
                    "normalization_seconds": normalized,
                    "export_seconds": exported,
                    "normalization_stats": dict(fake.normalization_stats),
                    **summary,
                }
            )
            stages.append((label, component))

        for i, level in enumerate(levels):
            label = f"__ssa_cut_stage_{i}"
            if label in original_counts:
                raise ValueError("reserved cut source name collision")
            stage(
                label, [_substitute(selected[key], replacements, key) for key in level]
            )
            source_counts[label] = len(level)
            for j, key in enumerate(level):
                replacements[key] = ("leaf", label, (j,))
        stage("final_output", [_substitute(root, replacements) for root in roots])
        inputs, operators, node_count = _merge(stages, path, original_counts, count)
    statistics = {
        "format": "shared_raw_DAG_cuts_v1",
        "outputs": count,
        "raw_union_nodes": raw_nodes,
        "selected_cut_nodes": len(selected),
        "cut_level_counts": [len(level) for level in levels],
        "fanout_threshold": fanout_threshold,
        "selected_cut_operations": dict(Counter(expr[0] for expr in selected.values())),
        "selected_fanout_min": min(fan.values()),
        "selected_fanout_max": max(fan.values()),
        "probe_nodes": probe_nodes,
        "original_source_inputs": list(inputs),
        "temporary_cut_inputs_external": False,
        "wall_seconds": time.perf_counter() - started,
    }
    shadow.normalization_stats = statistics
    return {
        "inputs": inputs,
        "nodes": node_count,
        "standard_ops": dict(operators),
        "constant_scalars": len(shadow.constants),
        "recipe_count": sum(summary["recipe_count"] for summary in summaries),
        "approximation_pcs": shadow.approximation_pcs,
        "approximation_policy": "rcp/rsqrt -> standard Div/Sqrt; ordered arithmetic retained",
        "shared_cuts": {"enabled": True, **statistics},
        "cut_stages": summaries,
        "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
