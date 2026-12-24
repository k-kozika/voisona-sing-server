"""Machine-discovered SSE head extension, shared by the generic root tracer.

No model names, instruction addresses, channel counts or parameter addresses are
encoded here. Numeric leaves must originate from root input, NN producers or
proven constants. Approximate reciprocal instructions lower to standard Div/Sqrt;
the original residual refinement operations are retained.
"""

from __future__ import annotations

import hashlib
import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

DOCS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "generic_heads_fulltrace", DOCS / "legacy-dll-cnn1-full-trace.py"
)
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)
Closed = full.Closed


class Shadow(full.Shadow):
    """Extend the fail-closed scalar lane SSA with reviewed numeric/mask ops."""

    def __init__(self, *args):
        super().__init__(*args)
        self.approximation_pcs = {}
        self.gpr_wide = {}

    def bits(self, e):
        if e is None:
            return 0
        if isinstance(e, tuple) and e[:2] == ("leaf", "constants"):
            return self.constants[e[2][0]]
        return None

    def zero(self):
        return self.constant(bytes(4), {"kind": "SSE_zero_semantics"})[0]

    def call_clobbers(self):
        super().call_clobbers()
        for name in ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11"):
            self.gpr_wide.pop(name, None)

    def summarize_math(self, name, pc):
        """Known named C math helper; return concrete float32 for emulator ABI."""
        if name not in ("floorf", "ceilf"):
            raise Closed("unsupported math helper " + name)
        raw = int(self.reg("xmm0")).to_bytes(16, "little")
        expression = self.xmm.get("xmm0", (False,) * 4)[0]
        if expression is False:
            raise Closed("unknown math helper argument")
        if expression is None:
            expression = self.constant(
                raw[:4], {"kind": "proven_constant_math_argument", "pc": hex(pc)}
            )[0]
        concrete = np.frombuffer(raw[:4], "<f4")[0]
        kind = "floor" if name.startswith("floor") else "ceil"
        result = np.float32(
            np.floor(concrete) if kind == "floor" else np.ceil(concrete)
        )
        self.call_clobbers()
        self.xmm["xmm0"] = ((kind, expression), False, False, False)
        self.register_writers["xmm0"] = hex(pc)
        self.pcs[hex(pc)] = "named math helper " + name
        return result

    @staticmethod
    def predicate(e):
        return isinstance(e, tuple) and e[0] in (
            "less",
            "le",
            "equal",
            "not",
            "or_bool",
            "and_bool",
            "isnan",
        )

    def bitop(self, mn, a, b):
        if a is False or b is False:
            raise Closed("unknown SIMD bit operand")
        aa, bb = self.bits(a), self.bits(b)
        if aa is not None and bb is not None:
            return None
        if mn in ("andps", "pand"):
            if aa == 0 or bb == 0:
                return self.zero()
            if aa == 0xFFFFFFFF:
                return b
            if bb == 0xFFFFFFFF:
                return a
            if aa == 0x7FFFFFFF:
                return ("abs", b)
            if bb == 0x7FFFFFFF:
                return ("abs", a)
            if self.predicate(a):
                return ("masked", a, b)
            if self.predicate(b):
                return ("masked", b, a)
        elif mn in ("andnps", "pandn"):
            if aa == 0:
                return b
            if aa == 0xFFFFFFFF or bb == 0:
                return self.zero()
            if self.predicate(a):
                return ("masked", ("not", a), b)
        elif mn in ("orps", "por"):
            if aa == 0:
                return b
            if bb == 0:
                return a
            if a == b:
                return a
            if a[0] == "masked" and b[0] == "masked":
                pa, pb = a[1], b[1]
                if pb == ("not", pa):
                    return ("where", pa, a[2], b[2])
                if pa == ("not", pb):
                    return ("where", pb, b[2], a[2])
            if self.predicate(a) and self.predicate(b):
                return ("or_bool", a, b)
        elif mn in ("xorps", "pxor"):
            if aa == 0:
                return b
            if bb == 0:
                return a
            if aa == 0x80000000:
                return ("neg", b)
            if bb == 0x80000000:
                return ("neg", a)
            if aa == 0xFFFFFFFF and self.predicate(b):
                return ("not", b)
            if bb == 0xFFFFFFFF and self.predicate(a):
                return ("not", a)
        raise Closed(f"unsupported numeric bit operation {mn}: {aa!r}, {bb!r}")

    def step(self, uc, address, size, ins):
        mn, ops = ins.mnemonic, ins.operands
        if mn in ("cvttss2si", "cvttps2dq"):
            self.instructions += 1
            self.counts[mn] += 1
            self.pcs[hex(address)] = mn + " " + ins.op_str
            values = self.get(ins, ops[1])
            values = values[:1] if mn == "cvttss2si" else values
            result = tuple(
                None
                if self.constant_expr(e)
                else ("int_trunc", e)
                if e is not False
                else False
                for e in values
            )
            if mn == "cvttss2si":
                key = full.core.canonical(ins.reg_name(ops[0].reg))
                self.gpr_bits[key] = result[0]
                self.int_taint[key] = not self.constant_expr(result[0])
            else:
                self.put(ins, ops[0], result)
            return
        if (
            mn in ("shl", "add")
            and len(ops) == 2
            and ops[0].type == X86_OP_REG
            and ops[0].size == 4
            and ops[1].type == X86_OP_IMM
        ):
            key = full.core.canonical(ins.reg_name(ops[0].reg))
            e = self.gpr_bits.get(key)
            kind = e[0] if isinstance(e, tuple) else None
            if mn == "shl" and ops[1].imm == 23 and kind == "int_trunc":
                value = ("exponent_shift", e)
            elif mn == "add" and ops[1].imm == 0x3F800000 and kind == "exponent_shift":
                value = ("pow2bits", e[1])
            else:
                value = None
            if value is not None:
                self.instructions += 1
                self.scalar_step(ins)
                self.gpr_bits[key] = value
                return
        if mn in ("pslld", "paddd"):
            self.instructions += 1
            self.counts[mn] += 1
            self.pcs[hex(address)] = mn + " " + ins.op_str
            left = self.get(ins, ops[0])
            out = []
            right = self.get(ins, ops[1]) if mn == "paddd" else (None,) * 4
            for a, b in zip(left, right):
                kind = a[0] if isinstance(a, tuple) else None
                if self.constant_expr(a) and (mn == "pslld" or self.constant_expr(b)):
                    out.append(None)
                elif mn == "pslld" and ops[1].imm == 23 and kind == "int_trunc":
                    out.append(("exponent_shift", a))
                elif (
                    mn == "paddd"
                    and kind == "exponent_shift"
                    and self.bits(b) == 0x3F800000
                ):
                    out.append(("pow2bits", a[1]))
                elif (
                    mn == "paddd"
                    and isinstance(b, tuple)
                    and b[0] == "exponent_shift"
                    and self.bits(a) == 0x3F800000
                ):
                    out.append(("pow2bits", b[1]))
                else:
                    raise Closed(
                        "unsupported integer-vector numeric construction " + mn
                    )
            self.put(ins, ops[0], tuple(out))
            return
        if mn in ("movapd", "movupd"):
            self.instructions += 1
            self.counts[mn] += 1
            self.pcs[hex(address)] = mn + " " + ins.op_str
            self.put(ins, ops[0], self.get(ins, ops[1]))
            return
        # Packed float constants are also transported as literal integer qwords.
        # Track their bits without allowing numeric data to taint an address.
        if mn in ("mov", "movabs") and len(ops) == 2 and ops[0].size == 8:
            dst, src = ops
            value = None
            if src.type == X86_OP_IMM:
                value = self.constant(
                    (src.imm & ((1 << 64) - 1)).to_bytes(8, "little"),
                    {"kind": "instruction_immediate", "pc": hex(address)},
                )
            elif src.type == X86_OP_REG:
                value = self.gpr_wide.get(full.core.canonical(ins.reg_name(src.reg)))
            elif src.type == X86_OP_MEM:
                addr = self.addr(ins, src)
                if all(
                    addr + i * 4 in self.mem or self.pe(addr + i * 4, 4)
                    for i in range(2)
                ):
                    value = self.get_mem(addr, 8, allow_unknown=True)
            result = super().step(uc, address, size, ins)
            if dst.type == X86_OP_REG:
                self.gpr_wide[full.core.canonical(ins.reg_name(dst.reg))] = value
            elif value is not None:
                addr = self.addr(ins, dst)
                for i, e in enumerate(value):
                    self.mem[addr + i * 4] = e
                    self.memory_writers[addr + i * 4] = hex(address)
                self.pending_store = (address, addr, value)
            return result
        unary = mn in ("rcpps", "rcpss", "rsqrtps", "rsqrtss", "sqrtps", "sqrtss")
        bitwise = mn in (
            "andps",
            "andnps",
            "orps",
            "xorps",
            "pand",
            "pandn",
            "por",
            "pxor",
        )
        compare = mn.startswith("cmp") and mn.endswith(("ps", "ss"))
        if unary or bitwise or compare:
            if (
                bitwise
                and ops[0].type == X86_OP_REG
                and ops[1].type == X86_OP_REG
                and ops[0].reg == ops[1].reg
                and mn in ("xorps", "pxor")
            ):
                return super().step(uc, address, size, ins)
            self.instructions += 1
            self.counts[mn] += 1
            self.pcs[hex(address)] = mn + " " + ins.op_str
            scalar = mn.endswith("ss")

            def operand(o):
                if scalar and o.type == X86_OP_MEM:
                    return self.get_mem(self.addr(ins, o), 4)
                v = self.get(ins, o)
                return v[:1] if scalar else v

            values = [operand(o) for o in (ops[1:2] if unary else ops[:2])]
            out = []
            for args in zip(*values):
                if any(e is False for e in args):
                    raise Closed(f"unknown SIMD dependency at {address:x}")
                if all(self.constant_expr(e) for e in args):
                    out.append(None)
                    continue
                if unary:
                    kind = (
                        "rsqrt"
                        if mn.startswith("rsqrt")
                        else "rcp"
                        if mn.startswith("rcp")
                        else "sqrt"
                    )
                    out.append((kind, args[0]))
                    if kind != "sqrt":
                        self.approximation_pcs[hex(address)] = (
                            mn
                            + " -> "
                            + ("Div(1,Sqrt(x))" if kind == "rsqrt" else "Div(1,x)")
                        )
                elif bitwise:
                    out.append(self.bitop(mn, *args))
                else:
                    predicate = mn[3:-2]
                    if predicate == "":
                        predicate = {
                            0: "eq",
                            1: "lt",
                            2: "le",
                            3: "unord",
                            4: "neq",
                            5: "nlt",
                            6: "nle",
                            7: "ord",
                        }.get(ops[2].imm & 7, "unsupported")
                    a, b = args
                    if predicate in ("lt", "le", "eq"):
                        out.append(
                            ({"lt": "less", "le": "le", "eq": "equal"}[predicate], a, b)
                        )
                    elif predicate in ("nlt", "nle", "neq"):
                        out.append(
                            (
                                "not",
                                (
                                    {"nlt": "less", "nle": "le", "neq": "equal"}[
                                        predicate
                                    ],
                                    a,
                                    b,
                                ),
                            )
                        )
                    else:
                        raise Closed("unsupported comparison " + mn)
            if scalar:
                out += list(self.xmm.get(ins.reg_name(ops[0].reg), (False,) * 4)[1:])
            self.put(ins, ops[0], tuple(out))
            return
        if mn in ("movhlps", "movlhps", "pshufd", "unpcklpd", "unpckhpd"):
            self.instructions += 1
            self.counts[mn] += 1
            self.pcs[hex(address)] = mn + " " + ins.op_str
            a, b = self.get(ins, ops[0]), self.get(ins, ops[1])
            if mn == "movhlps":
                v = b[2:] + a[2:]
            elif mn == "movlhps" or mn == "unpcklpd":
                v = a[:2] + b[:2]
            elif mn == "unpckhpd":
                v = a[2:] + b[2:]
            else:
                v = tuple(b[(ops[2].imm >> (2 * i)) & 3] for i in range(4))
            self.put(ins, ops[0], v)
            return
        if (
            ops
            and ops[0].type == X86_OP_REG
            and not ins.reg_name(ops[0].reg).startswith("xmm")
            and mn not in ("cmp", "test", "push")
        ):
            self.gpr_wide.pop(full.core.canonical(ins.reg_name(ops[0].reg)), None)
        return super().step(uc, address, size, ins)


def leaf_templates(t):
    if t[0] == "leaf":
        return [t]
    return [leaf for v in t[1:] for leaf in leaf_templates(v)]


def export(shadow, groups, count, path, input_counts, output_name="final_output"):
    """Export only standard ONNX operators from the proven lane expressions."""
    nodes = []
    initializers = []
    seq = 0

    def name(prefix="v"):
        nonlocal seq
        seq += 1
        return f"{prefix}_{seq}"

    def const(a, prefix="constant"):
        n = name(prefix)
        initializers.append(nh.from_array(np.asarray(a), n))
        return n

    def op(kind, *args, **attrs):
        n = name()
        nodes.append(h.make_node(kind, list(args), [n], **attrs))
        return n

    initializers.append(
        nh.from_array(np.array(shadow.constants, dtype="<u4").view("<f4"), "constants")
    )
    one = const(np.array(1, "f4"))
    zero = const(np.array(0, "f4"))
    indices_cache = {}
    ordered = []
    dest = []
    for g in groups:
        gathered = []
        for indices in g["leaves"]:
            arr = np.asarray(indices, "i8")
            key = hashlib.sha256(arr.tobytes()).digest()
            if key not in indices_cache:
                if len(arr) > 1 and np.all(np.diff(arr) == 1):
                    indices_cache[key] = op(
                        "Range",
                        const(np.array(arr[0], "i8")),
                        const(np.array(arr[-1] + 1, "i8")),
                        const(np.array(1, "i8")),
                    )
                else:
                    period = next(
                        (
                            p
                            for p in (
                                1,
                                4,
                                8,
                                16,
                                32,
                                64,
                                128,
                                256,
                                512,
                                1024,
                                2048,
                                4096,
                            )
                            if len(arr) % p == 0
                            and np.array_equal(
                                arr.reshape(-1, p),
                                np.broadcast_to(arr[:p], (len(arr) // p, p)),
                            )
                        ),
                        None,
                    )
                    indices_cache[key] = (
                        op(
                            "Tile",
                            const(arr[:period]),
                            const(np.array([len(arr) // period], "i8")),
                        )
                        if period is not None and period < len(arr)
                        else const(arr, "indices")
                    )
            gathered.append(indices_cache[key])
        cache = {}
        node_cache = {}

        def lower(t, cache=cache, node_cache=node_cache, gathered=gathered):
            identity = id(t)
            if identity in node_cache:
                return node_cache[identity]
            kind = t[0]
            # Lane templates number occurrences separately. Canonicalize by
            # the actual source/index tensor so shared polynomial subtrees
            # remain shared in ONNX rather than being duplicated per use.
            if kind == "leaf":
                key = (kind, t[1], gathered[t[2]])
                if key in cache:
                    node_cache[identity] = cache[key]
                    return cache[key]
                out = op("Gather", t[1], gathered[t[2]], axis=0)
            else:
                a = [lower(e) for e in t[1:]]
                key = (kind, *a)
                if key in cache:
                    node_cache[identity] = cache[key]
                    return cache[key]
                mapping = {
                    "add": "Add",
                    "sub": "Sub",
                    "mul": "Mul",
                    "max": "Max",
                    "min": "Min",
                    "div": "Div",
                    "sqrt": "Sqrt",
                    "abs": "Abs",
                    "neg": "Neg",
                    "less": "Less",
                    "le": "LessOrEqual",
                    "equal": "Equal",
                    "not": "Not",
                    "or_bool": "Or",
                    "and_bool": "And",
                    "where": "Where",
                    "floor": "Floor",
                    "ceil": "Ceil",
                }
                if kind == "rcp":
                    out = op("Div", one, a[0])
                elif kind == "rsqrt":
                    out = op("Div", one, op("Sqrt", a[0]))
                elif kind == "int_trunc":
                    out = op(
                        "Where",
                        op("Less", a[0], zero),
                        op("Ceil", a[0]),
                        op("Floor", a[0]),
                    )
                elif kind == "pow2bits":
                    # Exact meaning of ((int32(trunc(x)) << 23)+0x3f800000)
                    # reinterpreted as float, including sign and exponent wrap.
                    inrange = op(
                        "And",
                        op("GreaterOrEqual", a[0], const(np.array(-2147483648, "f4"))),
                        op("Less", a[0], const(np.array(2147483648, "f4"))),
                    )
                    numeric = op(
                        "Where", inrange, a[0], const(np.array(-2147483648, "f4"))
                    )
                    integer = op("Cast", numeric, to=T.INT64)
                    word = op(
                        "Mod",
                        op("Add", integer, const(np.array(127, "i8"))),
                        const(np.array(512, "i8")),
                        fmod=0,
                    )
                    exponent = op("Mod", word, const(np.array(256, "i8")), fmod=0)
                    signed = op(
                        "Where",
                        op("GreaterOrEqual", word, const(np.array(256, "i8"))),
                        const(np.array(-1, "f4")),
                        one,
                    )
                    power = op(
                        "Pow",
                        const(np.array(2, "f4")),
                        op(
                            "Sub",
                            op("Cast", exponent, to=T.FLOAT),
                            const(np.array(127, "f4")),
                        ),
                    )
                    power = op(
                        "Where",
                        op("Equal", exponent, const(np.array(0, "i8"))),
                        zero,
                        power,
                    )
                    power = op(
                        "Where",
                        op("Equal", exponent, const(np.array(255, "i8"))),
                        const(np.array(np.inf, "f4")),
                        power,
                    )
                    out = op("Mul", signed, power)
                elif kind == "masked":
                    out = op("Where", a[0], a[1], zero)
                elif kind in mapping:
                    out = op(mapping[kind], *a)
                else:
                    raise Closed("unsupported ONNX expression " + kind)
            cache[key] = out
            node_cache[identity] = out
            return out

        ordered.append(lower(g["template"]))
        dest.extend(g["destinations"])
    if len(groups) == 1 and dest == list(range(count)):
        nodes.append(h.make_node("Identity", ordered, [output_name]))
    else:
        joined = op("Concat", *ordered, axis=0)
        nodes.append(
            h.make_node(
                "ScatterND",
                [
                    const(np.zeros(count, "f4")),
                    const(np.array(dest, "i8").reshape(-1, 1)),
                    joined,
                ],
                [output_name],
            )
        )
    model = h.make_model(
        h.make_graph(
            nodes,
            "machine_discovered_SSE_numeric_head",
            [
                h.make_tensor_value_info(n, T.FLOAT, [c])
                for n, c in input_counts.items()
            ],
            [h.make_tensor_value_info(output_name, T.FLOAT, [count])],
            initializers,
        ),
        opset_imports=[h.make_opsetid("", 18)],
        producer_name="generic original-x86 lane SSA",
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return {
        "nodes": len(nodes),
        "standard_ops": dict(Counter(n.op_type for n in nodes)),
        "recipe_count": len(groups),
        "constant_scalars": len(shadow.constants),
        "approximation_pcs": shadow.approximation_pcs,
        "approximation_policy": "rcp/rsqrt -> standard Div/Sqrt; original refinement arithmetic retained",
        "recipes": [
            {
                "expression": g["template"],
                "output_scalars": len(g["destinations"]),
                "leaf_sources": [t[1] for t in leaf_templates(g["template"])],
            }
            for g in groups
        ],
    }


def capture_final(shadow, addr, count, path):
    groups = shadow.output(addr, count)
    used = {
        t[1]
        for g in groups
        for t in leaf_templates(g["template"])
        if t[1] != "constants"
    }
    inputs = {s: shadow.source_counts[s] for s in sorted(used)}
    return {
        "inputs": inputs,
        "output_name": "final_output",
        "input_count": count,
        **export(shadow, groups, count, path, inputs),
    }
