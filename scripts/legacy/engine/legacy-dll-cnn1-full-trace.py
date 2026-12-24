"""Persistent scalar-lane memory SSA from one executed ChisA JP CNN1 root.

Known Conv/MatMul calls are concrete native summaries during extraction only.
Each call input becomes a standard ONNX recipe whose only variable leaves are
root_input and automatically numbered earlier NN outputs. No per-window source
selection and no native target array can enter an exported recipe.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
spec = importlib.util.spec_from_file_location(
    "branch", DOCS / "legacy-dll-unicorn-branch.py"
)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
BASE, TABLE, STACK, BUFS, STRIDE = (
    core.BASE,
    core.TABLE,
    core.STACK,
    core.BUFS,
    core.STRIDE,
)
Closed = core.Closed


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Shadow(core.Shadow):
    """4-byte cells; None proven constant, False unknown, tuples expressions."""

    def __init__(self, *a):
        super().__init__(*a)
        self.active = True
        self.gpr_bits = {}
        self.source_counts = {}
        self.pending_store = None

    def constant(self, payload, origin=None):
        e = super().constant(payload, origin)
        return tuple(("leaf", "constants", (i,)) for i in e[2])

    def mark_source(self, name, addr, count):
        if addr % 4:
            raise Closed("source is not float aligned")
        self.source_counts[name] = count
        for i in range(count):
            self.mem[addr + i * 4] = ("leaf", name, (i,))

    def get_mem(self, addr, size=16, allow_unknown=False):
        if addr % 4 or size % 4:
            raise Closed(f"unsupported read {addr:x} {size}")
        result = []
        for p in range(addr, addr + size, 4):
            val = self.mem.get(p, None if self.pe(p, 4) else False)
            if val is False and not allow_unknown:
                raise Closed(f"unproven memory dependency {hex(p)}")
            if val is None:
                if self.ensure:
                    self.ensure(p, 4)
                val = self.constant(
                    bytes(self.uc.mem_read(p, 4)),
                    {
                        "kind": "PE_read" if self.pe(p, 4) else "proven_constant_store",
                        "address": hex(p),
                        "producer_pc": self.memory_writers.get(p),
                    },
                )[0]
            result.append(val)
        return tuple(result)

    def get(self, ins, op):
        if op.type == X86_OP_MEM:
            return self.get_mem(self.addr(ins, op), op.size, allow_unknown=True)
        name = ins.reg_name(op.reg)
        val = self.xmm.get(name, (False,) * 4)
        if name.startswith("xmm"):
            raw = None
            result = []
            for i, v in enumerate(val):
                if v is False:
                    result.append(False)
                    continue
                if v is None:
                    if raw is None:
                        raw = int(self.reg(name)).to_bytes(16, "little")
                    v = self.constant(
                        raw[i * 4 : i * 4 + 4],
                        {
                            "kind": "proven_constant_register",
                            "register": name,
                            "producer_pc": self.register_writers.get(name),
                        },
                    )[0]
                result.append(v)
            return tuple(result)
        if op.size == 4:
            v = self.gpr_bits.get(core.canonical(name), False)
            if v is False:
                raise Closed(f"unproven numeric GPR {name}")
            return (v,)
        raise Closed("unsupported vector operand " + name)

    def put(self, ins, op, value):
        if op.type == X86_OP_REG:
            name = ins.reg_name(op.reg)
            self.xmm[name] = value
            self.register_writers[name] = hex(ins.address)
        else:
            addr = self.addr(ins, op)
            if op.size % 4 or addr % 4:
                raise Closed("unsupported store width")
            if len(value) * 4 != op.size:
                raise Closed(
                    f"store width mismatch {ins.mnemonic} {len(value)} {op.size}"
                )
            for i, v in enumerate(value):
                self.mem[addr + i * 4] = v
                self.memory_writers[addr + i * 4] = hex(ins.address)
            self.last_sse_store = (ins.address, addr, op.size)
            self.stores[ins.address] += 1

    def integer_memory_write(self, uc, access, addr, size, value, unused):
        pc = self.reg("rip")
        if (
            self.last_sse_store
            and self.last_sse_store[0] == pc
            and self.last_sse_store[1] <= addr
            and addr + size <= self.last_sse_store[1] + self.last_sse_store[2]
        ):
            return
        if self.pending_store and self.pending_store[0] == pc:
            _, start, vals = self.pending_store
            if start <= addr and addr + size <= start + len(vals) * 4:
                return
        for p in range(addr & ~3, (addr + size + 3) & ~3, 4):
            self.mem[p] = False

    @staticmethod
    def constant_expr(v):
        return v is None or isinstance(v, tuple) and v[:2] == ("leaf", "constants")

    def step(self, uc, address, size, ins):
        self.instructions += 1
        ops, mn = ins.operands, ins.mnemonic
        vector = any(
            o.type == X86_OP_REG
            and ins.reg_name(o.reg).startswith(("xmm", "ymm", "zmm"))
            for o in ops
        )
        if vector:
            self.counts[mn] += 1
            self.pcs[hex(address)] = mn + " " + ins.op_str
            if mn in ("movaps", "movups", "movdqa", "movdqu"):
                self.put(ins, ops[0], self.get(ins, ops[1]))
                return
            if mn in ("movss", "movsd"):
                n = 1 if mn == "movss" else 2
                if ops[0].type == X86_OP_MEM:
                    self.put(ins, ops[0], self.get(ins, ops[1])[:n])
                    return
                src = self.get(ins, ops[1])[:n]
                old = self.xmm.get(ins.reg_name(ops[0].reg), (False,) * 4)
                # Legacy SSE memory scalar loads clear high bits; reg loads preserve.
                self.put(
                    ins,
                    ops[0],
                    src + ((None,) * (4 - n) if ops[1].type == X86_OP_MEM else old[n:]),
                )
                return
            if (
                mn in ("xorps", "pxor")
                and ops[0].type == X86_OP_REG
                and ops[1].type == X86_OP_REG
                and ops[0].reg == ops[1].reg
            ):
                self.put(ins, ops[0], (None,) * 4)
                return
            if mn in (
                "addps",
                "subps",
                "mulps",
                "maxps",
                "minps",
                "divps",
                "rsqrtps",
                "sqrtps",
                "rcpps",
                "addss",
                "subss",
                "mulss",
                "divss",
                "maxss",
                "minss",
                "sqrtss",
                "rsqrtss",
                "rcpss",
            ):
                unary = mn.startswith(("sqrt", "rsqrt", "rcp"))
                scalar = mn.endswith("ss")
                if scalar:
                    # Scalar instructions do not read the high lanes of memory.
                    vals = []
                    for o in ops[1:] if unary else ops:
                        if o.type == X86_OP_MEM:
                            vals.append(self.get_mem(self.addr(ins, o), 4))
                        else:
                            vals.append(self.get(ins, o)[:1])
                else:
                    vals = [self.get(ins, o) for o in (ops[1:] if unary else ops)]
                result = []
                for args in zip(*vals):
                    if any(a is False for a in args):
                        raise Closed(f"unproven SIMD argument {address:x} {mn}")
                    if all(self.constant_expr(a) for a in args):
                        result.append(None)
                    elif unary:
                        raise Closed("variable approximate/sqrt op " + mn)
                    else:
                        result.append((mn[:-2], *args))
                if scalar:
                    result += list(
                        self.xmm.get(ins.reg_name(ops[0].reg), (False,) * 4)[1:]
                    )
                self.put(ins, ops[0], tuple(result))
                return
            if mn == "shufps":
                a, b = self.get(ins, ops[0]), self.get(ins, ops[1])
                imm = ops[2].imm
                self.put(
                    ins,
                    ops[0],
                    (
                        a[imm & 3],
                        a[(imm >> 2) & 3],
                        b[(imm >> 4) & 3],
                        b[(imm >> 6) & 3],
                    ),
                )
                return
            if mn in ("unpcklps", "unpckhps"):
                a, b = self.get(ins, ops[0]), self.get(ins, ops[1])
                j = 0 if mn == "unpcklps" else 2
                self.put(ins, ops[0], (a[j], b[j], a[j + 1], b[j + 1]))
                return
            if mn in ("movd", "movq"):
                n = 1 if mn == "movd" else 2
                if ops[0].type == X86_OP_REG and ins.reg_name(ops[0].reg).startswith(
                    "xmm"
                ):
                    self.put(ins, ops[0], self.get(ins, ops[1])[:n] + (None,) * (4 - n))
                    return
            raise Closed(f"unsupported SIMD {address:x} {mn} {ins.op_str}")
        # Preserve exact float bitcopy through 32bit integer MOV without granting
        # numeric data permission to influence addresses or control flow.
        self.pending_store = None
        if mn in ("mov", "movabs") and len(ops) == 2:
            dst, src = ops
            if dst.type == X86_OP_REG:
                name = core.canonical(ins.reg_name(dst.reg))
                v = False
                if src.type == X86_OP_MEM and src.size == 4:
                    a = self.addr(ins, src)
                    if a in self.mem or self.pe(a, 4):
                        v = self.get_mem(a, 4)[0]
                elif src.type == X86_OP_REG and src.size == 4:
                    v = self.gpr_bits.get(core.canonical(ins.reg_name(src.reg)), False)
                self.gpr_bits[name] = v
            elif dst.type == X86_OP_MEM and dst.size == 4:
                a = self.addr(ins, dst)
                v = False
                if src.type == X86_OP_REG:
                    v = self.gpr_bits.get(core.canonical(ins.reg_name(src.reg)), False)
                elif src.type == X86_OP_IMM:
                    v = None
                self.mem[a] = v
                self.pending_store = (address, a, (v,))
        # Integer arithmetic changes float bit patterns; never retain an old copy.
        if (
            ops
            and ops[0].type == X86_OP_REG
            and mn not in ("mov", "movabs", "cmp", "test", "push")
        ):
            self.gpr_bits[core.canonical(ins.reg_name(ops[0].reg))] = False
        self.scalar_step(ins)

    def scalar_step(self, ins):
        ops, mn = ins.operands, ins.mnemonic
        jumps = {
            "jmp",
            "ja",
            "jae",
            "jb",
            "jbe",
            "je",
            "jne",
            "jg",
            "jge",
            "jl",
            "jle",
            "jo",
            "jno",
            "js",
            "jns",
            "jp",
            "jnp",
        }
        allowed = {
            "mov",
            "movabs",
            "lea",
            "cmp",
            "test",
            "add",
            "sub",
            "inc",
            "dec",
            "and",
            "or",
            "xor",
            "shl",
            "shr",
            "sar",
            "imul",
            "nop",
            "push",
            "pop",
            "ret",
            "leave",
            "endbr64",
        }
        if mn not in allowed | jumps:
            raise Closed(f"unsupported scalar {ins.address:x} {mn}")

        def numeric(op):
            if op.type == X86_OP_REG:
                return self.int_taint.get(core.canonical(ins.reg_name(op.reg)), False)
            if op.type == X86_OP_MEM:
                a = self.addr(ins, op)
                return BUFS <= a < BUFS + STRIDE * 1024 or self.int_memory_taint.get(
                    a, False
                )
            return False

        if mn in ("mov", "movabs"):
            # A MOV does not read the old destination. In particular an unknown
            # caller-saved register must not taint a restored pointer value.
            value = numeric(ops[1])
            if ops[0].type == X86_OP_REG:
                self.int_taint[core.canonical(ins.reg_name(ops[0].reg))] = value
            elif ops[0].type == X86_OP_MEM:
                self.int_memory_taint[self.addr(ins, ops[0])] = value
        elif mn == "lea":
            mem = ops[1].mem
            value = any(
                self.int_taint.get(core.canonical(ins.reg_name(r)), False)
                for r in (mem.base, mem.index)
                if r
            )
            self.int_taint[core.canonical(ins.reg_name(ops[0].reg))] = value
        elif mn in (
            "cmp",
            "test",
            "add",
            "sub",
            "inc",
            "dec",
            "and",
            "or",
            "xor",
            "shl",
            "shr",
            "sar",
            "imul",
        ):
            value = any(numeric(op) for op in ops)
            if (
                mn == "xor"
                and len(ops) == 2
                and ops[0].type == X86_OP_REG
                and ops[1].type == X86_OP_REG
                and ops[0].reg == ops[1].reg
            ):
                value = False
            self.flags_taint = value
            if mn not in ("cmp", "test") and ops[0].type == X86_OP_REG:
                self.int_taint[core.canonical(ins.reg_name(ops[0].reg))] = value
        if mn == "jmp" and (not ops or ops[0].type != X86_OP_IMM):
            raise Closed("indirect jump unsupported")
        if mn in jumps and mn != "jmp":
            self.branch_counts[ins.address] += 1
            if self.flags_taint:
                raise Closed(f"data-dependent branch {ins.address:x}")

    def call_clobbers(self):
        # Win64 caller-saved registers are not part of a void NN output summary.
        for i in range(6):
            self.xmm[f"xmm{i}"] = (False,) * 4
        for name in ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11"):
            self.gpr_bits[name] = False
            self.int_taint[name] = True
        self.flags_taint = True

    def output(self, addr, count):
        groups = {}

        def template(expr, leaves):
            if expr[0] == "leaf":
                k = len(leaves)
                leaves.append(expr)
                return ("leaf", expr[1], k)
            return (expr[0], *(template(v, leaves) for v in expr[1:]))

        for i in range(count):
            expr = self.get_mem(addr + i * 4, 4)[0]
            leaves = []
            tpl = template(expr, leaves)
            if tpl not in groups:
                groups[tpl] = {
                    "template": tpl,
                    "destinations": [],
                    "leaves": [[] for _ in leaves],
                }
            g = groups[tpl]
            g["destinations"].append(i)
            for dst, leaf in zip(g["leaves"], leaves):
                dst.extend(leaf[2])
        return list(groups.values())


def decode(dis, raw, lo):
    result = {}
    for ins in dis.disasm(raw, lo):
        names = {}
        ops = []
        for op in ins.operands:
            r = op.reg if op.type == X86_OP_REG else 0
            m = op.mem if op.type == X86_OP_MEM else None
            for rid in [r] + ([m.base, m.index] if m else []):
                if rid:
                    names[rid] = ins.reg_name(rid)
            ops.append(
                SimpleNamespace(
                    type=op.type,
                    size=op.size,
                    reg=r,
                    imm=op.imm if op.type == X86_OP_IMM else 0,
                    mem=SimpleNamespace(
                        base=m.base, index=m.index, scale=m.scale, disp=m.disp
                    )
                    if m
                    else None,
                )
            )
        result[ins.address] = SimpleNamespace(
            address=ins.address,
            size=ins.size,
            mnemonic=ins.mnemonic,
            op_str=ins.op_str,
            operands=ops,
            reg_name=names.get,
        )
    return result


def compare(a, b):
    a = np.asarray(a, dtype="<f4")
    b = np.asarray(b, dtype="<f4")
    return {
        "count": a.size,
        "max_abs_error": float(np.max(np.abs(a.astype("f8") - b), initial=0)),
        "allclose_1e-5": bool(np.allclose(a, b, atol=1e-5, rtol=1e-5)),
        "bitwise_equal": bool(np.array_equal(a.view("u4"), b.view("u4"))),
        "finite": bool(np.isfinite(a).all()),
    }
