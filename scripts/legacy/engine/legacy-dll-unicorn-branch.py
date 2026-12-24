"""Execute fused x86 in Unicorn and lower live SSE shadow expressions to ONNX."""

from __future__ import annotations

import hashlib
import struct
from collections import Counter
from pathlib import Path

import capstone as cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG
from unicorn import x86_const as x

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
BASE = 0x180000000
TABLE, STACK, BUFS, STRIDE = 0x2000000000, 0x3000000000, 0x4000000000, 0x4000000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Closed(RuntimeError):
    pass


def canonical(name):
    return {
        "eax": "rax",
        "ebx": "rbx",
        "ecx": "rcx",
        "edx": "rdx",
        "esi": "rsi",
        "edi": "rdi",
        "ebp": "rbp",
        "esp": "rsp",
    }.get(
        name,
        name[:-1] if name.startswith("r") and name[-1:] in ("d", "w", "b") else name,
    )


class Shadow:
    """Vector shadow with exact 16-byte memory cells and overwriting generations.

    None is a proven constant, False means unproven. Symbolic vectors are trees.
    Constants are read from the actual Unicorn register/memory after execution;
    their original operations and PCs are counted separately (constant folding).
    """

    def __init__(self, uc, sections, ensure=None):
        self.uc, self.sections, self.ensure = uc, sections, ensure
        self.active = False
        self.xmm, self.mem, self.generations = {}, {}, Counter()
        self.sources = []
        self.constants, self.constant_ids = [], {}
        self.counts, self.pcs, self.stores = Counter(), {}, Counter()
        self.int_taint, self.flags_taint, self.int_memory_taint = {}, False, {}
        self.branch_counts = Counter()
        self.last_sse_store = None
        self.instructions = 0
        self.leaf_reads = Counter()
        self.constant_origins, self.memory_writers, self.register_writers = {}, {}, {}

    def reg(self, name):
        return self.uc.reg_read(getattr(x, "UC_X86_REG_" + name.upper()))

    def addr(self, ins, op):
        m = op.mem
        if any(
            self.int_taint.get(canonical(ins.reg_name(r)), False)
            for r in (m.base, m.index)
            if r
        ):
            raise Closed(f"data-dependent effective address at {hex(ins.address)}")
        b = (
            ins.address + ins.size
            if m.base == cs.x86.X86_REG_RIP
            else self.reg(ins.reg_name(m.base))
            if m.base
            else 0
        )
        i = self.reg(ins.reg_name(m.index)) if m.index else 0
        return (b + i * m.scale + m.disp) & ((1 << 64) - 1)

    def pe(self, addr, size):
        return any(
            BASE + s["va"] <= addr and addr + size <= BASE + s["va"] + s["raw_size"]
            for s in self.sections
        )

    def constant(self, payload, origin=None):
        indices = []
        for (bits,) in struct.iter_unpack("<I", payload):
            if bits not in self.constant_ids:
                self.constant_ids[bits] = len(self.constants)
                self.constants.append(bits)
            indices.append(self.constant_ids[bits])
        if origin:
            key = repr(origin)
            if key not in self.constant_origins:
                self.constant_origins[key] = {
                    **origin,
                    "read_count": 0,
                    "pool_indices": set(),
                }
            self.constant_origins[key]["read_count"] += 1
            self.constant_origins[key]["pool_indices"].update(indices)
        return ("leaf", "constants", tuple(indices))

    def get_mem(self, addr, size=16):
        if size != 16 or addr % 4 or (self.active and addr % 16):
            raise Closed(f"unsupported shadow read width/alignment {hex(addr)} {size}")
        if self.active:
            for name, start, length in self.sources:
                if (
                    start <= addr
                    and addr + size <= start + length
                    and (addr not in self.mem or self.mem[addr][0] == "source")
                ):
                    self.leaf_reads[name] += 1
                    offset = (addr - start) // 4
                    return ("leaf", name, tuple(range(offset, offset + 4)))
        val = self.mem.get(addr, (0, None if self.pe(addr, size) else False))[1]
        if self.active and val is None:
            if self.ensure:
                self.ensure(addr, size)
            return self.constant(
                bytes(self.uc.mem_read(addr, size)),
                {
                    "kind": "PE_read"
                    if self.pe(addr, size)
                    else "proven_constant_store",
                    "address": hex(addr),
                    "producer_pc": self.memory_writers.get(addr),
                },
            )
        if self.active and val is False:
            raise Closed(f"unproven memory dependency {hex(addr)}")
        return val

    def get(self, ins, op):
        if op.type == X86_OP_MEM:
            return self.get_mem(self.addr(ins, op), op.size)
        if op.type != X86_OP_REG or not ins.reg_name(op.reg).startswith("xmm"):
            raise Closed(f"unsupported vector operand {ins.mnemonic} {ins.op_str}")
        name = ins.reg_name(op.reg)
        v = self.xmm.get(name, False)
        if self.active and v is None:
            return self.constant(
                int(self.reg(name)).to_bytes(16, "little"),
                {
                    "kind": "proven_constant_register",
                    "register": name,
                    "producer_pc": self.register_writers.get(name),
                },
            )
        if self.active and v is False:
            raise Closed(f"unproven register dependency {name} at {hex(ins.address)}")
        return v

    def put(self, ins, op, value):
        if op.type == X86_OP_REG:
            self.xmm[ins.reg_name(op.reg)] = value
            self.register_writers[ins.reg_name(op.reg)] = hex(ins.address)
        else:
            addr = self.addr(ins, op)
            if (op.size != 16 or addr % 16) and not self.active:
                for cell in range(addr & ~15, (addr + op.size + 15) & ~15, 16):
                    self.generations[cell] += 1
                    self.mem[cell] = (self.generations[cell], False)
                    self.memory_writers[cell] = hex(ins.address)
                self.last_sse_store = (ins.address, addr, op.size)
                return
            if op.size != 16 or addr % 16:
                raise Closed(
                    f"unsupported shadow store alignment/width {hex(addr)} {op.size}"
                )
            self.generations[addr] += 1
            self.mem[addr] = (self.generations[addr], value)
            self.memory_writers[addr] = hex(ins.address)
            self.last_sse_store = (ins.address, addr, op.size)
            if self.active:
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
        # Integer writes do not inherit a previous floating-point generation.
        for cell in range(addr & ~15, (addr + size + 15) & ~15, 16):
            self.generations[cell] += 1
            self.mem[cell] = (self.generations[cell], False)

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
            if (
                mn in ("xorps", "pxor")
                and ops[0].type == X86_OP_REG
                and ops[1].type == X86_OP_REG
                and ops[0].reg == ops[1].reg
            ):
                # The executing instruction will make the concrete register zero.
                self.put(ins, ops[0], None)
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
            ):
                args = [
                    self.get(ins, o)
                    for o in (ops[1:] if mn in ("rsqrtps", "sqrtps") else ops)
                ]
                if not self.active:
                    value = None if all(v is None for v in args) else False
                elif all(v[0] == "leaf" and v[1] == "constants" for v in args):
                    value = None
                elif mn in ("rsqrtps", "sqrtps"):
                    raise Closed(
                        "data-dependent sqrt/rsqrt is not supported by this exact lane subset"
                    )
                else:
                    value = (mn[:-2], *args)
                self.put(ins, ops[0], value)
                return
            # Pre-interval unsupported SIMD does not become a constant by accident.
            if not self.active:
                if ops and ops[0].type == X86_OP_REG:
                    name = ins.reg_name(ops[0].reg)
                    if name.startswith("xmm"):
                        self.xmm[name] = False
                    else:
                        self.int_taint[canonical(name)] = True
                elif ops and ops[0].type == X86_OP_MEM:
                    self.put(ins, ops[0], False)
                self.flags_taint = True
                return
            raise Closed(f"unsupported executed SIMD {hex(address)} {mn} {ins.op_str}")
        allowed_scalar = {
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
        if mn not in allowed_scalar and mn not in {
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
        }:
            raise Closed(
                f"unsupported executed scalar {hex(address)} {mn} {ins.op_str}"
            )
        # Concrete effective addresses are used, but data-dependent control flow
        # is rejected. GPR taint follows non-stack/non-table numeric loads.
        src_taint = False
        for o in ops:
            if o.type == X86_OP_REG:
                src_taint |= self.int_taint.get(canonical(ins.reg_name(o.reg)), False)
            elif o.type == X86_OP_MEM and mn != "lea":
                a = self.addr(ins, o)
                src_taint |= (
                    BUFS <= a < BUFS + STRIDE * 1024
                ) or self.int_memory_taint.get(a, False)
        if mn in ("mov", "movabs") and ops and ops[0].type == X86_OP_MEM:
            self.int_memory_taint[self.addr(ins, ops[0])] = src_taint
        if mn in ("mov", "movabs", "lea") and ops and ops[0].type == X86_OP_REG:
            name = canonical(ins.reg_name(ops[0].reg))
            if mn == "lea":
                value = any(
                    self.int_taint.get(canonical(ins.reg_name(r)), False)
                    for r in (ops[1].mem.base, ops[1].mem.index)
                    if r
                )
            elif len(ops) > 1 and ops[1].type == X86_OP_IMM:
                value = False
            elif len(ops) > 1 and ops[1].type == X86_OP_REG:
                value = self.int_taint.get(canonical(ins.reg_name(ops[1].reg)), False)
            else:
                value = src_taint
            self.int_taint[name] = value
        if mn in (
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
            if (
                mn == "xor"
                and len(ops) == 2
                and ops[0].type == X86_OP_REG
                and ops[1].type == X86_OP_REG
                and ops[0].reg == ops[1].reg
            ):
                src_taint = False
            self.flags_taint = src_taint
            if mn not in ("cmp", "test") and ops and ops[0].type == X86_OP_REG:
                self.int_taint[canonical(ins.reg_name(ops[0].reg))] = src_taint
        if mn == "jmp" and (not ops or ops[0].type != X86_OP_IMM):
            raise Closed("indirect jump is unsupported")
        if mn.startswith("j") and mn != "jmp":
            self.branch_counts[address] += 1
            if self.flags_taint:
                raise Closed(f"data-dependent branch {hex(address)}")

    def activate(self, sources):
        self.active = True
        self.sources = sources
        occupied = set()
        for name, addr, length in sources:
            if addr % 16 or length % 16:
                raise Closed("unaligned source range")
            for cell in range(addr, addr + length, 16):
                if cell in occupied:
                    raise Closed("overlapping source ranges")
                occupied.add(cell)
                self.generations[cell] += 1
                self.mem[cell] = ("source", None)
        self.instructions = 0
        self.counts.clear()
        self.pcs.clear()
        self.stores.clear()
        self.branch_counts.clear()
