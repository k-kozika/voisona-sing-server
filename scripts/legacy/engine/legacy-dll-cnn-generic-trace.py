"""Trace a CNN and verify the input graph for each network operation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import marshal
import mmap
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import capstone as cs
import numpy as np
import onnx
import unicorn as u
from unicorn import x86_const as x

EXECUTED_MODULE_CODE = sys._getframe().f_code
D = Path(__file__).resolve().parent
ROOT = D.parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


full = module("frozen_full", D / "legacy-dll-cnn1-full-trace.py")
core = full.core
Closed = full.Closed
BASE, TABLE, STACK, BUFS, STRIDE = (
    full.BASE,
    full.TABLE,
    full.STACK,
    full.BUFS,
    full.STRIDE,
)
sha = full.sha
compare = full.compare

GPR_ALIASES = {
    alias: stem
    for stem, aliases in {
        "rax": ("eax", "ax", "al", "ah"),
        "rbx": ("ebx", "bx", "bl", "bh"),
        "rcx": ("ecx", "cx", "cl", "ch"),
        "rdx": ("edx", "dx", "dl", "dh"),
        "rsi": ("esi", "si", "sil"),
        "rdi": ("edi", "di", "dil"),
        "rbp": ("ebp", "bp", "bpl"),
        "rsp": ("esp", "sp", "spl"),
    }.items()
    for alias in aliases
}


def canonical(name):
    return GPR_ALIASES.get(
        name,
        name[:-1] if name.startswith("r") and name[-1:] in ("d", "w", "b") else name,
    )


core.canonical = canonical


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_native(path, dll, role):
    data = json.loads(path.read_text())
    rows = data.get("rows", [data])
    row = next(
        (
            r
            for r in rows
            if r.get("dll", r.get("path")) == dll
            and r.get("model", r.get("role")) == role
        ),
        None,
    )
    if row is None:
        for entry in rows:
            if entry.get("model", entry.get("role")) != role or not entry.get(
                "manifest"
            ):
                continue
            candidate = (
                load_native(resolve(entry["manifest"]), dll, role)
                if entry.get("dll") == dll
                else json.loads(resolve(entry["manifest"]).read_text())
            )
            if candidate.get("dll") == dll and candidate.get("model") == role:
                row = candidate
                break
    if row is None:
        raise Closed(f"no native layout for {dll} {role} in {path}")
    if not row.get("states"):
        raise Closed("native manifest lacks root states")
    return row


def aliases_for(state):
    slots = []
    for entry in state["table_slots"]:
        s = dict(entry)
        span = s.get("readable") or {}
        base = s.get("allocation_base", span.get("allocation_base"))
        if base is None:
            raise Closed(f"unresolved native allocation for slot {s['slot']}")
        s["allocation_base"] = base
        s["allocation_offset"] = s.get(
            "allocation_offset", int(s["pointer"], 16) - int(base, 16)
        )
        slots.append(s)
    allocation_slots = {}
    for s in slots:
        allocation_slots[s["allocation_base"]] = min(
            allocation_slots.get(s["allocation_base"], s["slot"]), s["slot"]
        )
    aliases = {
        s["slot"]: BUFS
        + allocation_slots[s["allocation_base"]] * STRIDE
        + s["allocation_offset"]
        for s in slots
    }
    if any(
        s["allocation_offset"] < 0 or s["allocation_offset"] >= STRIDE for s in slots
    ):
        raise Closed("allocation exceeds reserved slot stride")
    return aliases, slots


class GPRTaint(dict):
    """Full-register address taint plus precise written/read bit ranges."""

    ALL = (1 << 64) - 1

    def __init__(self, values=(), masks=None, known=None):
        super().__init__()
        self.masks = {}
        self.known = {}
        for name, value in dict(values).items():
            self[name] = value
        if masks is not None:
            self.masks.update(masks)
            for name, mask in self.masks.items():
                dict.__setitem__(self, name, bool(mask))
        if known is not None:
            self.known = dict(known)

    def __setitem__(self, name, value):
        self.masks[name] = self.ALL if value else 0
        self.known[name] = 0 if value else self.ALL
        dict.__setitem__(self, name, bool(value))

    @staticmethod
    def span(name, size):
        return (8 if name in ("ah", "bh", "ch", "dh") else 0, size * 8)

    def read(self, name, size):
        shift, width = self.span(name, size)
        return bool(self.masks.get(canonical(name), 0) & (((1 << width) - 1) << shift))

    def is_known(self, name, size):
        shift, width = self.span(name, size)
        bits = ((1 << width) - 1) << shift
        return self.known.get(canonical(name), 0) & bits == bits

    def write(self, name, size, value, known=True):
        key = canonical(name)
        shift, width = self.span(name, size)
        bits = ((1 << width) - 1) << shift
        old = 0 if size >= 4 else self.masks.get(key, 0)
        mask = (old & ~bits) | (bits if value else 0)
        self.masks[key] = mask
        dict.__setitem__(self, key, bool(mask))
        prior = 0 if size >= 4 else self.known.get(key, 0)
        self.known[key] = (
            (prior & ~bits)
            | (bits if known else 0)
            | (((1 << 64) - (1 << 32)) if size == 4 else 0)
        )


class Shadow(full.Shadow):
    def __init__(self, *args):
        super().__init__(*args)
        self.int_taint = GPRTaint(self.int_taint)
        self.gpr_taint_masks = self.int_taint.masks
        self.gpr_known_masks = self.int_taint.known
        self.integer_byte_states = {}
        self.integer_known_ranges = []
        self.integer_pending_write = None
        self.flags_known = False

    def integer_memory_state(self, addr, size):
        tainted = False
        defined = True
        for p in range(addr, addr + size):
            state = self.integer_byte_states.get(p)
            if state is None:
                if BUFS <= p < BUFS + STRIDE * 1024:
                    return True, False
                state = (
                    (False, True)
                    if self.pe(p, 1)
                    or any(lo <= p < hi for lo, hi in self.integer_known_ranges)
                    else (False, False)
                )
            tainted |= state[0]
            defined &= state[1]
        return bool(tainted), bool(defined)

    def integer_memory_put(self, addr, size, tainted, known, pc=None):
        for p in range(addr, addr + size):
            if BUFS <= p < BUFS + STRIDE * 1024 and tainted and not known:
                self.integer_byte_states.pop(p, None)
            else:
                self.integer_byte_states[p] = (bool(tainted), bool(known))
        self.int_memory_taint[addr] = bool(tainted)
        if pc is not None:
            self.integer_pending_write = (pc, addr, size)

    def integer_memory_write(self, uc, access, addr, size, value, unused):
        full.Shadow.integer_memory_write(self, uc, access, addr, size, value, unused)
        pc = self.reg("rip")
        if self.integer_pending_write and self.integer_pending_write[0] == pc:
            _, start, length = self.integer_pending_write
            if start <= addr and addr + size <= start + length:
                return
        if BUFS <= addr < BUFS + STRIDE * 1024:
            for p in range(addr, addr + size):
                self.integer_byte_states.pop(p, None)
        else:
            for p in range(addr, addr + size):
                cell = self.mem.get(p & ~3, False)
                self.integer_byte_states[p] = (
                    (False, True)
                    if self.constant_expr(cell)
                    else (True, cell is not False)
                )

    def mark_source(self, name, addr, count):
        full.Shadow.mark_source(self, name, addr, count)
        for p in [p for p in self.integer_byte_states if addr <= p < addr + count * 4]:
            self.integer_byte_states.pop(p, None)

    def assert_nn_arguments(self, kind, count):
        for name in ("rcx", "rdx", "r8", "r9", "rsp"):
            if self.int_taint.read(name, 8):
                raise Closed(f"numeric NN argument register {name}")
            if not self.int_taint.is_known(name, 8):
                raise Closed(f"unproven NN argument register {name}")
        widths = [8] * count if kind == "conv" else [8, 8, 8, 4, 4]
        if len(widths) != count:
            raise Closed("unknown NN ABI descriptor length")
        for j, width in enumerate(widths):
            addr = self.reg("rsp") + 0x20 + j * 8
            tainted, known = self.integer_memory_state(addr, width)
            if tainted:
                raise Closed(f"numeric NN descriptor slot {j + 5}")
            if not known:
                raise Closed(f"unproven NN descriptor slot {j + 5}")
        return widths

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
        arithmetic = {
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
            "neg",
        }
        sets = {
            "seta",
            "setae",
            "setb",
            "setbe",
            "sete",
            "setne",
            "setg",
            "setge",
            "setl",
            "setle",
            "sets",
            "setns",
            "seto",
            "setno",
            "setp",
            "setnp",
        }
        allowed = (
            {
                "mov",
                "movabs",
                "lea",
                "mul",
                "nop",
                "push",
                "pop",
                "ret",
                "leave",
                "endbr64",
            }
            | arithmetic
            | sets
            | jumps
        )
        if mn not in allowed:
            raise Closed(f"unsupported scalar {ins.address:x} {mn}")

        def numeric(op):
            if op.type == full.X86_OP_REG:
                return self.int_taint.read(ins.reg_name(op.reg), op.size)
            if op.type == full.X86_OP_MEM:
                addr = self.addr(ins, op)
                return self.integer_memory_state(addr, op.size)[0]
            return False

        def known(op):
            if op.type == full.X86_OP_REG:
                return self.int_taint.is_known(ins.reg_name(op.reg), op.size)
            if op.type == full.X86_OP_MEM:
                return self.integer_memory_state(self.addr(ins, op), op.size)[1]
            return True

        def put(op, value, defined=True):
            if op.type == full.X86_OP_REG:
                self.int_taint.write(ins.reg_name(op.reg), op.size, value, defined)
            elif op.type == full.X86_OP_MEM:
                self.integer_memory_put(
                    self.addr(ins, op), op.size, value, defined, ins.address
                )

        if mn in ("mov", "movabs"):
            put(ops[0], numeric(ops[1]), known(ops[1]))
        elif mn == "lea":
            m = ops[1].mem
            registers = [
                ins.reg_name(r)
                for r in (m.base, m.index)
                if r and ins.reg_name(r) != "rip"
            ]
            put(
                ops[0],
                any(self.int_taint.get(canonical(name), False) for name in registers),
                all(self.int_taint.is_known(name, 8) for name in registers),
            )
        elif mn in sets:
            if ops[0].type != full.X86_OP_REG:
                raise Closed("memory SETcc unsupported")
            put(ops[0], self.flags_taint, self.flags_known)
            self.gpr_bits[canonical(ins.reg_name(ops[0].reg))] = False
        elif mn in arithmetic:
            inputs = ops[1:] if mn == "imul" and len(ops) == 3 else ops
            value = any(numeric(op) for op in inputs)
            if (
                mn == "xor"
                and len(ops) == 2
                and ops[0].type == full.X86_OP_REG
                and ops[1].type == full.X86_OP_REG
                and ops[0].reg == ops[1].reg
            ):
                value = False
            self.flags_taint = value
            self.flags_known = (
                all(known(op) for op in inputs)
                or mn == "xor"
                and len(ops) == 2
                and ops[0].type == full.X86_OP_REG
                and ops[1].type == full.X86_OP_REG
                and ops[0].reg == ops[1].reg
            )
            if mn not in ("cmp", "test"):
                put(ops[0], value, self.flags_known)
        elif mn == "mul":
            width = ops[0].size
            value = self.int_taint.read("rax", width) or numeric(ops[0])
            self.flags_taint = value
            self.flags_known = self.int_taint.is_known("rax", width) and known(ops[0])
            for name, size in (
                [("ax", 2)] if width == 1 else [("rax", width), ("rdx", width)]
            ):
                self.int_taint.write(name, size, value, self.flags_known)
                key = canonical(name)
                self.gpr_bits[key] = False
                if hasattr(self, "gpr_wide"):
                    self.gpr_wide.pop(key, None)
        elif mn == "push":
            self.integer_memory_put(
                self.reg("rsp") - 8, 8, numeric(ops[0]), known(ops[0]), ins.address
            )
        elif mn == "pop":
            addr = self.reg("rsp")
            tainted, defined = self.integer_memory_state(addr, 8)
            put(ops[0], tainted, defined)
            if ops[0].type == full.X86_OP_REG:
                self.gpr_bits[canonical(ins.reg_name(ops[0].reg))] = False
        if mn == "jmp" and (not ops or ops[0].type != full.X86_OP_IMM):
            raise Closed("indirect jump unsupported")
        if mn in jumps and mn != "jmp":
            self.branch_counts[ins.address] += 1
            if self.flags_taint:
                raise Closed(f"data-dependent branch {ins.address:x}")

    def import_memory(self, name, dest, source, count, pc, fill=None):
        """Copy current cells with snapshot semantics; byte fragments fail closed."""
        if count < 0 or count > 256 * 1024 * 1024:
            raise Closed("oversized memory helper")
        values = {}
        if fill is None and dest % 4 == source % 4:
            for p in range((dest + 3) & ~3, (dest + count) & ~3, 4):
                values[p] = self.get_mem(source + p - dest, 4, allow_unknown=True)[0]
        for p in range(dest & ~3, (dest + count + 3) & ~3, 4):
            self.mem[p] = (
                None
                if fill is not None and dest <= p and p + 4 <= dest + count
                else values.get(p, False)
            )
            self.memory_writers[p] = hex(pc)
        # Preserve explicit pointer-byte provenance; bulk numeric buffers keep
        # the conservative numeric/unknown default instead of millions of tags.
        snapshot = (
            {
                p: state
                for p, state in self.integer_byte_states.items()
                if source <= p < source + count
            }
            if fill is None
            else {}
        )
        states = (
            [self.integer_memory_state(source + i, 1) for i in range(count)]
            if fill is None
            and (count <= 4096 or not BUFS <= dest < BUFS + STRIDE * 1024)
            else None
        )
        for p in [p for p in self.integer_byte_states if dest <= p < dest + count]:
            self.integer_byte_states.pop(p, None)
        if states is not None:
            for i, state in enumerate(states):
                self.integer_byte_states[dest + i] = state
        elif fill is None:
            for p, state in snapshot.items():
                self.integer_byte_states[dest + p - source] = state
        elif count <= 4096 or not BUFS <= dest < BUFS + STRIDE * 1024:
            self.integer_memory_put(dest, count, False, True)
        for p in range(dest & ~3, (dest + count + 3) & ~3, 4):
            self.int_memory_taint[p] = fill is None


def run(o):
    rows = json.loads((D / "legacy-dll-all-cnn-evidence.json").read_text())["rows"]
    row = rows[o.inventory_index - 1]
    model = next(m for m in row["models"] if m["name"] == o.role)
    inv = next(
        r
        for r in json.loads((D / "legacy-dll-inventory-evidence.json").read_text())[
            "rows"
        ]
        if r["path"] == row["path"]
    )
    native = load_native(o.native_manifest, row["path"], o.role)
    state = next(s for s in native["states"] if s["case"] == 0)
    dll_digest = sha(resolve(row["path"]))
    if (
        dll_digest != row["dll_sha256"]
        or dll_digest != native.get("dll_sha256")
        or dll_digest != inv["sha256"]
    ):
        raise Closed("DLL hash differs from static/native inventory")
    native_tensors = {
        Path(t["file"]).name: t
        for case in native.get("cases", [])
        if case.get("case") == 0
        for t in case.get("tensors", [])
    }
    aliases, _ = aliases_for(state)
    trace = (resolve(native["directory"])).resolve()
    out = o.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "recipes").mkdir(exist_ok=True)
    executed_code = marshal.dumps(EXECUTED_MODULE_CODE)
    executed_code_sha256 = hashlib.sha256(executed_code).hexdigest()
    source_bytes = Path(__file__).read_bytes()
    source_matches_code = (
        marshal.dumps(
            compile(
                source_bytes,
                __file__,
                "exec",
                dont_inherit=True,
                optimize=sys.flags.optimize,
            )
        )
        == executed_code
    )
    source_snapshots = {
        p.name: sha(p)
        for p in [
            Path(__file__),
            D / "legacy-dll-cnn-generic-heads.py",
            D / "legacy-dll-cnn-generic-normalize.py",
            D / "legacy-dll-cnn-generic-cuts.py",
            D / "legacy-dll-cnn1-full-trace.py",
            D / "legacy-dll-unicorn-branch.py",
        ]
    }
    (out / "sources").mkdir(exist_ok=True)
    (out / "sources" / f"{executed_code_sha256}.marshal").write_bytes(executed_code)
    for filename in (
        "legacy-dll-cnn-generic-trace.py",
        "legacy-dll-cnn-generic-heads.py",
        "legacy-dll-cnn-generic-normalize.py",
        "legacy-dll-cnn-generic-cuts.py",
    ):
        (out / "sources" / f"{source_snapshots[filename]}.py").write_bytes(
            (D / filename).read_bytes()
        )
    fp = resolve(row["path"]).open("rb")
    pe = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)

    def off(rva):
        return next(
            s["raw_offset"] + rva - s["va"]
            for s in inv["sections"]
            if s["va"] <= rva < s["va"] + s["raw_size"]
        )

    def cstring(rva):
        start = off(rva)
        return pe[start : pe.find(b"\0", start)].decode()

    imports = {}
    ph = struct.unpack_from("<I", pe, 0x3C)[0]
    irva = struct.unpack_from("<I", pe, ph + 24 + 112 + 8)[0]
    if irva:
        desc = off(irva)
        while True:
            orig, _, _, name, first = struct.unpack_from("<5I", pe, desc)
            if not name:
                break
            for i in range(65536):
                thunk = struct.unpack_from("<Q", pe, off(orig or first) + i * 8)[0]
                if not thunk:
                    break
                if not thunk >> 63:
                    imports[BASE + first + i * 8] = (cstring(name), cstring(thunk + 2))
            desc += 20
    uc = u.Uc(u.UC_ARCH_X86, u.UC_MODE_64)
    pages = set()

    def ensure(addr, length):
        for page in range(addr & ~4095, (addr + length + 4095) & ~4095, 4096):
            if page in pages:
                continue
            uc.mem_map(page, 4096)
            pages.add(page)
            for s in inv["sections"]:
                lo, hi = (
                    max(BASE + s["va"], page),
                    min(BASE + s["va"] + s["raw_size"], page + 4096),
                )
                if lo < hi:
                    uc.mem_write(
                        lo,
                        pe[
                            s["raw_offset"] + lo - BASE - s["va"] : s["raw_offset"]
                            + hi
                            - BASE
                            - s["va"]
                        ],
                    )

    def write(addr, b):
        ensure(addr, len(b))
        uc.mem_write(addr, b)

    def invalid(uc, access, addr, size, value, data):
        if (
            TABLE <= addr < TABLE + 8192
            or STACK <= addr < STACK + 0x100000
            or BUFS <= addr < BUFS + STRIDE * 1024
            or any(
                BASE + s["va"]
                <= addr
                < BASE + s["va"] + max(s["raw_size"], s["virtual_size"])
                for s in inv["sections"]
            )
        ):
            ensure(addr, size)
            return True
        return False

    normalizer = module("generic_normalizer", D / "legacy-dll-cnn-generic-normalize.py")
    head = module("generic_heads", D / "legacy-dll-cnn-generic-heads.py")
    cuts = module("generic_cuts", D / "legacy-dll-cnn-generic-cuts.py")
    head.leaf_templates = normalizer.leaf_templates
    core._leaf_templates = normalizer.leaf_templates
    head.full.core.canonical = canonical

    class WithImports(head.Shadow):
        def __init__(self, *args):
            super().__init__(*args)
            self.int_taint = GPRTaint(self.int_taint)
            self.gpr_taint_masks = self.int_taint.masks
            self.gpr_known_masks = self.int_taint.known
            self.integer_byte_states = {}
            self.integer_known_ranges = []
            self.integer_pending_write = None
            self.flags_known = False

        import_memory = Shadow.import_memory
        integer_memory_state = Shadow.integer_memory_state
        integer_memory_put = Shadow.integer_memory_put
        integer_memory_write = Shadow.integer_memory_write
        mark_source = Shadow.mark_source
        assert_nn_arguments = Shadow.assert_nn_arguments
        scalar_step = Shadow.scalar_step
        output = normalizer.output

    shadow_class = WithImports
    shadow = shadow_class(uc, inv["sections"], ensure)
    uc.hook_add(u.UC_HOOK_MEM_UNMAPPED, invalid)
    uc.hook_add(u.UC_HOOK_MEM_WRITE, shadow.integer_memory_write)
    begin, end = BASE + int(model["begin_rva"], 16), BASE + int(model["end_rva"], 16)
    dis = cs.Cs(cs.CS_ARCH_X86, cs.CS_MODE_64)
    dis.detail = True
    instructions = full.decode(dis, pe[off(begin - BASE) : off(end - BASE)], begin)
    calls = {int(c["call_va"], 16): c for c in model["calls"]}
    indices = Counter()
    started = time.perf_counter()
    report = {
        "executed_bytecode": {
            "sha256": executed_code_sha256,
            "python": sys.version,
            "source_bytes_match": source_matches_code,
            "file": str(out / "sources" / f"{executed_code_sha256}.marshal"),
            "policy": "actual loaded module code, captured before runtime; marshal only for trusted own-run inspection",
        },
        "normalization_policy": "DAG unique exact leaf slots; arithmetic/operand order preserved; flat DAG metadata",
        "schema_version": 1,
        "source_snapshots": source_snapshots,
        "status": "running",
        "dll": row["path"],
        "dll_sha256": dll_digest,
        "inventory_index": o.inventory_index,
        "role": o.role,
        "model": o.role,
        "root_rva": model["begin_rva"],
        "root_end_rva": model["end_rva"],
        "calls": [],
        "imports": [],
        "source_counts": shadow.source_counts,
        "expected_nn_calls": sum(
            c.get("kind") in ("conv", "matmul_candidate") for c in model["calls"]
        ),
        "trace_dir": str(trace),
        "native_manifest": str(o.native_manifest),
        "native_manifest_sha256": sha(o.native_manifest),
        "native_layout_sha256": hashlib.sha256(
            json.dumps(native, sort_keys=True).encode()
        ).hexdigest(),
        "recipe_policy": "newly lowered recipes",
        "native_case_policy": "case0 summaries only; native inputs comparison only",
        "versions": {
            "unicorn": u.__version__,
            "capstone": cs.__version__,
            "numpy": np.__version__,
            "onnx": onnx.__version__,
        },
        "frozen_trace_sha256": sha(D / "legacy-dll-cnn1-full-trace.py"),
        "exporter_source_sha256": sha(D / "legacy-dll-unicorn-branch.py"),
        "policy": "one root execution; current 4-byte generations; automatic producer dependencies; fail closed",
    }

    def pathstr(path):
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    def save():
        report["nn_argument_provenance"] = {
            "policy": "all RCX/RDX/R8/R9/RSP bits and consumed stack bytes must be known and non-numeric; Conv20x64bit, MM3x64bit+2x32bit",
            "guarded_calls": sum(
                bool(
                    c.get("argument_provenance", {}).get(
                        "all_consumed_registers_and_descriptor_bytes_known_and_non_numeric"
                    )
                )
                for c in report["calls"]
            ),
            "expected_nn_calls": report["expected_nn_calls"],
        }
        report.update(
            wall_seconds=time.perf_counter() - started,
            instructions=shadow.instructions,
            sse_counts=dict(shadow.counts),
            script_sha256=source_snapshots[Path(__file__).name],
            source_files_unchanged=all(
                sha(D / k) == v for k, v in source_snapshots.items()
            ),
        )
        (out / "trace.json").write_text(json.dumps(report, indent=2) + "\n")

    def export_input(addr, count, label):
        t = time.perf_counter()
        path = out / "recipes" / f"{label}.onnx"
        summary = cuts.export(shadow, addr, count, path, head, normalizer)
        inputs = summary["inputs"]
        m = onnx.load(path)
        old = m.graph.output[0].name
        for n in m.graph.node:
            for j, v in enumerate(n.output):
                if v == old:
                    n.output[j] = "target_input"
        m.graph.output[0].name = "target_input"
        onnx.checker.check_model(m)
        onnx.save(m, path)
        summary["onnx_sha256"] = sha(path)
        return {
            "onnx_path": pathstr(path),
            "sha256": sha(path),
            "inputs": inputs,
            "output_name": "target_input",
            "input_count": count,
            "export_seconds": time.perf_counter() - t,
            "normalization_stats": dict(shadow.normalization_stats),
            **summary,
        }

    def helper(ins, c):
        target = (
            int(c["target_va"], 16)
            if c
            else (
                ins.operands[0].imm if ins.operands[0].type == full.X86_OP_IMM else None
            )
        )
        imported = None
        if target is not None:
            ensure(target, 6)
            code = bytes(uc.mem_read(target, 6))
            if code[:2] == b"\xff\x25":
                imported = imports.get(
                    target + 6 + struct.unpack_from("<i", code, 2)[0]
                )
        elif ins.operands[0].type == full.X86_OP_MEM:
            imported = imports.get(shadow.addr(ins, ins.operands[0]))
        if imported and imported[1] in ("floorf", "ceilf"):
            value = shadow.summarize_math(imported[1], ins.address)
            uc.reg_write(
                x.UC_X86_REG_XMM0,
                int.from_bytes(np.float32(value).tobytes() + bytes(12), "little"),
            )
            report["imports"].append(
                {
                    "call_va": hex(ins.address),
                    "import": list(imported),
                    "provenance": "symbolic scalar float ABI; standard Floor/Ceil",
                }
            )
            uc.reg_write(x.UC_X86_REG_RIP, ins.address + ins.size)
            return
        if not imported or imported[1] not in ("memcpy", "memmove", "memset"):
            raise Closed(
                f"unknown helper {ins.address:x} target={target} import={imported}"
            )
        for name in ("rcx", "r8") + (() if imported[1] == "memset" else ("rdx",)):
            if shadow.int_taint.get(name, False):
                raise Closed("data-dependent helper address/size " + name)
            if not shadow.int_taint.is_known(name, 8):
                raise Closed("unproven helper address/size " + name)
        dest, source, count = shadow.reg("rcx"), shadow.reg("rdx"), shadow.reg("r8")
        fill = source & 255 if imported[1] == "memset" else None
        if fill is not None and shadow.int_taint.read("dl", 1):
            raise Closed("data-dependent memset fill")
        if fill is not None and not shadow.int_taint.is_known("dl", 1):
            raise Closed("unproven memset fill")
        if count > 256 * 1024 * 1024:
            raise Closed("oversized helper")
        if fill is None:
            ensure(source, count)
            payload = bytes(uc.mem_read(source, count))
        else:
            payload = bytes([fill]) * count
        shadow.import_memory(imported[1], dest, source, count, ins.address, fill)
        write(dest, payload)
        shadow.call_clobbers()
        uc.reg_write(x.UC_X86_REG_RAX, dest)
        shadow.int_taint["rax"] = False
        report["imports"].append(
            {
                "call_va": hex(ins.address),
                "import": list(imported),
                "destination": hex(dest),
                "source": hex(source) if fill is None else None,
                "fill": fill,
                "bytes": count,
                "provenance": "snapshot current 4-byte cells; partial destination cells unknown",
            }
        )
        uc.reg_write(x.UC_X86_REG_RIP, ins.address + ins.size)

    def hook(uc, address, size, data):
        try:
            ins = instructions.get(address)
            if ins is None:
                raise Closed(f"left decoded root {address:x}")
            if address in calls and calls[address].get("kind") in (
                "conv",
                "matmul_candidate",
            ):
                c = calls[address]
                kind = "mm" if c["kind"] == "matmul_candidate" else "conv"
                i = indices[kind]
                expected = c["args5_to24"] if kind == "conv" else c["args5_to9"]
                widths = shadow.assert_nn_arguments(kind, len(expected))
                actual_args = [
                    int.from_bytes(
                        uc.mem_read(shadow.reg("rsp") + 0x20 + j * 8, width), "little"
                    )
                    for j, width in enumerate(widths)
                ]
                if actual_args != expected:
                    raise Closed(
                        f"runtime descriptor mismatch {actual_args} != {expected}"
                    )
                kernel = shadow.reg("r9" if kind == "conv" else "r8")
                if c.get("kernel_va") and kernel != int(c["kernel_va"], 16):
                    raise Closed("static kernel pointer mismatch")
                addr = shadow.reg("r8" if kind == "conv" else "r9")
                dest = shadow.reg("rdx")
                count = (
                    int(np.prod(c["input_nhwc"]))
                    if kind == "conv"
                    else expected[1] * expected[2]
                )
                rec = {
                    "kind": kind,
                    "index": i,
                    "call_va": hex(address),
                    "input_pointer": hex(addr),
                    "output_pointer": hex(dest),
                    "descriptor": c,
                    "actual_descriptor_matches": True,
                    "argument_provenance": {
                        "all_consumed_registers_and_descriptor_bytes_known_and_non_numeric": True,
                        "stack_widths": widths,
                    },
                    "kernel_pointer": hex(kernel),
                }
                report["pending_nn"] = {
                    "kind": kind,
                    "index": i,
                    "call_va": hex(address),
                    "input_count": count,
                    "phase": "kernel_proof_and_input_export",
                }
                save()
                if not c.get("kernel_va"):
                    kcount = (
                        c["kernel_bytes"] // 4
                        if kind == "conv"
                        else expected[0] * expected[2]
                    )
                    cells = shadow.get_mem(kernel, kcount * 4)
                    if not all(shadow.constant_expr(e) for e in cells):
                        raise Closed("generated kernel is not proven constant")
                    ensure(kernel, kcount * 4)
                    kp = out / f"{kind}-{i:03}-generated-kernel.f32"
                    kp.write_bytes(bytes(uc.mem_read(kernel, kcount * 4)))
                    native_kernel = trace / f"case0-conv-{i:03}-kernel.f32"
                    if (
                        native_kernel.exists()
                        and native_kernel.read_bytes() != kp.read_bytes()
                    ):
                        raise Closed("generated kernel differs from native")
                    rec["generated_kernel"] = {
                        "file": pathstr(kp),
                        "sha256": sha(kp),
                        "count": kcount,
                        "native_bitwise_equal": native_kernel.exists(),
                        "provenance": "constant-only construction tracked from PE/store origins",
                    }
                rec.update(export_input(addr, count, f"{kind}-{i:03}-input"))
                target = (
                    trace
                    / f"case0-{kind if kind == 'conv' else 'matmul'}-{i:03}-{'input' if kind == 'conv' else 'rhs'}.f32"
                )
                rec["native_input_file"] = pathstr(target)
                rec["native_input_sha256"] = sha(target) if target.exists() else None
                expected_input = native_tensors.get(target.name)
                if (
                    expected_input
                    and expected_input["sha256"] != rec["native_input_sha256"]
                ):
                    raise Closed("native input file hash mismatch")
                rec["native_input_manifest_hash_verified"] = bool(expected_input)
                rec["unicorn_vs_native"] = (
                    compare(
                        np.frombuffer(uc.mem_read(addr, count * 4), "<f4"),
                        np.fromfile(target, "<f4"),
                    )
                    if target.exists()
                    else {"missing": str(target)}
                )
                summary_file = (
                    trace
                    / f"case0-{kind if kind == 'conv' else 'matmul'}-{i:03}-output.f32"
                )
                payload = summary_file.read_bytes()
                summary_digest = hashlib.sha256(payload).hexdigest()
                expected_output = native_tensors.get(summary_file.name)
                if expected_output and expected_output["sha256"] != summary_digest:
                    raise Closed("native output summary hash mismatch")
                rec["native_output_manifest_hash_verified"] = bool(expected_output)
                outcount = (
                    int(np.prod(c["output_nhwc"]))
                    if kind == "conv"
                    else expected[0] * expected[1]
                )
                if len(payload) != outcount * 4:
                    raise Closed("native summary has wrong output size")
                write(dest, payload)
                shadow.mark_source(f"{kind}_{i}", dest, outcount)
                rec.update(output_count=outcount, native_output_sha256=summary_digest)
                report["calls"].append(rec)
                indices[kind] += 1
                report.pop("pending_nn", None)
                save()
                print(
                    kind,
                    i,
                    len(rec["inputs"]),
                    rec["unicorn_vs_native"],
                    round(report["wall_seconds"], 1),
                    flush=True,
                )
                shadow.call_clobbers()
                uc.reg_write(x.UC_X86_REG_RIP, address + size)
                return
            if ins.mnemonic == "call":
                helper(ins, calls.get(address))
                return
            if ins.mnemonic == "ret":
                # Root returns the result pointer; verify its shape against captured API.
                matches = next(
                    (
                        r["matches"]
                        for r in native.get("root_results", [])
                        if r["case"] == 0
                    ),
                    [],
                )
                matches = [r for r in matches if r.get("api_output_bitwise_equal")]
                if len(matches) != 1:
                    raise Closed(
                        "need exactly one native-verified result tuple location"
                    )
                result = matches[0]
                tuple_addr = pointers[result["table_slot"]] + result["tuple_offset"]
                addr = struct.unpack("<Q", uc.mem_read(tuple_addr, 8))[0]
                if shadow.int_memory_taint.get(tuple_addr, False):
                    raise Closed("data-dependent result pointer")
                final_file = trace / "case0-api-000-output.f32"
                count = final_file.stat().st_size // 4
                report["root_result_location"] = result
                final_recipe = export_input(addr, count, "final-output")
                report["final"] = {
                    **final_recipe,
                    "pointer": hex(addr),
                    "unicorn_vs_native": compare(
                        np.frombuffer(uc.mem_read(addr, count * 4), "<f4"),
                        np.fromfile(final_file, "<f4"),
                    ),
                }
                report.update(status="full_root_graph_extracted", stop_pc=hex(address))
                uc.emu_stop()
                return
            shadow.step(uc, address, size, ins)
        except Exception as exc:  # noqa: BLE001 - stop the native callback before reporting any failure
            report.update(
                status="closed_failure",
                stop_pc=hex(address),
                error=f"{type(exc).__name__}: {exc}",
                stop_instruction=(ins.mnemonic + " " + ins.op_str) if ins else None,
            )
            save()
            print(report["error"], flush=True)
            uc.emu_stop()

    uc.hook_add(u.UC_HOOK_CODE, hook)
    pointers = [BUFS + i * STRIDE for i in range(1024)]
    for slot, ptr in aliases.items():
        pointers[slot] = ptr
    write(TABLE, struct.pack("<1024Q", *pointers))
    shadow.integer_known_ranges.append((TABLE, TABLE + 8192))
    write(STACK + 0xFF000, bytes(4096))
    roots = [r for r in state["root_inputs"] if r.get("api_input_bitwise_equal")]
    if len(roots) != 1:
        raise Closed("need exactly one captured API-equivalent root payload")
    root = roots[0]
    root_file = resolve(root.get("file", str(trace / "case0-root-input.f32")))
    payload = root_file.read_bytes()
    if root.get("sha256") and hashlib.sha256(payload).hexdigest() != root["sha256"]:
        raise Closed("root input payload hash mismatch")
    write(pointers[root["slot"]], payload)
    shadow.mark_source("root_input", pointers[root["slot"]], len(payload) // 4)
    report.update(
        root_input_slot=root["slot"],
        root_input_source={**root, "file_sha256": sha(root_file)},
        allocation_aliases=aliases,
    )
    for r, v in [
        ("RSP", STACK + 0xFF008),
        ("R9", TABLE),
        ("RCX", TABLE + 0x1800),
        ("RDX", TABLE + 0x1900),
        ("R8", TABLE + 0x1A00),
    ]:
        uc.reg_write(getattr(x, "UC_X86_REG_" + r), v)
        shadow.int_taint[r.lower()] = False
    save()
    try:
        uc.emu_start(begin, end, count=o.budget)
    except u.UcError as exc:
        report.update(
            status="unicorn_failure", stop_pc=hex(shadow.reg("rip")), error=str(exc)
        )
    if report["status"] == "running":
        report.update(status="root_end_or_budget", stop_pc=hex(shadow.reg("rip")))
    report.update(
        constant_origins=[
            {**v, "pool_indices": sorted(v["pool_indices"])}
            for v in shadow.constant_origins.values()
        ],
        constant_pool_bits=shadow.constants,
        sse_pcs=shadow.pcs,
        store_pc_counts={hex(k): v for k, v in shadow.stores.items()},
        dll_unchanged=sha(resolve(row["path"])) == report["dll_sha256"],
    )
    save()
    print(report["status"], len(report["calls"]), report.get("error"), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory-index", type=int, required=True, choices=range(1, 33)
    )
    parser.add_argument("--role", choices=["CNN1", "CNN2"], required=True)
    parser.add_argument("--native-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=300000000)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
