"""Generic read-only native CNN boundary capture for every inventory index/role."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import capstone as cs
import numpy as np

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
BASE = 0x180000000
OUT = ROOT / "output/legacy-dll-cnn-generic/oracles"
SOURCE = DOCS / "legacy-dll-cnn-generic-native.c"
EXE = str(ROOT / "native.exe")
EVIDENCE = DOCS / "legacy-dll-cnn-generic-native.json"
REGISTRY_LOCK = threading.Lock()
_spec = importlib.util.spec_from_file_location(
    "native_state", DOCS / "legacy-dll-unicorn-native-state.py"
)
ns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ns)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(p, value):
    p.write_text(json.dumps(value, indent=2) + "\n")


def discover_slots(row, model, inv):
    """Track root entry R9 through GPR and constant stack spills/restores."""
    blob = (ROOT / row["path"]).read_bytes()
    start, end = int(model["begin_rva"], 16), int(model["end_rva"], 16)
    sec = next(s for s in inv["sections"] if s["va"] <= start < s["va"] + s["raw_size"])
    off = sec["raw_offset"] + start - sec["va"]
    md = cs.Cs(cs.CS_ARCH_X86, cs.CS_MODE_64)
    md.detail = True
    aliases = {"r9": 0}
    stack = {}
    sp = 0
    found = {}

    def stackloc(op):
        if (
            op.type == cs.CS_OP_MEM
            and md.reg_name(op.mem.base) == "rsp"
            and not op.mem.index
        ):
            return sp + op.mem.disp
        return None

    for ins in md.disasm(blob[off : off + end - start], BASE + start):
        ops = ins.operands
        prop = None
        spill = None
        for op in ops:
            if op.type == cs.CS_OP_MEM and op.access & cs.CS_AC_READ:
                b = ins.reg_name(op.mem.base)
                if b in aliases and not op.mem.index:
                    d = aliases[b] + op.mem.disp
                    if d >= 0 and d % 8 == 0 and op.size == 8:
                        found.setdefault(d // 8, []).append(hex(ins.address))
        if ins.mnemonic == "mov" and len(ops) == 2:
            a, b = ops
            if a.type == cs.CS_OP_REG:
                dest = ins.reg_name(a.reg)
                if b.type == cs.CS_OP_REG and ins.reg_name(b.reg) in aliases:
                    prop = (dest, aliases[ins.reg_name(b.reg)])
                elif stackloc(b) in stack:
                    prop = (dest, stack[stackloc(b)])
            elif stackloc(a) is not None:
                spill = (
                    stackloc(a),
                    aliases.get(ins.reg_name(b.reg))
                    if b.type == cs.CS_OP_REG
                    else None,
                )
        elif (
            ins.mnemonic == "lea"
            and len(ops) == 2
            and ops[0].type == cs.CS_OP_REG
            and ops[1].type == cs.CS_OP_MEM
        ):
            mem = ops[1].mem
            b = ins.reg_name(mem.base)
            if b in aliases and not mem.index:
                prop = (ins.reg_name(ops[0].reg), aliases[b] + mem.disp)
        for reg in ins.regs_access()[1]:
            aliases.pop(ins.reg_name(reg), None)
        if ins.mnemonic == "call":
            for reg in ["rax", "rcx", "rdx", "r8", "r9", "r10", "r11"]:
                aliases.pop(reg, None)
        if prop:
            aliases[prop[0]] = prop[1]
        if spill:
            stack.pop(spill[0], None)
            if spill[1] is not None:
                stack[spill[0]] = spill[1]
        if (
            ins.mnemonic in ["sub", "add"]
            and len(ops) == 2
            and ops[0].type == cs.CS_OP_REG
            and ins.reg_name(ops[0].reg) == "rsp"
            and ops[1].type == cs.CS_OP_IMM
        ):
            sp += ops[1].imm * (-1 if ins.mnemonic == "sub" else 1)
        elif ins.mnemonic == "push":
            sp -= 8
            if (
                ops
                and ops[0].type == cs.CS_OP_REG
                and ins.reg_name(ops[0].reg) in aliases
            ):
                stack[sp] = aliases[ins.reg_name(ops[0].reg)]
        elif ins.mnemonic == "pop":
            if ops and ops[0].type == cs.CS_OP_REG and sp in stack:
                aliases[ins.reg_name(ops[0].reg)] = stack[sp]
            sp += 8
    for item in ns.slots_for(row, model, inv):
        found.setdefault(item["slot"], []).extend(item["source_pcs"])
    return [
        {"slot": slot, "source_pcs": sorted(set(pcs))}
        for slot, pcs in sorted(found.items())
    ]


def tensor(path, count=None):
    assert path.stat().st_size % 4 == 0, path
    n = path.stat().st_size // 4
    if count is not None:
        assert n == count, (path, n, count)
    v = np.memmap(path, dtype="<f4", mode="r")
    assert np.isfinite(v).all(), path
    return {
        "file": str(path.relative_to(ROOT)),
        "count": n,
        "bytes": n * 4,
        "sha256": sha(path),
        "finite": True,
        "min": float(v.min()),
        "max": float(v.max()),
        "mean": float(v.mean(dtype=np.float64)),
    }


def capture(index, role, evidence, inventory, runtime, ffnn, args):
    row = evidence[index - 1]
    model = next(m for m in row["models"] if m["name"] == role)
    folder = OUT / f"{index:02}" / role
    folder.mkdir(parents=True, exist_ok=True)
    requested = discover_slots(row, model, inventory[row["path"]])
    sf = folder / "requested-slots.txt"
    sf.write_text("".join(str(s["slot"]) + "\n" for s in requested))
    conv = [c for c in model["calls"] if c.get("kind") == "conv"]
    mm = [c for c in model["calls"] if c.get("kind") == "matmul_candidate"]
    targets = sorted({c["target_va"] for c in mm})
    assert len(targets) <= 1, targets
    target = targets[0] if targets else ffnn[row["path"]]["layers"][0]["target"]
    assert len(model["conv_runtime_targets"]) == 1
    rc = runtime[row["path"]]["command"]
    pos = 4 if role == "CNN1" else 6
    command = [
        EXE,
        rc[1],
        "Run" + role,
        hex(int(next(iter(model["conv_runtime_targets"])), 16) - BASE),
        hex(int(target, 16) - BASE),
        *rc[pos : pos + 2],
        str(folder),
        "2" if args.detailed_cases == "all" else "1",
        model["begin_rva"],
        str(sf),
        str(len(conv)),
    ]
    before = sha(ROOT / row["path"])
    assert before == row["dll_sha256"]
    if not args.reuse or not (folder / "native.json").exists():
        then = time.perf_counter()
        with (
            (folder / "native.json").open("w") as stdout,
            (folder / "native.stderr").open("w") as stderr,
        ):
            proc = subprocess.run(
                command,
                stdout=stdout,
                stderr=stderr,
                timeout=240,
                check=False,
                env={
                    **os.environ,
                    "WINEPREFIX": os.environ["WINEPREFIX"],
                    "WINEDEBUG": "-all",
                    "WINEDLLOVERRIDES": "mscoree,mshtml=",
                },
            )
        save(
            folder / "execution.json",
            {
                "exit_code": proc.returncode,
                "wall_seconds": time.perf_counter() - then,
                "probe_source_sha256": sha(SOURCE),
                "command": command,
            },
        )
        assert proc.returncode == 0, (
            index,
            role,
            proc.returncode,
            (folder / "native.json").read_text(),
            (folder / "native.stderr").read_text()[-2000:],
        )
    execution = json.loads((folder / "execution.json").read_text())
    assert execution["exit_code"] == 0 and execution["probe_source_sha256"] == sha(
        SOURCE
    )
    native = json.loads((folder / "native.json").read_text())
    events = [json.loads(l) for l in (folder / "trace.jsonl").read_text().splitlines()]
    states = [
        ns.enrich(json.loads(l), events, folder)
        for l in (folder / "states.jsonl").read_text().splitlines()
    ]
    assert len(states) == 4
    cases = []
    for case in native["cases"]:
        ci = case["case"]
        ce = [e for e in events if e["case"] == ci and e["kind"] == "conv"]
        me = [e for e in events if e["case"] == ci and e["kind"] == "matmul"]
        assert (
            case["ok"]
            and case["guards"]
            and case["input_unchanged"]
            and case["root_calls"] == 1
            and case["finite"] == case["output_count"]
            and case["unhooked_bitwise_identical"]
        ), (index, role, case)
        assert len(ce) == len(conv), (index, role, len(ce), len(conv))
        assert len(me) == len(mm), (index, role, len(me), len(mm))
        tensors = []
        for e, c in zip(ce, conv):
            assert (
                e["args"] == c["args5_to24"]
                and int(e["return_va"], 16) == int(c["call_va"], 16) + 5
            ), (index, role, e, c)
            if e["kernel_static"]:
                assert e["kernel_va"] == c["kernel_va"], (e, c)
            a = e["args"]
            counts = {
                "input": int(np.prod(a[:4])),
                "output": a[0] * a[8] * a[9] * a[7],
                "kernel": int(np.prod(a[4:8])),
            }
            for which, count in counts.items():
                p = folder / f"case{ci}-conv-{e['index']:03}-{which}.f32"
                if p.exists():
                    tensors.append(
                        {
                            "kind": "conv",
                            "index": e["index"],
                            "which": which,
                            **tensor(p, count),
                        }
                    )
        for e, c in zip(me, mm):
            assert (
                e["args"] == c["args5_to9"]
                and int(e["return_va"], 16) == int(c["call_va"], 16) + 5
            ), (e, c)
            if e.get("lhs_static"):
                assert e["lhs_va"] == c["kernel_va"], (e, c)
            m, n, k, _, _ = e["args"]
            for which, count in [("rhs", k * n), ("output", m * n)]:
                p = folder / f"case{ci}-matmul-{e['index']:03}-{which}.f32"
                if p.exists():
                    tensors.append(
                        {
                            "kind": "matmul",
                            "index": e["index"],
                            "which": which,
                            **tensor(p, count),
                        }
                    )
        for which, count in [("input", int(rc[pos])), ("output", int(rc[pos + 1]))]:
            tensors.append(
                {
                    "kind": "api",
                    "index": 0,
                    "which": which,
                    **tensor(folder / f"case{ci}-api-000-{which}.f32", count),
                }
            )
        cases.append(
            {
                **case,
                "conv_descriptors_matched": len(ce),
                "matmul_descriptors_matched": len(me),
                "root_input_api_bitwise_equal": bool(states[ci]["root_inputs"]),
                "tensors": tensors,
            }
        )
    assert before == sha(ROOT / row["path"])
    result = {
        "schema_version": 2,
        "inventory_index": index,
        "dll": row["path"],
        "dll_sha256": before,
        "model": role,
        "root_rva": model["begin_rva"],
        "directory": str(folder.relative_to(ROOT)),
        "source_sha256": sha(Path(__file__)),
        "probe_sha256": sha(SOURCE),
        "execution": execution,
        "requested_slots": requested,
        "cases": cases,
        "states": states,
        "trace_file": str((folder / "trace.jsonl").relative_to(ROOT)),
        "input_cases": [
            "((i*17)%251-125)/512",
            "xorshift32 seed 0x12345678, low16/32768-1",
            "0.375*sin(float32(i%1000)*0.031)+0.125*xorshift32 seed0xcafebabe",
            "all zero",
        ],
        "capture_policy": {
            "all_boundaries_cases": [0]
            if args.detailed_cases != "all"
            else [0, 1, 2, 3],
            "last_conv_outputs_all_cases": 3,
            "all_matmul_outputs_all_cases": True,
            "static_weight_payloads": False,
            "generated_kernel_cases": [0]
            if args.detailed_cases != "all"
            else [0, 1, 2, 3],
        },
        "matmul_target": {
            "va": target,
            "source": "root static matmul descriptor"
            if targets
            else "FFNN primitive candidate; zero observations explicitly allowed",
            "observed_calls_case0": len(
                [e for e in events if e["case"] == 0 and e["kind"] == "matmul"]
            ),
        },
        "validation": {
            "descriptor_match_cases": 4,
            "hooked_unhooked_api_bitwise_equal_cases": 4,
            "guarded_api_cases": 4,
            "finite_api_cases": 4,
            "dll_unchanged": True,
            "root_input_api_bitwise_equal_cases": sum(
                bool(s["root_inputs"]) for s in states
            ),
            "f32_bytes": sum(p.stat().st_size for p in folder.glob("*.f32")),
        },
    }
    if (folder / "root-results.jsonl").exists():
        result["root_results"] = [
            json.loads(l)
            for l in (folder / "root-results.jsonl").read_text().splitlines()
        ]
    save(folder / "manifest.json", result)
    with REGISTRY_LOCK:
        entries = json.loads(EVIDENCE.read_text())["rows"] if EVIDENCE.exists() else []
        entries = [
            entry
            for entry in entries
            if (entry["inventory_index"], entry["model"]) != (index, role)
        ]
        entries.append(
            {
                "inventory_index": index,
                "model": role,
                "manifest": str((folder / "manifest.json").relative_to(ROOT)),
                "status": "validated",
                "conv_calls_case0": cases[0]["conv_calls"],
                "matmul_calls_case0": cases[0]["matmul_calls"],
                "validation": result["validation"],
            }
        )
        entries.sort(key=lambda entry: (entry["inventory_index"], entry["model"]))
        save(
            EVIDENCE,
            {
                "schema_version": 2,
                "scope": "Native capture registry; detailed root evidence in per-root manifests",
                "rows": entries,
            },
        )
    print(
        f"{index:02} {role} conv={len(conv)} mm={len(mm)} slots={len(requested)} bytes={result['validation']['f32_bytes']}",
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indices", default="all")
    p.add_argument("--roles", default="CNN1,CNN2")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--detailed-cases", choices=["case0", "all"], default="case0")
    args = p.parse_args()
    ev = json.loads((DOCS / "legacy-dll-all-cnn-evidence.json").read_text())["rows"]
    inv = {
        r["path"]: r
        for r in json.loads((DOCS / "legacy-dll-inventory-evidence.json").read_text())[
            "rows"
        ]
    }
    rt = {
        r["dll"]: r
        for r in json.loads((DOCS / "legacy-dll-runtime-evidence.json").read_text())[
            "results"
        ]
    }
    ff = {
        r["dll"]: r
        for r in json.loads((DOCS / "legacy-dll-all-ffnn-evidence.json").read_text())[
            "results"
        ]
    }
    indices = (
        list(range(1, len(ev) + 1))
        if args.indices == "all"
        else [int(i) for i in args.indices.split(",")]
    )
    roles = args.roles.split(",")
    assert all(r in ["CNN1", "CNN2"] for r in roles)
    subprocess.run(
        ["winegcc", "-m64", "-O2", str(SOURCE), "-o", EXE, "-lm"], check=True
    )
    jobs = [(i, r) for i in indices for r in roles]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda pair: capture(*pair, ev, inv, rt, ff, args), jobs))


if __name__ == "__main__":
    main()
