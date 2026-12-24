"""Read-only FFNN graph/constant recovery for the 32 inventoried legacy DLLs.

Weights are memmapped in place, never exported or modified. Existing inventory
supplies PE sections/hashes and runtime evidence supplies exact API float counts.
"""

import argparse
import hashlib
import json
import mmap
import os
import struct
import subprocess
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import (
    X86_OP_IMM,
    X86_OP_MEM,
    X86_OP_REG,
    X86_REG_R8,
    X86_REG_RIP,
    X86_REG_RSP,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).resolve().parent
BASE = 0x180000000


def offset(row, va, size=1):
    for section in row["sections"]:
        delta = va - BASE - section["va"]
        if 0 <= delta and delta + size <= section["raw_size"]:
            return section["raw_offset"] + delta
    raise ValueError(f"Out of file-backed section: {va:#x}, {size}")


def recover(row):
    """Discover candidate functions, decode call ABI, then bias/activation blocks."""
    cs = Cs(CS_ARCH_X86, CS_MODE_64)
    cs.detail = True
    path = ROOT / row["path"]
    with path.open("rb") as stream:
        data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        section = next(s for s in row["sections"] if s["name"] == ".text")
        pdata = next(s for s in row["sections"] if s["name"] == ".pdata")
        funcs = [
            struct.unpack_from("<III", data, pdata["raw_offset"] + p)[:2]
            for p in range(0, pdata["virtual_size"], 12)
        ]
        text = data[section["raw_offset"] : section["raw_offset"] + section["raw_size"]]
        candidates = set()
        # Win64 argument 6 is the batch dimension; observed variants use qword.
        # Do not guess the entry VA or any weight/bias address.
        for pattern in [
            bytes.fromhex("48c744242832000000"),
            bytes.fromhex("c744242832000000"),
        ]:
            start = 0
            while (p := text.find(pattern, start)) >= 0:
                rva = section["va"] + p
                candidates.update((s, e) for s, e in funcs if s <= rva < e)
                start = p + 1
        matches = []
        for start, end in sorted(candidates):
            raw = data[offset(row, BASE + start) : offset(row, BASE + end)]
            insns = list(cs.disasm(raw, BASE + start))
            stack, weight, calls = {}, None, []
            for index, ins in enumerate(insns):
                ops = ins.operands
                if (
                    ins.mnemonic == "mov"
                    and len(ops) == 2
                    and ops[0].type == X86_OP_MEM
                    and ops[0].mem.base == X86_REG_RSP
                    and ops[1].type == X86_OP_IMM
                ):
                    stack[ops[0].mem.disp] = ops[1].imm
                if (
                    ins.mnemonic == "lea"
                    and len(ops) == 2
                    and ops[0].type == X86_OP_REG
                    and ops[0].reg == X86_REG_R8
                    and ops[1].type == X86_OP_MEM
                    and ops[1].mem.base == X86_REG_RIP
                ):
                    weight = ins.address + ins.size + ops[1].mem.disp
                if ins.mnemonic == "call":
                    if not (
                        ops[0].type == X86_OP_IMM and weight and stack.get(0x28) == 50
                    ):
                        calls = []
                        break
                    calls.append(
                        {
                            "index": index,
                            "call_va": hex(ins.address),
                            "target": hex(ops[0].imm),
                            "input": stack.get(0x30),
                            "output": stack.get(0x20),
                            "batch": 50,
                            "transpose_a": stack.get(0x38),
                            "transpose_b": stack.get(0x40),
                            "weight_va": hex(weight),
                        }
                    )
                    stack, weight = {}, None
            if (
                not calls
                or calls[-1]["output"] != 1024
                or any(c["transpose_a"] != 0 or c["transpose_b"] != 0 for c in calls)
            ):
                continue
            if not all(a["output"] == b["input"] for a, b in pairwise(calls)):
                continue
            for k, call in enumerate(calls):
                block = insns[
                    call["index"] + 1 : calls[k + 1]["index"]
                    if k + 1 < len(calls)
                    else len(insns)
                ]
                constants = [
                    i.address + i.size + i.operands[1].mem.disp
                    for i in block
                    if i.mnemonic == "lea"
                    and len(i.operands) == 2
                    and i.operands[1].type == X86_OP_MEM
                    and i.operands[1].mem.base == X86_REG_RIP
                ]
                # Last block has one bias; intermediate blocks also set next W.
                constants = [
                    v
                    for v in constants
                    if v not in [int(c["weight_va"], 16) for c in calls]
                ]
                if len(constants) != 1:
                    raise ValueError(("bias ambiguity", path, constants))
                call["bias_va"] = hex(constants[0])
                call["activation"] = "Relu"
                call["activation_maxps_count"] = sum(
                    i.mnemonic == "maxps" for i in block
                )
                call["activation_zero_count"] = sum(
                    i.mnemonic == "xorps" and i.operands[0].reg == i.operands[1].reg
                    for i in block
                )
                assert call["activation_maxps_count"] == 2 and call[
                    "activation_zero_count"
                ] in (1, 2)
                offset(
                    row, int(call["weight_va"], 16), call["input"] * call["output"] * 4
                )
                offset(row, int(call["bias_va"], 16), call["output"] * 4)
            prefix = insns[: calls[0]["index"]]
            # Clipping data is referenced only in the two Beta prefix programs.
            prefix_min = [i for i in prefix if i.mnemonic == "minss"]
            clipping = [
                i.address + i.size + i.operands[1].mem.disp
                for i in prefix
                if i.mnemonic == "lea"
                and len(i.operands) == 2
                and i.operands[1].type == X86_OP_MEM
                and i.operands[1].mem.base == X86_REG_RIP
                and i.operands[0].reg != X86_REG_R8
            ]
            mode = (
                "identity"
                if not prefix_min
                else ("beta20" if calls[0]["input"] == 823 else "beta21")
            )
            # Normalize all constants, memory displacements and branch destinations:
            # distinct hashes distinguish register/schedule templates, not models.
            skeleton = [
                (
                    i.mnemonic,
                    [
                        (o.type, i.reg_name(o.reg))
                        if o.type == X86_OP_REG
                        else (
                            o.type,
                            i.reg_name(o.mem.base),
                            i.reg_name(o.mem.index),
                            o.mem.scale,
                        )
                        if o.type == X86_OP_MEM
                        else (o.type,)
                        for o in i.operands
                    ],
                )
                for i in insns
            ]
            matches.append(
                {
                    "compiled_function_va": hex(BASE + start),
                    "function_size": end - start,
                    "code_template_sha256": hashlib.sha256(
                        json.dumps(skeleton).encode()
                    ).hexdigest(),
                    "preprocess": mode,
                    "clip_upper_va": hex(clipping[0]) if mode != "identity" else None,
                    "clip_lower_va": hex(clipping[1]) if mode != "identity" else None,
                    "prefix_scalars": [
                        {
                            "register": i.reg_name(i.operands[0].reg),
                            "va": hex(i.address + i.size + i.operands[1].mem.disp),
                            "value": struct.unpack_from(
                                "<f",
                                data,
                                offset(
                                    row, i.address + i.size + i.operands[1].mem.disp, 4
                                ),
                            )[0],
                        }
                        for i in prefix
                        if i.mnemonic == "movss"
                        and len(i.operands) == 2
                        and i.operands[1].type == X86_OP_MEM
                        and i.operands[1].mem.base == X86_REG_RIP
                    ],
                    "layers": [
                        {k: v for k, v in c.items() if k != "index"} for c in calls
                    ],
                }
            )
        data.close()
    assert len(matches) == 1, (path, matches)
    result = matches[0]
    result.update(
        {
            "dll": row["path"],
            "dll_sha256": row["sha256"],
            "candidate_function_count": len(candidates),
            "status": "graph_and_parameters_recovered",
            "weight_layout": "row-major [input,output]",
            "remaining_uncertainty": "Finite synthetic inputs only; no NaN/Inf equivalence, speech pipeline, or bitwise arithmetic equivalence asserted. Beta prefix rules are two reviewed family templates, not a general x86 decompiler.",
            "parameter_count": sum(
                c["input"] * c["output"] + c["output"] for c in result["layers"]
            ),
            "semantic_signature": result["preprocess"]
            + ":"
            + "-".join(
                str(x)
                for x in [result["layers"][0]["input"]]
                + [c["output"] for c in result["layers"]]
            ),
        }
    )
    return result


def floats(row, va, count):
    return np.memmap(
        ROOT / row["path"],
        mode="r",
        dtype="<f4",
        offset=offset(row, va, count * 4),
        shape=(count,),
    )


def preprocess(x, row, graph):
    mode = graph["preprocess"]
    if mode == "identity":
        return x
    width = x.shape[1]
    delta = 2 if mode == "beta21" else 0
    upper = floats(row, int(graph["clip_upper_va"], 16), width - delta)
    lower = floats(row, int(graph["clip_lower_va"], 16), width - delta)
    out = x.copy()
    out[:, delta:] = np.maximum(lower, np.minimum(upper, x[:, delta:]))

    def clip(index, lo, hi):
        return np.maximum(np.float32(lo), np.minimum(np.float32(hi), x[:, index]))

    scalar = {s["register"]: np.float32(s["value"]) for s in graph["prefix_scalars"]}
    low, high = scalar["xmm2"], scalar["xmm1"]
    if mode == "beta20":
        out[:, 654] = (
            clip(654, low, high) * (1 - clip(653, 0, 1)) * (1 - clip(653, 0, 1))
        )
        out[:, 671] = (
            clip(671, 0, 1) * (1 - clip(670, low, high)) * (1 - clip(670, low, high))
        )
        out[:, 743] = clip(743, 0, 1) * (1 - clip(742, 0, 1)) * (1 - clip(742, 0, 1))
    else:
        out[:, 671] = clip(671, low, high) * (1 - clip(670, 0, 1))
        out[:, 687] = clip(687, low, high) * (1 - clip(686, 0, 1))
        out[:, 754] = clip(754, 0, scalar["xmm3"]) * (1 - clip(753, 0, 1))
        out[:, 755] = clip(755, 0, 1)
        out[:, 756] = clip(756, 0, scalar["xmm4"]) * (1 - clip(755, 0, 1))
        out[:, 757] = clip(757, 0, 1)
        out[:, 758] = clip(758, low, high) * (1 - clip(757, 0, 1))
    return out


def forward(x, row, graph):
    x = preprocess(x, row, graph)
    for layer in graph["layers"]:
        ni, no = layer["input"], layer["output"]
        w = floats(row, int(layer["weight_va"], 16), ni * no).reshape(ni, no)
        b = floats(row, int(layer["bias_va"], 16), no)
        x = np.maximum(x @ w + b, np.float32(0))
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--only", type=str)
    parser.add_argument("--reuse-oracles", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=DOCS / "legacy-dll-all-ffnn-evidence.json"
    )
    args = parser.parse_args()
    rows = json.loads((DOCS / "legacy-dll-inventory-evidence.json").read_text())["rows"]
    runtime = {
        x["dll"]: x
        for x in json.loads((DOCS / "legacy-dll-runtime-evidence.json").read_text())[
            "results"
        ]
    }
    results = []
    for index, row in enumerate(rows):
        if args.only and args.only not in row["path"]:
            continue
        graph = recover(row)
        assert graph["layers"][0]["input"] * 50 == int(
            runtime[row["path"]]["command"][2]
        )
        assert graph["layers"][-1]["output"] * 50 == int(
            runtime[row["path"]]["command"][3]
        )
        if args.validate:
            targetdir = ROOT / "output/legacy-dll-probe/all-ffnn" / f"{index + 1:02d}"
            targetdir.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                "WINEPREFIX": os.environ["WINEPREFIX"],
                "WINEDEBUG": "-all",
                "WINEDLLOVERRIDES": "mscoree,mshtml=",
                "VOISONA_PROBE_DUMP_DIR": str(targetdir),
            }
            command = [str(ROOT / "ffnn.exe")] + runtime[row["path"]]["command"][1:8]
            if not args.reuse_oracles:
                completed = subprocess.run(
                    command,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                (targetdir / "oracle.json").write_text(completed.stdout)
                (targetdir / "oracle.stderr").write_text(completed.stderr)
                assert completed.returncode == 0, (row["path"], completed.stderr)
            native = json.loads((targetdir / "oracle.json").read_text())
            assert native["initialize"] == 1 and all(
                c["ok"] and c["guards"] and c["finite"] == c["count"]
                for c in native["modules"][0]["cases"]
            )
            graph["native_success_guards_finite"] = True
            graph["oracle_command"] = command
            graph["oracle_directory"] = str(targetdir.relative_to(ROOT))
            cases = []
            for test in range(4):
                width = graph["layers"][0]["input"]
                x = (
                    np.full((50, width), [0, 0.25][test], np.float32)
                    if test < 2
                    else np.fromfile(targetdir / f"input-{test}.f32", "<f4").reshape(
                        50, width
                    )
                )
                y = forward(x, row, graph)
                target = np.fromfile(targetdir / f"RunFFNN-{test}.f32", "<f4").reshape(
                    y.shape
                )
                diff = y.astype(np.float64) - target.astype(np.float64)
                cases.append(
                    {
                        "input_case": [
                            "constant0",
                            "constant0.25",
                            "xorshift_uniform_-2_to_2",
                            "alternating_-100_100",
                        ][test],
                        "samples": int(y.size),
                        "max_abs_error": float(abs(diff).max()),
                        "rms_error": float(np.sqrt(np.mean(diff * diff))),
                        "allclose_atol_2e-5_rtol_2e-5": bool(
                            np.allclose(y, target, atol=2e-5, rtol=2e-5)
                        ),
                        "allclose_atol_1e-4_rtol_2e-5": bool(
                            np.allclose(y, target, atol=1e-4, rtol=2e-5)
                        ),
                    }
                )
            graph["cases"] = cases
            graph["status"] = (
                "oracle_validated"
                if all(c["allclose_atol_1e-4_rtol_2e-5"] for c in cases)
                else "oracle_mismatch"
            )
        results.append(graph)
        print(
            index + 1,
            row["path"],
            graph["semantic_signature"],
            graph["status"],
            flush=True,
        )
    result = {
        "scope": "All inventoried DLL FFNN graphs, parameters and synthetic float32 oracle comparison. No speech inference.",
        "method": "PE .pdata candidate discovery by batch=50 stack argument, Win64 XLA MatMul call decoding, RIP-relative weight/bias extraction and SSE bias/ReLU block checks; beta prefix semantic templates.",
        "probe_source_sha256": hashlib.sha256(
            (DOCS / "legacy-dll-all-ffnn-probe.c").read_bytes()
        ).hexdigest(),
        "recovery_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "capstone_version": __import__("capstone").__version__,
        "numpy_version": np.__version__,
        "summary": {
            "count": len(results),
            "statuses": dict(Counter(x["status"] for x in results)),
            "semantic_signatures": dict(
                Counter(x["semantic_signature"] for x in results)
            ),
            "code_template_hashes": dict(
                Counter(x["code_template_sha256"] for x in results)
            ),
        },
        "results": results,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
