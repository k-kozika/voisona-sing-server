"""Build CNN call descriptors from a verified legacy DLL and its voice configuration."""

from collections import Counter
import hashlib
import json
import os
import re
import struct
import subprocess

# The conversion engine uses the preferred image base of the supported DLLs.
BASE = 0x180000000


def read_sections(path):
    """Read the PE32+ section table used by the FFNN and CNN stages."""
    with path.open("rb") as stream:

        def read(size):
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("Truncated PE header")
            return data

        dos = read(64)
        if dos[:2] != b"MZ":
            raise ValueError("Missing DOS header")
        stream.seek(struct.unpack_from("<I", dos, 60)[0])
        signature, machine, count, optional_size = struct.unpack(
            "<4sHH12xH2x", read(24)
        )
        if signature != b"PE\0\0" or machine != 0x8664 or optional_size < 32:
            raise ValueError("Expected an x86-64 PE DLL")
        optional = read(optional_size)
        magic, base = struct.unpack_from("<H22xQ", optional)
        if magic != 0x20B or base != BASE:
            raise ValueError("Unsupported DLL image layout")
        sections = []
        for _ in range(count):
            name, size, va, raw_size, offset, flags = struct.unpack(
                "<8sIIII12xI", read(40)
            )
            sections.append(
                dict(
                    name=name.rstrip(b"\0").decode("ascii"),
                    virtual_size=size,
                    va=va,
                    raw_size=raw_size,
                    raw_offset=offset,
                    flags=hex(flags),
                )
            )
    missing = {".text", ".pdata", ".rdata"} - {s["name"] for s in sections}
    if missing:
        raise ValueError(f"Missing DLL sections: {sorted(missing)}")
    return sections


LINE = re.compile(r"\s*([0-9a-f]+):\s+(.+)")
STORE = re.compile(r"mov[lq]?\s+\$(0x[0-9a-f]+),((?:0x[0-9a-f]+)?)\(%rsp\)")
LEA = re.compile(r"lea\s+[^,]+\(%rip\),%(r8|r9)\s+#\s+(0x[0-9a-f]+)")
CALL = re.compile(r"call\s+(0x[0-9a-f]+)\b")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def functions(path, sections):
    s = next(s for s in sections if s["name"] == ".pdata")
    with path.open("rb") as stream:
        stream.seek(s["raw_offset"])
        raw = stream.read(s["virtual_size"])
    return [
        x
        for off in range(0, len(raw) - 11, 12)
        if (x := struct.unpack_from("<III", raw, off))[0] and x[1] > x[0]
    ]


def disassemble(path, start, end):
    text = subprocess.check_output(
        [
            "objdump",
            "-d",
            "--no-show-raw-insn",
            f"--start-address={start:#x}",
            f"--stop-address={end:#x}",
            str(path),
        ],
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    return [
        (int(m[1], 16), m[2]) for line in text.splitlines() if (m := LINE.match(line))
    ]


def parse_calls(path, sections, start, end):
    rd = next(s for s in sections if s["name"] == ".rdata")
    rstart, rend = BASE + rd["va"], BASE + rd["va"] + rd["raw_size"]
    stack, pointers, calls = {}, {}, []
    for address, inst in disassemble(path, BASE + start, BASE + end):
        if m := STORE.match(inst):
            stack[int(m[2] or "0", 16)] = int(m[1], 16)
        if m := LEA.match(inst):
            pointers[m[1]] = int(m[2], 16)
        if not (m := CALL.match(inst)):
            continue
        item = {
            "call_va": hex(address),
            "target_va": m[1],
            "literal_stack": {hex(k): v for k, v in sorted(stack.items())},
            "rdata_pointers": {
                k: hex(v) for k, v in pointers.items() if rstart <= v < rend
            },
        }
        args = [stack.get(i) for i in range(0x20, 0xC0, 8)]
        if None not in args and "r9" in item["rdata_pointers"]:
            (
                n,
                ih,
                iw,
                ic,
                kh,
                kw,
                kc,
                oc,
                oh,
                ow,
                sh,
                sw,
                pt,
                pb,
                pl,
                pr,
                dh,
                dw,
                rh,
                rw,
            ) = args
            # Conservative XLA Conv2DF32 signature and shape checks, no model addresses.
            if (
                n == 1
                and ih == kh == oh == 1
                and ic == kc
                and 0 < min(iw, ic, kw, oc, ow, sh, sw, dh, dw, rh, rw)
                and max(iw, ic, kw, oc, ow) < 100000
                and all(x >= 0 for x in [pt, pb, pl, pr])
            ):
                size = kh * kw * kc * oc * 4
                kernel = pointers["r9"]
                if kernel + size <= rend:
                    item.update(
                        kind="conv",
                        args5_to24=args,
                        kernel_va=hex(kernel),
                        kernel_bytes=size,
                        input_nhwc=[n, ih, iw, ic],
                        kernel_hwio=[kh, kw, kc, oc],
                        output_nhwc=[n, oh, ow, oc],
                    )
        # XLA EigenMatMulF32 call: options,out,lhs,rhs,m,n,k,transpose_lhs,transpose_rhs.
        mm = [stack.get(i) for i in range(0x20, 0x48, 8)]
        if (
            "kind" not in item
            and None not in mm
            and "r8" in item["rdata_pointers"]
            and mm[3] in [0, 1]
            and mm[4] in [0, 1]
            and 0 < min(mm[:3])
            and max(mm[:3]) < 100000
        ):
            item.update(
                kind="matmul_candidate",
                args5_to9=mm,
                kernel_va=item["rdata_pointers"]["r8"],
            )
        calls.append(item)
        # Never reuse stale argument literals across a call boundary.
        stack, pointers = {}, {}
    return calls


def extract(path, sections, config):
    """Match both CNNs by the input and output dimensions in the voice."""
    roots = []
    for start, end, unwind in functions(path, sections):
        if end - start < 8192:
            continue
        calls = parse_calls(path, sections, start, end)
        conv = [x for x in calls if x.get("kind") == "conv"]
        if not conv:
            continue
        # A discovered runtime target can also receive generated/workspace kernels.
        targets = {x["target_va"] for x in conv}
        for call in calls:
            if call.get("kind") or call["target_va"] not in targets:
                continue
            a = [call["literal_stack"].get(hex(i)) for i in range(0x20, 0xC0, 8)]
            if (
                None not in a
                and a[0] > 0
                and a[1] == a[4] == a[8] == 1
                and a[3] == a[6]
            ):
                call.update(
                    kind="conv",
                    args5_to24=a,
                    kernel_va=None,
                    kernel_source="register_or_workspace_unresolved",
                    kernel_bytes=a[4] * a[5] * a[6] * a[7] * 4,
                    input_nhwc=a[:4],
                    kernel_hwio=a[4:8],
                    output_nhwc=[a[0], a[8], a[9], a[7]],
                )
        conv = [x for x in calls if x.get("kind") == "conv"]
        names = [
            f"CNN{i}"
            for i in [1, 2]
            if conv[0]["input_nhwc"][3] == int(config[f"CNN{i}_NUM_INPUT_DIMENSIONS"])
            and conv[0]["input_nhwc"][2] >= int(config[f"CNN{i}_SEGMENT_LENGTH"])
            and conv[-1]["output_nhwc"][2:]
            == [
                int(config[f"CNN{i}_SEGMENT_LENGTH"]),
                int(config[f"CNN{i}_NUM_OUTPUT_DIMENSIONS"]),
            ]
        ]
        if len(names) != 1:
            continue
        name = names[0]
        shape_schedule = [
            [
                x["kind"],
                x.get("args5_to24", x.get("args5_to9")),
                x["literal_stack"].get("0xc0") if x["kind"] == "conv" else None,
            ]
            for x in calls
            if x.get("kind")
        ]
        abstract = []
        for kind, args, extra in shape_schedule:
            a = list(args)
            if kind == "conv":
                # Erase only configured external widths, not internal channel sizes.
                if a[3] == int(config.get(f"{name}_NUM_INPUT_DIMENSIONS", -1)):
                    a[3] = a[6] = "CONFIG_INPUT_CHANNELS"
                if a[7] == int(config.get(f"{name}_NUM_OUTPUT_DIMENSIONS", -1)):
                    a[7] = "CONFIG_OUTPUT_CHANNELS"
            abstract.append([kind, a, extra])
        roots.append(
            {
                "name": name,
                "begin_rva": hex(start),
                "end_rva": hex(end),
                "unwind_info_rva": hex(unwind),
                "call_count": len(calls),
                "conv_count": len(conv),
                "resolved_conv_kernel_count": sum(
                    x.get("kernel_va") is not None for x in conv
                ),
                "unresolved_conv_kernel_count": sum(
                    x.get("kernel_va") is None for x in conv
                ),
                "matmul_candidate_count": sum(
                    x.get("kind") == "matmul_candidate" for x in calls
                ),
                "conv_runtime_targets": dict(Counter(x["target_va"] for x in conv)),
                "schedule_sha256": digest(shape_schedule),
                "config_channel_abstracted_schedule_sha256": digest(abstract),
                "other_direct_call_count": sum(not x.get("kind") for x in calls),
                "calls": calls,
            }
        )
        if roots[-1]["unresolved_conv_kernel_count"]:
            instructions = disassemble(path, BASE + start, BASE + end)
            unknown = [c for c in conv if c.get("kernel_va") is None]
            size = unknown[0]["kernel_hwio"][1] * unknown[0]["kernel_hwio"][2] * 4
            sources = []
            for index, (va, inst) in enumerate(instructions[:-1]):
                imm = re.match(r"mov\s+\$(0x[0-9a-f]+),%", inst)
                nxt = re.match(
                    r"lea\s+[^,]+\(%rip\),%[a-z0-9]+\s+#\s+(0x[0-9a-f]+)",
                    instructions[index + 1][1],
                )
                if imm and nxt and int(imm[1], 16) == (-size & ((1 << 64) - 1)):
                    sources.append(
                        {
                            "loop_counter_setup_va": hex(va),
                            "source_va": nxt[1],
                            "candidate_source_bytes": size,
                        }
                    )
            roots[-1]["generated_kernel_observation"] = {
                "status": "static_loop_pattern_observed_not_numerically_validated",
                "hypothesis": "17x8 constants expanded into diagonal 1x17x8x8 kernels by scalar copies and zero fills; workspace is input-independent in observed setup",
                "source_loop_candidates": sources,
            }
        if {model["name"] for model in roots} == {"CNN1", "CNN2"}:
            if len(roots) != 2:
                raise ValueError("Ambiguous CNN functions in DLL")
            return roots
    raise ValueError(f"Could not identify both CNNs in {path.name} with objdump")
