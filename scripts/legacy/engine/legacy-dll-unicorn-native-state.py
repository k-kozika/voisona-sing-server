"""Capture native compiled-root ABI and requested buffer-table slots.

Source DLLs stay read-only; executable memory hooks are restored in process.
VirtualQuery describes virtual spans, not malloc object bounds.
"""

import hashlib
from pathlib import Path

import capstone as cs

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
BASE = 0x180000000


def slots_for(row, model, inv):
    """Linear table-pointer provenance; only constant-index actual loads requested.

    Conservatively clears written registers and Win64 volatile regs on CALL.
    Nonvolatile mov/lea aliases of entry R9 retain provenance. Records provenance
    PCs to make slot selection inspectable, and unions observed Unicorn reads.
    """
    blob = (ROOT / row["path"]).read_bytes()
    start, end = int(model["begin_rva"], 16), int(model["end_rva"], 16)
    s = next(s for s in inv["sections"] if s["va"] <= start < s["va"] + s["raw_size"])
    offset = s["raw_offset"] + start - s["va"]
    md = cs.Cs(cs.CS_ARCH_X86, cs.CS_MODE_64)
    md.detail = True
    aliases = {"r9": 0}
    found = {}
    for ins in md.disasm(blob[offset : offset + end - start], BASE + start):
        ops = ins.operands
        for op in ops:
            if op.type == cs.CS_OP_MEM and op.access & cs.CS_AC_READ:
                b = ins.reg_name(op.mem.base)
                if b in aliases and not op.mem.index:
                    disp = aliases[b] + op.mem.disp
                    if disp >= 0 and disp % 8 == 0 and op.size == 8:
                        found.setdefault(disp // 8, []).append(hex(ins.address))
                    else:
                        raise ValueError(
                            ("unexpected table access", ins.address, ins.op_str)
                        )
        propagated = None
        if len(ops) >= 2 and ops[0].type == cs.CS_OP_REG:
            dest = ins.reg_name(ops[0].reg)
            if ins.mnemonic == "mov" and ops[1].type == cs.CS_OP_REG:
                source = ins.reg_name(ops[1].reg)
                if source in aliases:
                    propagated = (dest, aliases[source])
            if ins.mnemonic == "lea" and ops[1].type == cs.CS_OP_MEM:
                mem = ops[1].mem
                source = ins.reg_name(mem.base)
                if source in aliases and not mem.index:
                    propagated = (dest, aliases[source] + mem.disp)
        for reg in ins.regs_access()[1]:
            aliases.pop(ins.reg_name(reg), None)
        if ins.mnemonic == "call":
            for reg in ["rax", "rcx", "rdx", "r8", "r9", "r10", "r11"]:
                aliases.pop(reg, None)
        if propagated:
            aliases[propagated[0]] = propagated[1]
    return [{"slot": k, "source_pcs": v} for k, v in sorted(found.items())]


def enrich(state, trace, folder):
    groups = {}
    for slot in state["table_slots"]:
        m = slot["readable"]
        p = int(slot["pointer"], 16)
        if m:
            slot["allocation_base"] = m["allocation_base"]
            slot["allocation_offset"] = p - int(m["allocation_base"], 16)
            group = groups.setdefault(
                m["allocation_base"],
                {
                    "base": m["allocation_base"],
                    "min_pointer": p,
                    "max_readable_end": 0,
                    "slots": [],
                },
            )
            group["min_pointer"] = min(group["min_pointer"], p)
            group["max_readable_end"] = max(
                group["max_readable_end"], int(m["base"], 16) + m["size"]
            )
            group["slots"].append(slot["slot"])
    state["allocations"] = list(groups.values())
    for group in state["allocations"]:
        for key in ["min_pointer", "max_readable_end"]:
            group[key] = hex(group[key])
    state["exact_pointer_aliases"] = [
        sorted(s["slot"] for s in state["table_slots"] if s["pointer"] == p)
        for p in sorted({s["pointer"] for s in state["table_slots"]})
        if sum(s["pointer"] == p for s in state["table_slots"]) > 1
    ]
    for key in ["input", "output"]:
        path = folder / f"case{state['case']}-api-000-{key}.f32"
        state["api"][key + "_file"] = str(path.relative_to(ROOT))
        state["api"][key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        state["api"][key + "_table_slots"] = [
            s["slot"]
            for s in state["table_slots"]
            if s["pointer"] == state["api"][key + "_ptr"]
        ]
    matched = []
    for event in trace:
        if event["case"] != state["case"]:
            continue
        e = dict(event)
        e["pointer_table_coordinates"] = {}
        for key, pointer in event.items():
            if not key.endswith("_ptr"):
                continue
            p = int(pointer, 16)
            e["pointer_table_coordinates"][key] = []
            for slot in state["table_slots"]:
                m = slot["readable"]
                if m and int(m["base"], 16) <= p < int(m["base"], 16) + m["size"]:
                    e["pointer_table_coordinates"][key].append(
                        {
                            "slot": slot["slot"],
                            "offset": p - int(slot["pointer"], 16),
                            "same_virtual_allocation": True,
                        }
                    )
        matched.append(e)
    for root_input in state.get("root_inputs", []):
        path = folder / f"case{state['case']}-root-input.f32"
        root_input["file"] = str(path.relative_to(ROOT))
        root_input["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert root_input["sha256"] == state["api"]["input_sha256"]
    state["native_calls"] = matched
    return state
