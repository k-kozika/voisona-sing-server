"""Read Talk's Japanese frontend tables from a PE32+ image without loading it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct


def unique(items, label):
    values = list(items)
    if len(values) != 1:
        raise ValueError(f"Expected one {label}, found {len(values)}")
    return values[0]


class Image:
    def __init__(self, data: bytes):
        self.data = data
        try:
            pe, = struct.unpack_from("<I", data, 60)
            if data[:2] != b"MZ" or data[pe:pe+4] != b"PE\0\0":
                raise ValueError("Expected a Talk PE executable")
            count, = struct.unpack_from("<H", data, pe + 6)
            size, _, magic = struct.unpack_from("<HHH", data, pe + 20)
            if magic != 0x20B or not 1 <= count <= 96:
                raise ValueError("Expected a PE32+ image")
            base, = struct.unpack_from("<Q", data, pe + 48)
            self.sections = []
            for i in range(count):
                offset = pe + 24 + size + 40 * i
                rva, length, start = struct.unpack_from("<III", data, offset + 12)
                if start + length > len(data):
                    raise ValueError("Truncated PE section")
                self.sections.append((start, start + length, base + rva))
        except struct.error as error:
            raise ValueError("Invalid PE header") from error

    def string(self, address):
        for start, end, va in self.sections:
            pos = start + address - va
            if start <= pos < end:
                stop = self.data.index(b"\0", pos, min(end, pos + 4096))
                return self.data[pos:stop].decode("utf-8"), (pos, stop + 1)
        raise ValueError("Invalid string address")

    def candidates(self, anchor, index):
        # Locate references to a distinctive string in the first few rows.
        for start, end, va in self.sections:
            pos = self.data.find(anchor, start, end)
            while pos >= 0:
                pointer = struct.pack("<Q", va + pos - start)
                for hit in re.finditer(re.escape(pointer), self.data):
                    origin = hit.start() - 8 * index
                    if origin >= 0 and origin % 8 == 0:
                        yield origin
                pos = self.data.find(anchor, pos + 1, end)

    def table(self, name, columns, anchor, index, matches):
        row = struct.Struct("<" + "Q" * len(columns))
        results = []
        for start in self.candidates(anchor.encode(), index):
            rows, spans = [], []
            try:
                for pos in range(start, min(len(self.data), start + 4096 * row.size), row.size):
                    pointers = row.unpack_from(self.data, pos)
                    if not any(pointers):
                        if len(rows) >= 10 and all(r[0] for r in rows) and matches(rows):
                            results.append((
                                {"columns": columns, "rows": rows},
                                {"table": [start, pos], "stride_bytes": row.size, "strings": spans},
                            ))
                        break
                    cells = [self.string(p) for p in pointers]
                    rows.append([value for value, _ in cells])
                    spans.append([span for _, span in cells])
            except (ValueError, struct.error):
                continue
        return unique(results, name)


def extract(exe: Path, output: Path) -> dict:
    data = exe.read_bytes()
    image = Image(data)
    rules, ranges = {}, {}
    specs = [
        ("text_normalization", ["source", "replacement"], "！\0", 3,
         lambda rows: rows[0] == [" ", "　"]
         and ["1", "１"] in rows and ["ｶﾞ", "ガ"] in rows),
        ("digit_nodes", ["surface", "node"], "〇,名詞,数,", 1,
         lambda rows: all(node.startswith(surface + ",名詞,数,") for surface, node in rows)),
        ("digit_normalize", ["surface", "value", "canonical_surface"], "１\0", 3,
         lambda rows: rows[1] == ["１", "1", "一"] and all(v.isdecimal() for _, v, _ in rows)),
    ]
    for name, columns, anchor, index, matches in specs:
        rules[name], ranges[name] = image.table(name, columns, anchor, index, matches)
    template = unique(re.finditer(
        rb"\*\^\*-\*\+\*=\*/PP1:\*[ -~]{100,8192}?/RC5:\*\x00", data
    ), "Japanese label template")
    if b"/SC13:ja_JP:*" not in template.group():
        raise ValueError("Expected Japanese label fields")
    ranges["template"] = [template.start(), template.end() - 1]
    output.mkdir()
    (output / "japanese-number-rules.json").write_text(
        json.dumps(rules, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "talker-japanese-template.txt").write_bytes(template.group()[:-1] + b"\n")
    return {"exe": exe.name, "sha256": hashlib.sha256(data).hexdigest(),
            "range_format": "file byte offsets [start, end), strings include terminating NUL",
            "ranges": ranges}
