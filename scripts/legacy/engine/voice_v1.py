"""Reader for the unencrypted v1 Song container."""

import struct
from pathlib import Path


def _ror8(value: int, amount: int) -> int:
    amount &= 7
    if amount == 0:
        return value & 0xFF
    return ((value >> amount) | (value << (8 - amount))) & 0xFF


# The original implementation builds three 256-byte lookup tables.  Entry
# ``k`` is the input byte rotated right by a per-table amount, nibble-swapped,
# and bitwise inverted.  The tables are indexed by output position modulo 3.
_TABLES: tuple[bytes, ...] = tuple(
    bytes((~_ror8(_ror8(value, pre_rotate), 4)) & 0xFF for value in range(256))
    for pre_rotate in (0, 1, 7)
)


def deobfuscate_block(block: bytes) -> bytes:
    """Undo the v1 byte permutation for one complete block.

    The decoder alternates between the front and the back of the input,
    producing ``front[0], back[0], front[1], back[1], ...``.  The lookup table
    for output index ``i`` is ``i % 3``.  Slicing lets the whole operation run
    in C for multi-megabyte blocks.
    """

    length = len(block)
    if length == 0:
        return b""

    front = block[: (length + 1) // 2]
    back = block[(length + 1) // 2 :][::-1]

    interleaved = bytearray(length)
    interleaved[0::2] = front
    interleaved[1::2] = back

    out = bytearray(length)
    out[0::3] = interleaved[0::3].translate(_TABLES[0])
    out[1::3] = interleaved[1::3].translate(_TABLES[1])
    out[2::3] = interleaved[2::3].translate(_TABLES[2])
    return bytes(out)


def decode_stream_blocks(data: bytes, offset: int = 0) -> tuple[bytes, int]:
    """Decode a sequence of ``[u32 length][payload]`` blocks.

    Returns ``(plaintext, block_count)``.
    """

    if offset < 0 or offset > len(data):
        raise ValueError("Invalid block-stream offset")

    out = bytearray()
    position = offset
    blocks = 0
    total = len(data)

    while position < total:
        if total - position < 4:
            raise ValueError(f"Truncated block length at offset 0x{position:X}")
        (size,) = struct.unpack_from("<I", data, position)
        position += 4
        if size == 0:
            raise ValueError(f"Zero-length block at offset 0x{position - 4:X}")
        if total - position < size:
            raise ValueError(
                f"Truncated block at offset 0x{position - 4:X}: "
                f"need {size} bytes, have {total - position}"
            )
        out += deobfuscate_block(data[position : position + size])
        position += size
        blocks += 1

    return bytes(out), blocks


class Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.position = 0

    def integer(self, size: int) -> int:
        end = self.position + size
        if end > len(self.data):
            raise ValueError(f"truncated integer at {self.position:#x}")
        result = int.from_bytes(self.data[self.position : end], "little")
        self.position = end
        return result

    def text(self) -> str:
        size = self.integer(4)
        if size > 1 << 20:
            raise ValueError("unreasonable text size")
        start = self.position
        self.position += size
        if self.position > len(self.data):
            raise ValueError("truncated text")
        return self.data[start : self.position].decode("utf-8")

    def config(self) -> dict:
        offset = self.position
        count = self.integer(8)
        if count > 1024:
            raise ValueError(f"unreasonable config count at {offset:#x}: {count}")
        pairs = {}
        for _ in range(count):
            key, value = self.text(), self.text()
            pairs[key] = value
        return {"offset": offset, "count": count, "pairs": pairs, "end": self.position}

    def blob(self, role: str, kind: str) -> dict:
        length_offset = self.position
        size = self.integer(8)
        start = self.position
        end = start + size
        if end > len(self.data):
            raise ValueError(f"truncated {role} blob at {start:#x}: {size}")
        self.position = end
        result = {
            "role": role,
            "kind": kind,
            "length_offset": length_offset,
            "offset": start,
            "size": size,
            "end": end,
            "prefix_hex": self.data[start : min(start + 16, end)].hex(),
        }
        if kind == "opaque":
            if self.data[start : start + 8] == b"[GLOBAL]":
                result["hmm_encoding"] = "plain_hts"
                metadata = self.data[start : min(start + 16384, end)]
            else:
                result["hmm_encoding"] = "binary_hts"
                metadata_size = int.from_bytes(self.data[start : start + 4], "little")
                if metadata_size > size - 4:
                    raise ValueError("HMM metadata exceeds blob")
                result["metadata_size"] = metadata_size
                metadata = deobfuscate_block(
                    self.data[start + 4 : start + 4 + metadata_size]
                )
            if not metadata.startswith(b"[GLOBAL]"):
                raise ValueError("HMM metadata lacks [GLOBAL]")
            selected = {
                "HTS_VOICE_VERSION",
                "SAMPLING_FREQUENCY",
                "FRAME_PERIOD",
                "NUM_STATES",
                "NUM_STREAMS",
                "STREAM_TYPE",
                "FULLCONTEXT_FORMAT",
                "FULLCONTEXT_VERSION",
            }
            result["hts_global"] = {
                key: value
                for line in metadata.decode("ascii", errors="replace").splitlines()
                if ":" in line
                for key, value in [line.split(":", 1)]
                if key in selected
            }
        return result

    def network(self, role: str) -> dict:
        config = self.config()
        count_offset = self.position
        count = self.integer(1)
        models = [self.blob(f"{role}[{i}]", "network") for i in range(count)]
        for model in models:
            start = model["offset"]
            model["ortm"] = self.data[start + 4 : start + 8] == b"ORTM"
        return {
            "role": role,
            "config": config,
            "count_offset": count_offset,
            "count": count,
            "models": models,
            "end": self.position,
        }


def inspect(path: Path) -> dict:
    raw = path.read_bytes()
    version, flags = struct.unpack_from("<II", raw)
    if version != 1:
        raise ValueError(f"unhandled outer version {version}")
    decoded, blocks = decode_stream_blocks(raw, 9)
    reader = Reader(decoded)
    config = reader.config()
    pairs = config["pairs"]
    labels = [reader.blob("frame", "label")]
    networks = []
    languages = pairs.get("LANGUAGE", "default").split(",")
    if "LANGUAGE" in pairs:
        for language in languages:
            labels.append(reader.blob(language, "label"))
            networks.append(reader.network(f"{language}_UNIQUE_CTXNN"))
        labels.append(reader.blob("common", "label"))
        networks.append(reader.network("COMMON_CTXNN"))
    if pairs.get("RUNTIME_TYPE") == "onnxruntime":
        networks.extend(
            reader.network(role) for role in ("FFNN", "CNN1", "CNN2", "DURNN")
        )
    opaque = []
    for language in languages:
        count_offset = reader.position
        count = reader.integer(1)
        opaque.append(
            {
                "language": language,
                "count_offset": count_offset,
                "count": count,
                "blobs": [
                    reader.blob(f"{language}[{i}]", "opaque") for i in range(count)
                ],
            }
        )
    auxiliary = []
    if reader.position < len(decoded):
        auxiliary.append(reader.config())
        if auxiliary[-1]["pairs"].get("RUNTIME_TYPE") == "onnxruntime":
            networks.append(reader.network("vocoder"))
    if reader.position != len(decoded):
        raise ValueError(f"unparsed bytes: {len(decoded) - reader.position}")
    return {
        "path": str(path),
        "file_size": len(raw),
        "container_version": version,
        "flags": flags,
        "label_byte": raw[8],
        "blocks": blocks,
        "decoded_size": len(decoded),
        "config": config,
        "labels": labels,
        "networks": networks,
        "opaque_sections": opaque,
        "auxiliary": auxiliary,
        "exact_eof": True,
    }
