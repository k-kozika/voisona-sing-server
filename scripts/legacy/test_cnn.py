"""Test CNN discovery without installing any voice packages."""

import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engine import cnn


class DiscoveryTests(unittest.TestCase):
    def test_truncated_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.dll"
            path.write_bytes(b"MZ")
            with self.assertRaisesRegex(ValueError, "Truncated"):
                cnn.read_sections(path)

    def test_match_by_shape_in_reverse_order(self):
        config = {}
        for i in (1, 2):
            config[f"CNN{i}_SEGMENT_LENGTH"] = "16"
            config[f"CNN{i}_NUM_INPUT_DIMENSIONS"] = str(i)
            config[f"CNN{i}_NUM_OUTPUT_DIMENSIONS"] = "4"

        def instructions(channels):
            args = [
                1,
                1,
                16,
                channels,
                1,
                1,
                channels,
                4,
                1,
                16,
                1,
                1,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
            ]
            lines = [
                f"movl ${arg:#x},{32 + 8 * i:#x}(%rsp)" for i, arg in enumerate(args)
            ]
            lines.extend(["lea 0x10(%rip),%r9 # 0x180010000", "call 0x180020000"])
            return list(enumerate(lines))

        sections = [{"name": ".rdata", "va": 0x10000, "raw_size": 4096}]
        functions = [(0x1000, 0x4000, 0), (0x4000, 0x7000, 0)]
        with (
            patch.object(cnn, "functions", return_value=functions),
            patch.object(
                cnn, "disassemble", side_effect=[instructions(2), instructions(1)]
            ),
        ):
            models = cnn.extract(Path("fixture.dll"), sections, config)
        self.assertEqual([m["name"] for m in models], ["CNN2", "CNN1"])
        self.assertEqual(models[0]["calls"][0]["kernel_bytes"], 32)

    def test_missing_networks_fail_before_conversion(self):
        with patch.object(cnn, "functions", return_value=[]):
            with self.assertRaisesRegex(ValueError, "both CNNs"):
                cnn.extract(Path("fixture.dll"), [], {})
