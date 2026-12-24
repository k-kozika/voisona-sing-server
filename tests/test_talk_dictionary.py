"""Offline extraction tests with variable PE section and installer layouts."""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import talk_dictionary as dic
import talk_resources


def image(start):
    # Synthetic PE32+ with one section. Vary both its offset and virtual address.
    base = 0x140000000
    rva = start * 16
    data = bytearray(start)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, 128)
    struct.pack_into("<4sHH", data, 128, b"PE\0\0", 0x8664, 1)
    struct.pack_into("<HHH", data, 148, 240, 0, 0x20B)
    struct.pack_into("<Q", data, 176, base)

    def table(rows):
        addresses = []
        for row in rows:
            for value in row:
                addresses.append(base + rva + len(data) - start)
                data.extend(value.encode() + b"\0")
        data.extend(bytes(-len(data) % 8))
        for address in addresses:
            data.extend(struct.pack("<Q", address))
        data.extend(bytes(8 * len(rows[0])))

    table([(" ", "　"), ("!", "！"), ("ｶﾞ", "ガ")] + [(str(i), chr(0xFF10+i)) for i in range(10)])
    digits = "〇一二三四五六七八九"
    table([(d, d + ",名詞,数,test") for d in digits])
    table([(chr(0xFF10+i), str(i), d) for i, d in enumerate(digits)])
    data.extend(b"*^*-*+*=*/PP1:*/SC13:ja_JP:*" + b"/TEST:*" * 24 + b"/RC5:*\0")
    struct.pack_into("<III", data, 404, rva, len(data) - start, start)
    return bytes(data)


class DictionaryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.target = self.output / "dic/Talker/ja_JP.UTF-8"
        mock = patch.object(dic, "unpack", self.unpack)
        mock.start()
        self.addCleanup(mock.stop)

    @staticmethod
    def unpack(installer, staging):
        for name in dic.DICTIONARY:
            (staging / name).write_bytes(b"example")
        (staging / "VoiSona Talk.exe").write_bytes(installer.read_bytes())

    @patch("talk_dictionary.urlopen")
    def test_official_url_and_reuse(self, request):
        response = io.BytesIO(image(512))
        response.geturl = lambda: "https://cdn.voisona.com/editor/example.exe"
        request.return_value = response
        dic.install(self.output)
        dic.install(self.output)
        request.assert_called_once_with("https://voisona.com/talk/download/windows/", timeout=90)
        self.assertFalse((self.target / "VoiSona Talk.exe").exists())
        path = self.target / "naa.bin"
        path.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            dic.install(self.output)
        self.assertEqual(path.read_bytes(), b"existing")

    def test_extraction_record_is_local_to_each_dictionary(self):
        installer = self.output / "installer.exe"
        for start in (512, 4096):
            installer.write_bytes(image(start))
            output = self.output / str(start)
            dic.install(output, installer)
            record = output / "dic/Talker/ja_JP.UTF-8" / dic.METADATA
            meta = json.loads(record.read_text(encoding="utf-8"))
            self.assertEqual(meta["installer_sha256"], dic.digest(installer))
        dic.install(self.output / "512")

    def test_layout_changes_preserve_data_and_update_source_ranges(self):
        for start in (512, 4096):
            exe = self.output / "VoiSona Talk.exe"
            data = image(start)
            exe.write_bytes(data)
            dest = self.output / str(start)
            meta = talk_resources.extract(exe, dest)
            rules = json.loads((dest / "japanese-number-rules.json").read_text())
            self.assertEqual(meta["sha256"], hashlib.sha256(data).hexdigest())
            for name, table in rules.items():
                self.assertEqual(set(table), {"columns", "rows"})
                info = meta["ranges"][name]
                lo, hi = info["table"]
                self.assertGreaterEqual(lo, start)
                self.assertEqual(hi - lo, len(table["rows"]) * info["stride_bytes"])
                for row, spans in zip(table["rows"], info["strings"]):
                    self.assertEqual([data[a:b-1].decode() for a, b in spans], row)
        self.assertEqual((self.output / "512/japanese-number-rules.json").read_bytes(),
                         (self.output / "4096/japanese-number-rules.json").read_bytes())

    def test_upgrade_and_invalid_source(self):
        installer = self.output / "installer.exe"
        installer.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            dic.install(self.output, installer)
        self.assertFalse(self.target.exists())
        self.target.mkdir()
        installer.write_bytes(image(512))
        for name in dic.DICTIONARY:
            (self.target / name).write_bytes(b"example")
        (self.target / "dict.bin").write_bytes(b"different")
        with self.assertRaises(ValueError):
            dic.install(self.output, installer)
        self.assertFalse((self.target / "frontend").exists())
        (self.target / "dict.bin").write_bytes(b"example")
        dic.install(self.output, installer)
        self.assertTrue((self.target / dic.METADATA).is_file())
