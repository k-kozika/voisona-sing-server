"""Run with python3 -m unittest discover -s scripts/legacy."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import convert


class ConverterTests(unittest.TestCase):
    def test_recipe_consistency(self):
        recipes = json.loads((convert.HERE / "recipes.json").read_text())
        self.assertEqual(len(recipes), 32)
        pairs = set()
        for recipe in recipes:
            for key in (recipe, recipe["voice"]):
                path = Path(key["path"])
                self.assertFalse(path.is_absolute())
                self.assertNotIn("..", path.parts)
            pairs.add((recipe["voice"]["sha256"], recipe["sha256"]))
        self.assertEqual(len(pairs), len(recipes))

    def test_shared_voice_needs_both_hashes(self):
        recipes = json.loads((convert.HERE / "recipes.json").read_text())
        first, second = recipes[3:5]
        self.assertEqual(first["voice"]["sha256"], second["voice"]["sha256"])
        for expected, item in enumerate((first, second), 4):
            with patch(
                "convert.digest", side_effect=[first["voice"]["sha256"], item["sha256"]]
            ):
                self.assertEqual(convert.identify("voice", "library")[0], expected)
        with (
            patch("convert.digest", side_effect=[first["voice"]["sha256"], "unknown"]),
            self.assertRaisesRegex(ValueError, "DLL SHA-256 mismatch"),
        ):
            convert.identify("voice", "library")

    def test_unknown_input_never_executes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.tsnvoice"
            path.write_bytes(b"invalid")
            with patch("convert.subprocess.run") as runner:
                with self.assertRaisesRegex(ValueError, "unknown legacy voice"):
                    convert.identify(path, path)
                runner.assert_not_called()

    def test_publication_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "validated"
            dest = root / "voice.tsnvoice"
            source.write_bytes(b"original")
            convert.publish(source, dest)
            source.write_bytes(b"replacement")
            with self.assertRaises(FileExistsError):
                convert.publish(source, dest)
            self.assertEqual(dest.read_bytes(), b"original")
            self.assertEqual(set(root.iterdir()), {source, dest})


if __name__ == "__main__":
    unittest.main()
