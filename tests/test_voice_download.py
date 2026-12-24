"""Exercise model selection and transfers without logging in to a real account."""
from hashlib import md5, sha256
import json
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import voice_download as vd


def record(name="sing", kind="TSSinger", versions=("1", "2")):
    return {"voices": {
        "name": name, "type": {"name": kind}, "speaker": {"name": "Example"},
        "voicefiles": [{"name": f"{name}.tsnvoice", "version": v} for v in versions],
    }}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "models"
        self.root.mkdir()
        self.args = SimpleNamespace(output=self.root, no_trials=False, latest_only=False,
                                    voice=None, limit=None, song_only=False, talk_only=False,
                                    legacy_dir=self.root.parent / "legacy", dll_only=False, no_verify=False,
                                    config=self.root/"unused", quiet=True, catalog_output=None,
                                    skip_conversion=False, conversion_jobs=1, catalog_only=False,
                                    overwrite=False, dry_run=False)
        talk = record("talk", "TSTalker", ("2.0.0", "2.0.1", "3"))
        self.catalog = {"licenses": [record(), talk, dict(record("invalid"), is_valid=False)],
                        "trial_licenses": [record(), record("trial")]}

    def test_selection(self):
        jobs = list(vd.plan(self.catalog, self.args))
        self.assertEqual([j.version for j in jobs], ["1", "2", "2.0.0", "2.0.1", "3", "1", "2"])
        self.assertEqual([j.version for j in jobs if j.talk], ["2.0.0", "2.0.1", "3"])
        self.args.no_trials = self.args.latest_only = True
        self.assertEqual([j.version for j in vd.plan(self.catalog, self.args)], ["2", "3"])
        self.catalog["licenses"].pop(1)
        self.assertEqual([j.version for j in vd.plan(self.catalog, self.args)], ["2"])

    def test_talk_selection_and_transfer(self):
        self.catalog["trial_licenses"].append({"voices": [
            record("talk", "TSTalker", ("3",))["voices"],
            record("other", "TSTalker", ("4",))["voices"],
        ]})
        self.args.talk_only = True
        jobs = list(vd.plan(self.catalog, self.args))
        self.assertEqual([j.version for j in jobs], ["2.0.0", "2.0.1", "3", "4"])
        self.assertTrue(all(j.talk for j in jobs))
        self.args.catalog_input = self.root / "catalog.json"
        self.args.catalog_input.write_text(json.dumps(self.catalog))
        with (
            patch.object(vd, "transfer", return_value="downloaded") as transfer,
            patch.object(vd, "fetch_voice", side_effect=AssertionError("Talk sent to Sing converter")),
        ):
            self.assertEqual(vd.run(self.args), 0)
            self.assertEqual(transfer.call_count, len(jobs))
        self.args.voice = "OTHER"
        self.assertEqual(list(vd.plan(self.catalog, self.args)), jobs[-1:])
        self.args.voice = None
        self.args.talk_only = False
        self.args.song_only = True
        self.assertFalse(any(j.talk for j in vd.plan(self.catalog, self.args)))

    def test_dll_uses_own_version_and_voice_directory(self):
        self.args.dll_only = True
        file = self.catalog["licenses"][0]["voices"]["voicefiles"][0]
        file["voicelibraries"] = [{"name": "a.dll", "version": "1 beta"},
                                  {"name": "a.dylib", "version": "1"}]
        job, = vd.plan(self.catalog, self.args)
        self.assertEqual(job.path, self.args.legacy_dir / "sing/1/a.dll")
        client = vd.Client(self.root / "unused")
        client.get = MagicMock(return_value=SimpleNamespace(text="https://cdn.voisona.com/a"))
        client.url(job)
        client.get.assert_called_once_with("voicelibraries/a.dll/1%20beta/download")

    def test_reject_catalog_paths(self):
        for name in ("..", "../file", "a\\b", "/absolute"):
            with self.assertRaises(ValueError):
                vd.component(name)

    def test_refresh(self):
        config = self.root / "config.json"
        config.write_text(json.dumps({"mail": "test@example.com", "license_key": "test"}))
        client = vd.Client(config)
        client.session = MagicMock()
        first, refreshed = MagicMock(), MagicMock()
        first.json.return_value = {"access": "first", "refresh": "test-refresh"}
        refreshed.json.return_value = {"access": "second"}
        client.session.post.side_effect = [first, refreshed]
        client.session.get.side_effect = [MagicMock(status_code=401), MagicMock(status_code=200)]
        self.assertEqual(client.get("licenses/status/").status_code, 200)
        self.assertEqual(client.session.post.call_args.kwargs["json"], {"refresh": "test-refresh"})
        self.assertEqual(client.session.get.call_args.kwargs["headers"]["Authorization"], "Bearer second")

    @patch("voice_download.requests.get")
    def test_atomic_transfer_and_verification(self, get):
        response = get.return_value.__enter__.return_value
        client = MagicMock()
        for algorithm in (md5, sha256):
            path = self.root / algorithm().name
            job = vd.Job(path, "1", algorithm(b"good").hexdigest())
            self.args.overwrite = False
            response.iter_content.return_value = [b"go", b"od"]
            self.assertEqual(vd.transfer(client, job, self.args), "downloaded")
            self.assertEqual(vd.transfer(client, job, self.args), "skipped")
            self.args.overwrite = True
            response.iter_content.return_value = [b"corrupt"]
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                vd.transfer(client, job, self.args)
            self.assertEqual(path.read_bytes(), b"good")
            self.assertFalse(list(self.root.glob("*.part")))

    def legacy_job(self):
        file = self.catalog["licenses"][0]["voices"]["voicefiles"][0]
        file.update(hash=md5(b"raw").hexdigest(), voicelibraries=[
            {"name": "a.dll", "version": "1 beta", "hash": md5(b"dll").hexdigest()},
        ])
        self.args.limit = 1
        self.args.song_only = True
        self.args.catalog_input = self.root / "catalog.json"
        self.args.catalog_input.write_text(json.dumps(self.catalog))
        return next(vd.plan(self.catalog, self.args))

    @staticmethod
    def config_for(path):
        return {"LIBRARY_NAME": "a"} if path.read_bytes() == b"raw" else {"RUNTIME_TYPE": "onnxruntime"}

    @staticmethod
    def fake_converter(command, check, **kwargs):
        assert check
        dest = Path(command[command.index("--output") + 1]) / "sing/1/sing.tsnvoice"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"embedded")

    def test_convert_and_reuse_without_login(self):
        job = self.legacy_job()
        dll, = job.libraries
        dll.path.parent.mkdir(parents=True)
        dll.path.with_name("sing.tsnvoice").write_bytes(b"raw")
        dll.path.write_bytes(b"dll")
        with (
            patch.object(vd, "sing_config", side_effect=self.config_for),
            patch.object(vd.Client, "url", side_effect=AssertionError("unexpected network")),
            patch.object(vd.subprocess, "run", side_effect=self.fake_converter) as run,
        ):
            self.args.dry_run = True
            self.assertEqual(vd.run(self.args), 0)
            run.assert_not_called()
            self.assertFalse(job.path.exists())
            self.args.dry_run = False
            self.assertEqual(vd.run(self.args), 0)
            self.assertEqual(job.path.read_bytes(), b"embedded")
            self.assertFalse(job.path.with_name("a.dll").exists())
            self.assertEqual(dll.path.read_bytes(), b"dll")
            self.assertEqual(dll.path.with_name("sing.tsnvoice").read_bytes(), b"raw")
            self.assertEqual(vd.run(self.args), 0)
            run.assert_called_once()
            job.path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "unverified"):
                vd.convert_legacy(dll.path.with_name("sing.tsnvoice"), dll.path, job.path, self.args)
            self.assertEqual(job.path.read_bytes(), b"changed")

    def test_fresh_download_and_conversion_failure_recovery(self):
        job = self.legacy_job()
        dll, = job.libraries
        self.args.skip_conversion = True
        with (
            patch.object(vd, "sing_config", side_effect=self.config_for),
            patch.object(vd.Client, "url", return_value="https://example.test/input"),
            patch.object(vd.requests, "get") as get,
            patch.object(vd.subprocess, "run") as run,
        ):
            get.return_value.__enter__.return_value.iter_content.side_effect = [[b"raw"], [b"dll"]]
            self.assertEqual(vd.run(self.args), 0)
            run.assert_not_called()
            self.assertFalse(job.path.exists())
            self.args.skip_conversion = False
            run.side_effect = subprocess.CalledProcessError(1, "uv")
            with patch("sys.stderr"):
                self.assertEqual(vd.run(self.args), 1)
            self.assertFalse(job.path.exists())
            self.assertEqual(dll.path.read_bytes(), b"dll")
            run.side_effect = self.fake_converter
            self.assertEqual(vd.run(self.args), 0)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(job.path.read_bytes(), b"embedded")
            self.args.overwrite = True
            run.side_effect = subprocess.CalledProcessError(1, "uv")
            with self.assertRaises(subprocess.CalledProcessError):
                vd.convert_legacy(dll.path.with_name("sing.tsnvoice"), dll.path, job.path, self.args)
            self.assertEqual(job.path.read_bytes(), b"embedded")

    def test_embedded_voice_does_not_invoke_converter(self):
        self.legacy_job()
        self.catalog["licenses"][0]["voices"]["voicefiles"][0].update(
            hash=sha256(b"embedded").hexdigest(), voicelibraries=[]
        )
        self.args.catalog_input.write_text(json.dumps(self.catalog))
        job, = vd.plan(self.catalog, self.args)
        job.path.parent.mkdir(parents=True)
        job.path.write_bytes(b"embedded")
        with (
            patch.object(vd, "sing_config", side_effect=self.config_for),
            patch.object(vd.subprocess, "run") as run,
        ):
            self.assertEqual(vd.run(self.args), 0)
            run.assert_not_called()
            self.assertFalse(self.args.legacy_dir.exists())

    def test_download_ignores_files_in_old_layout(self):
        job = self.legacy_job()
        dll, = job.libraries
        job.path.parent.mkdir(parents=True)
        job.path.write_bytes(b"raw")
        old_dll = job.path.with_name("a.dll")
        old_dll.write_bytes(b"dll")
        self.args.skip_conversion = True
        with (
            patch.object(vd, "sing_config", side_effect=self.config_for),
            patch.object(vd.Client, "url", return_value="https://example.test/input"),
            patch.object(vd.requests, "get") as get,
        ):
            get.return_value.__enter__.return_value.iter_content.side_effect = [[b"raw"], [b"dll"]]
            self.assertEqual(vd.run(self.args), 0)
            self.assertEqual(get.call_count, 2)
        self.assertEqual(job.path.read_bytes(), b"raw")
        self.assertEqual(old_dll.read_bytes(), b"dll")
        self.assertEqual(dll.path.read_bytes(), b"dll")
        self.assertEqual(dll.path.with_name("sing.tsnvoice").read_bytes(), b"raw")
