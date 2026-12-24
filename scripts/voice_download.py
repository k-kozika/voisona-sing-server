"""VoiSona catalog and streamed downloads for the local singing server."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote, urlsplit
import uuid

import requests

from legacy.engine import voice_v1

CONVERTER = Path(__file__).resolve().parent / "legacy"

# Windows account API settings shared with the existing VoiSona client.
API_BASE = "https://voisona.com/api/v1"
BASIC_AUTH = ("mozart", "xfGKApM)g7uS")


class Client:
    def __init__(self, config: Path):
        self.config = config
        self.session = requests.Session()
        self.access = self.refresh = None
        self.app_uuid = None

    def headers(self):
        return {"TS-Auth": secrets.token_hex(32), "TS-App-UUID": self.app_uuid}

    def login(self):
        if self.refresh:
            path = "auth/token/refresh/"
            body = {"refresh": self.refresh}
        else:
            config = json.loads(self.config.read_text(encoding="utf-8"))
            if not config.get("mail") or not config.get("license_key"):
                raise ValueError("Talker/config.json requires mail and license_key")
            for parent in self.config.resolve().parents:
                path = parent / "app_uuid"
                if path.is_file():
                    self.app_uuid = path.read_text(encoding="utf-8").strip()
                    break
            self.app_uuid = self.app_uuid or str(uuid.uuid4())
            path = "auth/token/"
            body = {
                "email": config["mail"], "password": config["license_key"],
                "version": "1.19.1", "plugin_type": "TSSinger", "os_name": "windows",
                "api_enabled": config.get("http_server_enabled", True),
            }
        response = self.session.post(f"{API_BASE}/{path}", headers=self.headers(),
                                     auth=BASIC_AUTH, json=body, timeout=60)
        response.raise_for_status()
        token = response.json()
        if not token.get("access"):
            raise ValueError("No access token in login response")
        self.access = token["access"]
        self.refresh = token.get("refresh") or self.refresh

    def get(self, path):
        if not self.access:
            self.login()
        for attempt in range(2):
            headers = self.headers()
            headers["Authorization"] = f"Bearer {self.access}"
            response = self.session.get(f"{API_BASE}/{path}", headers=headers, timeout=60)
            if response.status_code != 401 or attempt:
                response.raise_for_status()
                return response
            self.login()

    def url(self, job):
        route = "voicelibraries" if job.library else "voicefiles"
        name = quote(job.path.name, safe="")
        version = quote(job.version, safe="")
        response = self.get(f"{route}/{name}/{version}/download")
        url = response.text.strip()
        if url.startswith("{"):
            obj = response.json()
            url = obj.get("download_url") or obj.get("url")
        if not isinstance(url, str) or urlsplit(url).scheme != "https" or not urlsplit(url).hostname:
            raise ValueError("Invalid download URL")
        return url


@dataclass(frozen=True)
class Job:
    path: Path
    version: str
    checksum: str | None
    library: bool = False
    libraries: tuple[Job, ...] = ()
    talk: bool = False


def component(value):
    if not isinstance(value, str) or value in ("", ".", "..") or any(c in value for c in "/\\:\0"):
        raise ValueError(f"Invalid catalog file or version: {value!r}")
    return value


def plan(catalog, args):
    if not isinstance(catalog, dict) or not isinstance(catalog.get("licenses"), list):
        raise ValueError("Expected a licenses/status catalog")
    selected = {}
    for key in ("licenses", "trial_licenses"):
        if key == "trial_licenses" and args.no_trials:
            break
        for record in catalog.get(key) or []:
            if record.get("is_valid") is False:
                continue
            voices = record.get("voices") or []
            for voice in voices if isinstance(voices, list) else [voices]:
                kind = (voice.get("type") or {}).get("name")
                files = voice.get("voicefiles") or []
                if kind not in ("TSSinger", "TSTalker"):
                    continue
                talk = kind == "TSTalker"
                if (talk and (args.song_only or args.dll_only)) or (not talk and args.talk_only):
                    continue
                speaker = (voice.get("speaker") or {}).get("name", "")
                if args.voice and args.voice.casefold() not in f"{voice['name']} {speaker}".casefold():
                    continue
                for file in files[-1:] if args.latest_only else files:
                    selected.setdefault((file["name"], file["version"]), (file, talk))
    if not selected:
        raise ValueError("No matching voices")
    for file, talk in list(selected.values())[:args.limit]:
        name, version = component(file["name"]), component(file["version"])
        folder = Path(component(Path(name).stem)) / version
        if talk:
            yield Job(args.output / folder / name, version, file.get("hash"), talk=True)
            continue
        libraries = tuple(
            Job(args.legacy_dir / folder / component(lib["name"]), component(lib["version"]),
                lib.get("hash"), True)
            for lib in file.get("voicelibraries") or [] if lib["name"].lower().endswith(".dll")
        )
        if args.dll_only:
            yield from libraries
        else:
            yield Job(args.output / folder / name, version, file.get("hash"), libraries=libraries)


@contextmanager
def atomic_output(path, *, overwrite=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    partial = Path(temp.name)
    try:
        with temp:
            yield temp
        if overwrite:
            partial.replace(path)
        else:
            path.hardlink_to(partial)
    finally:
        partial.unlink(missing_ok=True)


def transfer(client, job, args):
    expected = None if args.no_verify else job.checksum
    algorithm = None
    if expected:
        algorithm = {32: "md5", 64: "sha256"}.get(len(expected))
        if not algorithm:
            raise ValueError("Unsupported catalog hash")
        expected = expected.lower()
    if job.path.exists() and not args.overwrite:
        if algorithm:
            with job.path.open("rb") as source:
                if hashlib.file_digest(source, algorithm).hexdigest() != expected:
                    raise ValueError("Existing file checksum mismatch. Use --overwrite to replace it.")
        return "skipped"
    url = client.url(job)
    if args.dry_run:
        print(url)
        return "planned"
    checksum = hashlib.new(algorithm) if algorithm else None
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with atomic_output(job.path) as out:
            for block in response.iter_content(1024 * 1024):
                out.write(block)
                if checksum:
                    checksum.update(block)
            if not out.tell() or (checksum and checksum.hexdigest() != expected):
                raise ValueError("Empty download or checksum mismatch")
    return "downloaded"


def sing_config(path: Path) -> dict[str, str]:
    """Read only the first v1 block. Other container versions pass through."""
    with path.open("rb") as stream:
        header = stream.read(13)
        if len(header) != 13:
            raise ValueError("Truncated Sing package header")
        if int.from_bytes(header[:4], "little") != 1:
            return {}
        size = int.from_bytes(header[9:], "little")
        if not 0 < size <= 1 << 20:
            raise ValueError("Invalid Sing configuration block size")
        block = stream.read(size)
        if len(block) != size:
            raise ValueError("Truncated Sing configuration block")
    return voice_v1.Reader(voice_v1.deobfuscate_block(block)).config()["pairs"]


def legacy_library(path: Path) -> str | None:
    config = sing_config(path)
    if "RUNTIME_TYPE" not in config and config.get("LIBRARY_NAME"):
        return config["LIBRARY_NAME"]
    return None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_voice(client, job, args, totals):
    """Use catalog hints for staging, then select the DLL from the actual voice."""
    target = job.path
    original = args.legacy_dir / target.relative_to(args.output)
    source = original if job.libraries else target
    status = transfer(client, replace(job, path=source), args)
    totals[status] += 1
    if args.dry_run:
        for library in job.libraries:
            totals[transfer(client, library, args)] += 1
        return None
    library_name = legacy_library(source)
    if library_name is None:
        # A catalog DLL alone does not imply that the package needs conversion.
        if source != target:
            if target.exists() and not args.overwrite:
                if digest(source) != digest(target):
                    raise ValueError(f"Conflicting file at {target}")
            else:
                with source.open("rb") as stream, atomic_output(target, overwrite=args.overwrite) as out:
                    shutil.copyfileobj(stream, out)
            source.unlink()
        return None
    matches = [lib for lib in job.libraries if lib.path.stem == library_name]
    if len(matches) != 1:
        raise ValueError(f"Expected one catalog DLL for {library_name}")
    dll = matches[0]
    totals[transfer(client, dll, args)] += 1
    return original, dll.path, target


def convert_legacy(original, dll, target, args):
    # The distribution hash describes the input, never the embedded ORT result.
    receipt = original.with_suffix(".conversion.json")
    inputs = {"voice": digest(original), "dll": digest(dll)}
    if target.exists() and not args.overwrite:
        if receipt.is_file():
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if isinstance(previous, dict) and previous.get("inputs") == inputs and previous.get("output") == digest(target):
                return "skipped"
        raise ValueError("Existing conversion is unverified or outdated. Use --overwrite to replace it.")
    with TemporaryDirectory(dir=original.parent, prefix=".conversion-") as staging:
        subprocess.run(
            ["uv", "run", "--project", str(CONVERTER), "--locked", str(CONVERTER / "convert.py"),
             str(original), str(dll), "--output", staging, "--jobs", str(args.conversion_jobs)],
            check=True, stdout=subprocess.DEVNULL if args.quiet else None,
        )
        candidate = Path(staging) / target.relative_to(args.output)
        if not candidate.is_file() or sing_config(candidate).get("RUNTIME_TYPE") != "onnxruntime":
            raise ValueError("Converter did not produce the expected standalone package")
        checksum = hashlib.sha256()
        with candidate.open("rb") as stream, atomic_output(target, overwrite=args.overwrite) as out:
            while block := stream.read(1 << 20):
                checksum.update(block)
                out.write(block)
        result = {"inputs": inputs, "output": checksum.hexdigest()}
        with atomic_output(receipt) as stream:
            stream.write((json.dumps(result, indent=2) + "\n").encode())
    return "converted"


def run(args):
    client = Client(args.config)
    try:
        if args.catalog_input:
            catalog = json.loads(args.catalog_input.read_text(encoding="utf-8"))
        else:
            catalog = client.get("licenses/status/").json()
        destination = args.catalog_output or args.output / "catalog.json"
        if not isinstance(catalog, dict) or "licenses" not in catalog:
            raise ValueError("Invalid license catalog")
        if not args.catalog_input or destination.resolve() != args.catalog_input.resolve():
            with atomic_output(destination) as out:
                out.write((json.dumps(catalog, indent=2, ensure_ascii=False) + "\n").encode())
        if args.catalog_only:
            print(f"Catalog: {destination}")
            return 0
        jobs = list(plan(catalog, args))
        pending = []
        totals = dict(downloaded=0, skipped=0, planned=0, converted=0, failed=0)
        for index, job in enumerate(jobs, 1):
            if not args.quiet:
                print(f"[{index}/{len(jobs)}] {job.path}", flush=True)
            try:
                if job.library or job.talk:
                    totals[transfer(client, job, args)] += 1
                else:
                    pair = fetch_voice(client, job, args, totals)
                    if pair and not args.skip_conversion:
                        pending.append(pair)
            except (OSError, ValueError, requests.RequestException) as exc:
                totals["failed"] += 1
                print(f"Failed: {job.path}: {exc}", file=sys.stderr)
        # Finish downloading modern voices and Talk before starting long conversions.
        for index, (original, dll, target) in enumerate(pending, 1):
            if not args.quiet:
                print(f"[legacy {index}/{len(pending)}] {original} -> {target}", flush=True)
            try:
                totals[convert_legacy(original, dll, target, args)] += 1
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                totals["failed"] += 1
                print(f"Conversion failed: {original}: {exc}", file=sys.stderr)
        print(" ".join(f"{key}={value}" for key, value in totals.items()))
        return int(bool(totals["failed"]))
    finally:
        client.session.close()
