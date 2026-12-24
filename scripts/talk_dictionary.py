"""Install the Japanese speech dictionary without running the Windows installer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen

import talk_resources

WINDOWS_URL = "https://voisona.com/talk/download/windows/"
DICTIONARY = ("char.bin", "dict.bin", "matrix.bin", "naa.bin", "sys.dic", "unk.dic")
GENERATED = ("frontend/japanese-number-rules.json", "frontend/talker-japanese-template.txt")
METADATA = "frontend/extraction.json"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def download(path: Path) -> str:
    with urlopen(WINDOWS_URL, timeout=90) as response:
        url = urlsplit(response.geturl())
        if url.scheme != "https" or url.hostname != "cdn.voisona.com":
            raise ValueError("Expected the official Windows download to redirect to the VoiSona CDN")
        print(f"Downloading {url.path}", flush=True)
        with path.open("xb") as out:
            shutil.copyfileobj(response, out)
        return url.path


def unpack(installer: Path, staging: Path) -> None:
    from refinery.lib.inno.archive import InnoArchive

    archive = InnoArchive(bytearray(installer.read_bytes()))
    for name in (*DICTIONARY, "VoiSona Talk.exe"):
        suffix = f"/dic/Talker/ja_JP.UTF-8/{name}" if name in DICTIONARY else f"/{name}"
        entry = talk_resources.unique(
            (entry for entry in archive.files
             if entry.path.replace("\\", "/").casefold().endswith(suffix.casefold())),
            suffix,
        )
        data = archive.read_file_and_check(entry)
        if not data:
            raise ValueError(f"Empty installer entry: {name}")
        (staging / name).write_bytes(data)


def hashes(target: Path) -> dict:
    return {name: digest(target / name) for name in DICTIONARY + GENERATED}


def install(output: Path, installer: Path | None = None) -> None:
    target = output / "dic/Talker/ja_JP.UTF-8"
    if (target / "frontend").exists():
        meta = json.loads((target / METADATA).read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or hashes(target) != meta.get("files"):
            raise ValueError(f"Unexpected dictionary or frontend data in {target}. Use another --output.")
        if installer is not None and digest(installer) != meta.get("installer_sha256"):
            raise ValueError("A different installer was used. Use another --output.")
        print(f"Verified existing dictionary and Talk resources: {target}", flush=True)
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        if installer is None:
            installer = Path(tmp) / "installer.exe"
            origin = download(installer)
        else:
            origin = installer.name
        staging = Path(tmp) / "dictionary"
        staging.mkdir()
        unpack(installer, staging)
        exe = staging / "VoiSona Talk.exe"
        meta = talk_resources.extract(exe, staging / "frontend")
        exe.unlink()
        meta.update(installer=origin, installer_sha256=digest(installer), files=hashes(staging))
        (staging / METADATA).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
        if target.exists():
            # Upgrade the six-file layout only when the installer is a match.
            for name in DICTIONARY:
                if not (target / name).is_file() or digest(target / name) != meta["files"][name]:
                    raise ValueError(f"Existing {target / name} differs. Use another --output.")
            (staging / "frontend").rename(target / "frontend")
        else:
            staging.rename(target)
    print(f"Installed Japanese dictionary and Talk resources: {target}", flush=True)
