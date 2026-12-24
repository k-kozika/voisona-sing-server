"""Convert a known v1 Sing voice and its matching DLL into a standalone ORT package."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from engine import cnn, voice_v1

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identify(voice, dll):
    recipes = json.loads((HERE / "recipes.json").read_text())
    checksum = digest(voice)
    # Some releases share the same voice file and differ only in the DLL.
    candidates = [
        (index, recipe)
        for index, recipe in enumerate(recipes, 1)
        if recipe["voice"]["sha256"] == checksum
    ]
    if not candidates:
        raise ValueError(f"unknown legacy voice SHA-256 {checksum}")
    library_hash = digest(dll)
    for index, recipe in candidates:
        if library_hash == recipe["sha256"]:
            return index, recipes
    expected = ", ".join(recipe["path"] for _, recipe in candidates)
    raise ValueError(
        f"DLL SHA-256 mismatch ({library_hash}), expected one of {expected}"
    )


def prepare(root, index, recipes, voice, dll):
    # Preserve the relative paths used in the graph validation manifests.
    engine = root / "engine"
    shutil.copytree(
        HERE / "engine", engine, ignore=shutil.ignore_patterns("__pycache__")
    )
    recipe = recipes[index - 1]
    source = root / recipe["voice"]["path"]
    library = root / recipe["path"]
    for path, target, checksum in [
        (voice, source, recipe["voice"]["sha256"]),
        (dll, library, recipe["sha256"]),
    ]:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if digest(target) != checksum:
            raise ValueError(f"input changed during copy: {path}")

    def write(name, records):
        (engine / (name + "-evidence.json")).write_text(json.dumps(records))

    config = voice_v1.inspect(source)["config"]["pairs"]
    if config.get("LIBRARY_NAME") != library.stem:
        raise ValueError("voice and library names do not match")
    recipe["voice"]["primary_config"] = config
    recipe["sections"] = cnn.read_sections(library)
    write("legacy-dll-inventory", {"rows": recipes})
    write("model-compatibility-legacy-model", {"rows": [recipe["voice"]]})
    command = ["", "Z:" + str(library).replace("/", "\\"), *recipe["sizes"]]
    write(
        "legacy-dll-runtime", {"results": [{"dll": recipe["path"], "command": command}]}
    )
    # The downstream tools use the original one-based inventory index.
    graphs = [None] * len(recipes)
    graphs[index - 1] = {
        "path": recipe["path"],
        "dll_sha256": recipe["sha256"],
        "config": config,
        "models": cnn.extract(library, recipe["sections"], config),
    }
    write("legacy-dll-all-cnn", {"rows": graphs})
    return engine


def convert(root, index, recipes, voice, dll, jobs):
    engine = prepare(root, index, recipes, voice, dll)
    env = dict(
        os.environ,
        WINEPREFIX=str(root / "wine"),
        WINEDEBUG="-all",
        WINEDLLOVERRIDES="mscoree,mshtml=",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        TF_NUM_INTEROP_THREADS="1",
        TF_NUM_INTRAOP_THREADS="2",
    )
    env.pop("PYTHONOPTIMIZE", None)
    output = root / "output"
    cnn = output / "legacy-dll-cnn-generic"
    key = f"{index:02d}"

    def run(name, *args):
        print(f"Running {name} ...", flush=True)
        subprocess.run(
            [sys.executable, engine / (name + ".py"), *args],
            cwd=root,
            env=env,
            check=True,
        )

    subprocess.run(
        [
            "winegcc",
            "-m64",
            "-O2",
            engine / "legacy-dll-all-ffnn-probe.c",
            "-o",
            root / "ffnn.exe",
            "-lm",
        ],
        check=True,
        env=env,
    )
    run("legacy-dll-all-ffnn", "--validate", "--only", recipes[index - 1]["path"])
    run("export_legacy_ffnn", "--indices", key)
    if index in (30, 31):
        run("export_legacy_vocoder", "--indices", key)
    run("legacy-dll-cnn-generic-native", "--indices", key)

    def convert_cnn(role):
        print(f"Converting {role} ...", flush=True)
        native = cnn / "oracles" / key / role / "manifest.json"
        trace = cnn / "trace" / key / role
        run(
            "legacy-dll-cnn-generic-trace",
            "--inventory-index",
            key,
            "--role",
            role,
            "--native-manifest",
            native,
            "--output-dir",
            trace,
        )
        manifest = trace / "trace.json"
        result = json.loads(manifest.read_text())
        if result["status"] != "full_root_graph_extracted":
            raise RuntimeError(f"{role}: {result.get('error', result['status'])}")
        run(
            "legacy-dll-cnn-generic-compose",
            "--manifest",
            manifest,
            "--native",
            native,
            "--output",
            cnn / "independent" / key / role,
        )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(convert_cnn, ("CNN1", "CNN2")))
    run("repack_legacy_models", "--indices", key)
    return (
        output
        / "repacked-legacy"
        / key
        / Path(recipes[index - 1]["voice"]["path"]).name
    )


def publish(result, destination):
    # The work directory and the model directory may be on different volumes.
    with tempfile.NamedTemporaryFile(dir=destination.parent) as stage:
        with result.open("rb") as stream:
            shutil.copyfileobj(stream, stage)
        stage.flush()
        os.link(stage.name, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice", type=Path)
    parser.add_argument("dll", type=Path)
    parser.add_argument(
        "--output", type=Path, default=HERE.parents[1] / "models/converted"
    )
    parser.add_argument(
        "--jobs", type=int, choices=(1, 2), default=1, help="parallel CNN conversions"
    )
    parser.add_argument(
        "--check", action="store_true", help="verify inputs without executing the DLL"
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="keep intermediate files for diagnostics",
    )
    args = parser.parse_args()
    try:
        index, recipes = identify(args.voice, args.dll)
        source = Path(recipes[index - 1]["voice"]["path"])
        destination = args.output.resolve() / Path(*source.parts[-3:])
        print(f"Matched recipe {index}: {destination}", flush=True)
        if args.check:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite {destination}")
        for program in ("wine", "winegcc", "objdump"):
            if not shutil.which(program):
                raise RuntimeError(f"missing required command: {program}")
        root = Path(tempfile.mkdtemp(prefix="sing-"))
        try:
            result = convert(root, index, recipes, args.voice, args.dll, args.jobs)
            publish(result, destination)
            print(f"Published {destination}")
        finally:
            if args.keep_work:
                print(f"Work directory: {root}")
            else:
                shutil.rmtree(root)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")


if __name__ == "__main__":
    main()
