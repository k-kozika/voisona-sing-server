#!/usr/bin/env python3
"""Run the text example against every local Sing package, retaining all outputs.

Build first: cargo build --release --example synthesize_text
Run: python3 scripts/check_text_models.py
"""

import argparse
from array import array
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import quote
import wave


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="123円です。")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--talk-model", type=Path)
    args = parser.parse_args()
    binary = root / "target/release/examples/synthesize_text"
    if not binary.is_file():
        parser.error("build the release synthesize_text example first")
    models = sorted((root / "models").rglob("*_svss.tsnvoice"))
    if not models:
        parser.error("no models found")
    started = datetime.now(timezone.utc)
    output = (args.output or root / "output/model-checks" / started.strftime("%Y%m%dT%H%M%SZ")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "started_utc": started.isoformat(), "text": args.text,
        "timeout_seconds": args.timeout, "total": len(models),
        "example_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "talk_model_override": str(args.talk_model) if args.talk_model else None,
        "results": [],
    }
    for index, model in enumerate(models, 1):
        folder = output / f"{index:03d}"
        folder.mkdir()
        wav = folder / "speech.wav"
        command = [str(binary), args.text, "--model", str(model), "--output", str(wav)]
        if args.talk_model:
            command.extend(["--talk-model", str(args.talk_model.resolve())])
        result = {"model": str(model.relative_to(root)), "command": command,
                  "log": str((folder / "run.log").relative_to(output))}
        begin = time.monotonic()
        with (folder / "run.log").open("w") as log:
            try:
                completed = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                           timeout=args.timeout, check=False)
                result["exit_code"] = completed.returncode
                result["status"] = "ok" if completed.returncode == 0 else "error"
            except subprocess.TimeoutExpired:
                result.update(status="timeout", exit_code=None)
        result["elapsed_seconds"] = round(time.monotonic() - begin, 3)
        log_text = (folder / "run.log").read_text(errors="replace")
        if result["status"] == "ok":
            try:
                with wave.open(str(wav), "rb") as reader:
                    if reader.getsampwidth() != 2 or reader.getnchannels() != 1:
                        raise ValueError("expected mono PCM16")
                    samples = array("h", reader.readframes(reader.getnframes()))
                    if sys.byteorder != "little":
                        samples.byteswap()
                    if not samples or not any(samples):
                        raise ValueError("empty or silent WAV")
                    result["wav"] = str(wav.relative_to(output))
                    result["sample_rate"] = reader.getframerate()
                    result["seconds"] = reader.getnframes() / reader.getframerate()
                    result["peak_pcm16"] = max(abs(sample) for sample in samples)
                stats = json.loads(wav.with_suffix(".json").read_text())
                result["synthesis_report"] = stats
            except (OSError, ValueError, wave.Error) as error:
                result.update(status="invalid_output", error=str(error))
        else:
            error = log_text[log_text.find("Error:"):] if "Error:" in log_text else log_text
            result["error"] = error.strip() or f"process exited {result['exit_code']}"
        report["results"].append(result)
        report["counts"] = dict(Counter(row["status"] for row in report["results"]))
        (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        detail = result.get("error", f"{result.get('seconds', 0):.3f}s").splitlines()[0]
        print(f"[{index}/{len(models)}] {result['status']}: {result['model']}: {detail}", flush=True)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Sing model text synthesis check", "", f"Text: {args.text}", "",
             f"Results: {report['counts']} (total {len(models)})", "",
             "Default Talk donor is used unless overridden. Checks cover this text only; audio quality is not rated.", "",
             "## Error groups", ""]
    for error, count in Counter(row["error"] for row in report["results"] if "error" in row).most_common():
        lines.extend([f"### {count} models", "", "```text", error, "```", ""])
    lines.extend(["## All models", "", "| Model | Result | WAV / error log |", "|---|---|---|"])
    for row in report["results"]:
        target = row.get("wav", row["log"])
        lines.append(f"| {row['model']} | {row['status']} | [file]({quote(target)}) |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"Report: {output / 'summary.md'}", flush=True)
    return 1 if any(row["status"] != "ok" for row in report["results"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
