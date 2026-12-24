#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["binary-refinery==0.11.3", "requests>=2.32,<3"]
# ///
"""Download Sing and Talk assets and convert legacy Sing voices."""
import argparse
from http.client import HTTPException
import os
from pathlib import Path
import sys

import requests

import talk_dictionary
import voice_download

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=os.getenv("VOISONA_CONFIG"))
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "models")
    parser.add_argument("--catalog-input", type=Path, help="Reuse a saved catalog")
    parser.add_argument("--no-trials", action="store_true")
    parser.add_argument("--legacy-dir", type=Path, help="Original DLL voices and libraries (default: legacy/ beside the output directory)")
    parser.add_argument("--skip-conversion", action="store_true", help="Store legacy inputs without running the converter")
    parser.add_argument("--conversion-jobs", type=int, choices=(1, 2), default=1, help="Parallel CNNs per legacy voice (default: 1)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dictionary-only", action="store_true", help="Skip model downloads and login")
    mode.add_argument("--skip-dictionary", action="store_true", help="Only download voice packages")
    parser.add_argument("--installer", type=Path, help="Use a local Talk EXE instead of downloading")
    parser.add_argument("--catalog-output", type=Path, help="Save the full catalog here")
    parser.add_argument("--catalog-only", action="store_true", help="Only save the catalog")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--talk-only", action="store_true", help="Skip Sing voices")
    selection.add_argument("--song-only", action="store_true", help="Skip Talk and dictionary")
    selection.add_argument("--dll-only", action="store_true", help="Only download Sing Windows DLLs")
    parser.add_argument("--latest-only", action="store_true", help="Use last catalog version per Sing voice")
    parser.add_argument("--voice", help="Filter by voice or speaker name")
    parser.add_argument("--limit", type=int, help="Maximum number of Sing versions")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing model files")
    parser.add_argument("--no-verify", action="store_true", help="Disable catalog hash checks")
    parser.add_argument("--dry-run", action="store_true", help="Resolve URLs without fetching files or dictionary")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.catalog_only and args.dll_only:
        parser.error("--catalog-only and --dll-only cannot be combined")
    if args.catalog_only or args.dll_only or args.song_only or args.dry_run:
        if args.dictionary_only:
            parser.error("--dictionary-only cannot be combined with model-only options")
        args.skip_dictionary = True
    if args.installer and args.skip_dictionary:
        parser.error("--installer cannot be used with --skip-dictionary")
    config = args.config
    if config is None:
        config = ROOT.parent / "Techno-Speech/VoiSona Talk/Talker/config.json"
        if not config.is_file():
            config = ROOT / "config.json"
    args.config = config.expanduser()
    args.output = args.output.expanduser().resolve()
    args.legacy_dir = (args.legacy_dir or args.output.parent / "legacy").expanduser().resolve()
    if not (args.catalog_only or args.dictionary_only) and (args.legacy_dir.is_relative_to(args.output) or args.output.is_relative_to(args.legacy_dir)):
        parser.error("--legacy-dir and --output must be separate, non-nested directories")
    if not args.dictionary_only and not args.catalog_input and not args.config.is_file():
        parser.error("Supply the installed Talker/config.json with --config or VOISONA_CONFIG")
    try:
        if not args.skip_dictionary:
            talk_dictionary.install(args.output, args.installer)
        return 0 if args.dictionary_only else voice_download.run(args)
    except (OSError, ValueError, HTTPException, requests.RequestException) as error:
        parser.exit(1, f"Download error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
