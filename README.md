# voisona-sing-server

Rust client and CLI for the VoiSona Song (`TSSinger`) license/download API.

The binary is `download_all_song`. It logs in with the account stored in
`Talker/config.json`, reads `licenses/status`, selects every `TSSinger` record,
and downloads each catalog version into:

```
<output>/<voice>/<version>/<file>
```

The field named `license_key` in `config.json` is the account password used by
the API, not a per-voice key. The config path is selected in this order:
`--config`, `$VOISONA_CONFIG`, then
`Techno-Speech/VoiSona Talk/Talker/config.json` relative to the current working
directory.

## Run

```bash
cargo run --bin download_all_song -- \
  --config "../Techno-Speech/VoiSona Talk/Talker/config.json" \
  --output models
```

The default is the full parity set:

- every version of every licensed Song voice (12 files for the two Chis-A
  licenses on the reference account)
- every version of every Song trial (75 files across 41 trial licenses)

That is 87 files on the reference account. Use `--latest-only` for one file per
voice: 2 Chis-A files plus 41 trials = 43 files.

## Options

```text
--config PATH       Talker/config.json
-o, --output DIR    output directory (default: song-downloads)
--no-trials         skip trial_licenses
--latest-only       take only the last version of each voice
--overwrite         replace an existing file even if its hash is wrong
--no-verify         skip catalog hash verification
--dry-run           resolve and print URLs without downloading
--voice TEXT        filter by voice name or speaker
--limit N           stop after N selected files
-q, --quiet         suppress the per-file start line
```

## Integrity and layout

Downloads are streamed to a sibling `.part` file, checked against the catalog
hash (MD5 for the current 32-hex hashes; SHA-256 is supported for 64-hex
hashes), and moved into place with `rename`. An existing file is skipped only
when its hash matches. A hash mismatch aborts that file and leaves the existing
file alone unless `--overwrite` is set.

The downloader is product-agnostic; the parser in the Python `voisona` package
is Talk-specific. A Song `.tsnvoice` downloads and verifies, but its container
layout is not parsed by that package yet.

## Build and test

```bash
cargo test
cargo clippy --all-targets
```
