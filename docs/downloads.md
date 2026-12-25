# Downloading models and dictionaries

Run [download_models.py](../scripts/download_models.py) from the repository root.
uv installs the Python dependencies declared in the script. The first run may
take a few minutes to build them. The downloader runs entirely in Python.

```sh
uv run scripts/download_models.py --help
uv run scripts/download_models.py --config "/path/to/Talker/config.json"
```

## Account and catalog

Pass the path to your VoiSona Talk account configuration with `--config PATH`
or set `VOISONA_CONFIG`. The command-line option takes precedence. You can
also place `config.json` in the repository root as a fallback.

Keep credentials, the account catalog, and resolved download URLs private.
The catalog contains the full response from `licenses/status/`, including
entries excluded by your filters. The default path is `models/catalog.json`.

```sh
uv run scripts/download_models.py --catalog-only
uv run scripts/download_models.py --catalog-input models/catalog.json --no-trials
```

A saved catalog lets you verify local packages without logging in. Resolving
URLs for missing packages still requires credentials.

## Options

| Option | Effect |
| --- | --- |
| `--config PATH` | Read the account configuration from this file. |
| `-o, --output DIR` | Save files under this directory. Defaults to `models/`. Pass the same directory to the server with `--models`. |
| `--catalog-input PATH` | Read a saved catalog instead of fetching a new one. |
| `--catalog-output PATH` | Choose where to save the full catalog. |
| `--catalog-only` | Save the catalog and stop before fetching any packages or dictionaries. |
| `--no-trials` | Exclude trial licenses. |
| `--voice TEXT` | Match a Sing or Talk voice or speaker name, ignoring case. |
| `--latest-only` | Select the last catalog version of each Sing or Talk voice. |
| `--limit N` | Keep the first N selected versions across both types. |
| `--talk-only` | Download Talk voices and the dictionary. Add `--skip-dictionary` for voices alone. |
| `--song-only` | Skip Talk and the dictionary. |
| `--legacy-dir PATH` | Store original legacy voices and DLLs here. Defaults to `legacy/` beside the output directory. |
| `--skip-conversion` | Download legacy inputs and defer conversion. |
| `--conversion-jobs {1,2}` | Use one or two workers per conversion. Defaults to one. |
| `--dll-only` | Fetch only Windows DLLs for the selected Sing versions. |
| `--dictionary-only` | Fetch the dictionary and text processing files without account credentials. |
| `--installer FILE` | Read a local Windows installer instead of fetching it. |
| `--skip-dictionary` | Skip the dictionary and generated text processing files. |
| `--overwrite` | Download selected files again and rebuild selected conversions. |
| `--no-verify` | Skip catalog checksum verification for model transfers. |
| `--dry-run` | Resolve and print URLs for pending transfers. Skip the dictionary, transfers and conversion. |
| `-q, --quiet` | Suppress per-file progress lines. |

## Selection and storage

[voice_download.py](../scripts/voice_download.py) processes licenses before
trials and skips invalid entries. By default it downloads every available
version of every Sing and Talk voice in the account catalog, in all languages.
It keeps the first record for each filename and version. Either type can be
absent. Only Sing packages go through legacy conversion.

At startup the server tries Japanese Talk files (`*_ja_JP_*_tts.tsnvoice`)
under `--models` in descending numeric version order, breaking ties by path.
It uses the first package that loads with duration and pitch support, then
keeps it in memory for all Sing voices. If none loads, it checks the installed
Talk voices. Pass `--talk-model FILE` to use a specific package without fallback.

Packages use `<output>/<voice-id>/<version>/<filename>`. The downloader
writes a temporary file in the destination directory, checks the catalog MD5
or SHA-256 when available, then replaces the destination. A matching existing
file is reused. A mismatch stops that transfer unless you pass `--overwrite`.

## Legacy Sing voices

The downloader reads the Sing package configuration. Voices with an embedded
runtime stay in the output directory. For a v1 voice that names an external
library without a runtime, the downloader saves the original in
`legacy/<voice-id>/<version>/` and fetches the matching Windows DLL using
its own catalog version and checksum. Keep the output and legacy directories separate.

After all transfers, the downloader runs the [legacy converter](../scripts/legacy/README.md)
for each pair in turn. It requires uv, x86-64 Linux, Wine, winegcc, GNU objdump (binutils), a C compiler
and several GiB of temporary space. The converter checks both files against
known SHA-256 pairs before executing the DLL, even with `--no-verify`.
Only validated packages are published to `<output>/<voice-id>/<version>/`.
The server needs no DLL. It accepts Japanese text and can also use converted English voices with [approximate pronunciation](implementation.md#scope-and-limitations).

Run again without `--skip-conversion` to resume. A `.conversion.json` file
beside each original records the hashes of both inputs and the converted
package. Matching conversions are skipped. If an existing output has no
matching record, check it before using `--overwrite`. A failed conversion
leaves the inputs available for retry and does not replace a working package.
The downloader continues with other voices and exits with an error if any failed.

## Japanese dictionary

```sh
uv run scripts/download_models.py --dictionary-only
uv run scripts/download_models.py --dictionary-only --installer /path/to/installer.exe
```

[talk_dictionary.py](../scripts/talk_dictionary.py) follows the
[official Windows download](https://voisona.com/talk/download/windows/) to
the VoiSona CDN. It uses `binary-refinery` to locate and verify Inno Setup
entries by name. Neither the installer nor the application runs. Both stay
in temporary storage when downloaded.

The dictionary lives under `<output>/dic/Talker/ja_JP.UTF-8/`. It contains
`dict.bin`, `sys.dic`, `matrix.bin`, `char.bin`, `unk.dic`, and the accent
model `naa.bin`. [talk_resources.py](../scripts/talk_resources.py) locates
tables and the label template in the PE sections of `VoiSona Talk.exe`.
It identifies their structure without fixed addresses or a fixed installer
version. Missing or ambiguous matches stop extraction.

| File under `frontend/` | Contents |
| --- | --- |
| `japanese-number-rules.json` | Ordered text replacements, numeric aliases, and digit records |
| `talker-japanese-template.txt` | Japanese phoneme label template |
| `extraction.json` | Source EXE name, installer information, SHA-256 hashes, and byte ranges |

Ranges use zero-based file offsets into the extracted EXE, with the end
excluded. String ranges follow table row and column order and include the
terminating NUL. Table ranges exclude the terminating row.

The first two files support speech synthesis. The downloader stores
`extraction.json` only in the dictionary's `frontend/` directory and uses
it to verify the files on subsequent runs.

If only the six dictionary files exist, the downloader adds `frontend/` after
matching them against the installer. A complete verified installation skips
the download. Use a fresh `--output` directory to try a different release.

## Runtime lookup

The server uses `--dictionary`, then `VOISONA_JAPANESE_DICT`, then the
dictionary under `--models`. If `frontend/` is missing beside
`dict.bin`, the server looks in the repository's default downloaded dictionary.
Run `uv run scripts/download_models.py --dictionary-only` to populate it.
