# Legacy Sing converter

Convert one original v1 Sing `.tsnvoice` and its matching Windows DLL to a
single `.tsnvoice` with embedded ONNX Runtime models. The server only needs
the converted file and its usual Talk and dictionary resources.

The [downloader](../../docs/downloads.md#legacy-sing-voices) already runs this
tool and publishes directly under `models/<voice-id>/<version>/`. Use the
standalone command below for individual pairs. Keep only one copy of each
converted version under `models/`.

## Usage

Run from the server repository root on x86-64 Linux with uv, Wine, winegcc,
GNU objdump (binutils) and a C compiler. The converter supports Python 3.12 through 3.14
and has its own virtual environment and lockfile.
It runs the DLL during conversion. Use trusted files from your installation.

```sh
voice="/path/to/voice.tsnvoice"
dll="/path/to/matching.dll"
python3 scripts/legacy/convert.py "$voice" "$dll" --check
uv run --project scripts/legacy --locked scripts/legacy/convert.py "$voice" "$dll"
cargo run --release
```

The first command checks the SHA-256 pair using only the Python standard
library. A match identifies the recipe, including the version. Some versions
have identical voice files and different DLLs. Unknown pairs are rejected
before any DLL runs.

The conversion can take tens of minutes or longer and needs several GiB of
temporary storage. Set `TMPDIR` to a local filesystem with enough free space.
The converter uses a private Wine prefix for each run. It writes the package
to `models/converted/<voice-id>/<version>/<voice-id>.tsnvoice` after validation.
It never replaces the original or an existing output. Restart the server to
refresh `/speakers`.

| Option | Effect |
|---|---|
| `--check` | Identify the pair without executing the DLL or writing files. |
| `--output DIR` | Choose a different output root. Use a directory under the server's `--models` root for automatic discovery. |
| `--jobs 2` | Process CNN1 and CNN2 concurrently. The default is one to limit peak memory use. |
| `--keep-work` | Retain intermediate graphs, native test data and validation reports. The printed workspace contains copies of the inputs. |

## Scope

[recipes.json](recipes.json) identifies 32 known DLL and voice pairs by hash.
During conversion, [cnn.py](engine/cnn.py) reads the DLL section table and
uses GNU objdump to identify the two CNNs by the dimensions in the voice
configuration. It writes call descriptors for the selected pair to the
temporary working directory. Model weights come from the supplied inputs.

The server uses the Japanese profiles (29 pairs). The other three pairs
are English voices. Conversion does not add language support. See the
[rendering limitations](../../docs/implementation.md#scope-and-limitations)
for legacy excitation and emotion handling.

## Validation

The converter records four reference inputs per network, exports the FFNN
and both CNNs, and converts the optional Beta vocoder. It preserves the
question definitions and HMM data. Before publication it reads the package
back and compares embedded network outputs with the DLL on those inputs.
These checks cover the networks, not audio parity with the editor.

```sh
python3 -m unittest discover -s scripts/legacy
cargo test --release --lib repacked_legacy_inventory_loads_and_runs -- --ignored
```

The Rust test requires at least one converted package. Set
`VOISONA_CONVERTED_DIR` if you changed the output root.
