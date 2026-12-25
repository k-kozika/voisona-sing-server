# voisona-sing-server

A local HTTP server that reads Japanese text aloud using a VoiSona Sing voice.
VoiSona Talk supplies the rhythm and intonation.

## Usage

Install Rust with Cargo, uv, Python 3.11+, and the ONNX Runtime CPU shared library.
Set `ORT_DYLIB_PATH` to the library file if the system cannot find it.

Run these commands from the repository root. Replace the config path with your
VoiSona Talk account configuration.

```sh
uv run scripts/download_models.py --config "/path/to/Talker/config.json"
cargo run --release
```

The first command downloads the Japanese dictionary and all available
Talk and Sing versions, including trials. Add `--no-trials` to exclude trials.
The server uses one compatible Japanese Talk package for rhythm and intonation.
The server lists compatible Sing packages in `models/`, including SINGER2
and Cross-Lingual versions. Cross-Lingual voices use Japanese. English-only
and Mandarin-only voices approximate Japanese sounds. Select a version from the style menu
when a speaker has multiple versions. Restart after adding packages.

The downloader saves older voices and their DLLs in `legacy/` and automatically
[converts them](docs/downloads.md#legacy-sing-voices) into standalone packages
in `models/`. Conversion requires x86-64 Linux, Wine, winegcc, GNU objdump (binutils) and a C compiler.
It can take an hour or more per voice. Use `--skip-conversion` to defer it.

Open [the speech demo](http://127.0.0.1:3000/) to try it. The server has no
authentication. Keep it on localhost unless you provide access controls.

## CLI arguments

Pass server options after `--`, for example
`cargo run --release -- --listen 127.0.0.1:50021`.

| Option | Purpose | Default |
| --- | --- | --- |
| `-l, --listen IP:PORT` | Bind address | `127.0.0.1:3000` |
| `--models DIR` | Look up models and dictionary files here | `models/` |
| `--model FILE` | Limit the list to these Sing files. Repeat as needed. | All compatible versions |
| `--talk-model FILE` | Select the Talk package | Highest compatible Japanese version |
| `--dictionary PATH` | Select a dictionary directory or `dict.bin` | Automatic |

See [download options](docs/downloads.md) and [offline WAV synthesis](docs/synthesis.md)
for the other commands.

## API

The four endpoints follow the VOICEVOX request flow. **The query JSON is specific
to this server.** Clients can pass it through unchanged or edit `speedScale`.

| Endpoint | Input | Response |
| --- | --- | --- |
| `GET /speakers` | None | Speakers with UUIDs and numeric style IDs |
| `GET /speaker_info` | `speaker_uuid`, optional `resource_format=base64\|url` | Speaker and style details |
| `POST /audio_query` | URL parameters `text` and `speaker` | JSON such as `{"speaker":0,"text":"こんにちは。","speedScale":1.0}` |
| `POST /synthesis` | Query JSON body, optional `speaker` URL override | 48 kHz mono PCM16 WAV |

Use `styles[].id` from `/speakers` for `speaker`. The latest available Chis-A version uses `0`.
Higher `speedScale` values produce faster speech. Each request accepts up to
1,000 characters and can produce up to 60 seconds of audio.

```sh
base=http://127.0.0.1:3000
curl -fsS -X POST -G "$base/audio_query" \
  --data-urlencode 'text=こんにちは。' --data-urlencode 'speaker=0' -o query.json
curl -fsS "$base/synthesis" -H 'Content-Type: application/json' \
  --data-binary @query.json -o hello.wav
```

See [API behavior and errors](docs/api.md) and [implementation and tests](docs/implementation.md).
