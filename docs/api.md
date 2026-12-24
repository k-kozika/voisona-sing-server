# HTTP API behavior

Start the server with `cargo run --release`. The [browser demo](http://127.0.0.1:3000/)
uses the same endpoints as the [curl example](../README.md#api).

## Speaker selection

```sh
base=http://127.0.0.1:3000
curl -fsS "$base/speakers"
```

The server groups packages by filename stem and reads the version from the
parent directory. Each version is a `talk` style, newest first. A single
version appears as `ノーマル`. Multiple versions appear as `v2.1.0`, `v2.0.0`, etc.
Display names come from `catalog.json` when available.

The filename stem determines the speaker UUID and the newest version's style
ID (zero for Chis-A). Older styles use IDs derived from the stem and version.
Refresh `/speakers` after installing a newer version or changing the selection.
Duplicate versions of one speaker and style ID collisions fail at startup.

Use the speaker UUID for metadata and the integer style ID for speech.
For example, to inspect the first speaker using Python to read the UUID:

```sh
uuid=$(curl -fsS "$base/speakers" | python3 -c 'import json, sys; print(json.load(sys.stdin)[0]["speaker_uuid"])')
curl -fsS "$base/speaker_info?speaker_uuid=$uuid"
```

The default `resource_format=base64` returns a transparent PNG placeholder.
With `resource_format=url`, the server returns the same PNG as a data URL.
The sample list is empty and synthesis morphing is disabled.

## Speech requests

`POST /audio_query` validates the URL parameters and returns a self-contained
JSON object. The server keeps no session between calls. You can change
`speedScale` before sending the object to `POST /synthesis` with
`Content-Type: application/json`. Valid speeds range from 0.01 to 100,
with 1.0 as the default. The optional `speaker` URL parameter on
`/synthesis` takes precedence over the style ID in the body.

```sh
curl -fsS "$base/synthesis?speaker=0" -H 'Content-Type: application/json' \
  -d '{"speaker":0,"text":"こんにちは。","speedScale":1.25}' -o fast.wav
```

The API follows the [VOICEVOX speaker schema](https://github.com/VOICEVOX/voicevox_engine/blob/master/voicevox_engine/metas/metas.py)
and [two-step request flow](https://github.com/VOICEVOX/voicevox_engine/blob/master/voicevox_engine/app/routers/tts_pipeline.py).
Clients that inspect or edit standard VOICEVOX accent phrases require an adapter.
The server computes reading, accent, timing, and intonation during synthesis.
The response is a mono, 48 kHz, 16-bit PCM WAV file.

## Limits and errors

The server keeps the Talk model and dictionary in memory. Switching styles
loads the requested Sing package and releases the previous one. One worker processes jobs
in order, with room for 16 pending requests.

| HTTP status | Cause |
| --- | --- |
| 404 | Unknown speaker UUID or style ID |
| 422 | Blank text, more than 1,000 characters, an out-of-range speed, or a synthesis failure such as audio exceeding 60 seconds |
| 503 | The synthesis queue is full or unavailable |
| 500 | The worker stopped before it returned a result |

Application errors include a JSON `detail` field. The HTTP framework can
reject malformed query parameters or JSON before the application handles them.
