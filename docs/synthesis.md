# Offline WAV synthesis

Run these examples from the repository root after [downloading the models](downloads.md).
They use the same speech pipeline as the HTTP server.

## Quick example

```sh
cargo run --release --example synthesize_text -- '123円です。'
```

The [example](../examples/synthesize_text.rs) writes `output/chisa-text.wav`
and three JSON files with the same filename stem. The `-request` file contains
the replayable score, the `-prosody` file records timing and pitch, and the
remaining JSON file contains synthesis statistics. Override the defaults with
`--model FILE`, `--talk-model FILE`, or `--output FILE`.

## Generate and replay a score

```sh
mkdir -p output
model=models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice
cargo run --release --bin synthesize -- \
  --model "$model" --text '私は学生です。' --speech-rate 1.0 \
  --output output/hello.wav --dump-request output/hello-request.json \
  --dump-timing output/hello-prosody.json --dump-reading output/hello-reading.json \
  --report output/hello-stats.json

cargo run --release --bin synthesize -- \
  --model "$model" --input output/hello-request.json --output output/replay.wav
```

The [synthesize CLI](../src/bin/synthesize.rs) requires a Sing model, an
output file, and exactly one of `--text` and `--input`. The replay file contains
timed phoneme labels and can be rendered without running Talk inference.
The HTTP audio query has a different schema and cannot be used as a replay file.

| Argument | Purpose |
| --- | --- |
| `--model FILE` | Sing voice package |
| `-o, --output FILE` | Destination WAV file |
| `--text TEXT` | Japanese text to analyze |
| `--input FILE` | Saved synthesis request |
| `--dictionary PATH` | Dictionary directory or `dict.bin` |
| `--talk-model FILE` | Talk package for text input, defaulting to the highest compatible Japanese version |
| `--speech-rate N` | Speaking speed for text input, default 1.0 |
| `--tempo N` | Sing score tempo for text input, default 150 BPM, independent of Talk timing |
| `--seed N` | Noise seed for text input, default 1 |
| `--threads N` | Inference threads, default 2 |
| `--dump-request FILE` | Save the timed score for replay |
| `--dump-reading FILE` | Save tokens and pronunciation for text input |
| `--dump-timing FILE` | Save Talk timing and pitch for text input |
| `--report FILE` | Save waveform statistics |

## Rust API

```rust,ignore
use voisona_sing_server::synthesis::{Synthesizer, TalkDurationModel, TextRequest};

let mut synth = Synthesizer::load(sing_path, 2)?;
let mut talk = TalkDurationModel::load_with_pitch(talk_path, 2)?;
let (request, prosody) = synth.prepare_text_with_talk_prosody(
    &TextRequest::new("私は学生です。"), &mut talk, 1.0,
)?;
synth.synthesize(&request)?.write_wav("speech.wav")?;
```

For an explicit score, see [synthesize_vowels](../examples/synthesize_vowels.rs).
The library also exposes fixed-score and HMM timing adapters.
