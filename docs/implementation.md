# Speech synthesis and testing

## From Japanese text to audio

1. The [dictionary reader](../src/synthesis/dictionary.rs) segments Japanese
   text. The [number processor](../src/synthesis/numbers.rs) applies ordered
   replacements and expands numeric expressions. Talk's `dict.bin` supplies
   mora, part-of-speech, and conjugation tables.
2. The [pronunciation stage](../src/synthesis/talk_pronunciation.rs) applies
   long-vowel and devoicing markers and builds word, mora, and phoneme records.
   The pipeline uses `jpreprocess-njd` 0.17.0 for number, pronunciation, and
   devoicing rules. The original analysis compared 49 number rule sets.
3. The [accent model](../src/synthesis/talk_accent.rs) uses `naa.bin` for
   pitch accents and phrase connections. Missing resources cause an error.
4. Talk's [duration network](../src/synthesis/talk_duration.rs) predicts
   phoneme lengths. Its [pitch networks](../src/synthesis/talk_pitch.rs)
   predict a continuous pitch curve. The optional score field `score_lf0`
   contains one finite natural logarithm of frequency in Hz per 5 ms frame.
5. The Sing HMM allocates states within each predicted phoneme duration.
   The Sing acoustic networks use the pitch curve and retain their own
   expression, vibrato, and voiced/unvoiced decisions. Talk receives unvoiced
   vowel markers while Sing receives its own phoneme notation. Only timing
   and pitch pass between the two models.

The [Singer table](../resources/README.md) is embedded at build time. The
[Talk resources](downloads.md#japanese-dictionary) load from disk. Rust runs
inference and signal processing locally using the ONNX Runtime CPU shared
library. The tested combination used ONNX Runtime 1.32.0 and `ort` 2.0.0-rc.15.

## Acoustic rendering

The frontend uses longest-prefix kana matching and handles syllables,
closures, and long vowels. Duration processing uses HMM trees, probability
distributions, modifiers, and variance-weighted integer allocation. The
acoustic path expands states, clips numeric features, and crossfades CNN
context windows. It models voicing, vibrato phase and envelope, and C0 gating.

The [waveform stage](../src/synthesis/dsp.rs) includes mode-1 MLSA stability
correction, BAP spectrum conversion, zero-iteration cepstral analysis, polar
Gaussian excitation, an optional learned prenet, and streaming MLSA filtering.
The usual prenet path leaves `MlsaCheck` disabled, following
`SYNTHESIZER_USE_GIVEN_EXCITATION=false`. The library exposes
`Synthesizer::set_mlsa_check(true)` for experiments. Output scaling divides
raw MLSA samples by 32768 and clips to the PCM16 range without whole-file
peak normalization.

## Scope and limitations

The server [selects a compatible Japanese Talk package](downloads.md#selection-and-storage) at startup.
Without `--model`, the server recursively scans for `.tsnvoice` files, skips
Talk packages, and checks Sing profiles before listing them. It logs excluded
voices at startup. Full network validation runs when a voice loads. Explicit
`--model` arguments bypass discovery and trigger full validation at startup.

Sing ORT profiles supply feature widths, speaker and emotion codes,
prenet window sizes and Padé order. The server uses the first emotion code
and a one-frame vibrato majority filter (no smoothing) when the filter size
is absent. Output parity with the editor has not been verified.

The server skips original DLL packages. The [legacy converter](../scripts/legacy/README.md)
embeds the networks for use without Wine or the DLL. Encrypted v2 voices
remain unsupported.

[SINGER2](singer2.md) changes the phone flags in the 118-field labels.
[Cross-Lingual models](cross-lingual.md) select the Japanese context network
and HMMs by language even when the package name starts with a different
locale. The server uses one language throughout an utterance.

The HMM metadata identifies the phone inventory. For monolingual English
and Mandarin packages the [label adapter](../src/synthesis/labels.rs)
substitutes approximate sounds, keeping the original Japanese phone count
and Talk timing. For example, English maps `a` to `aa` and Mandarin maps
`ts` to `c`. Consonant clusters, stress, tones and Japanese vowel length
may sound unnatural. Text analysis remains Japanese for all packages.

The server uses the first style's duration weights. If a multi-HMM package
has no duration codes and the number of style candidates matches the HMM
count, the server uses the first HMM. Both plain and binary HTS duration
data are supported. A missing Padé order defaults to 5 for voices without
a prenet. These voices feed
the excitation directly to the MLSA filter. For 22-band aperiodicity the
server approximates the eight logit coefficients by cosine projection on
equally spaced band centers. This can change breathiness and timbre.

The score adapter rounds absolute note boundaries. Its defaults disable
realignment, state skipping, and shortened silence, use duration mode 0 and
fade 0, and enable parameter modification. The original UI may override them.

No reference capture from the original application establishes exact agreement
for intermediate labels, arrays, or audio. Open questions include annotated
number grouping, category and pronunciation processing, devoicing, phrase
contexts, expression controls, optional realignment, silence handling,
filter latency, binary-pattern edge cases, FFT and inference precision,
export gain, and quantization.

## Tests

Run from the repository root. The default tests use local fixtures and
mocked downloads.

```sh
uv run --with requests python -m unittest discover -s tests -p 'test_*.py'
cargo test
cargo clippy --all-targets
```

After [setup](downloads.md), run the tests that use real dictionaries and
models. The profile test requires the original Japanese legacy voices. The
[converter tests](../scripts/legacy/README.md#validation) cover converted packages.

```sh
cargo test --release --lib -- --ignored --skip repacked_legacy_inventory_loads_and_runs
cargo test --release --test synthesis -- --ignored --nocapture
```

These tests cover kanji, particles, 24 numeric contexts, HMM durations,
phoneme boundaries, pitch replay, pauses, invalid pitch, and accent prediction
across multiple 60-mora windows. Waveform checks include a 1,201-frame render
across CNN boundaries and a one-frame prenet tail.

The real-model suite also checks the two phone flag formats, selection of
a non-first Japanese branch, split MGC and multi-HMM duration profiles.
To keep WAV files and per-package logs for every installed Sing version,
run the following commands.

```sh
cargo build --release --example synthesize_text
python3 scripts/check_text_models.py --text 'こんにちは。' --output target/voice-check
```

With the server running, use `python3 tests/http_smoke.py` to check metadata,
request validation, WAV format, and the effect of changing speech speed.
Add `--all-styles` to render a short sentence with every listed style.
