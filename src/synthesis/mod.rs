//! Local CPU synthesis of Japanese text with ORT Song profiles.
//! Japanese text uses the optional local Talk dictionary, followed by a
//! quarter-note Song score and HMM-derived state times. Optional timing adapters
//! use unconstrained Song HMM times or Talk DURNN note-length predictions.
//! See the analysis documents for recovered contracts and remaining differences.

mod container;
mod dictionary;
pub use dictionary::{DictionaryReading, JapaneseDictionary, ReadingToken};
mod dsp;
mod features;
mod frontend;
mod labels;
mod talk_duration;
mod talk_pronunciation;
pub use talk_pronunciation::{TalkMora, TalkPronunciationReport, TalkWord};
mod timing;
pub use frontend::TextRequest;
pub use talk_duration::{
    TalkAccentReport, TalkDurationModel, TalkPhoneTiming, TalkProsodyReport, TalkTimingReport,
};
mod network;
mod numbers;
pub use numbers::NumberToken;

use std::{collections::BTreeMap, path::Path};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use container::Package;
use features::{Questions, note_name, validate_label};
use network::Network;

const MAX_FRAMES: usize = 12000;
const UNVOICED: f64 = -1e10;

fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;

    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(data) {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

fn default_seed() -> u64 {
    1
}

/// A timed phoneme supplied by the caller, with a Song full-context label.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TimedPhoneme {
    pub label: String,
    /// MIDI note number; null is an unpitched/silent phoneme.
    pub midi: Option<u8>,
    /// Explicit state durations in 5 ms frames, in state order 2..6.
    pub state_frames: [usize; 5],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SynthesisRequest {
    pub phonemes: Vec<TimedPhoneme>,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Optional continuous score, in natural-log Hz at 5 ms/frame. No unvoiced sentinel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_lf0: Option<Vec<f64>>,
}

#[derive(Debug, Serialize)]
pub struct SynthesisReport {
    pub voice_sha256: String,
    pub sample_rate: u32,
    pub frames: usize,
    pub samples: usize,
    pub seconds: f64,
    pub voiced_frames: usize,
    pub raw_peak: f64,
    pub raw_rms: f64,
    pub output_gain: f64,
    pub mlsa_check: bool,
    pub stabilized_frames: usize,
    pub seed: u64,
    /// Per-channel mean CNN1 values, useful when diagnosing feature errors.
    pub cnn1_mean: [f64; 7],
    pub latent_rms: f64,
    pub external_pitch: bool,
    pub score_hz_range: [f64; 2],
    pub rendered_hz_range: [f64; 2],
    pub implementation: &'static str,
}

pub struct SynthesisResult {
    /// Mono waveform with explicit PCM-unit conversion (raw MLSA / 32768).
    pub samples: Vec<f32>,
    pub report: SynthesisReport,
}

impl SynthesisResult {
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        self.write_wav_to(std::io::BufWriter::new(std::fs::File::create(path)?))
    }

    pub fn write_wav_to(&self, output: impl std::io::Write + std::io::Seek) -> Result<()> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: self.report.sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(output, spec)?;
        for &sample in &self.samples {
            ensure!(sample.is_finite(), "cannot write non-finite waveform");
            writer.write_sample((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
        }
        writer.finalize()?;
        Ok(())
    }
}

pub struct Synthesizer {
    voice_sha256: String,
    dictionary: Option<JapaneseDictionary>,
    questions: Questions,
    context: Option<ContextEncoder>,
    split_mgc: bool,
    ffnn: Network,
    cnn1: Network,
    cnn2: Network,
    prenet: Option<Network>,
    alpha: f64,
    sample_rate: u32,
    frame_period: usize,
    vib_window: usize,
    pade_order: usize,
    context_code: Vec<f32>,
    duration_model: timing::DurationModel,
    noise_gate: Option<f64>,
    mlsa_check: bool,
}

fn expect(config: &BTreeMap<String, String>, key: &str, value: &str) -> Result<()> {
    ensure!(
        config.get(key).map(String::as_str) == Some(value),
        "unsupported voice profile: {key} must be {value}, got {:?}",
        config.get(key)
    );
    Ok(())
}

struct ContextEncoder {
    unique: (Questions, Network),
    common: (Questions, Network),
}

impl ContextEncoder {
    fn encode(&mut self, request: &SynthesisRequest) -> Result<Vec<f32>> {
        let mut phones = Vec::new();
        let mut states = Vec::new();
        for p in &request.phonemes {
            self.unique.0.validate(&p.label)?;
            self.common.0.validate(&p.label)?;
            phones.extend(self.unique.0.state_features(&p.label, 0));
            for state in 0..5 {
                states.extend(self.common.0.state_features(&p.label, state));
            }
        }
        let unique = self.unique.1.sequence(&phones, 0)?;
        let common = self.common.1.sequence(&states, 0)?;
        Self::combine(&unique, &common)
    }

    // One language-specific embedding per phone, five common rows per phone.
    fn combine(unique: &[f64], common: &[f64]) -> Result<Vec<f32>> {
        ensure!(
            unique.len().is_multiple_of(32) && common.len() == 5 * unique.len(),
            "inconsistent CTXNN outputs"
        );
        let mut result = Vec::with_capacity(common.len() * 2);
        for (i, row) in common.as_chunks::<32>().0.iter().enumerate() {
            let offset = i / 5 * 32;
            result.extend(
                unique[offset..offset + 32]
                    .iter()
                    .chain(row)
                    .map(|&x| x as f32),
            );
        }
        Ok(result)
    }
}

struct Profile {
    frame_width: usize,
    state_width: usize,
    state_columns: usize,
    cnn_widths: (usize, usize),
    pade_order: usize,
    code: Vec<f32>,
}

impl Profile {
    fn parse(config: &BTreeMap<String, String>) -> Result<Self> {
        for (key, value) in [
            ("SAMPLING_FREQUENCY", "48000"),
            ("FRAME_PERIOD", "240"),
            ("NUM_STATES", "5"),
            ("LF0_CONTEXT_DIMENSIONS", "1"),
            ("GAMMA", "0"),
        ] {
            expect(config, key, value)?;
        }
        let number = |key: &str| -> Result<usize> {
            Ok(config
                .get(key)
                .with_context(|| format!("missing {key}"))?
                .parse()?)
        };
        let multilingual = config.contains_key("LANGUAGE");
        if multilingual {
            for (key, value) in [
                ("FFNN_NUM_INPUT_DIMENSIONS", "64"),
                ("ja_JP_UNIQUE_CTXNN_NUM_OUTPUT_DIMENSIONS", "32"),
                ("COMMON_CTXNN_NUM_OUTPUT_DIMENSIONS", "32"),
            ] {
                expect(config, key, value)?;
            }
        }
        let frame_width = number("FRAME_CONTEXT_DIMENSIONS")?;
        let phones = number("PHONEME_CONTEXT_DIMENSIONS")?;
        let state_columns = number("STATE_CONTEXT_DIMENSIONS")?;
        ensure!(
            if multilingual {
                state_columns == 0 && phones == 0
            } else {
                (phones > 0 && state_columns == 2) || (state_columns == 0 && phones == 836)
            },
            "unsupported state context"
        );
        let cnn_widths = match config.get("ACOUSTIC_FEATURES").map(String::as_str) {
            Some("LF0,VIB,MGC0,BAP0,MGC1,BAP1,LAT") => {
                expect(config, "ACOUSTIC_FEATURE_DIMENSIONS", "2,3,1,1,49,7,40")?;
                expect(config, "EXCITATION_TYPE", "mlsa_filter_based")?;
                (7, 96)
            }
            Some("LF0,VIB,BAP0,MGC,BAP,LAT") => {
                expect(config, "ACOUSTIC_FEATURE_DIMENSIONS", "2,3,1,50,7,40")?;
                expect(config, "EXCITATION_TYPE", "mlsa_filter_based")?;
                (7, 96)
            }
            Some("LF0,VIB,BAP0,MGC,BAP") => {
                expect(config, "ACOUSTIC_FEATURE_DIMENSIONS", "2,3,1,50,7")?;
                (7, 56)
            }
            Some("LF0,VIB,MGC,BAP") => {
                expect(config, "ACOUSTIC_FEATURE_DIMENSIONS", "2,3,50,22")?;
                (6, 71)
            }
            _ => anyhow::bail!("unsupported acoustic features"),
        };
        ensure!(
            matches!(
                (frame_width, phones),
                (
                    5,
                    0 | 613 | 759 | 821 | 835 | 836 | 859 | 870 | 888 | 903 | 936 | 1002
                ) | (40, 801)
            ),
            "unsupported frame/phoneme profile {frame_width}/{phones}"
        );
        let pade_order = if cnn_widths.1 != 96 && !config.contains_key("PADE_ORDER") {
            5
        } else {
            number("PADE_ORDER")?
        };
        ensure!(
            matches!(pade_order, 5 | 7),
            "unsupported Padé order {pade_order}"
        );
        // The first emotion candidate is the default. Speaker values can be
        // negative or all zero and must be passed through unchanged.
        let mut code = Vec::new();
        for key in ["EMOTION", "SPEAKER"] {
            let width = number(&format!("{key}_CONTEXT_DIMENSIONS"))?;
            ensure!(width <= 1024, "unexpected {key} code width");
            if width == 0 {
                continue;
            }
            let codes = config
                .get(&format!("ja_JP_{key}_CODE"))
                .or_else(|| config.get(&format!("{key}_CODE")));
            let Some(raw) = codes else {
                let field = if key == "SPEAKER" {
                    "SPEAKER_INDEX"
                } else {
                    "AVAILABLE_EMOTION_INDICES"
                };
                let index = config
                    .get(field)
                    .and_then(|v| v.split(',').next())
                    .with_context(|| format!("missing {key} code or index"))?
                    .parse::<usize>()?;
                ensure!(index < width, "invalid {key} index");
                code.extend((0..width).map(|i| if i == index { 1.0 } else { 0.0 }));
                continue;
            };
            ensure!(!raw.is_empty(), "empty {key} code");
            for (index, candidate) in raw.split_terminator(';').enumerate() {
                let values = candidate
                    .split(',')
                    .map(|s| s.trim().parse::<f32>())
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(
                    values.len() == width && values.iter().all(|x| x.is_finite()),
                    "invalid {key} code"
                );
                if index == 0 {
                    code.extend(values);
                }
            }
        }
        Ok(Self {
            frame_width,
            state_width: phones + state_columns,
            state_columns,
            cnn_widths,
            pade_order,
            code,
        })
    }
}

impl Synthesizer {
    /// Check the primary settings without creating any ONNX sessions.
    pub fn check_profile(path: &Path) -> Result<()> {
        Profile::parse(&Package::inspect(path)?)?;
        Ok(())
    }

    /// Keep the dictionary and the previous usable voice if loading fails.
    pub fn switch_voice(&mut self, path: &Path, threads: usize) -> Result<()> {
        let mut next = Self::load_literal(path, threads)?;
        next.dictionary = self.dictionary.take();
        next.mlsa_check = self.mlsa_check;
        *self = next;
        Ok(())
    }

    /// Load the voice networks from one local voice package. No cloud requests.
    pub fn load(path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let dictionary = JapaneseDictionary::default_path();
        let selected = if dictionary.exists() || std::env::var_os("VOISONA_JAPANESE_DICT").is_some()
        {
            Some(dictionary.as_path())
        } else {
            None
        };
        Self::load_inner(path.as_ref(), threads, selected)
    }

    /// Load a specific dict.bin and its companion files instead of auto-discovery.
    pub fn load_with_dictionary(
        path: impl AsRef<Path>,
        threads: usize,
        dictionary: impl AsRef<Path>,
    ) -> Result<Self> {
        Self::load_inner(path.as_ref(), threads, Some(dictionary.as_ref()))
    }

    /// Load only the Song voice; text is interpreted as explicit kana lyrics.
    pub fn load_literal(path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        Self::load_inner(path.as_ref(), threads, None)
    }

    fn load_inner(path: &Path, threads: usize, dictionary_path: Option<&Path>) -> Result<Self> {
        ensure!((1..=64).contains(&threads), "threads must be 1..64");
        let mut package = Package::open(path)?;
        let profile = Profile::parse(&package.config)?;
        let segment = if profile.cnn_widths.1 == 96 {
            let segment: usize = package
                .vocoder
                .get("SEGMENT_LENGTH")
                .context("missing prenet segment length")?
                .parse()?;
            ensure!(
                matches!(segment, 126 | 226),
                "unsupported prenet segment length"
            );
            for (key, value) in [
                ("NEURAL_VOCODER_TYPE", "2"),
                ("FRAME_PERIOD", "240"),
                ("SAMPLING_FREQUENCY", "48000"),
                ("LEFT_MARGIN_LENGTH", "13"),
                ("RIGHT_MARGIN_LENGTH", "13"),
                ("FRAME_FEATURE_DIMENSION", "40"),
                ("SAMPLE_FEATURE_DIMENSION", "1"),
            ] {
                expect(&package.vocoder, key, value)?;
            }
            Some(segment)
        } else {
            ensure!(
                package.vocoder.is_empty() && !package.networks.contains_key("vocoder"),
                "unexpected legacy vocoder"
            );
            None
        };
        let questions = Questions::compile(
            &package.questions,
            profile.frame_width,
            profile.state_width,
            profile.state_columns,
        )?;
        let duration_code = package
            .config
            .get(if package.context_questions.is_some() {
                "ja_JP_HMM_DUR_CODE"
            } else {
                "HMM_DUR_CODE"
            })
            .map(String::as_str);
        if duration_code.is_none() && package.hmms.len() > 1 {
            let candidates = package
                .config
                .get("EMOTION_CODE")
                .map(|s| s.split_terminator(';').count())
                .or_else(|| {
                    package
                        .config
                        .get("AVAILABLE_EMOTION_INDICES")
                        .map(|s| s.split(',').count())
                });
            ensure!(
                candidates == Some(package.hmms.len()),
                "no duration code for {} HMMs and {candidates:?} styles",
                package.hmms.len()
            );
        }
        ensure!(
            !package.networks.contains_key("DURNN"),
            "DURNN timing is unsupported"
        );
        let duration_model =
            timing::DurationModel::load(&package.hmms, duration_code, &package.config)?;
        let noise_gate = match package.config.get("NOISE_GATE_TYPE").map(String::as_str) {
            Some("c0_threshold") => Some(
                package
                    .config
                    .get("NOISE_GATE_C0_THRESHOLD")
                    .context("missing noise gate threshold")?
                    .parse::<f64>()?,
            ),
            None | Some("none") => None,
            _ => anyhow::bail!("unsupported noise gate type"),
        };
        let mut load = |role: &str| -> Result<Network> {
            let blob = package
                .networks
                .remove(role)
                .with_context(|| format!("missing {role}"))?;
            Network::new(&blob, threads).with_context(|| format!("load {role} in ONNX Runtime"))
        };
        let context = if let Some((unique, common)) = package.context_questions {
            let mut branch = |role: &str, schema: String| -> Result<_> {
                let model = load(role)?;
                ensure!(
                    model.input_shapes.len() == 1 && model.output_shape[2] == 32,
                    "invalid {role} shape"
                );
                let prefix = if role == "UNIQUE_CTXNN" {
                    "ja_JP_UNIQUE_CTXNN"
                } else {
                    role
                };
                expect(
                    &package.config,
                    &format!("{prefix}_NUM_INPUT_DIMENSIONS"),
                    &model.input_shapes[0][2].to_string(),
                )?;
                let questions = Questions::compile(&schema, 0, model.input_shapes[0][2], 0)
                    .with_context(|| format!("compile {role} questions"))?;
                Ok((questions, model))
            };
            Some(ContextEncoder {
                unique: branch("UNIQUE_CTXNN", unique)?,
                common: branch("COMMON_CTXNN", common)?,
            })
        } else {
            None
        };
        let ffnn = load("FFNN")?;
        let cnn1 = load("CNN1")?;
        let cnn2 = load("CNN2")?;
        let (first_width, second_width) = profile.cnn_widths;
        let cnn_width = 1 + profile.code.len() + profile.frame_width + 1024;
        for (model, input, output) in [
            (
                &ffnn,
                if context.is_some() {
                    64
                } else {
                    profile.state_width
                },
                1024,
            ),
            (&cnn1, cnn_width, first_width),
            (&cnn2, cnn_width + first_width, second_width),
        ] {
            ensure!(
                model.input_shapes.len() == 1
                    && model.input_shapes[0][2] == input
                    && model.output_shape[2] == output,
                "voice network widths do not match the supported profile"
            );
        }
        let prenet = if let Some(segment) = segment {
            let prenet = load("vocoder")?;
            ensure!(
                prenet.input_shapes.len() == 2
                    && prenet.output_shape == [1, (segment - 26) * 240, 1],
                "unsupported excitation prenet shape"
            );
            ensure!(
                prenet.input_shapes.contains(&vec![1, segment * 240, 1])
                    && prenet.input_shapes.contains(&vec![1, segment, 40]),
                "unsupported excitation prenet inputs"
            );
            Some(prenet)
        } else {
            None
        };
        let alpha: f64 = package
            .config
            .get("ALPHA")
            .context("missing ALPHA")?
            .split(',')
            .next()
            .unwrap()
            .trim()
            .parse()?;
        ensure!(
            alpha.is_finite() && (0.0..0.6).contains(&alpha),
            "unsupported alpha"
        );
        let vib_window: usize = package
            .config
            .get("VIB_VUV_MAJORITY_FILTER_SIZE")
            .map(String::as_str)
            .unwrap_or("1")
            .parse()?;
        ensure!((1..=501).contains(&vib_window), "invalid VIB filter size");
        let dictionary = dictionary_path.map(JapaneseDictionary::open).transpose()?;
        Ok(Self {
            voice_sha256: package.sha256,
            dictionary,
            questions,
            context,
            split_mgc: package.config["ACOUSTIC_FEATURES"].contains("MGC0"),
            ffnn,
            cnn1,
            cnn2,
            prenet,
            alpha,
            sample_rate: 48000,
            frame_period: 240,
            vib_window,
            pade_order: profile.pade_order,
            context_code: profile.code,
            duration_model,
            noise_gate,
            mlsa_check: false,
        })
    }

    /// Optional adapter extension: enable the recovered given-excitation mode1
    /// stability correction. The original ordinary prenet path leaves it off.
    pub fn set_mlsa_check(&mut self, enabled: bool) {
        self.mlsa_check = enabled;
    }

    /// Construct labels and HMM timing, using one quarter note per syllable.
    /// Replace the automatically discovered Talk Japanese dictionary.
    pub fn load_dictionary(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.dictionary = Some(JapaneseDictionary::open(path)?);
        Ok(())
    }

    /// Keep explicitly supplied kana as lyrics without morphological reading changes.
    pub fn disable_dictionary(&mut self) {
        self.dictionary = None;
    }

    /// Return selected words and pronunciation before constructing a Song score.
    pub fn analyze_text(&self, text: &str) -> Result<DictionaryReading> {
        self.dictionary.as_ref().context("Japanese dictionary is not loaded; provide dict.bin via --dictionary or VOISONA_JAPANESE_DICT")?.analyze(text)
    }

    pub fn prepare_text(&self, request: &TextRequest) -> Result<SynthesisRequest> {
        if let Some(dictionary) = &self.dictionary {
            let mut request = request.clone();
            request.text = dictionary.analyze(&request.text)?.kana;
            frontend::prepare(&request, &self.duration_model)
        } else {
            frontend::prepare(request, &self.duration_model)
        }
    }

    /// Predict total/state times once with the Song HMM, conditioned on the
    /// reference quarter-note score (tempo affects that conditioning).
    /// Uses the existing dictionary/kana path; no Talk duration model is needed.
    pub fn prepare_text_with_hmm(&self, request: &TextRequest) -> Result<SynthesisRequest> {
        let mut request = request.clone();
        if let Some(dictionary) = &self.dictionary {
            request.text = dictionary.analyze(&request.text)?.kana;
        }
        frontend::prepare_hmm(&request, &self.duration_model)
    }

    /// Preserve Talk phone lengths; distribute states inside each phone with the Song HMM.
    pub fn prepare_text_with_talk(
        &self,
        request: &TextRequest,
        talk: &mut TalkDurationModel,
        speech_rate: f64,
    ) -> Result<(SynthesisRequest, TalkTimingReport)> {
        let reading = self.analyze_text(&request.text)?;
        let report = talk.predict(&reading, speech_rate)?;
        let mut prepared = frontend::prepare_score(
            request,
            &self.duration_model,
            report.song_syllables.clone(),
            Some(&report.song_note_frames),
        )?;
        self.align_talk_timing(&mut prepared, &report)?;
        Ok((prepared, report))
    }

    pub fn synthesize_text(&mut self, request: &TextRequest) -> Result<SynthesisResult> {
        let prepared = self.prepare_text(request)?;
        self.synthesize(&prepared)
    }

    /// Transfer Talk's phoneme lengths and continuous score F0 to this Sing voice.
    pub fn prepare_text_with_talk_prosody(
        &self,
        request: &TextRequest,
        talk: &mut TalkDurationModel,
        speech_rate: f64,
    ) -> Result<(SynthesisRequest, TalkProsodyReport)> {
        let reading = self.analyze_text(&request.text)?;
        let report = talk.predict_prosody(&reading, speech_rate)?;
        let mut offset = 0;
        let note_pitches: Vec<u8> = report
            .timing
            .song_note_frames
            .iter()
            .map(|&n| {
                let mean = report.score_lf0[offset..offset + n].iter().sum::<f64>() / n as f64;
                offset += n;
                (69. + 12. * (mean - 440f64.ln()) / std::f64::consts::LN_2)
                    .round()
                    .clamp(12., 127.) as u8
            })
            .collect();
        let mut prepared = frontend::prepare_pitched_score(
            request,
            &self.duration_model,
            report.timing.song_syllables.clone(),
            Some(&report.timing.song_note_frames),
            Some(&note_pitches),
        )?;
        self.align_talk_timing(&mut prepared, &report.timing)?;
        prepared.score_lf0 = Some(report.score_lf0.clone());
        validate_request(&prepared)?;
        Ok((prepared, report))
    }

    fn align_talk_timing(
        &self,
        prepared: &mut SynthesisRequest,
        report: &TalkTimingReport,
    ) -> Result<()> {
        let source: Vec<_> = report.phones.iter().filter(|p| p.phone != "sil").collect();
        ensure!(
            source.len() == prepared.phonemes.len(),
            "Talk/Sing phone count mismatch"
        );
        for (phone, source) in prepared.phonemes.iter_mut().zip(source) {
            let fields = labels::parse(&phone.label)?;
            let normalized = if matches!(source.phone.as_str(), "A" | "I" | "U" | "E" | "O") {
                source.phone.to_ascii_lowercase()
            } else {
                source.phone.clone()
            };
            ensure!(
                fields[3] == self.duration_model.label_profile.phone(&normalized),
                "Talk/Sing phone mismatch: {} vs {}",
                source.phone,
                fields[3]
            );
            let (mu, var) = self.duration_model.distribution(&phone.label)?;
            let states = timing::allocate(&mu, &var, source.state_frames.iter().sum())?;
            phone.state_frames = states.try_into().unwrap();
        }
        Ok(())
    }

    pub fn synthesize(&mut self, request: &SynthesisRequest) -> Result<SynthesisResult> {
        let frames = validate_request(request)?;
        for p in &request.phonemes {
            self.questions.validate(&p.label)?;
        }
        eprintln!(
            "features: {} phonemes, {frames} frames",
            request.phonemes.len()
        );
        let state_input = if let Some(context) = &mut self.context {
            context.encode(request)?
        } else {
            let mut state_input =
                Vec::with_capacity(request.phonemes.len() * 5 * self.ffnn.input_shapes[0][2]);
            for phoneme in &request.phonemes {
                for s in 0..5 {
                    state_input.extend(self.questions.state_features(&phoneme.label, s));
                }
            }
            state_input
        };
        let embedding = self.ffnn.sequence(&state_input, 0)?;
        let score = score_pitch(request, frames);
        let width = self.cnn1.input_shapes[0][2];
        let mut base = Vec::with_capacity(frames * width);
        let mut t = 0;
        let mut pitched = Vec::with_capacity(frames);
        for (p, phoneme) in request.phonemes.iter().enumerate() {
            let flags = self.questions.frame_flags(&phoneme.label);
            let duration = phoneme.state_frames.iter().sum();
            let mut i = 0;
            for (s, &state_duration) in phoneme.state_frames.iter().enumerate() {
                for _ in 0..state_duration {
                    base.push(score[t] as f32);
                    base.extend_from_slice(&self.context_code);
                    base.extend(self.questions.frame_features(i, duration));
                    base.extend_from_slice(&flags);
                    base.extend(
                        embedding[(p * 5 + s) * 1024..(p * 5 + s + 1) * 1024]
                            .iter()
                            .map(|&v| v as f32),
                    );
                    pitched.push(phoneme.midi.is_some());
                    i += 1;
                    t += 1;
                }
            }
        }
        eprintln!("inference: CNN1");
        let first = self.cnn1.sequence(&base, 200)?;
        let first_width = self.cnn1.output_shape[2];
        let mut second_input = Vec::with_capacity(frames * (width + first_width));
        for (a, b) in first
            .chunks_exact(first_width)
            .zip(base.chunks_exact(width))
        {
            second_input.extend(a.iter().map(|&v| v as f32));
            second_input.extend_from_slice(b);
        }
        eprintln!("inference: CNN2");
        let second = self.cnn2.sequence(&second_input, 200)?;
        // CNN2 consumes the original order. Canonicalize only for the DSP.
        let mut first = first;
        if self.split_mgc {
            canonicalize_split_mgc(&mut first);
        }
        let (lf0, mut mgc, bap, latent) =
            acoustic_features(&first, &second, &pitched, self.vib_window);
        if let Some(threshold) = self.noise_gate {
            apply_noise_gate(&mut mgc, request, threshold)?;
        }
        let stabilized_frames = if self.mlsa_check {
            dsp::stabilize(&mut mgc, self.alpha)
        } else {
            0
        };
        eprintln!("excitation: mixed noise/pulse filters");
        let excitation = dsp::excitation(
            &lf0,
            &bap,
            self.frame_period,
            self.sample_rate,
            request.seed,
        )?;
        let refined = if let Some(prenet) = &mut self.prenet {
            eprintln!("inference: excitation prenet");
            Self::run_prenet(prenet, &excitation, &latent)?
        } else {
            excitation
        };
        eprintln!("waveform: final MLSA filter");
        let mut samples = dsp::filter(
            &refined,
            &mgc,
            self.frame_period,
            self.alpha,
            self.pade_order,
        )?;
        let raw_peak = samples
            .iter()
            .map(|x| f64::from(x.abs()))
            .fold(0.0, f64::max);
        ensure!(
            raw_peak.is_finite() && raw_peak > 1e-12,
            "synthesis produced no usable audio"
        );
        let raw_rms = (samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>()
            / samples.len() as f64)
            .sqrt();
        // PCM-unit conversion is an explicit adapter policy. The executable's
        // export/UI volume has not been recovered; no whole-song normalization.
        let output_gain = 1.0 / 32768.0;
        for sample in &mut samples {
            *sample = (f64::from(*sample) * output_gain) as f32;
        }
        let report = SynthesisReport {
            voice_sha256: self.voice_sha256.clone(),
            sample_rate: self.sample_rate,
            frames,
            samples: samples.len(),
            seconds: samples.len() as f64 / f64::from(self.sample_rate),
            voiced_frames: lf0.iter().filter(|&&x| x > -1e9).count(),
            raw_peak,
            raw_rms,
            output_gain,
            mlsa_check: self.mlsa_check,
            stabilized_frames,
            seed: request.seed,
            cnn1_mean: std::array::from_fn(|c| {
                first
                    .chunks_exact(first_width)
                    .map(|row| row.get(c).copied().unwrap_or(0.0))
                    .sum::<f64>()
                    / frames as f64
            }),
            latent_rms: (latent.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()
                / latent.len().max(1) as f64)
                .sqrt(),
            external_pitch: request.score_lf0.is_some(),
            score_hz_range: hz_range(&score),
            rendered_hz_range: hz_range(&lf0),
            implementation: "japanese-sing-ort; corrected neutral BAP sign; optional external score LF0; unverified numerical parity",
        };
        Ok(SynthesisResult { samples, report })
    }

    fn run_prenet(prenet: &mut Network, excitation: &[f32], latent: &[f32]) -> Result<Vec<f32>> {
        let frames = latent.len() / 40;
        let mut waveform = Vec::with_capacity(frames * 240);
        let step = prenet.output_shape[1] / 240;
        let segment = step + 26;
        for start in (0..frames).step_by(step) {
            let mut sample = vec![0.0; segment * 240];
            let mut frame = Vec::with_capacity(segment * 40);
            for i in 0..segment {
                let t = start as isize + i as isize - 13;
                let clamped = t.clamp(0, frames as isize - 1) as usize;
                frame.extend_from_slice(&latent[clamped * 40..(clamped + 1) * 40]);
                if (0..frames as isize).contains(&t) {
                    sample[i * 240..(i + 1) * 240]
                        .copy_from_slice(&excitation[t as usize * 240..(t as usize + 1) * 240]);
                }
            }
            let arrays = if prenet.input_shapes[0][2] == 1 {
                vec![sample, frame]
            } else {
                vec![frame, sample]
            };
            let output = prenet.run(arrays)?;
            // The graph already removes the left/right margins.
            waveform.extend_from_slice(&output[..step.min(frames - start) * 240]);
        }
        Ok(waveform)
    }
}

fn apply_noise_gate(
    mgc: &mut [[f64; 50]],
    request: &SynthesisRequest,
    threshold: f64,
) -> Result<()> {
    let mut open = Vec::with_capacity(mgc.len());
    let mut cursor = 0;
    for phone in &request.phonemes {
        let fields = labels::parse(&phone.label)?;
        let n = phone.state_frames.iter().sum::<usize>();
        for c in &mgc[cursor..cursor + n] {
            open.push(fields[3] != "sil" && (fields[3] != "pau" || c[0] >= threshold));
        }
        cursor += n;
    }
    let mut weights = vec![0.0f64; mgc.len()];
    for reverse in [false, true] {
        let mut remaining = 0usize;
        for j in 0..mgc.len() {
            let i = if reverse { mgc.len() - 1 - j } else { j };
            remaining = if open[i] {
                20
            } else {
                remaining.saturating_sub(1)
            };
            weights[i] = weights[i].max(remaining as f64 / 20.0);
        }
    }
    for (row, w) in mgc.iter_mut().zip(weights) {
        if w < 1.0 {
            row[0] = w * row[0] - (1.0 - w) * 3.0;
        }
    }
    Ok(())
}

fn validate_request(request: &SynthesisRequest) -> Result<usize> {
    ensure!(
        !request.phonemes.is_empty() && request.phonemes.len() <= 2000,
        "request needs 1..2000 phonemes"
    );
    let mut total = 0usize;
    for phoneme in &request.phonemes {
        validate_label(&phoneme.label)?;
        let mut duration = 0usize;
        for &count in &phoneme.state_frames {
            ensure!(count <= MAX_FRAMES, "state duration exceeds 60 seconds");
            duration += count;
        }
        ensure!(
            duration > 0 && duration <= MAX_FRAMES,
            "invalid phoneme duration"
        );
        total += duration;
        ensure!(total <= MAX_FRAMES, "request exceeds 60 seconds");
        if let Some(midi) = phoneme.midi {
            ensure!((12..=127).contains(&midi), "MIDI pitch must be 12..127");
            let expected = format!("/E:{}]", note_name(midi));
            ensure!(
                phoneme.label.contains(&expected),
                "label pitch does not match MIDI {midi}: expected {expected}"
            );
        }
    }
    ensure!(
        request.phonemes.iter().any(|p| p.midi.is_some()),
        "at least one pitched phoneme is required"
    );
    if let Some(score) = &request.score_lf0 {
        ensure!(
            score.len() == total,
            "score LF0 must have one value per frame"
        );
        ensure!(
            score
                .iter()
                .all(|x| x.is_finite() && *x >= 20f64.ln() && *x <= 20000f64.ln()),
            "score LF0 must be finite natural-log Hz in 20..20000 Hz; interpolate unvoiced gaps first"
        );
    }
    Ok(total)
}

fn score_pitch(request: &SynthesisRequest, frames: usize) -> Vec<f64> {
    if let Some(score) = &request.score_lf0 {
        return score.clone();
    }
    let mut score = Vec::with_capacity(frames);
    for p in &request.phonemes {
        let pitch = p.midi.map(|m| {
            ((440f64).ln() + (f64::from(m) - 69.0) * std::f64::consts::LN_2 / 12.0)
                .clamp(20f64.ln(), 20000f64.ln())
        });
        score.extend(std::iter::repeat_n(pitch, p.state_frames.iter().sum()));
    }
    let valid: Vec<(usize, f64)> = score
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.map(|v| (i, v)))
        .collect();
    let mut right = 0;
    (0..frames)
        .map(|i| {
            while right + 1 < valid.len() && valid[right].0 < i {
                right += 1;
            }
            if let Some(v) = score[i] {
                return v;
            }
            if i < valid[0].0 {
                return valid[0].1;
            }
            if i > valid[valid.len() - 1].0 {
                return valid[valid.len() - 1].1;
            }
            let (a, va) = valid[right - 1];
            let (b, vb) = valid[right];
            va + (vb - va) * (i - a) as f64 / (b - a) as f64
        })
        .collect()
}

fn hz_range(lf0: &[f64]) -> [f64; 2] {
    let mut min = f64::INFINITY;
    let mut max = 0.0f64;
    for &l in lf0.iter().filter(|x| **x > UNVOICED) {
        let hz = l.exp();
        min = min.min(hz);
        max = max.max(hz);
    }
    if min.is_finite() {
        [min, max]
    } else {
        [0., 0.]
    }
}

fn majority(values: &[bool], window: usize) -> Vec<bool> {
    let left = window / 2;
    let right = (window - 1) / 2;
    let mut prefix = vec![0usize; values.len() + 1];
    for (i, &v) in values.iter().enumerate() {
        prefix[i + 1] = prefix[i] + usize::from(v);
    }
    (0..values.len())
        .map(|i| {
            let begin = i.saturating_sub(left);
            let end = (i + right + 1).min(values.len());
            let votes = prefix[end] - prefix[begin];
            match (2 * votes).cmp(&(end - begin)) {
                std::cmp::Ordering::Equal => values[i],
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
            }
        })
        .collect()
}

type AcousticFeatures = (Vec<f64>, Vec<[f64; 50]>, Vec<[f64; 8]>, Vec<f32>);

fn canonicalize_split_mgc(first: &mut [f64]) {
    for frame in first.as_chunks_mut::<7>().0 {
        frame.swap(5, 6);
    }
}

fn acoustic_features(
    first: &[f64],
    second: &[f64],
    pitched: &[bool],
    vib_window: usize,
) -> AcousticFeatures {
    let rows: Vec<_> = first.chunks_exact(first.len() / pitched.len()).collect();
    let second_width = second.len() / pitched.len();
    let vib_flags: Vec<bool> = rows.iter().map(|c| c[4] >= 0.5).collect();
    let vib_flags = majority(&vib_flags, vib_window);
    let mut lf0 = Vec::with_capacity(pitched.len());
    let mut mgc = Vec::with_capacity(pitched.len());
    let mut bap = Vec::with_capacity(pitched.len());
    let mut latent = Vec::with_capacity(pitched.len() * 40);
    let valid: Vec<bool> = rows
        .iter()
        .enumerate()
        .map(|(i, a)| {
            a[1] >= 0.5 && pitched[i] && vib_flags[i] && a[2] != UNVOICED && a[3] != UNVOICED
        })
        .collect();
    let rate: Vec<f64> = rows.iter().map(|a| a[3].clamp(2.0, 10.0)).collect();
    let mut envelope = vec![0.0f64; rows.len()];
    let mut phases = vec![0.0f64; rows.len()];
    for i in 1..rows.len() {
        if valid[i] {
            phases[i] = phases[i - 1] + rate[i];
            envelope[i] = (envelope[i - 1] + rate[i] * 0.01).min(1.0);
        }
    }
    let mut reverse = 0.0;
    for i in (0..rows.len()).rev() {
        if !valid[i] {
            reverse = 0.0;
        } else if reverse < 1.0 {
            reverse += rate[i] * 0.01;
            envelope[i] *= reverse;
        }
    }
    for (i, (a, b)) in rows
        .iter()
        .zip(second.chunks_exact(second_width))
        .enumerate()
    {
        let voiced = a[1] >= 0.5 && pitched[i];
        let mut pitch = if voiced { a[0] } else { UNVOICED };
        if valid[i] {
            let depth = a[2].clamp(0.0, 400.0);
            pitch += depth * envelope[i] * std::f64::consts::LN_2 / 1200.0
                * (std::f64::consts::TAU * 0.005 * phases[i]).sin();
        }
        lf0.push(pitch);
        mgc.push(std::array::from_fn(|c| {
            if c == 0 { a[a.len() - 1] } else { b[c - 1] }
        }));
        if second_width == 71 {
            bap.push(dsp::legacy_bands(&b[49..]));
            continue;
        }
        bap.push(std::array::from_fn(|c| {
            // raw BAP0 -> editable HUSKY negates once; final BAP negates again.
            if c == 0 { a[5] } else { b[48 + c] }
        }));
        latent.extend(b[56..].iter().map(|&v| v as f32));
    }
    (lf0, mgc, bap, latent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the original Japanese legacy voices"]
    fn legacy_profiles_match_network_widths() {
        let recipes: serde_json::Value =
            serde_json::from_str(include_str!("../../scripts/legacy/recipes.json")).unwrap();
        let mut japanese = 0;
        for recipe in recipes.as_array().unwrap() {
            let voice = &recipe["voice"];
            if !voice["path"].as_str().unwrap().contains("_ja_JP_") {
                continue;
            }
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(voice["path"].as_str().unwrap());
            let config = Package::read_config(&path).unwrap();
            let profile = Profile::parse(&config).unwrap();
            let cnn_input = 1 + profile.frame_width + profile.code.len() + 1024;
            for (role, input, output) in [
                ("FFNN", profile.state_width, 1024),
                ("CNN1", cnn_input, profile.cnn_widths.0),
                (
                    "CNN2",
                    cnn_input + profile.cnn_widths.0,
                    profile.cnn_widths.1,
                ),
            ] {
                assert_eq!(
                    config[&format!("{role}_NUM_INPUT_DIMENSIONS")],
                    input.to_string()
                );
                assert_eq!(
                    config[&format!("{role}_NUM_OUTPUT_DIMENSIONS")],
                    output.to_string()
                );
            }
            japanese += 1;
        }
        assert_eq!(japanese, 29);
    }

    #[test]
    fn context_outputs_follow_phone_then_state_order() {
        let unique: Vec<_> = (0..64).map(f64::from).collect();
        let common: Vec<_> = (100..420).map(f64::from).collect();
        let rows = ContextEncoder::combine(&unique, &common).unwrap();
        assert_eq!(rows.len(), 640);
        for (i, row) in rows.as_chunks::<64>().0.iter().enumerate() {
            assert_eq!(row[0], (i / 5 * 32) as f32);
            assert_eq!(row[32], (100 + i * 32) as f32);
        }
        assert!(ContextEncoder::combine(&unique, &common[32..]).is_err());
    }

    #[test]
    fn split_mgc_uses_cnn1_column_five_for_gain() {
        let mut first = [5.5, 1., 0., 6., 0., 3., -0.8];
        canonicalize_split_mgc(&mut first);
        let (_, mgc, bap, latent) = acoustic_features(&first, &[0.; 96], &[true], 1);
        assert_eq!((mgc[0][0], bap[0][0], latent.len()), (3., -0.8, 40));
    }

    #[test]
    fn legacy_streams_without_prenet() {
        let first = [0., 0., 0., 0., 0., -0.8, 3.];
        let (_, mgc, bap, latent) = acoustic_features(&first, &[0.; 56], &[false], 1);
        assert_eq!(mgc[0][0], 3.);
        assert_eq!(bap[0][0], -0.8);
        assert!(latent.is_empty());
        let mut second = [0.; 71];
        second[49..].fill(0.5);
        let (_, mgc, bap, latent) = acoustic_features(&first[..6], &second, &[false], 1);
        assert_eq!(mgc[0][0], -0.8);
        assert!((bap[0][0] - 0.5).abs() < 1e-9);
        assert!(bap[0][1..].iter().all(|x| x.abs() < 1e-9));
        assert!(latent.is_empty());
    }

    #[test]
    fn streams_reassemble_with_bap0_sign_and_latent_offset() {
        let a = [5.5, 1.0, 0.0, 6.0, 0.0, 2.0, 3.0];
        let b: Vec<f64> = (0..96).map(|i| i as f64).collect();
        let (pitch, mgc, bap, latent) = acoustic_features(&a, &b, &[true], 75);
        assert_eq!(pitch, [5.5]);
        assert_eq!(&mgc[0][..3], [3.0, 0.0, 1.0]);
        assert_eq!(bap[0], [2.0, 49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0]);
        assert_eq!(
            latent,
            b[56..].iter().map(|&v| v as f32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn sing_vuv_decides_voicing_with_a_continuous_pitch_score() {
        let first = [5.5, 0.2, 0., 6., 0., 2., 3., 5.6, 0.8, 0., 6., 0., 2., 3.];
        let second = vec![0.; 2 * 96];
        let (lf0, _, _, _) = acoustic_features(&first, &second, &[true, true], 75);
        assert_eq!(lf0, [UNVOICED, 5.6]);
    }

    #[test]
    fn majority_preserves_current_value_on_even_boundary_ties() {
        assert_eq!(majority(&[true, false], 75), [true, false]);
        assert_eq!(majority(&[true, false, true], 3), [true, true, true]);
    }

    #[test]
    fn json_rejects_misspelled_fields_and_negative_durations() {
        assert!(serde_json::from_str::<SynthesisRequest>(r#"{"phonemes":[],"sead":5}"#).is_err());
        assert!(
            serde_json::from_str::<TimedPhoneme>(
                r#"{"label":"a","midi":60,"state_frames":[-1,1,1,1,1]}"#
            )
            .is_err()
        );
    }

    #[test]
    fn score_pitch_fills_gaps_in_log_frequency_and_clamps_low_notes() {
        let phoneme = |midi| TimedPhoneme {
            label: String::new(),
            midi,
            state_frames: [1, 0, 0, 0, 0],
        };
        let request = SynthesisRequest {
            phonemes: vec![phoneme(Some(60)), phoneme(None), phoneme(Some(72))],
            seed: 7,
            score_lf0: None,
        };
        let score = score_pitch(&request, 3);
        assert!((score[1] - (score[0] + score[2]) / 2.0).abs() < 1e-12);
        assert!((score[2] - score[0] - std::f64::consts::LN_2).abs() < 1e-12);
        let request = SynthesisRequest {
            phonemes: vec![phoneme(Some(12))],
            seed: 7,
            score_lf0: None,
        };
        assert_eq!(score_pitch(&request, 1), [20f64.ln()]);
    }
}
