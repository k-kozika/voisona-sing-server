//! Talk DURNN timing and optional FFNN/CNN1 prosody for a Song voice.
use super::{
    DictionaryReading,
    container::TalkDurationPackage,
    features::pattern_regex,
    network::Network,
    talk_pronunciation::{TalkPronunciation, TalkPronunciationReport},
    timing::allocate,
};
use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

#[path = "talk_pitch.rs"]
mod pitch;
use pitch::PitchNetworks;
pub use pitch::TalkProsodyReport;
#[path = "talk_accent.rs"]
mod accent;
use accent::JapaneseAccentModel;
pub use accent::TalkAccentReport;

struct Question {
    patterns: Vec<Regex>,
    bounds: Option<(f64, f64)>,
}
struct Questions(Vec<Question>);
impl Questions {
    fn compile(text: &str) -> Result<Self> {
        Self::compile_range(text, 19..922)
    }
    fn compile_range(text: &str, range: std::ops::Range<usize>) -> Result<Self> {
        let rows: Vec<_> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        ensure!(rows.len() == 922, "unsupported Talk question schema");
        Self::compile_rows(&rows[range])
    }
    fn compile_accent(text: &str) -> Result<Self> {
        let rows: Vec<_> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        ensure!(rows.len() == 529, "unsupported Talk accent question schema");
        Self::compile_rows(&rows)
    }
    fn compile_rows(rows: &[&str]) -> Result<Self> {
        let bound = Regex::new(r"\b(MIN|MAX)=([-+0-9.eE]+)")?;
        let mut out = Vec::new();
        for line in rows {
            let begin = line.find('{').context("missing Talk question pattern")?;
            let end = line.rfind('}').context("unterminated Talk question")?;
            ensure!(end > begin, "invalid Talk question braces");
            let patterns = &line[begin + 1..end];
            let numeric = patterns.contains("%d");
            let mut limits = BTreeMap::new();
            for c in bound.captures_iter(line) {
                limits.insert(c[1].to_owned(), c[2].parse::<f64>()?);
            }
            let bounds = if numeric {
                let low = *limits.get("MIN").context("missing Talk MIN")?;
                let high = *limits.get("MAX").context("missing Talk MAX")?;
                ensure!(
                    low.is_finite() && high.is_finite() && high > low,
                    "invalid Talk limits"
                );
                Some((low, high))
            } else {
                None
            };
            out.push(Question {
                patterns: patterns
                    .split(',')
                    .map(|p| pattern_regex(p.trim(), numeric))
                    .collect::<Result<_>>()?,
                bounds,
            });
        }
        Ok(Self(out))
    }
    fn features(&self, label: &str) -> Vec<f32> {
        self.0
            .iter()
            .map(|q| {
                if let Some((low, high)) = q.bounds {
                    q.patterns
                        .iter()
                        .find_map(|p| p.captures(label))
                        .and_then(|c| c.get(1)?.as_str().parse::<f64>().ok())
                        .map_or(0.0, |v| ((v - low) / (high - low)).clamp(0.0, 1.0) as f32)
                } else {
                    f32::from(q.patterns.iter().any(|p| p.is_match(label)))
                }
            })
            .collect()
    }
}

#[derive(Debug, Serialize)]
pub struct TalkPhoneTiming {
    pub phone: String,
    pub label: String,
    /// Model values before pause modifiers: means5, variances5, phone mean/variance.
    pub prediction: [f64; 12],
    pub state_frames: [usize; 5],
}
#[derive(Debug, Serialize)]
pub struct TalkTimingReport {
    pub pronunciation: TalkPronunciationReport,
    pub accent: Option<TalkAccentReport>,
    pub voice_sha256: String,
    pub speech_rate: f64,
    pub emotion_code: [f32; 5],
    pub max_duration_variance: f64,
    pub phones: Vec<TalkPhoneTiming>,
    pub song_syllables: Vec<Vec<String>>,
    pub song_note_frames: Vec<usize>,
    pub seconds: f64,
    pub frontend: &'static str,
    pub limitations: Vec<&'static str>,
}

/// Local Talk DURNN, with optional FFNN/CNN1 for a continuous speech pitch score.
pub struct TalkDurationModel {
    sha256: String,
    questions: Questions,
    network: Network,
    emotion: [f32; 5],
    pitch: Option<PitchNetworks>,
    accent: Option<JapaneseAccentModel>,
    pronunciation: Option<TalkPronunciation>,
    threads: usize,
}
impl TalkDurationModel {
    pub fn load(path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        Self::load_inner(path.as_ref(), threads, false)
    }
    /// Load the same Talk package's DURNN, FFNN and CNN1 for speech prosody.
    pub fn load_with_pitch(path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        Self::load_inner(path.as_ref(), threads, true)
    }
    fn load_inner(path: &Path, threads: usize, with_pitch: bool) -> Result<Self> {
        ensure!((1..=64).contains(&threads), "threads must be 1..64");
        let mut package = TalkDurationPackage::open(path, with_pitch)?;
        let pitch = if with_pitch {
            Some(PitchNetworks::load(&mut package, threads)?)
        } else {
            None
        };
        for (key, value) in [
            ("PHONEME_CONTEXT_DIMENSIONS", "903"),
            ("NUM_STATES", "5"),
            ("SAMPLING_FREQUENCY", "48000"),
            ("FRAME_PERIOD", "240"),
            ("DUR_MODIFICATION", "[0-4][MEAN][MULTIPLY]:*-pau+*,0.5"),
            ("PDUR_MODIFICATION", "[0][MEAN][MULTIPLY]:*-pau+*,0.5"),
        ] {
            super::expect(&package.config, key, value)?;
        }
        let style = package
            .config
            .get("DUR_EMOTION_CODE")
            .context("missing duration styles")?
            .split(';')
            .next()
            .context("empty duration styles")?
            .split(',')
            .map(|v| v.trim().parse::<f32>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let emotion: [f32; 5] = style
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected five duration style values"))?;
        ensure!(
            emotion.iter().all(|v| v.is_finite()),
            "invalid duration style"
        );
        let questions = Questions::compile(&package.questions)?;
        let network = Network::new(&package.model, threads)?;
        ensure!(
            network.input_shapes == [vec![1, 50, 908]] && network.output_shape == [1, 50, 12],
            "unsupported Talk DURNN shape"
        );
        Ok(Self {
            sha256: package.sha256,
            questions,
            network,
            emotion,
            pitch,
            accent: None,
            pronunciation: None,
            threads,
        })
    }
    /// Predict durations and a continuous score LF0 using this Talk voice's
    /// own FFNN/CNN1. Does not use Talk CNN2, LAT or its excitation prenet.
    pub fn predict_prosody(
        &mut self,
        reading: &DictionaryReading,
        speech_rate: f64,
    ) -> Result<TalkProsodyReport> {
        ensure!(
            self.pitch.is_some(),
            "Talk pitch networks are not loaded; use load_with_pitch"
        );
        let timing = self.predict(reading, speech_rate)?;
        self.pitch
            .as_mut()
            .unwrap()
            .predict(timing, &self.questions)
    }
    pub fn predict(
        &mut self,
        reading: &DictionaryReading,
        speech_rate: f64,
    ) -> Result<TalkTimingReport> {
        ensure!(
            speech_rate.is_finite() && (0.01..=100.0).contains(&speech_rate),
            "speech rate must be 0.01..100"
        );
        let path = reading
            .dictionary_path
            .parent()
            .context("dictionary needs a parent")?
            .join("naa.bin");
        if self.accent.as_ref().is_none_or(|model| model.path != path) {
            self.accent = Some(JapaneseAccentModel::load(&path, self.threads)?);
        }
        if self
            .pronunciation
            .as_ref()
            .is_none_or(|rules| rules.path != reading.dictionary_path)
        {
            self.pronunciation = Some(TalkPronunciation::load(&reading.dictionary_path)?);
        }
        let context = ContextLabels::build_with_accent(
            reading,
            self.accent.as_mut().unwrap(),
            self.pronunciation.as_ref().unwrap(),
        )?;
        let mut input = Vec::new();
        for label in &context.labels {
            input.extend(self.questions.features(label));
            input.extend(self.emotion);
        }
        let predictions = self.network.sequence(&input, 0)?;
        let mut means = Vec::new();
        let mut vars = Vec::new();
        for (phone, row) in context
            .phones
            .iter()
            .zip(predictions.as_chunks::<12>().0.iter())
        {
            let (mu, var) = fuse(row, phone == "pau", speech_rate)?;
            means.extend(mu);
            vars.extend(var);
        }
        let target = (means.iter().sum::<f64>() + 0.5).floor() as usize;
        // Includes boundary silences during allocation; they are excluded from the score below.
        ensure!(
            target <= super::MAX_FRAMES + 2000,
            "Talk prediction exceeds synthesis duration limit"
        );
        let frames = allocate(&means, &vars, target)?;
        let phones: Vec<_> = context
            .phones
            .into_iter()
            .zip(context.labels)
            .zip(predictions.as_chunks::<12>().0.iter())
            .zip(frames.as_chunks::<5>().0.iter())
            .map(|(((phone, label), row), states)| TalkPhoneTiming {
                phone,
                label,
                prediction: *row,
                state_frames: *states,
            })
            .collect();
        let mut song_syllables: Vec<Vec<String>> = Vec::new();
        let mut song_note_frames: Vec<usize> = Vec::new();
        let mut pending = false;
        for group in context.mora_ranges {
            let symbols: Vec<_> = phones[group.clone()]
                .iter()
                .map(|p| song_phone(&p.phone))
                .collect();
            if symbols == ["sil"] {
                continue;
            }
            let n: usize = phones[group].iter().flat_map(|p| p.state_frames).sum();
            let vowel = symbols.iter().any(|p| is_vowel(p));
            if symbols == ["pau"]
                || song_syllables.is_empty()
                || song_syllables.last().unwrap() == &["pau"]
                || (vowel && !pending)
            {
                pending = !vowel && symbols != ["pau"];
                song_syllables.push(symbols);
                song_note_frames.push(n);
            } else {
                song_syllables.last_mut().unwrap().extend(symbols);
                *song_note_frames.last_mut().unwrap() += n;
                if vowel {
                    pending = false;
                }
            }
        }
        ensure!(
            !pending && song_syllables.iter().flatten().any(|p| is_vowel(p)),
            "Talk input has no pronounced vowel"
        );
        let seconds = song_note_frames.iter().sum::<usize>() as f64 * 0.005;
        Ok(TalkTimingReport {
            pronunciation: context
                .pronunciation
                .context("Talk pronunciation report missing")?,
            accent: context.accent,
            voice_sha256: self.sha256.clone(),
            speech_rate,
            emotion_code: self.emotion,
            max_duration_variance: 300.0,
            phones,
            song_syllables,
            song_note_frames,
            seconds,
            frontend: "dict.bin/MeCab + Talk dictionary pronunciation structure + Talk naa.bin HL/phrase chaining + NJD linguistic passes",
            limitations: vec![
                "Talk naa.bin predicts HL and linguistic phrase chaining; acoustic phrase boundaries use dictionary punctuation; NJD linguistic passes retained; ap.bin CRF and manual accent annotations are not connected",
                "Moras approximate Talk syllable units; core-word distances and unsupported flags remain xx",
                "Talk phoneme lengths are transferred to Song; Song HMM redistributes states within each phone; outer silence is trimmed",
            ],
        })
    }
}
fn song_phone(p: &str) -> String {
    if matches!(p, "A" | "I" | "U" | "E" | "O") {
        p.to_ascii_lowercase()
    } else {
        p.to_owned()
    }
}
fn is_vowel(p: &str) -> bool {
    matches!(
        p,
        "a" | "i" | "u" | "e" | "o" | "A" | "I" | "U" | "E" | "O" | "N"
    )
}
fn class(p: &str) -> &str {
    match p {
        "sil" => "s",
        "pau" => "p",
        "cl" => "b",
        p if is_vowel(p) => "v",
        _ => "c",
    }
}
fn fuse(row: &[f64], pause: bool, speed: f64) -> Result<([f64; 5], [f64; 5])> {
    ensure!(
        row.len() == 12 && row.iter().all(|x| x.is_finite() && *x > 0.0),
        "invalid Talk duration PDF"
    );
    let modifier = if pause { 0.5 } else { 1.0 };
    let p = (row[10] * modifier).max(0.5);
    let w = row[11].min(1500.0);
    let mut mu = [0.0; 5];
    let mut var = [0.0; 5];
    for i in 0..5 {
        mu[i] = (row[i] * modifier).max(0.1).min(p);
        var[i] = row[5 + i].min(300.0).min(w);
    }
    let m = mu.iter().sum::<f64>();
    let v = var.iter().sum::<f64>();
    let target = (v * p + m * w) / (v + w) / speed;
    for i in 0..5 {
        mu[i] = (mu[i] + (target - m) * var[i] / v).max(1.0);
    }
    Ok((mu, var))
}

#[derive(Clone)]
struct Mora {
    phones: Vec<String>,
    word: usize,
    lp: usize,
    ap: usize,
    hl: &'static str,
}
#[derive(Clone)]
struct Word {
    pos: String,
    ctype: String,
    cform: String,
    lp: usize,
    ap: usize,
    lexical_accent: usize,
}
struct ContextLabels {
    phones: Vec<String>,
    labels: Vec<String>,
    mora_ranges: Vec<std::ops::Range<usize>>,
    accent: Option<TalkAccentReport>,
    pronunciation: Option<TalkPronunciationReport>,
}
fn set(map: &mut BTreeMap<String, String>, key: impl Into<String>, value: impl ToString) {
    map.insert(key.into(), value.to_string());
}
fn count(map: &mut BTreeMap<String, String>, key: impl Into<String>, value: usize, cap: usize) {
    set(map, key, value.min(cap));
}
impl ContextLabels {
    fn build_with_accent(
        reading: &DictionaryReading,
        accent: &mut JapaneseAccentModel,
        rules: &TalkPronunciation,
    ) -> Result<Self> {
        let pronunciation = rules.structure(reading)?;
        let mut moras = Vec::new();
        let mut words = Vec::new();
        let mut styles = Vec::new();
        let mut previous_ap = None;
        for (wi, source) in pronunciation.words.iter().enumerate() {
            let ap = source.acoustic_phrase;
            if previous_ap.is_some_and(|previous| previous != ap) {
                moras.push(Mora {
                    phones: vec!["pau".into()],
                    word: usize::MAX,
                    lp: usize::MAX,
                    ap,
                    hl: "u",
                });
            }
            previous_ap = Some(ap);
            let lp = styles.len();
            styles.push(if source.interrogative { "0001" } else { "0000" });
            words.push(Word {
                pos: source.pos.clone(),
                ctype: source.ctype.clone(),
                cform: source.cform.clone(),
                lp,
                ap,
                lexical_accent: source.lexical_accent,
            });
            for mora in &source.moras {
                moras.push(Mora {
                    phones: mora.phones.clone(),
                    word: wi,
                    lp,
                    ap,
                    hl: "u",
                });
            }
        }
        let acoustic_count = pronunciation.acoustic_phrase_count;
        {
            // NAA observes one pseudo-phoneme per mora, not the acoustic phone
            // sequence. Before prediction, all unannotated HL is unknown ('u').
            let initial = Self::from_units(
                moras.clone(),
                words.clone(),
                styles.clone(),
                acoustic_count,
                &rules.template,
            )?;
            let symbols: Vec<_> = std::iter::once("sil".to_owned())
                .chain(moras.iter().map(|m| accent::mora_symbol(&m.phones)))
                .chain(std::iter::once("sil".to_owned()))
                .collect();
            let input_labels: Vec<_> = initial
                .mora_ranges
                .iter()
                .enumerate()
                .map(|(i, range)| {
                    let suffix = initial.labels[range.start].split_once("/PP1:").unwrap().1;
                    let symbol = |delta: isize| {
                        i.checked_add_signed(delta)
                            .and_then(|j| symbols.get(j))
                            .map_or("xx", String::as_str)
                    };
                    format!(
                        "{}^{}-{}+{}={}/PP1:{}",
                        symbol(-2),
                        symbol(-1),
                        symbol(0),
                        symbol(1),
                        symbol(2),
                        suffix
                    )
                })
                .collect();
            let report = accent.predict(input_labels)?;
            for (i, m) in moras.iter_mut().enumerate() {
                if m.word != usize::MAX {
                    m.hl = if report.hl.as_bytes()[i + 1] == b'h' {
                        "h"
                    } else {
                        "l"
                    };
                }
            }
            let mut new_styles = Vec::new();
            let mut previous_ap = None;
            for (wi, word) in words.iter_mut().enumerate() {
                let first = moras
                    .iter()
                    .position(|m| m.word == wi)
                    .context("word has no moras")?;
                let chained =
                    previous_ap == Some(word.ap) && report.chain.as_bytes()[first + 1] == b'1';
                let style = styles[word.lp];
                if !chained {
                    new_styles.push(style);
                } else if style == "0001" {
                    *new_styles.last_mut().unwrap() = style;
                }
                word.lp = new_styles.len() - 1;
                for mora in moras.iter_mut().filter(|m| m.word == wi) {
                    mora.lp = word.lp;
                }
                previous_ap = Some(word.ap);
            }
            let mut context =
                Self::from_units(moras, words, new_styles, acoustic_count, &rules.template)?;
            context.accent = Some(report);
            context.pronunciation = Some(pronunciation);
            Ok(context)
        }
    }

    fn from_units(
        mut moras: Vec<Mora>,
        words: Vec<Word>,
        styles: Vec<&str>,
        acoustic_count: usize,
        template: &str,
    ) -> Result<Self> {
        ensure!(
            !moras.is_empty() && moras.len() <= 512,
            "Talk text needs 1..512 moras"
        );
        // Explicit boundary silences participate in the quinphone window.
        let boundary = || Mora {
            phones: vec!["sil".to_owned()],
            word: usize::MAX,
            lp: usize::MAX,
            ap: usize::MAX,
            hl: "u",
        };
        moras.insert(0, boundary());
        moras.push(boundary());
        let mut phones = Vec::new();
        let mut owners = Vec::new();
        let mut ranges = Vec::new();
        for (m, mora) in moras.iter().enumerate() {
            let begin = phones.len();
            for (i, p) in mora.phones.iter().enumerate() {
                phones.push(p.clone());
                owners.push((m, i));
            }
            ranges.push(begin..phones.len());
        }
        let normal: Vec<_> = moras
            .iter()
            .enumerate()
            .filter(|(_, m)| m.word != usize::MAX)
            .map(|(i, _)| i)
            .collect();
        let syllable_fields = |f: &mut BTreeMap<String, String>, prefix: &str, m: &Mora| {
            if m.word == usize::MAX {
                return;
            }
            count(f, format!("{prefix}1"), m.phones.len(), 2);
            if let Some(vi) = m.phones.iter().position(|p| is_vowel(p)) {
                set(f, format!("{prefix}2"), &m.phones[vi]);
                if vi > 0 {
                    set(f, format!("{prefix}3"), &m.phones[vi - 1]);
                }
                if vi + 1 < m.phones.len() {
                    set(f, format!("{prefix}4"), &m.phones[vi + 1]);
                }
            }
            set(
                f,
                format!("{prefix}{}", if prefix == "SC" { 13 } else { 7 }),
                m.hl,
            );
        };
        let word_fields = |f: &mut BTreeMap<String, String>, prefix: &str, wi: usize| {
            let w = &words[wi];
            count(
                f,
                format!("{prefix}1"),
                moras.iter().filter(|m| m.word == wi).count(),
                19,
            );
            set(f, format!("{prefix}2"), &w.pos);
            {
                let accent = w.lexical_accent;
                let syllables = moras.iter().filter(|m| m.word == wi).count();
                set(
                    f,
                    format!("{prefix}{}", if prefix == "WC" { 13 } else { 5 }),
                    if accent == 0 {
                        "01"
                    } else if accent == syllables {
                        "10"
                    } else {
                        "00"
                    },
                );
            }
            set(
                f,
                format!("{prefix}{}", if prefix == "WC" { 15 } else { 7 }),
                &w.ctype,
            );
            set(
                f,
                format!("{prefix}{}", if prefix == "WC" { 16 } else { 8 }),
                &w.cform,
            );
        };
        let phrase_fields =
            |f: &mut BTreeMap<String, String>, prefix: &str, index: usize, linguistic: bool| {
                let selected: Vec<_> = normal
                    .iter()
                    .filter(|&&i| {
                        if linguistic {
                            moras[i].lp == index
                        } else {
                            moras[i].ap == index
                        }
                    })
                    .collect();
                if selected.is_empty() {
                    return;
                }
                count(
                    f,
                    format!("{prefix}1"),
                    selected.len(),
                    if linguistic { 49 } else { 99 },
                );
                count(
                    f,
                    format!("{prefix}2"),
                    words
                        .iter()
                        .filter(|w| {
                            if linguistic {
                                w.lp == index
                            } else {
                                w.ap == index
                            }
                        })
                        .count(),
                    if linguistic { 19 } else { 49 },
                );
                if linguistic {
                    set(f, format!("{prefix}3"), styles[index]);
                }
            };
        let mut labels = Vec::new();
        for (pi, (mi, local)) in owners.iter().copied().enumerate() {
            let m = &moras[mi];
            let mut f = BTreeMap::new();
            set(&mut f, "PC1", class(&phones[pi]));
            if pi > 0 {
                set(&mut f, "PP1", class(&phones[pi - 1]));
            }
            if pi + 1 < phones.len() {
                set(&mut f, "PN1", class(&phones[pi + 1]));
            }
            count(&mut f, "UC1", normal.len(), 499);
            count(&mut f, "UC2", words.len(), 199);
            count(&mut f, "UC3", styles.len(), 99);
            count(&mut f, "UC4", acoustic_count, 49);
            if m.word != usize::MAX {
                count(&mut f, "PC2", local + 1, 2);
                count(&mut f, "PC3", m.phones.len() - local, 2);
                if m.phones[..local].iter().any(|p| is_vowel(p)) {
                    set(&mut f, "PC4", 1);
                }
                if m.phones[local + 1..].iter().any(|p| is_vowel(p)) {
                    set(&mut f, "PC5", 1);
                }
                set(&mut f, "PC6", "0000");
                set(&mut f, "PC7", "0000");
                syllable_fields(&mut f, "SC", m);
                if mi > 0 {
                    syllable_fields(&mut f, "SP", &moras[mi - 1]);
                }
                if mi + 1 < moras.len() {
                    syllable_fields(&mut f, "SN", &moras[mi + 1]);
                }
                for (level, base, cap) in [(0, 5, 19), (1, 7, 49), (2, 9, 99)] {
                    let group: Vec<_> = normal
                        .iter()
                        .copied()
                        .filter(|&i| match level {
                            0 => moras[i].word == m.word,
                            1 => moras[i].lp == m.lp,
                            _ => moras[i].ap == m.ap,
                        })
                        .collect();
                    let index = group.iter().position(|&i| i == mi).unwrap();
                    count(
                        &mut f,
                        format!("SC{base}"),
                        index + 1,
                        if level == 2 { 49 } else { cap },
                    );
                    count(&mut f, format!("SC{}", base + 1), group.len() - index, cap);
                    let distance_base = 14 + level * 4;
                    for (off, h, back) in [
                        (0, "h", true),
                        (1, "h", false),
                        (2, "l", true),
                        (3, "l", false),
                    ] {
                        let found = if back {
                            (0..index).rev().find(|&k| moras[group[k]].hl == h)
                        } else {
                            (index + 1..group.len()).find(|&k| moras[group[k]].hl == h)
                        };
                        if let Some(k) = found {
                            count(
                                &mut f,
                                format!("SC{}", distance_base + off),
                                index.abs_diff(k),
                                cap,
                            );
                        }
                    }
                }
                word_fields(&mut f, "WC", m.word);
                if m.word > 0 {
                    word_fields(&mut f, "WP", m.word - 1);
                }
                if m.word + 1 < words.len() {
                    word_fields(&mut f, "WN", m.word + 1);
                }
                for (base, linguistic, cap) in [(5, true, 19), (7, false, 49)] {
                    let group: Vec<_> = words
                        .iter()
                        .enumerate()
                        .filter(|(_, w)| {
                            if linguistic {
                                w.lp == m.lp
                            } else {
                                w.ap == m.ap
                            }
                        })
                        .map(|(i, _)| i)
                        .collect();
                    let index = group.iter().position(|&i| i == m.word).unwrap();
                    count(&mut f, format!("WC{base}"), index + 1, cap);
                    count(&mut f, format!("WC{}", base + 1), group.len() - index, cap);
                }
                phrase_fields(&mut f, "LC", m.lp, true);
                if m.lp > 0 {
                    phrase_fields(&mut f, "LP", m.lp - 1, true);
                }
                if m.lp + 1 < styles.len() {
                    phrase_fields(&mut f, "LN", m.lp + 1, true);
                }
                count(&mut f, "LC4", m.lp + 1, 99);
                count(&mut f, "LC5", styles.len() - m.lp, 99);
                phrase_fields(&mut f, "AC", m.ap, false);
                if m.ap > 0 {
                    phrase_fields(&mut f, "AP", m.ap - 1, false);
                }
                if m.ap + 1 < acoustic_count {
                    phrase_fields(&mut f, "AN", m.ap + 1, false);
                }
                count(&mut f, "AC3", m.ap + 1, 49);
                count(&mut f, "AC4", acoustic_count - m.ap, 49);
            }
            let quin: Vec<_> = (0..5)
                .map(|d| {
                    pi.checked_add(d)
                        .and_then(|v| v.checked_sub(2))
                        .and_then(|i| phones.get(i))
                        .map_or("xx", String::as_str)
                })
                .collect();
            let mut label = format!(
                "{}^{}-{}+{}={}",
                quin[0], quin[1], quin[2], quin[3], quin[4]
            );
            for field in template.trim().split('/').skip(1) {
                let (key, _) = field.split_once(':').unwrap();
                label.push('/');
                label.push_str(field.strip_suffix('*').unwrap());
                label.push_str(f.get(key).map_or("xx", String::as_str));
            }
            labels.push(label);
        }
        Ok(Self {
            phones,
            labels,
            mora_ranges: ranges,
            accent: None,
            pronunciation: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pdf_fusion_caps_variance_and_scales_target_before_minima() {
        let row = [2., 3., 4., 5., 6., 1., 2., 3., 4., 5., 30., 10.];
        let (mu, var) = fuse(&row, false, 1.).unwrap();
        assert_eq!(var, [1., 2., 3., 4., 5.]);
        assert!((mu.iter().sum::<f64>() - 26.).abs() < 1e-12);
        let (fast, _) = fuse(&row, false, 2.).unwrap();
        assert!((fast.iter().sum::<f64>() - 13.).abs() < 1e-12);
        let (pause, _) = fuse(&row, true, 1.).unwrap();
        assert!(pause.iter().sum::<f64>() < mu.iter().sum());
        let mut wide = row;
        wide[5..10].fill(1000.0);
        wide[11] = 10000.0;
        let (_, capped) = fuse(&wide, false, 1.).unwrap();
        assert_eq!(capped, [300.; 5]);
        let mut narrow = row;
        narrow[11] = 0.1;
        let (_, capped) = fuse(&narrow, false, 1.).unwrap();
        assert_eq!(capped, [0.1; 5]);
    }
}
