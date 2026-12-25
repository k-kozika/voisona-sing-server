//! Kana lyrics or Talk-timed phoneme groups -> artificial score -> Singer labels.
//! The score policy is ours; dictionary, grouping and label layout are recovered.
use super::{
    SynthesisRequest, TimedPhoneme,
    features::note_name,
    labels,
    timing::{DurationModel, allocate},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

fn pitch() -> u8 {
    60
}
fn tempo() -> f64 {
    150.0
}
fn seed() -> u64 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextRequest {
    pub text: String,
    #[serde(default = "pitch")]
    pub midi: u8,
    #[serde(default = "tempo")]
    pub tempo: f64,
    #[serde(default = "seed")]
    pub seed: u64,
}

impl TextRequest {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            midi: pitch(),
            tempo: tempo(),
            seed: seed(),
        }
    }
}

fn class(phone: &str) -> &'static str {
    match phone {
        "a" | "i" | "u" | "e" | "o" | "N" => "v",
        "cl" => "b",
        _ => "c",
    }
}

fn syllables(text: &str) -> Result<Vec<Vec<String>>> {
    ensure!(text.len() <= 16384, "text exceeds 16 KiB");
    let table: Vec<(&str, Vec<String>)> = include_str!("../../resources/singer-japanese.table")
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let key = fields.next()?;
            Some((key, fields.map(str::to_owned).collect()))
        })
        .collect();
    let mut output: Vec<Vec<String>> = Vec::new();
    let mut pending = false;
    let mut cursor = 0;
    while cursor < text.len() {
        let tail = &text[cursor..];
        let c = tail.chars().next().unwrap();
        if c.is_whitespace() {
            cursor += c.len_utf8();
            continue;
        }
        let phones = if "ー－—―−".contains(c) {
            cursor += c.len_utf8();
            let previous = output
                .last()
                .context("long-vowel mark needs a preceding syllable")?;
            ensure!(
                previous.last().is_some_and(|p| class(p) == "v"),
                "long vowel after a consonant is not yet supported"
            );
            vec![previous.last().unwrap().clone()]
        } else if let Some((key, phones)) = table
            .iter()
            .filter(|(key, _)| tail.starts_with(key))
            .max_by_key(|(key, _)| key.len())
        {
            cursor += key.len();
            phones.clone()
        } else {
            bail!(
                "unsupported lyric character {c:?} at byte {cursor}; supply kana/katakana reading (kanji, romaji and expression marks are not implemented)"
            );
        };
        let vowel = phones.iter().any(|p| class(p) == "v");
        if output.is_empty() || (vowel && !pending) {
            output.push(phones);
            pending = !vowel;
        } else {
            let last = output.last_mut().unwrap();
            // The parser suppresses duplicate closure-only additions.
            if !(phones == ["cl"] && last.last().is_some_and(|p| p == "cl")) {
                last.extend(phones);
            }
            if vowel {
                pending = false;
            }
        }
    }
    ensure!(
        !output.is_empty() && !pending,
        "text needs a pronounced vowel"
    );
    ensure!(output.len() <= 256, "too many syllables");
    Ok(output)
}

fn position(
    fields: &mut [String],
    offset: usize,
    counts: (usize, usize),
    seconds: (f64, f64),
    ticks: (usize, usize),
    fraction: f64,
    phrase: bool,
) {
    let values = [
        counts.0.min(49),
        counts.1.min(49),
        (seconds.0 * 10.0)
            .floor()
            .max(0.0)
            .min(if phrase { 199.0 } else { 49.0 }) as usize,
        (seconds.1 * 10.0)
            .floor()
            .max(0.0)
            .min(if phrase { 199.0 } else { 49.0 }) as usize,
        ticks.0.min(if phrase { 499 } else { 96 }),
        ticks.1.min(if phrase { 499 } else { 96 }),
        (fraction * 100.0).floor().clamp(0.0, 100.0) as usize,
        100 - (fraction * 100.0).floor().clamp(0.0, 100.0) as usize,
    ];
    for (i, v) in values.iter().enumerate() {
        fields[offset + i] = v.to_string();
    }
}

pub(super) fn prepare(request: &TextRequest, hmm: &DurationModel) -> Result<SynthesisRequest> {
    prepare_score(request, hmm, syllables(&request.text)?, None)
}

/// One-pass experiment: condition the HMM on the reference quarter-note score,
/// then remove its timing anchors and use the predicted state means/variances.
pub(super) fn prepare_hmm(request: &TextRequest, hmm: &DurationModel) -> Result<SynthesisRequest> {
    let syllables = syllables(&request.text)?;
    // Song's HMM includes note-duration questions. Keep the conditioning score
    // explicit, rather than seeking a fixed point or pretending it is text-only.
    let provisional = prepare_score(request, hmm, syllables.clone(), None)?;
    let pdfs = provisional
        .phonemes
        .iter()
        .map(|p| hmm.distribution(&p.label))
        .collect::<Result<Vec<_>>>()?;
    let means: Vec<_> = pdfs.iter().flat_map(|(mu, _)| *mu).collect();
    let variances: Vec<_> = pdfs.iter().flat_map(|(_, var)| *var).collect();
    let target = (means.iter().map(|m| m.max(1.0)).sum::<f64>() + 0.5).floor() as usize;
    ensure!(
        target <= super::MAX_FRAMES,
        "HMM prediction exceeds 60 seconds"
    );
    let durations = allocate(&means, &variances, target)?;
    let mut offset = 0;
    let note_frames: Vec<usize> = syllables
        .iter()
        .map(|s| {
            let end = offset + s.len() * 5;
            let length = durations[offset..end].iter().sum();
            offset = end;
            length
        })
        .collect();
    let mut prepared = prepare_score(request, hmm, syllables, Some(&note_frames))?;
    // Rebuild acoustic contexts with the realized lengths, but retain the one-pass
    // HMM prediction. Re-evaluating PDFs here would change the conditioning score.
    for (p, states) in prepared
        .phonemes
        .iter_mut()
        .zip(durations.as_chunks::<5>().0)
    {
        p.state_frames = *states;
    }
    Ok(prepared)
}

pub(super) fn prepare_score(
    request: &TextRequest,
    hmm: &DurationModel,
    syllables: Vec<Vec<String>>,
    predicted_frames: Option<&[usize]>,
) -> Result<SynthesisRequest> {
    prepare_pitched_score(request, hmm, syllables, predicted_frames, None)
}

pub(super) fn prepare_pitched_score(
    request: &TextRequest,
    hmm: &DurationModel,
    syllables: Vec<Vec<String>>,
    predicted_frames: Option<&[usize]>,
    note_pitches: Option<&[u8]>,
) -> Result<SynthesisRequest> {
    ensure!(
        (12..=127).contains(&request.midi),
        "MIDI pitch must be 12..127"
    );
    ensure!(
        request.tempo.is_finite() && (30.0..=199.0).contains(&request.tempo),
        "tempo must be 30..199"
    );
    let count = syllables.len();
    if let Some(pitches) = note_pitches {
        ensure!(
            pitches.len() == count && pitches.iter().all(|m| (12..=127).contains(m)),
            "invalid note pitch sequence"
        );
    }
    let pitch = |i: usize| note_pitches.map_or(request.midi, |p| p[i]);
    let seconds = 60.0 / request.tempo;
    let boundary = |note: usize| (note as f64 * seconds / 0.005 + 0.5).floor() as usize;
    let note_frames: Vec<usize> = if let Some(frames) = predicted_frames {
        ensure!(frames.len() == count, "predicted note count mismatch");
        frames.to_vec()
    } else {
        (0..count).map(|i| boundary(i + 1) - boundary(i)).collect()
    };
    ensure!(count > 0 && count <= 512, "invalid score length");
    let mut boundaries = vec![0usize];
    for &frames in &note_frames {
        ensure!(
            frames > 0 && frames <= super::MAX_FRAMES,
            "invalid note duration"
        );
        boundaries.push(boundaries.last().unwrap() + frames);
    }
    let variable = predicted_frames.is_some();
    let span = |a: usize, b: usize| {
        if variable {
            (boundaries[b] - boundaries[a]) as f64 * 0.005
        } else {
            (b - a) as f64 * seconds
        }
    };
    let ticks = |duration: f64| (duration / seconds * 24.0 + 0.5).floor() as usize;
    ensure!(
        boundaries[count] <= super::MAX_FRAMES,
        "text exceeds 60 seconds at selected tempo"
    );
    let phones: Vec<&str> = syllables.iter().flatten().map(String::as_str).collect();
    let mut phonemes = Vec::new();
    let mut global = 0;
    for (note, syllable) in syllables.iter().enumerate() {
        let frames = note_frames[note];
        let mut generated = Vec::new();
        let mut means = Vec::new();
        let mut variances = Vec::new();
        for (local, phone) in syllable.iter().enumerate() {
            let mut f = vec!["xx".to_owned(); 118];
            f[0] = if phone == "pau" {
                "p".to_owned()
            } else {
                class(phone).to_owned()
            };
            for delta in 0..5 {
                let index = (global as isize) + delta as isize - 2;
                if index >= 0 && (index as usize) < phones.len() {
                    f[1 + delta] = hmm.label_profile.phone(phones[index as usize]).to_owned();
                    f[6 + delta] = hmm.label_profile.flags.to_owned();
                }
            }
            f[11] = (local + 1).min(9).to_string();
            f[12] = (syllable.len() - local).min(9).to_string();
            if class(phone) == "c" {
                if let Some(v) = syllable[..local].iter().rposition(|p| class(p) == "v") {
                    f[13] = (local - v).min(9).to_string();
                }
                if let Some(v) = syllable[local + 1..].iter().position(|p| class(p) == "v") {
                    f[14] = (v + 1).min(9).to_string();
                }
            }
            for (slot, neighbor) in [
                (16, note.checked_sub(1)),
                (21, Some(note)),
                (26, (note + 1 < count).then_some(note + 1)),
            ] {
                if let Some(n) = neighbor {
                    f[slot] = syllables[n].len().min(9).to_string();
                    f[slot + 1] = "1".to_owned();
                    f[slot + 2] = "1".to_owned();
                    f[slot + 3] = hmm.label_profile.language.to_owned();
                    f[slot + 4] = hmm.label_profile.syllable.to_owned();
                }
            }
            for (slot, neighbor) in [
                (31, note.checked_sub(1)),
                (40, Some(note)),
                (100, (note + 1 < count).then_some(note + 1)),
            ] {
                if let Some(neighbor) = neighbor {
                    let note_seconds = span(neighbor, neighbor + 1);
                    let values = [
                        note_name(pitch(neighbor)),
                        (pitch(neighbor) % 12).to_string(),
                        "0".to_owned(),
                        "n".to_owned(),
                        (request.tempo + 0.5).floor().to_string(),
                        "1".to_owned(),
                        ((note_seconds * 100.0).floor().min(499.0) as usize).to_string(),
                        ticks(note_seconds).to_string(),
                    ];
                    f[slot..slot + 8].clone_from_slice(&values);
                }
            }
            // Four-note groups and one phrase; prediction can supply variable lengths.
            let bar_start = note / 4 * 4;
            let bar_notes = (count - bar_start).min(4);
            let bar_position = note - bar_start;
            position(
                &mut f,
                49,
                (bar_position + 1, bar_notes - bar_position),
                (span(bar_start, note), span(note, bar_start + bar_notes)),
                (
                    ticks(span(bar_start, note)),
                    ticks(span(note, bar_start + bar_notes)),
                ),
                if variable {
                    span(bar_start, note) / span(bar_start, bar_start + bar_notes)
                } else {
                    bar_position as f64 / bar_notes as f64
                },
                false,
            );
            position(
                &mut f,
                57,
                (note + 1, count - note),
                (span(0, note), span(note, count)),
                (ticks(span(0, note)), ticks(span(note, count))),
                if variable {
                    span(0, note) / span(0, count)
                } else {
                    note as f64 / count as f64
                },
                true,
            );
            f[65] = "0".to_owned();
            f[66] = "0".to_owned();
            if note > 0 {
                let delta = i16::from(pitch(note - 1)) - i16::from(pitch(note));
                f[96] = format!("{}{}", if delta < 0 { "m" } else { "p" }, delta.abs());
            }
            if note + 1 < count {
                let delta = i16::from(pitch(note + 1)) - i16::from(pitch(note));
                f[97] = format!("{}{}", if delta < 0 { "m" } else { "p" }, delta.abs());
            }
            f[98] = "0".to_owned();
            f[99] = "0".to_owned();
            // G/I are absent neighbor phrases. H is current phrase length.
            f[111] = count.min(99).to_string();
            f[112] = count.min(99).to_string();
            let bars = count.div_ceil(4);
            f[115] = (count / bars).min(99).to_string();
            f[116] = (count / bars).min(99).to_string();
            f[117] = "1".to_owned();
            let label = labels::render(&f)?;
            let (mu, var) = hmm.distribution(&label)?;
            means.extend(mu);
            variances.extend(var);
            generated.push(label);
            global += 1;
        }
        let durations = allocate(&means, &variances, frames)?;
        for (label, states) in generated
            .into_iter()
            .zip(durations.as_chunks::<5>().0.iter())
        {
            phonemes.push(TimedPhoneme {
                label,
                midi: if syllable == &["pau"] {
                    None
                } else {
                    Some(pitch(note))
                },
                state_frames: *states,
            });
        }
    }
    Ok(SynthesisRequest {
        phonemes,
        seed: request.seed,
        score_lf0: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dictionary_longest_match_closure_grouping_and_macron() {
        assert_eq!(
            syllables("きゃクァ").unwrap(),
            [vec!["ky", "a"], vec!["k", "w", "a"]]
        );
        assert_eq!(
            syllables("かっかー").unwrap(),
            [vec!["k", "a", "cl"], vec!["k", "a"], vec!["a"]]
        );
        assert_eq!(
            syllables("っかん").unwrap(),
            [vec!["cl", "k", "a"], vec!["N"]]
        );
        assert!(syllables("漢字").is_err());
        assert!(syllables("か'").is_err());
    }
}
