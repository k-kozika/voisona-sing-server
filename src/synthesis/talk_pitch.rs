//! Talk FFNN/CNN1 speech prosody, on the Talk duration model's own state timeline.
use super::{Questions, TalkTimingReport};
use crate::synthesis::{container::TalkDurationPackage, network::Network};
use anyhow::{Context, Result, ensure};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct TalkProsodyReport {
    pub timing: TalkTimingReport,
    /// Cropped Talk CNN1 output, before VUV inverse conversion; natural log Hz.
    pub raw_lf0: Vec<f64>,
    /// Raw Talk CNN1 VUV (threshold 0.5); not forced onto the Sing voice.
    pub vuv: Vec<f64>,
    /// VUV>=0.5, excluding explicit pauses; used to interpolate score gaps.
    pub voiced: Vec<bool>,
    /// Continuous natural log Hz for the Sing score input, including filled gaps.
    pub score_lf0: Vec<f64>,
    pub emotion_code: [f32; 5],
    pub voiced_hz_min: f64,
    pub voiced_hz_max: f64,
    pub implementation: &'static str,
}

pub(super) struct PitchNetworks {
    ffnn: Network,
    cnn1: Network,
    hl: Questions,
    emotion: [f32; 5],
}

impl PitchNetworks {
    pub fn load(package: &mut TalkDurationPackage, threads: usize) -> Result<Self> {
        for (key, value) in [
            ("FRAME_CONTEXT_DIMENSIONS", "17"),
            ("STATE_CONTEXT_DIMENSIONS", "2"),
            ("SPEAKER_CONTEXT_DIMENSIONS", "0"),
            ("EMOTION_CONTEXT_DIMENSIONS", "5"),
            ("LF0_CONTEXT_DIMENSIONS", "0"),
        ] {
            crate::synthesis::expect(&package.config, key, value)?;
        }
        let rows: Vec<_> = package
            .questions
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.starts_with('#'))
            .collect();
        for (i, name, min, max) in [
            (0, "Pos_to_Half_C-Frame_in_Phone(Fw)", 1, 88),
            (1, "Pos_to_Half_C-Frame_in_Phone(Bw)", 1, 88),
            (2, "Pos_Percent_C-Frame_in_Phone(Fw)", 0, 100),
            (3, "Pos_Percent_C-Frame_in_Phone(Bw)", 0, 100),
            (4, "Phone_Duration", 1, 88),
            (17, "Pos_C-State_in_Phone(Fw)", 2, 6),
            (18, "Pos_C-State_in_Phone(Bw)", 2, 6),
        ] {
            ensure!(
                rows.get(i) == Some(&format!("{name} MIN={min} MAX={max}").as_str()),
                "unsupported Talk frame/state question {i}"
            );
        }
        let emotion: Vec<f32> = package
            .config
            .get("EMOTION_CODE")
            .context("missing Talk emotion code")?
            .split(';')
            .next()
            .context("empty emotion code")?
            .split(',')
            .map(|x| x.trim().parse())
            .collect::<std::result::Result<_, _>>()?;
        let emotion: [f32; 5] = emotion
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected five emotion values"))?;
        ensure!(
            emotion.iter().all(|v| v.is_finite()),
            "invalid Talk emotion code"
        );
        let ffnn = Network::new(
            &package
                .pitch_networks
                .remove("FFNN")
                .context("missing Talk FFNN")?,
            threads,
        )?;
        let cnn1 = Network::new(
            &package
                .pitch_networks
                .remove("CNN1")
                .context("missing Talk CNN1")?,
            threads,
        )?;
        ensure!(
            ffnn.input_shapes == [vec![1, 50, 905]] && ffnn.output_shape == [1, 50, 1024],
            "unsupported Talk FFNN shape"
        );
        ensure!(
            cnn1.input_shapes == [vec![1, 1000, 1046]] && cnn1.output_shape == [1, 1000, 4],
            "unsupported Talk CNN1 shape"
        );
        Ok(Self {
            ffnn,
            cnn1,
            hl: Questions::compile_range(&package.questions, 5..17)?,
            emotion,
        })
    }

    pub fn predict(
        &mut self,
        timing: TalkTimingReport,
        questions: &Questions,
    ) -> Result<TalkProsodyReport> {
        let mut state_input = Vec::with_capacity(timing.phones.len() * 5 * 905);
        for phone in &timing.phones {
            let context = questions.features(&phone.label);
            for state in 0..5 {
                state_input.extend([state as f32 / 4.0, (4 - state) as f32 / 4.0]);
                state_input.extend_from_slice(&context);
            }
        }
        let embedding = self.ffnn.sequence(&state_input, 0)?;
        let total: usize = timing.phones.iter().flat_map(|p| p.state_frames).sum();
        let mut input = Vec::with_capacity(total * 1046);
        for (p, phone) in timing.phones.iter().enumerate() {
            let duration: usize = phone.state_frames.iter().sum();
            let hl = self.hl.features(&phone.label);
            let mut frame = 0;
            for (state, &length) in phone.state_frames.iter().enumerate() {
                for _ in 0..length {
                    // Talk's order is emotion, frame context, state embedding.
                    input.extend(self.emotion);
                    input.extend(frame_features(frame, duration));
                    input.extend_from_slice(&hl);
                    input.extend(
                        embedding[(p * 5 + state) * 1024..(p * 5 + state + 1) * 1024]
                            .iter()
                            .map(|x| *x as f32),
                    );
                    frame += 1;
                }
            }
        }
        let prediction = self.cnn1.sequence(&input, 200)?;
        let mut raw_lf0 = Vec::new();
        let mut vuv = Vec::new();
        let mut voiced = Vec::new();
        let mut offset = 0;
        for phone in &timing.phones {
            let length = phone.state_frames.iter().sum::<usize>();
            if phone.phone != "sil" {
                for row in prediction[offset * 4..(offset + length) * 4]
                    .as_chunks::<4>()
                    .0
                {
                    raw_lf0.push(row[0]);
                    vuv.push(row[1]);
                    voiced.push(phone.phone != "pau" && row[1] >= 0.5);
                }
            }
            offset += length;
        }
        ensure!(
            raw_lf0.len() == timing.song_note_frames.iter().sum::<usize>(),
            "Talk pitch timeline mismatch"
        );
        let score_lf0 = fill_score(&raw_lf0, &voiced)?;
        let voiced_hz_min = raw_lf0
            .iter()
            .zip(&voiced)
            .filter(|(_, v)| **v)
            .map(|(l, _)| l.exp())
            .fold(f64::INFINITY, f64::min);
        let voiced_hz_max = raw_lf0
            .iter()
            .zip(&voiced)
            .filter(|(_, v)| **v)
            .map(|(l, _)| l.exp())
            .fold(0.0, f64::max);
        Ok(TalkProsodyReport {
            timing,
            raw_lf0,
            vuv,
            voiced,
            score_lf0,
            emotion_code: self.emotion,
            voiced_hz_min,
            voiced_hz_max,
            implementation: "Talk FFNN905 + CNN11046; neutral first style; accent backend recorded in timing; continuous lnHz score transfer",
        })
    }
}

pub(super) fn frame_features(i: usize, duration: usize) -> [f32; 5] {
    let d = duration as f64;
    let normalize = |v: f64, low: f64, high: f64| ((v - low) / (high - low)).clamp(0.0, 1.0) as f32;
    [
        normalize(((i + 1) as f64).clamp(1., 88.).min(d / 2.), 1., 88.),
        normalize((d - i as f64).clamp(1., 88.).min(d / 2.), 1., 88.),
        if duration == 1 {
            0.5
        } else {
            (i as f64 / (duration - 1) as f64) as f32
        },
        if duration == 1 {
            0.5
        } else {
            ((duration - i - 1) as f64 / (duration - 1) as f64) as f32
        },
        normalize(d, 1., 88.),
    ]
}

fn fill_score(raw: &[f64], voiced: &[bool]) -> Result<Vec<f64>> {
    ensure!(
        raw.len() == voiced.len() && !raw.is_empty(),
        "invalid Talk LF0/VUV sequence"
    );
    ensure!(
        raw.iter()
            .all(|x| x.is_finite() && *x >= 20f64.ln() && *x <= 20000f64.ln()),
        "invalid Talk log F0 output"
    );
    let valid: Vec<_> = voiced
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.then_some(i))
        .collect();
    ensure!(!valid.is_empty(), "Talk CNN1 predicted no voiced frames");
    let mut right = 0;
    Ok((0..raw.len())
        .map(|i| {
            while right + 1 < valid.len() && valid[right] < i {
                right += 1;
            }
            if i <= valid[0] {
                raw[valid[0]]
            } else if i >= valid[valid.len() - 1] {
                raw[valid[valid.len() - 1]]
            } else if voiced[i] {
                raw[i]
            } else {
                let a = valid[right - 1];
                let b = valid[right];
                raw[a] + (raw[b] - raw[a]) * (i - a) as f64 / (b - a) as f64
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unvoiced_score_gaps_interpolate_log_hz_and_extend_edges() {
        let raw = [9., 5., 9., 6., 9.];
        assert_eq!(
            fill_score(&raw, &[false, true, false, true, false]).unwrap(),
            [5., 5., 5.5, 6., 6.]
        );
        assert!(fill_score(&raw, &[false; 5]).is_err());
        assert_eq!(frame_features(0, 1), [0., 0., 0.5, 0.5, 0.]);
        assert_eq!(frame_features(0, 88)[4], 1.);
    }
}
