//! Shared Japanese Talk neural accent resource (dic/.../naa.bin).
use super::Questions;
use crate::synthesis::{container::AccentPackage, network::Network};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize)]
pub struct TalkAccentReport {
    pub model_path: PathBuf,
    pub model_sha256: String,
    /// One label per mora, with outer sil and internal pau rows.
    pub labels: Vec<String>,
    pub prediction: Vec<[f64; 5]>,
    /// h iff output[1] > output[2]; ties select l.
    pub hl: String,
    /// 1 iff output[3] > output[4]; at word starts, 1 joins the previous phrase.
    pub chain: String,
    pub implementation: &'static str,
}

pub(super) struct JapaneseAccentModel {
    pub path: PathBuf,
    sha256: String,
    questions: Questions,
    network: Network,
}

impl JapaneseAccentModel {
    pub fn load(path: &Path, threads: usize) -> Result<Self> {
        let package = AccentPackage::open(path)?;
        let questions = Questions::compile_accent(&package.questions)?;
        let network = Network::new(&package.model, threads)?;
        ensure!(
            network.input_shapes == [vec![1, 60, 529]] && network.output_shape == [1, 60, 5],
            "unsupported Talk neural accent shape"
        );
        Ok(Self {
            path: path.to_owned(),
            sha256: package.sha256,
            questions,
            network,
        })
    }

    pub fn predict(&mut self, labels: Vec<String>) -> Result<TalkAccentReport> {
        ensure!(
            !labels.is_empty() && labels.len() <= 1026,
            "invalid accent sequence length"
        );
        let input: Vec<_> = labels
            .iter()
            .flat_map(|label| self.questions.features(label))
            .collect();
        let mut prediction = vec![[0.; 5]; labels.len()];
        // 140829440: zero padding; 60-row windows, next begin +=48.
        // Later windows discard their first 12 outputs. No edge repetition or blend.
        for (begin, end, skip) in windows(labels.len()) {
            let mut padded = vec![0f32; 60 * 529];
            padded[..(end - begin) * 529].copy_from_slice(&input[begin * 529..end * 529]);
            let output = self.network.run(vec![padded])?;
            for i in skip..end - begin {
                prediction[begin + i] = std::array::from_fn(|c| f64::from(output[i * 5 + c]));
            }
        }
        let (hl, chain) = decisions(&prediction);
        Ok(TalkAccentReport {
            model_path: self.path.clone(),
            model_sha256: self.sha256.clone(),
            labels,
            prediction,
            hl,
            chain,
            implementation: "Talk naa.bin 529->5; mora rows; zero-padded 60/12 windows; recovered HL/chain decisions; dictionary/NJD pronunciation adapter",
        })
    }
}

fn windows(count: usize) -> Vec<(usize, usize, usize)> {
    if count == 0 {
        return Vec::new();
    }
    let mut out = vec![(0, count.min(60), 0)];
    let mut begin = 48;
    while begin < count.saturating_sub(12) {
        out.push((begin, (begin + 60).min(count), 12));
        begin += 48;
    }
    out
}

fn decisions(prediction: &[[f64; 5]]) -> (String, String) {
    let hl = prediction
        .iter()
        .map(|r| if r[1] > r[2] { 'h' } else { 'l' })
        .collect();
    let chain = prediction
        .iter()
        .map(|r| if r[3] > r[4] { '1' } else { '0' })
        .collect();
    (hl, chain)
}

pub(super) fn mora_symbol(phones: &[String]) -> String {
    if phones == ["pau"] {
        return "pau".to_owned();
    }
    if phones.len() == 1 {
        format!("%{}", phones[0])
    } else {
        format!("{}%{}", phones[0], phones[1..].join("%"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_accent_window_copy_policy_and_tie_decisions() {
        assert_eq!(windows(1), [(0, 1, 0)]);
        assert_eq!(windows(60), [(0, 60, 0)]);
        assert_eq!(windows(61), [(0, 60, 0), (48, 61, 12)]);
        assert_eq!(windows(109), [(0, 60, 0), (48, 108, 12), (96, 109, 12)]);
        for count in [1, 12, 48, 60, 61, 108, 109, 514] {
            let mut copied = vec![0; count];
            for (begin, end, skip) in windows(count) {
                for n in &mut copied[begin + skip..end] {
                    *n += 1;
                }
            }
            assert!(copied.iter().all(|&n| n == 1));
        }
        assert_eq!(
            decisions(&[[0., 2., 1., 3., 2.], [9., 1., 1., 0., 0.]]),
            ("hl".to_owned(), "10".to_owned())
        );
        assert_eq!(mora_symbol(&["hy".into(), "a".into()]), "hy%a");
        assert_eq!(mora_symbol(&["cl".into()]), "%cl");
    }
}
