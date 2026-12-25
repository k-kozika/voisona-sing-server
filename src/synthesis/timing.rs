//! Song binary HMM duration PDF/tree and variance-weighted integer allocation.
//! Recovered readers 14044d350/14044d8f0, decider 140892bf0/140894110.

use super::container::decode_block;
use anyhow::{Context, Result, ensure};
use regex::Regex;
use std::collections::BTreeMap;

pub(super) fn glob(pattern: &str) -> Result<Regex> {
    let mut result = String::from("^");
    for c in pattern.chars() {
        match c {
            '*' => result.push_str(".*"),
            '?' => result.push('.'),
            c => result.push_str(&regex::escape(&c.to_string())),
        }
    }
    result.push('$');
    Ok(Regex::new(&result)?)
}

enum Child {
    Node(i32),
    Pdf(usize),
}
struct Node {
    question: String,
    no: Child,
    yes: Child,
}
pub(super) struct DurationModel {
    readers: Vec<(f64, DurationTree)>,
    pub label_profile: super::labels::LabelProfile,
}

struct DurationTree {
    format: String,
    questions: BTreeMap<String, Vec<Regex>>,
    nodes: BTreeMap<i32, Node>,
    pdfs: Vec<([f64; 5], [f64; 5])>,
    modifiers: Vec<Modifier>,
}
struct Modifier {
    begin: usize,
    end: usize,
    variance: bool,
    operation: String,
    pairs: Vec<(Regex, f64)>,
}

impl DurationModel {
    pub fn load(
        blobs: &[Vec<u8>],
        code: Option<&str>,
        config: &BTreeMap<String, String>,
    ) -> Result<Self> {
        let weights = default_weights(blobs.len(), code)?;
        let mut readers = Vec::new();
        for (weight, blob) in weights.into_iter().zip(blobs) {
            if weight != 0. {
                readers.push((weight, DurationTree::parse(blob)?));
            }
        }
        let format = &readers[0].1.format;
        ensure!(
            readers.iter().all(|(_, tree)| &tree.format == format),
            "mixed HMM label formats"
        );
        let label_profile = super::labels::LabelProfile::new(
            format,
            config["LABEL_TYPE"] == "SINGER2",
            config.contains_key("LANGUAGE"),
        )?;
        Ok(Self {
            readers,
            label_profile,
        })
    }

    pub fn distribution(&self, label: &str) -> Result<([f64; 5], [f64; 5])> {
        let mut means = [0.; 5];
        let mut variances = [0.; 5];
        for (weight, reader) in &self.readers {
            let (mu, var) = reader.distribution(label)?;
            for i in 0..5 {
                means[i] += weight * mu[i];
                variances[i] += weight * var[i];
            }
        }
        Ok((means, variances))
    }
}

// The default style selects the first row of the duration code matrix.
fn default_weights(count: usize, code: Option<&str>) -> Result<Vec<f64>> {
    if count == 1 {
        return Ok(vec![1.]);
    }
    ensure!(count > 0, "empty HMM set");
    // Without a code matrix, the style vector directly selects a reader.
    let Some(code) = code else {
        let mut weights = vec![0.; count];
        weights[0] = 1.;
        return Ok(weights);
    };
    let row = code.split(';').next().unwrap();
    let weights = row
        .split(',')
        .map(|v| v.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        weights.len() == count
            && weights.iter().all(|v| v.is_finite() && *v >= 0.)
            && (weights.iter().sum::<f64>() - 1.).abs() < 1e-5,
        "invalid duration weights for {count} HMMs"
    );
    Ok(weights)
}

impl DurationTree {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let plain = bytes.starts_with(b"[GLOBAL]");
        let (metadata, data) = if plain {
            let marker = b"[DATA]\n";
            let start = bytes
                .windows(marker.len())
                .position(|w| w == marker)
                .context("missing HTS data")?
                + marker.len();
            (bytes[..start].to_vec(), &bytes[start..])
        } else {
            let n =
                u32::from_le_bytes(bytes.get(..4).context("truncated HMM")?.try_into()?) as usize;
            let mut metadata = Vec::new();
            decode_block(
                bytes.get(4..4 + n).context("truncated HMM metadata")?,
                &mut metadata,
            );
            (metadata, &bytes[4 + n..])
        };
        let metadata = std::str::from_utf8(&metadata)?;
        let section = |key: &str| -> Result<Vec<u8>> {
            let range = metadata
                .lines()
                .find_map(|l| l.strip_prefix(&format!("{key}:")))
                .context("missing HMM section")?;
            let (a, b) = range.split_once('-').context("HMM range")?;
            let (a, b) = (a.parse::<usize>()?, b.parse::<usize>()?);
            ensure!(b >= a, "invalid HMM range");
            let section = data.get(a..=b).context("truncated HMM section")?;
            if plain {
                return Ok(section.to_vec());
            }
            let mut out = Vec::new();
            decode_block(section, &mut out);
            Ok(out)
        };
        let pdf = section("DURATION_PDF")?;
        let count = u32::from_le_bytes(pdf.get(..4).context("HMM PDF count")?.try_into()?) as usize;
        ensure!(
            pdf.len() == 4 + count * 40,
            "unsupported duration PDF shape"
        );
        let mut pdfs = Vec::new();
        for row in pdf[4..].as_chunks::<40>().0 {
            let values: Vec<f64> = row
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f64::from(f32::from_le_bytes(*v)))
                .collect();
            ensure!(
                values.iter().all(|v| v.is_finite()) && values[5..].iter().all(|&v| v > 0.0),
                "invalid duration PDF"
            );
            pdfs.push((values[..5].try_into()?, values[5..].try_into()?));
        }
        let tree = section("DURATION_TREE")?;
        let quoted = Regex::new("\"([^\"]*)\"")?;
        let mut questions = BTreeMap::new();
        let mut nodes = BTreeMap::new();
        fn child(s: &str) -> Result<Child> {
            if s.starts_with('"') {
                Ok(Child::Pdf(
                    s.trim_matches('"')
                        .rsplit('_')
                        .next()
                        .context("PDF leaf")?
                        .parse::<usize>()?
                        .checked_sub(1)
                        .context("PDF index zero")?,
                ))
            } else {
                Ok(Child::Node(s.parse()?))
            }
        }
        for line in std::str::from_utf8(&tree)?.lines().map(str::trim) {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.first() == Some(&"QS") {
                let patterns = quoted
                    .captures_iter(line)
                    .map(|c| glob(&c[1]))
                    .collect::<Result<Vec<_>>>()?;
                questions.insert(fields[1].to_owned(), patterns);
            } else if fields.len() == 4 && fields[0].parse::<i32>().is_ok() {
                nodes.insert(
                    fields[0].parse()?,
                    Node {
                        question: fields[1].to_owned(),
                        no: child(fields[2])?,
                        yes: child(fields[3])?,
                    },
                );
            }
        }
        ensure!(nodes.contains_key(&0), "duration tree has no root");
        let mut modifiers = Vec::new();
        for line in metadata
            .lines()
            .filter(|l| l.starts_with("USE_VOICE_MODIFICATION[DUR]"))
        {
            let (key, value) = line.split_once(':').context("duration modifier")?;
            let parts: Vec<&str> = key
                .split('[')
                .skip(1)
                .map(|s| s.trim_end_matches(']'))
                .collect();
            ensure!(
                parts.len() == 6 && parts[1] == "2" && parts[2] == "0",
                "unsupported duration modifier layout"
            );
            let (begin, end) = parts[3].split_once('-').unwrap_or((parts[3], parts[3]));
            let values: Vec<&str> = value.split(',').collect();
            ensure!(values.len().is_multiple_of(2), "modifier pairs");
            let pairs = values
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| Ok((glob(p[0])?, p[1].parse()?)))
                .collect::<Result<Vec<_>>>()?;
            modifiers.push(Modifier {
                begin: begin.parse()?,
                end: end.parse()?,
                variance: parts[4] == "VARIANCE",
                operation: parts[5].to_owned(),
                pairs,
            });
        }
        let format = metadata
            .lines()
            .find_map(|line| line.strip_prefix("FULLCONTEXT_FORMAT:"))
            .context("missing HMM label format")?
            .trim()
            .to_owned();
        Ok(Self {
            format,
            questions,
            nodes,
            pdfs,
            modifiers,
        })
    }

    pub fn distribution(&self, label: &str) -> Result<([f64; 5], [f64; 5])> {
        let mut index = 0;
        let mut selected = None;
        for _ in 0..self.nodes.len() + 1 {
            let node = self.nodes.get(&index).context("invalid duration node")?;
            let matched = self
                .questions
                .get(&node.question)
                .context("missing duration question")?
                .iter()
                .any(|p| p.is_match(label));
            match if matched { &node.yes } else { &node.no } {
                Child::Node(n) => index = *n,
                Child::Pdf(n) => {
                    selected = Some(*n);
                    break;
                }
            }
        }
        let (mut means, mut variances) = *self
            .pdfs
            .get(selected.context("cyclic duration tree")?)
            .context("invalid PDF leaf")?;
        for m in &self.modifiers {
            if let Some((_, v)) = m.pairs.iter().find(|(p, _)| p.is_match(label)) {
                let values = if m.variance {
                    &mut variances
                } else {
                    &mut means
                };
                for x in values
                    .get_mut(m.begin..=m.end)
                    .context("modifier state range")?
                {
                    *x = match m.operation.as_str() {
                        "ADD" => *x + v,
                        "MULTIPLY" => *x * v,
                        "CEIL" => x.min(*v),
                        "FLOOR" => x.max(*v),
                        _ => anyhow::bail!("unsupported duration modifier"),
                    };
                }
            }
        }
        for m in &mut means {
            *m = m.max(0.1);
        }
        Ok((means, variances))
    }
}

pub(super) fn allocate(means: &[f64], variances: &[f64], target: usize) -> Result<Vec<usize>> {
    ensure!(
        !means.is_empty() && means.len() == variances.len() && target >= means.len(),
        "duration target is shorter than state minimum"
    );
    let rho = (target as f64 - means.iter().sum::<f64>()) / variances.iter().sum::<f64>();
    let mut durations: Vec<usize> = means
        .iter()
        .zip(variances)
        .map(|(m, v)| (m + rho * v + 0.5).floor().max(1.0) as usize)
        .collect();
    let mut sum: usize = durations.iter().sum();
    while sum != target {
        let sign = if sum < target { 1.0 } else { -1.0 };
        let index = (0..means.len())
            .filter(|&i| sign > 0.0 || durations[i] > 1)
            .min_by(|&i, &j| {
                let cost = |k: usize| {
                    (rho - ((durations[k] as f64 + sign) - means[k]) / variances[k]).abs()
                };
                cost(i).total_cmp(&cost(j)).then(i.cmp(&j))
            })
            .context("duration constraints cannot meet target")?;
        if sign > 0.0 {
            durations[index] += 1;
            sum += 1;
        } else {
            durations[index] -= 1;
            sum -= 1;
        }
    }
    Ok(durations)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn allocation_obeys_sum_minimum_and_variance() {
        assert_eq!(allocate(&[2.0, 2.0], &[1.0, 3.0], 8).unwrap(), [3, 5]);
        assert_eq!(allocate(&[0.1, 10.0], &[1.0, 2.0], 2).unwrap(), [1, 1]);
        assert!(allocate(&[2.0, 2.0], &[1.0, 1.0], 1).is_err());
    }

    #[test]
    fn interpolates_both_means_and_variances_before_allocation() {
        let tree = |mu, var| DurationTree {
            format: "HTS_SVSS_JPN".into(),
            questions: BTreeMap::from([("always".into(), vec![glob("*").unwrap()])]),
            nodes: BTreeMap::from([(
                0,
                Node {
                    question: "always".into(),
                    yes: Child::Pdf(0),
                    no: Child::Pdf(0),
                },
            )]),
            pdfs: vec![([mu; 5], [var; 5])],
            modifiers: vec![],
        };
        let model = DurationModel {
            readers: vec![(0.25, tree(4., 8.)), (0.75, tree(8., 4.))],
            label_profile: super::super::labels::LabelProfile::new("HTS_SVSS_JPN", true, true)
                .unwrap(),
        };
        assert_eq!(model.distribution("label").unwrap(), ([7.; 5], [5.; 5]));
    }

    #[test]
    fn default_style_interpolation() {
        assert_eq!(default_weights(1, None).unwrap(), [1.]);
        assert_eq!(default_weights(2, None).unwrap(), [1., 0.]);
        assert_eq!(
            default_weights(2, Some("0.25,0.75;1,0")).unwrap(),
            [0.25, 0.75]
        );
        for invalid in ["1", "1,-1", "0,0", "NaN,1"] {
            assert!(default_weights(2, Some(invalid)).is_err());
        }
    }

    #[test]
    #[ignore = "requires local reference voice"]
    fn local_hmm_decoding_tree_and_integer_allocation_match_static_fixture() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
        let package = super::super::container::Package::open(&path).unwrap();
        let model = DurationTree::parse(&package.hmms[0]).unwrap();
        assert_eq!(model.pdfs.len(), 60);
        let (means, variances) = model.distribution("x^xx-k+a=xx_").unwrap();
        let natural = (means.iter().map(|v| v.max(1.0)).sum::<f64>() + 0.5) as usize;
        assert_eq!(natural, 21);
        assert_eq!(
            allocate(&means, &variances, natural).unwrap(),
            [8, 2, 3, 2, 6]
        );
        assert_eq!(allocate(&means, &variances, 50).unwrap(), [23, 3, 7, 4, 13]);
        let (means, variances) = model.distribution("x^xx-sil+xx=xx_").unwrap();
        assert_eq!(allocate(&means, &variances, 50).unwrap(), [10; 5]);
    }
}
