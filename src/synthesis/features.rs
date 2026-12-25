//! Song question compilation. See voisona/docs/song-synthesis-pipeline.md §3.

use super::labels;
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;

enum Kind {
    Binary(Vec<Regex>),
    Numeric(usize, f64, f64, Option<f64>, Option<f64>),
    Category(&'static str, Vec<String>),
    Position(String, f64, f64),
}

struct Question {
    kind: Kind,
}

pub(super) struct Questions {
    rows: Vec<Question>,
    frame_width: usize,
}

/// HTS glob syntax is *, ?; brackets are literal (e.g. the state suffix [4]).
pub(super) fn pattern_regex(pattern: &str, numeric: bool) -> Result<Regex> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut expression = String::from("^");
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' => expression.push_str(".*?"),
            '?' => expression.push('.'),
            '%' if chars.get(i + 1) == Some(&'%') => {
                expression.push('%');
                i += 1;
            }
            '%' if numeric && chars.get(i + 1) == Some(&'d') => {
                expression.push_str("([-+]?[0-9]+(?:\\.[0-9]+)?|xx|x)");
                i += 1;
            }
            c => expression.push_str(&regex::escape(&c.to_string())),
        }
        i += 1;
    }
    expression.push('$');
    Regex::new(&expression).context("compile Song question pattern")
}

pub(super) fn note_name(midi: u8) -> String {
    let names = [
        "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
    ];
    format!(
        "{}{}",
        names[(midi % 12) as usize],
        i16::from(midi) / 12 - 1
    )
}

fn category(name: &str) -> Option<Option<Kind>> {
    for (prefix, left, _right) in [
        ("L-Note_Abs_Scale<=", "/D:", "!"),
        ("C-Note_Abs_Scale<=", "/E:", "]"),
        ("R-Note_Abs_Scale<=", "/F:", "#"),
    ] {
        if let Some(suffix) = name.strip_prefix(prefix) {
            return Some(
                suffix
                    .starts_with("C0")
                    .then(|| Kind::Category(left, (12..132).map(note_name).collect())),
            );
        }
    }
    for (prefix, left, _right) in [
        ("C-Note_Prev_Delta_Abs_Scale<=", "~", "+"),
        ("C-Note_Next_Delta_Abs_Scale<=", "+", "!"),
    ] {
        if let Some(suffix) = name.strip_prefix(prefix) {
            return Some(suffix.starts_with("-19").then(|| {
                Kind::Category(
                    left,
                    (-19i32..=19)
                        .map(|n| format!("{}{}", if n < 0 { "m" } else { "p" }, n.abs()))
                        .collect(),
                )
            }));
        }
    }
    name.strip_prefix("C-Note_Dynamic<=").map(|suffix| {
        suffix.starts_with("p4").then(|| {
            Kind::Category(
                "-",
                [
                    "p4", "p3", "p2", "p1", "mp", "n", "mf", "f1", "f2", "f3", "f4",
                ]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            )
        })
    })
}

fn numeric_prefix(value: &str) -> Result<f64> {
    use std::sync::OnceLock;
    static NUMBER: OnceLock<Regex> = OnceLock::new();
    if value.is_empty() {
        return Ok(0.0);
    }
    let pattern = NUMBER.get_or_init(|| {
        Regex::new(r"^[\t\n\r ]*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?").unwrap()
    });
    let number: f64 = pattern
        .find(value)
        .context("invalid numeric label field")?
        .as_str()
        .trim()
        .parse()?;
    ensure!(number.is_finite(), "non-finite numeric label field");
    Ok(number)
}

fn normalize(value: f64, low: f64, high: f64) -> f32 {
    // Legacy constant questions have no dynamic range.
    if low == high {
        return 0.0;
    }
    ((value - low) / (high - low)).clamp(0.0, 1.0) as f32
}

impl Questions {
    pub fn validate(&self, label: &str) -> Result<()> {
        let fields = labels::parse(label)?;
        for row in &self.rows {
            if let Kind::Numeric(index, _, _, _, _) = row.kind {
                let field = fields[index];
                if field != "x" && field != "xx" {
                    numeric_prefix(field)?;
                }
            }
        }
        Ok(())
    }

    pub fn compile(
        text: &str,
        frame_width: usize,
        state_width: usize,
        state_columns: usize,
    ) -> Result<Self> {
        if frame_width > 0 {
            ensure!(frame_width >= 5, "incomplete frame features");
            let names: Vec<_> = text
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.starts_with('#'))
                .take(frame_width + state_columns)
                .filter_map(|s| s.split_whitespace().next())
                .collect();
            ensure!(
                names.len() == frame_width + state_columns
                    && matches!(
                        &names[..2],
                        [
                            "Pos_to_Half_C-Frame_in_Phone(Fw)",
                            "Pos_to_Half_C-Frame_in_Phone(Bw)"
                        ] | ["Pos_C-Frame_in_Phone(Fw)", "Pos_C-Frame_in_Phone(Bw)"]
                    )
                    && names[2..4]
                        == [
                            "Pos_Percent_C-Frame_in_Phone(Fw)",
                            "Pos_Percent_C-Frame_in_Phone(Bw)"
                        ]
                    && matches!(names[4], "Phoneme_Duration" | "Phone_Duration")
                    && (state_columns == 0
                        || names[frame_width..]
                            == ["Pos_C-State_in_Phone(Fw)", "Pos_C-State_in_Phone(Bw)"]),
                "unsupported frame/state question order"
            );
        }
        let limits = Regex::new(r"\b(CLIP_MIN|CLIP_MAX|MIN|MAX)=([-+0-9.eE]+)")?;
        let mut rows = Vec::new();
        for line in text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            let name = line.split_whitespace().next().context("empty question")?;
            if let Some(kind) = category(name) {
                if let Some(kind) = kind {
                    rows.push(Question { kind });
                }
                continue;
            }
            let mut low = None;
            let mut high = None;
            let mut clip_low = None;
            let mut clip_high = None;
            for captures in limits.captures_iter(line) {
                let n: f64 = captures[2].parse()?;
                match &captures[1] {
                    "MIN" => low = Some(n),
                    "MAX" => high = Some(n),
                    "CLIP_MIN" => clip_low = Some(n),
                    "CLIP_MAX" => clip_high = Some(n),
                    _ => unreachable!(),
                }
            }
            let bounds = || -> Result<(f64, f64)> {
                let low = low.context("numeric question has no MIN")?;
                let high = high.context("numeric question has no MAX")?;
                ensure!(
                    low.is_finite() && high.is_finite() && low <= high,
                    "invalid MIN/MAX"
                );
                Ok((low, high))
            };
            let kind = if let Some(begin) = line.find('{') {
                let end = line.rfind('}').context("unclosed question pattern")?;
                let patterns = &line[begin + 1..end];
                // Numeric templates use %% for a literal percent and %d for extraction.
                let numeric = patterns.as_bytes().windows(2).enumerate().any(|(i, w)| {
                    w == b"%d"
                        && patterns[..i]
                            .bytes()
                            .rev()
                            .take_while(|&b| b == b'%')
                            .count()
                            % 2
                            == 0
                });
                if numeric {
                    let (low, high) = bounds()?;
                    Kind::Numeric(
                        labels::numeric_field(patterns)?,
                        low,
                        high,
                        clip_low,
                        clip_high,
                    )
                } else {
                    Kind::Binary(
                        patterns
                            .split(',')
                            .map(|p| pattern_regex(p, false))
                            .collect::<Result<_>>()?,
                    )
                }
            } else {
                let (low, high) = bounds()?;
                // Fail explicitly if a voice needs position operators this implementation lacks.
                ensure!(
                    matches!(
                        name,
                        "Pos_C-Frame_in_Phone(Fw)"
                            | "Pos_C-Frame_in_Phone(Bw)"
                            | "Pos_to_Half_C-Frame_in_Phone(Fw)"
                            | "Pos_to_Half_C-Frame_in_Phone(Bw)"
                            | "Pos_Percent_C-Frame_in_Phone(Fw)"
                            | "Pos_Percent_C-Frame_in_Phone(Bw)"
                            | "Phoneme_Duration"
                            | "Phone_Duration"
                            | "Pos_C-State_in_Phone(Fw)"
                            | "Pos_C-State_in_Phone(Bw)"
                    ),
                    "unsupported position question {name}"
                );
                Kind::Position(name.to_owned(), low, high)
            };
            rows.push(Question { kind });
        }
        ensure!(
            rows.len() == frame_width + state_width,
            "question count differs from package dimensions: {}",
            rows.len()
        );
        ensure!(
            frame_width == 0
                || rows[5..frame_width]
                    .iter()
                    .all(|row| matches!(row.kind, Kind::Binary(_))),
            "unsupported additional frame questions"
        );
        Ok(Self { rows, frame_width })
    }

    fn value(
        question: &Question,
        label: &str,
        fields: &[&str],
        i: usize,
        duration: usize,
        state: usize,
    ) -> f32 {
        match &question.kind {
            Kind::Binary(patterns) => f32::from(patterns.iter().any(|p| p.is_match(label))),
            Kind::Numeric(index, low, high, clip_low, clip_high) => {
                let field = fields.get(*index).copied().unwrap_or("");
                if field == "xx" || field == "x" {
                    return 0.0;
                }
                let value = numeric_prefix(field).expect("validated numeric context");
                normalize(
                    value.clamp(clip_low.unwrap_or(*low), clip_high.unwrap_or(*high)),
                    *low,
                    *high,
                )
            }
            Kind::Category(left, categories) => {
                let index = match *left {
                    "/D:" => 31,
                    "/E:" => 40,
                    "/F:" => 100,
                    "~" => 96,
                    "+" => 97,
                    "-" => 43,
                    _ => unreachable!(),
                };
                categories
                    .iter()
                    .position(|v| v == fields[index])
                    .map_or(0.0, |i| i as f32 / categories.len() as f32)
            }
            Kind::Position(name, low, high) => {
                let d = duration as f64;
                let i = i as f64;
                let value = match name.as_str() {
                    "Pos_C-Frame_in_Phone(Fw)" => i + 1.0,
                    "Pos_C-Frame_in_Phone(Bw)" => d - i,
                    "Pos_to_Half_C-Frame_in_Phone(Fw)" => (i + 1.0).clamp(*low, *high).min(d / 2.0),
                    "Pos_to_Half_C-Frame_in_Phone(Bw)" => (d - i).clamp(*low, *high).min(d / 2.0),
                    "Pos_Percent_C-Frame_in_Phone(Fw)" => {
                        if duration == 1 {
                            50.0
                        } else {
                            100.0 * i / (d - 1.0)
                        }
                    }
                    "Pos_Percent_C-Frame_in_Phone(Bw)" => {
                        if duration == 1 {
                            50.0
                        } else {
                            100.0 * (d - i - 1.0) / (d - 1.0)
                        }
                    }
                    "Pos_C-State_in_Phone(Fw)" => (state + 2) as f64,
                    "Pos_C-State_in_Phone(Bw)" => (6 - state) as f64,
                    _ => d,
                };
                normalize(value, *low, *high)
            }
        }
    }

    pub fn state_features(&self, label: &str, state: usize) -> Vec<f32> {
        let fields = labels::parse(label).expect("validated Singer label");
        self.rows[self.frame_width..]
            .iter()
            .map(|q| Self::value(q, label, &fields, 0, 1, state))
            .collect()
    }

    // Some packages move phone option flags into the frame block.
    pub fn frame_flags(&self, label: &str) -> Vec<f32> {
        self.rows[5..self.frame_width]
            .iter()
            .map(|q| Self::value(q, label, &[], 0, 1, 0))
            .collect()
    }

    pub fn frame_features(&self, i: usize, duration: usize) -> [f32; 5] {
        std::array::from_fn(|c| Self::value(&self.rows[c], "", &[], i, duration, 0))
    }
}

pub(super) fn validate_label(label: &str) -> Result<()> {
    ensure!(
        label.len() <= 65536 && label.is_ascii(),
        "label must be ASCII and at most 64 KiB"
    );
    for section in [
        "/A:", "/B:", "/C:", "/D:", "/E:", "/F:", "/G:", "/H:", "/I:", "/J:",
    ] {
        ensure!(
            label.contains(section),
            "full-context label is missing {section}"
        );
    }
    ensure!(
        label.contains('^') && label.contains('-') && label.contains('+'),
        "invalid phoneme context"
    );
    if label.contains('\n') || label.contains('\r') {
        bail!("one label per phoneme is required");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_percent_escaping_and_unknown_values() {
        let regex = pattern_regex("*%%%d|*", true).unwrap();
        assert_eq!(&regex.captures("abc%120|x").unwrap()[1], "120");
        assert_eq!(&regex.captures("abc%xx|x").unwrap()[1], "xx");
        assert!(
            pattern_regex("*$4/4%%*", false)
                .unwrap()
                .is_match("x$4/4%150|x")
        );
        assert!(
            pattern_regex("*-a+*[4]", false)
                .unwrap()
                .is_match("xx^i-a+u[4]")
        );
    }

    #[test]
    fn special_categories_use_encoded_delta_names_and_count_denominator() {
        let kind = category("C-Note_Prev_Delta_Abs_Scale<=-19")
            .unwrap()
            .unwrap();
        let q = Question { kind };
        assert_eq!(
            Questions::value(
                &q,
                "",
                &{
                    let mut f = vec!["xx"; 118];
                    f[96] = "p0";
                    f
                },
                0,
                1,
                0
            ),
            19.0 / 39.0
        );
        assert!(category("C-Note_Abs_Scale<=B9").unwrap().is_none());
        assert_eq!(note_name(60), "C4");
    }

    #[test]
    fn short_frame_position_is_defined_and_half_duration_is_fractional() {
        let q = Question {
            kind: Kind::Position("Pos_Percent_C-Frame_in_Phone(Fw)".into(), 0.0, 100.0),
        };
        assert_eq!(Questions::value(&q, "", &[], 0, 1, 0), 0.5);
        let q = Question {
            kind: Kind::Position("Pos_to_Half_C-Frame_in_Phone(Fw)".into(), 1.0, 200.0),
        };
        assert_eq!(Questions::value(&q, "", &[], 2, 3, 0), 0.5 / 199.0);
    }
}
