//! Talk-derived text normalization and the ordinary, unannotated NJD number path.
//! The pinned NJD tables were compared with the executable: see numerical docs.
use super::dictionary::ReadingToken;
use anyhow::{Context, Result, ensure};
use jpreprocess_core::word_entry::WordEntry;
use jpreprocess_njd::{NJD, NJDNode, digit, digit_sequence};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Deserialize)]
struct Table {
    rows: Vec<Vec<String>>,
}
#[derive(Deserialize)]
pub(super) struct Rules {
    text_normalization: Table,
    digit_nodes: Table,
    digit_normalize: Table,
}
impl Rules {
    pub(super) fn load(dict: &Path) -> Result<Self> {
        let path = super::dictionary::frontend_path(dict).join("japanese-number-rules.json");
        let data = std::fs::read(&path).with_context(|| {
            format!(
                "read {} (run uv run scripts/download_models.py --dictionary-only)",
                path.display()
            )
        })?;
        let rules: Self = serde_json::from_slice(&data).context("invalid Talk number rules")?;
        for (table, width) in [
            (&rules.text_normalization, 2),
            (&rules.digit_nodes, 2),
            (&rules.digit_normalize, 3),
        ] {
            ensure!(
                !table.rows.is_empty()
                    && table
                        .rows
                        .iter()
                        .all(|r| r.len() == width && !r[0].is_empty()),
                "invalid Talk number table in {}",
                path.display()
            );
        }
        Ok(rules)
    }
}

/// 1403ee170 -> 1403f5bd0 -> 14049f9f0: first matching replacement, source order.
pub(super) fn normalize(rules: &Rules, text: &str) -> String {
    let mut remaining = text;
    let mut output = String::with_capacity(text.len());
    while !remaining.is_empty() {
        if let Some(row) = rules
            .text_normalization
            .rows
            .iter()
            .find(|r| remaining.starts_with(&r[0]))
        {
            output.push_str(&row[1]);
            remaining = &remaining[row[0].len()..];
        } else {
            let c = remaining.chars().next().unwrap();
            output.push(c);
            remaining = &remaining[c.len_utf8()..];
        }
    }
    output
}

pub(super) fn is_number(feature: &str) -> bool {
    feature.split(',').nth(1) == Some("数")
}

fn canonical_digit<'a>(rules: &'a Rules, surface: &str) -> Option<&'a str> {
    rules
        .digit_normalize
        .rows
        .iter()
        .find(|r| r[0] == surface)
        .map(|r| r[2].as_str())
}

pub(super) fn load_node(surface: &str, feature: &str) -> Result<Vec<NJDNode>> {
    parse_node(surface, feature, false)
}

pub(super) fn load_token(token: &ReadingToken) -> Result<Vec<NJDNode>> {
    parse_node(&token.surface, &token.feature, token.unknown)
}

fn parse_node(surface: &str, feature: &str, unknown: bool) -> Result<Vec<NJDNode>> {
    let mut fields = feature.split(',').collect::<Vec<_>>();
    // Unknown MeCab entries may only supply POS. Pad them before either NJD pass.
    if unknown && (4..=10).contains(&fields.len()) {
        while fields.len() < 12 {
            fields.push(if fields.len() == 9 { "*/*" } else { "*" });
        }
    }
    ensure!(
        (11..=12).contains(&fields.len()),
        "unsupported NJD feature column count for {surface:?}"
    );
    fields.resize(12, "-1");
    let entry =
        WordEntry::load(&fields).with_context(|| format!("parse NJD feature for {surface:?}"))?;
    if let WordEntry::Multiple(parts) = &entry {
        let prefix: usize = parts
            .iter()
            .take(parts.len().saturating_sub(1))
            .map(|(s, _)| s.len())
            .sum();
        ensure!(
            prefix <= surface.len() && surface.is_char_boundary(prefix),
            "compound NJD feature exceeds surface {surface:?}"
        );
    }
    Ok(NJDNode::load(surface, &entry))
}

/// Raw numeric expansion is separate from the MeCab trace, which stays intact.
#[derive(Debug, Serialize)]
pub struct NumberToken {
    pub surface: String,
    pub pronunciation: String,
    /// Complete post-number NJD CSV record (includes the surface column).
    pub njd_feature: String,
}

/// Execute only numeric passes. Accent phrase/type and devoicing are separate.
pub(super) fn process(rules: &Rules, tokens: &[ReadingToken]) -> Result<Option<Vec<NumberToken>>> {
    if !tokens.iter().any(|t| is_number(&t.feature)) {
        return Ok(None);
    }
    let mut njd = NJD { nodes: Vec::new() };
    let mut digit_span = 0usize;
    for token in tokens {
        let fields = token.feature.split(',').collect::<Vec<_>>();
        // Bound canonical digit nodes, not just UTF-8 characters: aliases such
        // as いち also become one node before magnitude conversion.
        if is_number(&token.feature) {
            if canonical_digit(rules, &token.surface).is_some() {
                digit_span += 1;
            } else {
                for c in token.surface.chars() {
                    if canonical_digit(rules, &c.to_string()).is_some() {
                        digit_span += 1;
                    } else {
                        digit_span = 0;
                    }
                }
            }
        } else if token.surface != "，" {
            digit_span = 0;
        }
        ensure!(
            digit_span <= 72,
            "numeric spans longer than 72 digits are unsupported"
        );
        let missing = fields.get(8).is_none_or(|p| p.is_empty() || *p == "*");
        if missing && is_number(&token.feature) {
            // Our MeCab fallback can group unknown fullwidth digits. Expand using
            // the executable's own canonical digit records before the NJD pass.
            let mut split = Vec::new();
            for c in token.surface.chars() {
                let text = c.to_string();
                let canonical = canonical_digit(rules, &text).unwrap_or(&text);
                let canonical = if canonical == "０" { "〇" } else { canonical };
                let row = rules
                    .digit_nodes
                    .rows
                    .iter()
                    .find(|r| r[0] == canonical)
                    .with_context(|| {
                        format!("unknown numeric token {text:?} has no digit record")
                    })?;
                let (surface, feature) = row[1].split_once(',').context("Talk digit node CSV")?;
                split.extend(load_node(surface, feature)?);
            }
            njd.nodes.extend(split);
        } else {
            // Padding a short symbol row would silently discard an unreadable
            // unknown token during numeric conversion.
            ensure!(
                !token.unknown || !token.pronunciation.is_empty() || fields.len() >= 11,
                "unknown token without pronunciation: {:?}",
                token.surface
            );
            njd.nodes.extend(load_token(token)?);
        }
    }
    digit_sequence::njd_digit_sequence(&mut njd);
    digit::njd_set_digit(&mut njd);
    Ok(Some(
        njd.nodes
            .into_iter()
            .map(|node| NumberToken {
                surface: node.get_string().to_owned(),
                pronunciation: node.get_pron().to_pure_string(),
                njd_feature: node.to_string(),
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rules() -> &'static Rules {
        static RULES: std::sync::OnceLock<Rules> = std::sync::OnceLock::new();
        RULES.get_or_init(|| {
            Rules::load(&crate::synthesis::JapaneseDictionary::default_path()).unwrap()
        })
    }
    fn token(surface: &str, feature: &str) -> ReadingToken {
        ReadingToken {
            surface: surface.to_owned(),
            feature: feature.to_owned(),
            pronunciation: String::new(),
            unknown: false,
        }
    }
    fn digit(c: char) -> ReadingToken {
        let s = c.to_string();
        let n = canonical_digit(rules(), &s).unwrap();
        let n = if n == "０" { "〇" } else { n };
        let row = rules().digit_nodes.rows.iter().find(|r| r[0] == n).unwrap();
        let (_, feature) = row[1].split_once(',').unwrap();
        token(&s, feature)
    }
    fn reading(tokens: &[ReadingToken]) -> String {
        process(rules(), tokens)
            .unwrap()
            .unwrap()
            .iter()
            .map(|n| n.pronunciation.as_str())
            .collect()
    }
    #[test]
    #[ignore = "requires extracted Talk frontend tables"]
    fn text_normalization_preserves_table_order_and_composes_halfwidth() {
        assert_eq!(
            normalize(rules(), "123,456.7 (08-09)"),
            "１２３，４５６．７　（０８−０９）"
        );
        assert_eq!(normalize(rules(), "ｶﾞｯﾂﾎﾟｰｽﾞ"), "ガッツポーズ");
    }
    #[test]
    #[ignore = "requires extracted Talk frontend tables"]
    fn source_magnitude_leading_zero_and_number_context() {
        let digits = |s: &str| s.chars().map(digit).collect::<Vec<_>>();
        assert_eq!(reading(&digits("１２３")), "ヒャクニジューサン");
        assert_eq!(reading(&digits("０１２３")), "ゼロイチニーサン");
        let mut numbered = vec![token(
            "番号",
            "名詞,一般,*,*,*,*,番号,バンゴウ,バンゴー,3/4,C2",
        )];
        numbered.extend(digits("１２３"));
        assert_eq!(reading(&numbered), "バンゴーイチニーサン");
    }
    #[test]
    #[ignore = "requires extracted Talk frontend tables"]
    fn counter_date_and_decimal_rules_are_connected() {
        let mut counter = vec![digit('１')];
        counter.push(token("本", "名詞,接尾,助数詞,*,*,*,本,ホン,ホン,1/2,*"));
        assert_eq!(reading(&counter), "イッポン");
        let mut date = vec![digit('２'), digit('０')];
        date.push(token("日", "名詞,接尾,助数詞,*,*,*,日,ニチ,ニチ,0/2,*"));
        assert_eq!(reading(&date), "ハツカ");
        let decimal = vec![
            digit('０'),
            token("．", "記号,一般,*,*,*,*,．,．,．,*/*,*"),
            digit('１'),
        ];
        assert_eq!(reading(&decimal), "レーテンイチ");
    }
    #[test]
    #[ignore = "requires extracted Talk frontend tables"]
    fn unknown_numeric_groups_expand_and_overlong_numbers_fail() {
        let group = |s: &str| token(s, "名詞,数,*,*,*,*,*,*,*,*/*,*");
        assert_eq!(reading(&[group("１２３")]), "ヒャクニジューサン");
        assert!(process(rules(), &[group(&"１".repeat(73))]).is_err());
        let alias = token("いち", "名詞,数,*,*,*,*,いち,イチ,イチ,2/2,C3");
        let aliases = (0..73)
            .map(|_| token(&alias.surface, &alias.feature))
            .collect::<Vec<_>>();
        assert!(process(rules(), &aliases).is_err());
        assert!(process(rules(), &[group("🦄")]).is_err());
    }
}
