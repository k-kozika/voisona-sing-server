//! Talk's dictionary-driven pronunciation structure, recovered from
//! 14048fd30 / 14048dfc0 / 140490900 / 14048f550. No jpcommon phone mapping.
use super::{DictionaryReading, dictionary, numbers};
use anyhow::{Context, Result, bail, ensure};
use jpreprocess_njd::{NJD, pronunciation, unvoiced_vowel};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize)]
pub struct TalkMora {
    pub phones: Vec<String>,
    pub macron: bool,
}

#[derive(Debug, Serialize)]
pub struct TalkWord {
    pub surface: String,
    pub pronunciation: String,
    pub pos: String,
    pub ctype: String,
    pub cform: String,
    pub lexical_accent: usize,
    pub acoustic_phrase: usize,
    pub interrogative: bool,
    pub moras: Vec<TalkMora>,
}

#[derive(Debug, Serialize)]
pub struct TalkPronunciationReport {
    pub dictionary_sha256: String,
    pub words: Vec<TalkWord>,
    pub acoustic_phrase_count: usize,
    pub implementation: &'static str,
}

pub(super) struct TalkPronunciation {
    pub path: PathBuf,
    pub template: String,
    sha256: String,
    mora: Vec<(String, Vec<String>)>,
    long: String,
    unvoice: String,
    pauses: Vec<String>,
    question: String,
    question_original: String,
    pos: Vec<(Vec<String>, String)>,
    label_pos: BTreeMap<String, String>,
    ctype: BTreeMap<String, String>,
    cform: BTreeMap<String, String>,
    label_ctype: BTreeMap<String, String>,
    label_cform: BTreeMap<String, String>,
}

fn pairs(text: &str) -> Result<BTreeMap<String, String>> {
    text.split(',')
        .map(|row| {
            let (key, value) = row.split_once(':').context("invalid Talk table row")?;
            Ok((key.to_owned(), value.to_owned()))
        })
        .collect()
}

impl TalkPronunciation {
    pub fn load(path: &Path) -> Result<Self> {
        let template_path = dictionary::frontend_path(path).join("talker-japanese-template.txt");
        let template = fs::read_to_string(&template_path)
            .with_context(|| format!("read {}", template_path.display()))?;
        ensure!(
            template.starts_with("*^*-*+*=*/PP1:")
                && template.contains("/SC13:ja_JP:*")
                && template
                    .trim()
                    .split('/')
                    .skip(1)
                    .all(|field| field.contains(':') && field.ends_with('*')),
            "invalid Talk label template: {}",
            template_path.display()
        );
        let bytes = fs::read(path)
            .with_context(|| format!("read Talk pronunciation rules {}", path.display()))?;
        let sha256 = super::sha256_hex(&bytes);
        let mut cursor = 0;
        let config = dictionary::config(&bytes, &mut cursor)?;
        let get = |key: &str| {
            config
                .get(key)
                .with_context(|| format!("missing Talk pronunciation {key}"))
        };
        let special = pairs(get("SPECIAL_PRON_TABLE")?)?;
        let symbol = |key: &str| -> Result<String> {
            let value = special
                .get(key)
                .with_context(|| format!("missing Talk symbol {key}"))?;
            ensure!(!value.is_empty(), "empty Talk symbol {key}");
            Ok(value.clone())
        };
        let mora = get("MORA2PHONEME_LIST")?
            .split(',')
            .map(|row| {
                let mut fields = row.split(':');
                let key = fields.next().context("empty Talk mora")?.to_owned();
                let phones: Vec<_> = fields.map(str::to_owned).collect();
                ensure!(
                    !key.is_empty() && !phones.is_empty() && phones.iter().all(|p| !p.is_empty()),
                    "invalid Talk mora row"
                );
                Ok((key, phones))
            })
            .collect::<Result<_>>()?;
        let pos = get("NJD_POS_CONVERT_LIST")?
            .split(',')
            .map(|row| {
                let mut fields: Vec<_> = row.split(':').map(str::to_owned).collect();
                ensure!(fields.len() == 5, "invalid Talk POS conversion row");
                let value = fields.pop().unwrap();
                Ok((fields, value))
            })
            .collect::<Result<_>>()?;
        let mut pauses: Vec<_> = get("SHORT_PAUSE_PRON_LIST")?
            .split(',')
            .map(str::to_owned)
            .collect();
        pauses.push(symbol("SHORT_PAUSE")?);
        let style = pairs(get("STYLE_ORIG_TABLE")?)?;
        Ok(Self {
            path: path.to_owned(),
            template,
            sha256,
            mora,
            long: symbol("LONG_VOWEL")?,
            unvoice: symbol("UNVOICE")?,
            question: symbol("QUESTION")?,
            question_original: style
                .get("QUESTION")
                .context("missing question style")?
                .clone(),
            pauses,
            pos,
            label_pos: pairs(get("LABEL_POS_TABLE")?)?,
            ctype: pairs(get("NJD_CTYPE_CONVERT_TABLE")?)?,
            cform: pairs(get("NJD_CFORM_CONVERT_TABLE")?)?,
            label_ctype: pairs(get("LABEL_CTYPE_TABLE")?)?,
            label_cform: pairs(get("LABEL_CFORM_TABLE")?)?,
        })
    }

    /// Native lookup is the first matching prefix in the serialized table.
    /// Long/unvoice symbols are handled before ordinary mora rows.
    fn parse_word(&self, text: &str, previous: Option<&str>) -> Result<Vec<TalkMora>> {
        let mut remaining = text;
        let mut moras: Vec<TalkMora> = Vec::new();
        while !remaining.is_empty() {
            if let Some(tail) = remaining.strip_prefix(&self.unvoice) {
                // Leading unvoice marks are discarded by 14048dfc0. They do
                // not reach backward across a word into an earlier mora.
                if let Some(phone) = moras.last_mut().and_then(|m| m.phones.last_mut()) {
                    match phone.as_str() {
                        "a" => *phone = "A".into(),
                        "i" => *phone = "I".into(),
                        "u" => *phone = "U".into(),
                        "e" => *phone = "E".into(),
                        "o" => *phone = "O".into(),
                        _ => {}
                    }
                }
                remaining = tail;
            } else if let Some(tail) = remaining.strip_prefix(&self.long) {
                // Copy the last phone, including uppercase vowels/closures;
                // do not seek an earlier vowel or cross an acoustic pause.
                if let Some(phone) = moras
                    .last()
                    .and_then(|m| m.phones.last())
                    .map(String::as_str)
                    .or(previous)
                {
                    moras.push(TalkMora {
                        phones: vec![phone.to_owned()],
                        macron: true,
                    });
                }
                remaining = tail;
            } else if let Some((key, phones)) =
                self.mora.iter().find(|(key, _)| remaining.starts_with(key))
            {
                moras.push(TalkMora {
                    phones: phones.clone(),
                    macron: false,
                });
                remaining = &remaining[key.len()..];
            } else {
                bail!("Talk mora table cannot parse {remaining:?} in pronunciation {text:?}");
            }
        }
        Ok(moras)
    }

    fn attributes(&self, fields: &[&str]) -> (String, String, String) {
        let pos = self
            .pos
            .iter()
            .find(|(pattern, _)| {
                pattern
                    .iter()
                    .zip(&fields[..4])
                    .all(|(p, f)| p == "*" || p == f)
            })
            .and_then(|(_, name)| self.label_pos.get(name))
            .cloned()
            .unwrap_or_else(|| "xx".into());
        let convert =
            |raw: &str, table: &BTreeMap<String, String>, labels: &BTreeMap<String, String>| {
                table
                    .get(raw)
                    .and_then(|name| labels.get(name))
                    .cloned()
                    .unwrap_or_else(|| "xx".into())
            };
        (
            pos,
            convert(fields[4], &self.ctype, &self.label_ctype),
            convert(fields[5], &self.cform, &self.label_cform),
        )
    }

    pub fn structure(&self, reading: &DictionaryReading) -> Result<TalkPronunciationReport> {
        let mut njd = NJD { nodes: Vec::new() };
        if let Some(tokens) = &reading.number_tokens {
            for token in tokens {
                let (surface, feature) = token
                    .njd_feature
                    .split_once(',')
                    .context("NJD numeric CSV")?;
                njd.nodes.extend(numbers::load_node(surface, feature)?);
            }
        } else {
            for token in &reading.tokens {
                njd.nodes.extend(numbers::load_token(token)?);
            }
        }
        // Keep the existing NJD linguistic passes. Their output pronunciation
        // string (with explicit ’) is parsed by Talk's tables, not NJD phones.
        pronunciation::njd_set_pronunciation(&mut njd);
        unvoiced_vowel::njd_set_unvoiced_vowel(&mut njd);
        let mut words: Vec<TalkWord> = Vec::new();
        let mut acoustic_phrase = 0;
        let mut pending_pause = false;
        for node in &njd.nodes {
            let pron = node.get_pron().to_string();
            let question = pron == self.question || node.get_string() == self.question_original;
            if question || self.pauses.iter().any(|p| p == &pron) {
                if let Some(word) = words.last_mut() {
                    word.interrogative |= question;
                }
                pending_pause = true;
                continue;
            }
            if pron.is_empty() || pron == "*" {
                continue;
            }
            let previous = if pending_pause {
                None
            } else {
                words
                    .last()
                    .and_then(|w| w.moras.last())
                    .and_then(|m| m.phones.last())
                    .map(String::as_str)
            };
            let moras = self.parse_word(&pron, previous)?;
            if moras.is_empty() {
                continue;
            }
            if pending_pause && !words.is_empty() {
                acoustic_phrase += 1;
            }
            pending_pause = false;
            let csv = node.to_string();
            let fields: Vec<_> = csv.split(',').collect();
            ensure!(
                fields.len() >= 11,
                "invalid NJD word for Talk pronunciation"
            );
            let (pos, ctype, cform) = self.attributes(&fields[1..]);
            words.push(TalkWord {
                surface: node.get_string().to_owned(),
                pronunciation: pron,
                pos,
                ctype,
                cform,
                lexical_accent: node.get_pron().accent(),
                acoustic_phrase,
                interrogative: false,
                moras,
            });
        }
        ensure!(!words.is_empty(), "Talk input has no pronounced words");
        Ok(TalkPronunciationReport {
            dictionary_sha256: self.sha256.clone(),
            words,
            acoustic_phrase_count: acoustic_phrase + 1,
            implementation: "Talk dict.bin ordered mora/POS/conjugation tables; 14048dfc0 long/unvoice structure; NJD numeric/pronunciation/devoicing passes retained; punctuation-derived acoustic phrases",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires local Talk Japanese dictionary"]
    fn compounds_keep_word_accents_with_and_without_numbers() -> Result<()> {
        let dictionary = crate::synthesis::JapaneseDictionary::open(
            crate::synthesis::JapaneseDictionary::default_path(),
        )?;
        let reading = dictionary.analyze("ありがとうございます")?;
        assert_eq!(reading.kana, "アリガトーゴザイマス");
        assert_eq!(reading.tokens.len(), 1);
        assert!(reading.tokens[0].feature.contains("ありがとう:ございます"));
        let rules = TalkPronunciation::load(&reading.dictionary_path)?;
        for text in ["ありがとうございます", "1本ありがとうございます"] {
            let reading = dictionary.analyze(text)?;
            let report = rules.structure(&reading)?;
            let words: Vec<_> = report
                .words
                .iter()
                .map(|w| (w.surface.as_str(), w.lexical_accent))
                .collect();
            assert!(words.ends_with(&[("ありがとう", 2), ("ございます", 4)]));
        }
        let reading = dictionary.analyze("生麦生米生卵")?;
        assert_eq!(reading.kana, "ナマムギナマゴメナマタマゴ");
        assert_eq!(rules.structure(&reading)?.words.len(), 3);
        Ok(())
    }

    #[test]
    #[ignore = "requires local Talk dict.bin"]
    fn native_tables_drive_moras_special_symbols_and_word_attributes() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../VoiSona Talk/dic/Talker/ja_JP.UTF-8/dict.bin");
        let rules = TalkPronunciation::load(&root).unwrap();
        let phones = |s: &str, previous| {
            rules
                .parse_word(s, previous)
                .unwrap()
                .into_iter()
                .map(|m| m.phones)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            phones("ヴョクヮ", None),
            [vec!["by", "o"], vec!["k", "u"], vec!["w", "a"]]
        );
        assert_eq!(
            phones("カーキ’", None),
            [vec!["k", "a"], vec!["a"], vec!["k", "I"]]
        );
        assert_eq!(phones("’ーア", None), [vec!["a"]]);
        assert_eq!(phones("ー", Some("U")), [vec!["U"]]);
        assert_eq!(phones("ッー", None), [vec!["cl"], vec!["cl"]]);
        assert_eq!(phones("’ア", Some("u")), [vec!["a"]]);
        assert!(rules.parse_word("☃", None).is_err());
        assert_eq!(
            rules.attributes(&["動詞", "自立", "*", "*", "一段", "連用形"]),
            ("20".into(), "3".into(), "1".into())
        );
        assert_eq!(
            rules.attributes(&["フィラー", "*", "*", "*", "*", "*"]),
            ("09".into(), "xx".into(), "xx".into())
        );
        let dictionary = crate::synthesis::JapaneseDictionary::open(root).unwrap();
        let report = rules
            .structure(&dictionary.analyze("1本、20日は晴れですか？").unwrap())
            .unwrap();
        assert_eq!(report.acoustic_phrase_count, 2);
        assert!(report.words.last().unwrap().interrogative);
        assert!(
            report
                .words
                .iter()
                .flat_map(|w| &w.moras)
                .flat_map(|m| &m.phones)
                .any(|p| p == "cl")
        );
        let single = rules.parse_word("カー", None).unwrap();
        assert!(!single[0].macron && single[1].macron);
        let foreign = rules
            .structure(&dictionary.analyze("ヴョクヮです。").unwrap())
            .unwrap();
        let moras: Vec<_> = foreign
            .words
            .iter()
            .flat_map(|w| &w.moras)
            .map(|m| m.phones.clone())
            .collect();
        assert!(moras.iter().any(|p| p == &["by", "o"]));
        assert!(moras.iter().any(|p| p == &["w", "a"]));
    }
}
