//! Local Talk dictionary -> pronunciation adapter for Song.
//! dict.bin provides frontend rules; sys.dic/matrix.bin/char.bin/unk.dic
//! provide the MeCab v102 lexicon, costs and unknown-word categories.
use super::numbers;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

fn u16_at(data: &[u8], pos: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(
        data.get(pos..pos + 2)
            .context("truncated dictionary u16")?
            .try_into()?,
    ))
}
fn u32_at(data: &[u8], pos: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        data.get(pos..pos + 4)
            .context("truncated dictionary u32")?
            .try_into()?,
    ))
}
fn zstring(data: &[u8]) -> Result<&str> {
    let end = data
        .iter()
        .position(|&b| b == 0)
        .context("unterminated dictionary string")?;
    Ok(std::str::from_utf8(&data[..end])?)
}
pub(super) fn config(data: &[u8], cursor: &mut usize) -> Result<BTreeMap<String, String>> {
    let n = u64::from_le_bytes(
        data.get(*cursor..*cursor + 8)
            .context("truncated dict.bin config")?
            .try_into()?,
    );
    *cursor += 8;
    ensure!(n <= 1024, "unreasonable dict.bin configuration count");
    let mut output = BTreeMap::new();
    for _ in 0..n {
        let mut string = || -> Result<String> {
            let n = u32_at(data, *cursor)? as usize;
            *cursor += 4;
            let value = std::str::from_utf8(
                data.get(*cursor..*cursor + n)
                    .context("truncated dict.bin config string")?,
            )?
            .to_owned();
            *cursor += n;
            Ok(value)
        };
        let key = string()?;
        let value = string()?;
        ensure!(
            output.insert(key, value).is_none(),
            "duplicate dict.bin configuration key"
        );
    }
    Ok(output)
}

struct Lexicon {
    bytes: Vec<u8>,
    trie_end: usize,
    token_start: usize,
    feature_start: usize,
    left: usize,
    right: usize,
}
#[derive(Clone, Copy)]
struct Entry {
    left: usize,
    right: usize,
    cost: i16,
    feature: usize,
    unknown: bool,
}
impl Lexicon {
    fn open(path: &Path, kind: u32) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            bytes.len() >= 72 && (u32_at(&bytes, 0)? ^ 0xef718f77) as usize == bytes.len(),
            "invalid MeCab dictionary magic/length: {}",
            path.display()
        );
        ensure!(
            u32_at(&bytes, 4)? == 102 && u32_at(&bytes, 8)? == kind,
            "unsupported MeCab dictionary version/type"
        );
        ensure!(
            zstring(&bytes[40..72])? == "UTF-8",
            "dictionary must be UTF-8"
        );
        let left = u32_at(&bytes, 16)? as usize;
        let right = u32_at(&bytes, 20)? as usize;
        let trie_size = u32_at(&bytes, 24)? as usize;
        let token_size = u32_at(&bytes, 28)? as usize;
        let feature_size = u32_at(&bytes, 32)? as usize;
        ensure!(
            trie_size.is_multiple_of(8) && token_size.is_multiple_of(16),
            "invalid MeCab table size"
        );
        let token_start = 72 + trie_size;
        let feature_start = token_start + token_size;
        ensure!(
            feature_start + feature_size == bytes.len(),
            "MeCab section sizes disagree with EOF"
        );
        Ok(Self {
            bytes,
            trie_end: token_start,
            token_start,
            feature_start,
            left,
            right,
        })
    }
    fn unit(&self, index: usize) -> Option<(i32, u32)> {
        let p = 72 + index.checked_mul(8)?;
        if p + 8 > self.trie_end {
            return None;
        }
        Some((
            i32::from_le_bytes(self.bytes[p..p + 4].try_into().ok()?),
            u32::from_le_bytes(self.bytes[p + 4..p + 8].try_into().ok()?),
        ))
    }
    fn prefixes(&self, text: &str) -> Result<Vec<(usize, Entry)>> {
        let mut output = Vec::new();
        let mut base = self.unit(0).context("empty dictionary trie")?.0;
        for (i, c) in text.bytes().enumerate() {
            if base < 0 {
                break;
            }
            let Some((next, check)) = self.unit(base as usize + usize::from(c) + 1) else {
                break;
            };
            if check != base as u32 {
                break;
            }
            base = next;
            if base < 0 {
                break;
            }
            let Some((value, check)) = self.unit(base as usize) else {
                break;
            };
            if check == base as u32 && value < 0 {
                let value = (-(i64::from(value)) - 1) as usize;
                for token in value >> 8..(value >> 8) + (value & 255) {
                    let p = self.token_start + token * 16;
                    ensure!(
                        p + 16 <= self.feature_start,
                        "MeCab token index out of range"
                    );
                    let left = u16_at(&self.bytes, p)? as usize;
                    let right = u16_at(&self.bytes, p + 2)? as usize;
                    ensure!(
                        left < self.left && right < self.right,
                        "MeCab context ID out of range"
                    );
                    output.push((
                        i + 1,
                        Entry {
                            left,
                            right,
                            cost: u16_at(&self.bytes, p + 6)? as i16,
                            feature: u32_at(&self.bytes, p + 8)? as usize,
                            unknown: false,
                        },
                    ));
                }
            }
        }
        Ok(output)
    }
    fn feature(&self, entry: Entry) -> Result<&str> {
        zstring(
            self.bytes
                .get(self.feature_start + entry.feature..)
                .context("MeCab feature offset out of range")?,
        )
    }
}

#[derive(Clone, Copy)]
struct CharInfo(u32);
impl CharInfo {
    fn same(self, other: Self) -> bool {
        self.0 & other.0 & 0x3ffff != 0
    }
    fn category(self) -> usize {
        ((self.0 >> 18) & 255) as usize
    }
    fn length(self) -> usize {
        ((self.0 >> 26) & 15) as usize
    }
    fn group(self) -> bool {
        self.0 & (1 << 30) != 0
    }
    fn invoke(self) -> bool {
        self.0 & (1 << 31) != 0
    }
}

/// Trace of the actual selected dictionary entries; no weights are exported.
#[derive(Debug, Serialize)]
pub struct ReadingToken {
    pub surface: String,
    pub pronunciation: String,
    pub feature: String,
    pub unknown: bool,
}

// NJD expands the original CSV into words. Only the kana preview joins them.
fn compound_pronunciation(fields: &[&str]) -> Result<String> {
    let parts = fields.get(6..10).context("missing compound word fields")?;
    let count = parts[0].split(':').count();
    // WordEntry::load zips the four columns and would silently drop excess parts.
    ensure!(
        count > 1
            && parts.iter().all(|field| {
                field.split(':').count() == count && field.split(':').all(|s| !s.is_empty())
            }),
        "inconsistent compound word fields for {:?}",
        parts[0]
    );
    Ok(parts[2].replace(':', ""))
}

#[derive(Debug, Serialize)]
pub struct DictionaryReading {
    pub kana: String,
    pub normalized_text: String,
    pub number_tokens: Option<Vec<numbers::NumberToken>>,
    pub number_backend: Option<&'static str>,
    pub tokens: Vec<ReadingToken>,
    pub dictionary_path: PathBuf,
    pub dictionary_sha256: String,
}

pub(super) fn frontend_path(dict: &Path) -> PathBuf {
    let local = dict.with_file_name("frontend");
    if local.exists() {
        return local;
    }
    // An existing Talk installation has the dictionary but no generated tables.
    Path::new(env!("CARGO_MANIFEST_DIR")).join("models/dic/Talker/ja_JP.UTF-8/frontend")
}

pub struct JapaneseDictionary {
    number_rules: numbers::Rules,
    path: PathBuf,
    sha256: String,
    lexicon: Lexicon,
    unknown: Lexicon,
    matrix: Vec<u8>,
    matrix_left: usize,
    chars: Vec<u8>,
    char_offset: usize,
    unknown_entries: Vec<Vec<Entry>>,
    mora: Vec<(String, Vec<String>)>,
    reduction: String,
    marks: Vec<String>,
}

impl JapaneseDictionary {
    /// Accept the actual dict.bin path, or its containing directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let path = if path.is_dir() {
            path.join("dict.bin")
        } else {
            path.to_owned()
        };
        let root = path.parent().context("dict.bin needs a parent directory")?;
        let data = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let number_rules = numbers::Rules::load(&path)?;
        let sha256 = super::sha256_hex(&data);
        let mut cursor = 0;
        let rules = config(&data, &mut cursor)?;
        let word_rules = config(&data, &mut cursor)?;
        let mut mora = rules
            .get("MORA2PHONEME_LIST")
            .context("dict.bin has no MORA2PHONEME_LIST")?
            .split(',')
            .map(|v| {
                let mut fields = v.split(':');
                Ok((
                    fields.next().context("empty mora")?.to_owned(),
                    fields.map(str::to_owned).collect::<Vec<_>>(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let special = rules
            .get("SPECIAL_PRON_TABLE")
            .context("dict.bin has no special pronunciation rules")?;
        let long = special
            .split(',')
            .find_map(|p| p.strip_prefix("LONG_VOWEL:"))
            .context("dict.bin has no long vowel rule")?;
        mora.push((long.to_owned(), Vec::new()));
        let reduction = word_rules
            .get("VOWEL_REDUCTION")
            .context("dict.bin has no VOWEL_REDUCTION")?
            .clone();
        ensure!(
            word_rules.get("WORD_INFO_TYPES").map(String::as_str)
                == Some("_P_, _PG1_, _PG2_, _PG3_, _CT_, _CF_, _ORI_"),
            "unsupported dict.bin word feature layout"
        );
        let mut marks = Vec::new();
        for key in ["MARK_PRON_LIST", "SHORT_PAUSE_PRON_LIST"] {
            marks.extend(
                rules
                    .get(key)
                    .context("dict.bin is missing mark rules")?
                    .split(',')
                    .map(str::to_owned),
            );
        }
        let lexicon = Lexicon::open(&root.join("sys.dic"), 0)?;
        let unknown = Lexicon::open(&root.join("unk.dic"), 2)?;
        let matrix = fs::read(root.join("matrix.bin"))?;
        let matrix_left = u16_at(&matrix, 0)? as usize;
        let matrix_right = u16_at(&matrix, 2)? as usize;
        ensure!(
            matrix_left == lexicon.left
                && matrix_right == lexicon.right
                && matrix.len() == 4 + 2 * matrix_left * matrix_right,
            "incompatible connection matrix"
        );
        ensure!(
            unknown.left == matrix_left && unknown.right == matrix_right,
            "incompatible unknown dictionary"
        );
        let chars = fs::read(root.join("char.bin"))?;
        let categories = u32_at(&chars, 0)? as usize;
        ensure!(
            (1..=256).contains(&categories),
            "invalid character category count"
        );
        let char_offset = 4 + categories * 32;
        ensure!(
            chars.len() >= char_offset + 65535 * 4,
            "truncated character map"
        );
        let mut unknown_entries = Vec::new();
        for i in 0..categories {
            let name = zstring(&chars[4 + i * 32..4 + (i + 1) * 32])?;
            let entries = unknown
                .prefixes(name)?
                .into_iter()
                .filter(|(n, _)| *n == name.len())
                .map(|(_, mut e)| {
                    e.unknown = true;
                    e
                })
                .collect::<Vec<_>>();
            ensure!(
                !entries.is_empty(),
                "unknown dictionary is missing category {name}"
            );
            unknown_entries.push(entries);
        }
        Ok(Self {
            number_rules,
            path,
            sha256,
            lexicon,
            unknown,
            matrix,
            matrix_left,
            chars,
            char_offset,
            unknown_entries,
            mora,
            reduction,
            marks,
        })
    }

    pub fn default_path() -> PathBuf {
        Self::path_for_models(&Path::new(env!("CARGO_MANIFEST_DIR")).join("models"))
    }

    pub fn path_for_models(models: &Path) -> PathBuf {
        if let Some(path) = std::env::var_os("VOISONA_JAPANESE_DICT") {
            return PathBuf::from(path);
        }
        let downloaded = models.join("dic/Talker/ja_JP.UTF-8");
        let installed = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../VoiSona Talk/dic/Talker/ja_JP.UTF-8/dict.bin");
        if downloaded.exists() || !installed.is_file() {
            downloaded.join("dict.bin")
        } else {
            installed
        }
    }

    fn char_info(&self, c: char) -> CharInfo {
        let code = if (c as u32) < 65535 { c as usize } else { 0 };
        CharInfo(u32_at(&self.chars, self.char_offset + code * 4).expect("validated character map"))
    }
    fn transition(&self, right: usize, left: usize) -> i64 {
        i64::from(
            u16_at(&self.matrix, 4 + 2 * (right + self.matrix_left * left))
                .expect("validated context IDs") as i16,
        )
    }
    fn candidates(&self, text: &str) -> Result<Vec<(usize, Entry)>> {
        let mut entries = self.lexicon.prefixes(text)?;
        let first = text.chars().next().context("empty token lookup")?;
        let info = self.char_info(first);
        if !entries.is_empty() && !info.invoke() {
            return Ok(entries);
        }
        let unknown = self
            .unknown_entries
            .get(info.category())
            .context("character category out of range")?;
        let mut lengths = Vec::new();
        if info.group() {
            let mut previous = info;
            let mut end = first.len_utf8();
            let mut count = 0;
            for c in text[end..].chars() {
                let next = self.char_info(c);
                if !previous.same(next) {
                    break;
                }
                previous = next;
                end += c.len_utf8();
                count += 1;
            }
            if count <= 24 {
                lengths.push(end);
            }
        }
        let mut end = first.len_utf8();
        for _ in 0..info.length() {
            if !lengths.contains(&end) {
                lengths.push(end);
            }
            let Some(c) = text[end..].chars().next() else {
                break;
            };
            if !info.same(self.char_info(c)) {
                break;
            }
            end += c.len_utf8();
        }
        if entries.is_empty() && lengths.is_empty() {
            lengths.push(first.len_utf8());
        }
        for n in lengths {
            entries.extend(unknown.iter().map(|&e| (n, e)));
        }
        Ok(entries)
    }

    fn clean_pronunciation(&self, pronunciation: &str) -> String {
        if self.marks.iter().any(|s| s == pronunciation) {
            return String::new();
        }
        pronunciation
            .chars()
            .filter(|&c| !self.reduction.contains(c))
            .map(|c| {
                if ('ぁ'..='ゖ').contains(&c) {
                    char::from_u32(c as u32 + 0x60).unwrap()
                } else {
                    c
                }
            })
            .collect()
    }

    fn validate_pronunciation(&self, surface: &str, pronunciation: &str) -> Result<()> {
        let mut remaining = pronunciation;
        while !remaining.is_empty() {
            if let Some((m, _)) = self
                .mora
                .iter()
                .filter(|(m, _)| remaining.starts_with(m))
                .max_by_key(|(m, _)| m.len())
            {
                remaining = &remaining[m.len()..];
            } else {
                bail!("dictionary has no usable pronunciation for {surface:?}: {pronunciation:?}");
            }
        }
        Ok(())
    }

    /// Select the minimum lexical+connection-cost path, including BOS/EOS.
    pub fn analyze(&self, text: &str) -> Result<DictionaryReading> {
        ensure!(
            !text.is_empty() && text.len() <= 16384 && !text.contains('\0'),
            "text must contain 1..16384 UTF-8 bytes and no NUL"
        );
        let normalized_text = numbers::normalize(&self.number_rules, text);
        let text = normalized_text.as_str();
        struct Node {
            entry: Entry,
            start: usize,
            end: usize,
            cost: i64,
            previous: usize,
        }
        let bos = Entry {
            left: 0,
            right: 0,
            cost: 0,
            feature: 0,
            unknown: false,
        };
        let mut nodes = vec![Node {
            entry: bos,
            start: 0,
            end: 0,
            cost: 0,
            previous: 0,
        }];
        let mut ends = vec![Vec::new(); text.len() + 1];
        ends[0].push(0);
        let mut final_nodes = Vec::new();
        for pos in 0..=text.len() {
            if ends[pos].is_empty() {
                continue;
            }
            let mut start = pos;
            for c in text[pos..].chars() {
                if !self.char_info(c).same(self.char_info(' ')) {
                    break;
                }
                start += c.len_utf8();
            }
            if start == text.len() {
                final_nodes.extend(ends[pos].iter().rev().copied());
                continue;
            }
            let candidates = self.candidates(&text[start..])?;
            for (length, entry) in candidates.into_iter().rev() {
                let end = start + length;
                ensure!(
                    text.is_char_boundary(end),
                    "dictionary match ends inside UTF-8 character"
                );
                let mut best = None;
                for &previous in ends[pos].iter().rev() {
                    let cost = nodes[previous].cost
                        + self.transition(nodes[previous].entry.right, entry.left)
                        + i64::from(entry.cost);
                    if best.is_none_or(|(value, _)| cost < value) {
                        best = Some((cost, previous));
                    }
                }
                if let Some((cost, previous)) = best {
                    ensure!(nodes.len() < 1_000_000, "dictionary lattice is too large");
                    ends[end].push(nodes.len());
                    nodes.push(Node {
                        entry,
                        start,
                        end,
                        cost,
                        previous,
                    });
                }
            }
        }
        let mut best = None;
        for i in final_nodes {
            let cost = nodes[i].cost + self.transition(nodes[i].entry.right, 0);
            if best.is_none_or(|(value, _)| cost < value) {
                best = Some((cost, i));
            }
        }
        let mut cursor = best.context("dictionary found no complete token path")?.1;
        let mut selected = Vec::new();
        while cursor != 0 {
            selected.push(cursor);
            cursor = nodes[cursor].previous;
        }
        selected.reverse();
        let mut kana = String::new();
        let mut tokens = Vec::new();
        for i in selected {
            let node = &nodes[i];
            let surface = &text[node.start..node.end];
            let feature = if node.entry.unknown {
                self.unknown.feature(node.entry)?
            } else {
                self.lexicon.feature(node.entry)?
            };
            let fields = feature.split(',').collect::<Vec<_>>();
            let pronunciation = fields
                .get(8)
                .copied()
                .filter(|s| !s.is_empty() && *s != "*")
                .unwrap_or(surface);
            let normalized = if fields.first() == Some(&"記号") {
                String::new()
            } else if fields.get(6).is_some_and(|s| s.contains(':'))
                || fields.get(8).is_some_and(|s| s.contains(':'))
            {
                self.clean_pronunciation(&compound_pronunciation(&fields)?)
            } else {
                self.clean_pronunciation(pronunciation)
            };
            if !numbers::is_number(feature) {
                self.validate_pronunciation(surface, &normalized)?;
            }
            tokens.push(ReadingToken {
                surface: surface.to_owned(),
                pronunciation: normalized,
                feature: feature.to_owned(),
                unknown: node.entry.unknown,
            });
        }
        let mut number_tokens = numbers::process(&self.number_rules, &tokens)?;
        let number_backend = number_tokens
            .as_ref()
            .map(|_| "jpreprocess-njd-0.17.0; Talk static numeric rule comparison");
        if let Some(processed) = &mut number_tokens {
            for token in processed {
                token.pronunciation = self.clean_pronunciation(&token.pronunciation);
                self.validate_pronunciation(&token.surface, &token.pronunciation)?;
                kana.push_str(&token.pronunciation);
            }
        } else {
            for token in &tokens {
                self.validate_pronunciation(&token.surface, &token.pronunciation)?;
                kana.push_str(&token.pronunciation);
            }
        }
        ensure!(
            !kana.is_empty(),
            "dictionary result contains no pronounced text"
        );
        Ok(DictionaryReading {
            kana,
            normalized_text,
            number_tokens,
            number_backend,
            tokens,
            dictionary_path: self.path.clone(),
            dictionary_sha256: self.sha256.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compound_columns_must_describe_the_same_words() {
        let mut fields = [
            "名詞",
            "一般",
            "*",
            "*",
            "*",
            "*",
            "中:一日",
            "ナカ:イチニチ",
            "ナカ:イチニチ",
            "1/2:4/4",
            "*",
        ];
        assert_eq!(compound_pronunciation(&fields).unwrap(), "ナカイチニチ");
        fields[9] = "1/2";
        assert!(compound_pronunciation(&fields).is_err());
        fields[9] = "1/2:";
        assert!(compound_pronunciation(&fields).is_err());
    }

    #[test]
    fn malformed_configuration_fails_without_slicing_panics() {
        assert!(config(&[0; 7], &mut 0).is_err());
        assert!(config(&[255; 8], &mut 0).is_err());
        let mut bytes = 1u64.to_le_bytes().to_vec();
        bytes.extend(100u32.to_le_bytes());
        assert!(config(&bytes, &mut 0).is_err());
    }
    #[test]
    #[ignore = "requires local Talk Japanese dictionary"]
    fn local_dictionary_reads_kanji_and_particle_pronunciation() {
        let dictionary = JapaneseDictionary::open(JapaneseDictionary::default_path()).unwrap();
        for (text, expected) in [
            ("漢字", "カンジ"),
            ("私は学生です", "ワタシワガクセーデス"),
            ("東京へ行く", "トーキョーエイク"),
            ("こんにちは", "コンニチワ"),
        ] {
            assert_eq!(dictionary.analyze(text).unwrap().kana, expected, "{text}");
        }
        assert!(dictionary.analyze("🦄").is_err());
    }

    #[test]
    #[ignore = "requires local Talk Japanese dictionary"]
    fn local_dictionary_normalizes_and_reads_number_contexts() {
        let dictionary = JapaneseDictionary::open(JapaneseDictionary::default_path()).unwrap();
        for (text, expected) in [
            ("123", "ヒャクニジューサン"),
            ("１２３", "ヒャクニジューサン"),
            ("0123", "ゼロイチニーサン"),
            ("番号123", "バンゴーイチニーサン"),
            ("1,234", "センニヒャクサンジューヨン"),
            ("300", "サンビャク"),
            ("600", "ロッピャク"),
            ("8000", "ハッセン"),
            ("3人", "サンニン"),
            ("1人", "ヒトリ"),
            ("2人", "フタリ"),
            ("1本", "イッポン"),
            ("3本", "サンボン"),
            ("6本", "ロッポン"),
            ("8本", "ハッポン"),
            ("20日", "ハツカ"),
            ("14日", "ジューヨッカ"),
            ("24日", "ニジューヨッカ"),
            ("1月1日", "イチガツツイタチ"),
            ("1日", "イチニチ"),
            ("0.1", "レーテンイチ"),
            ("3.14", "サンテンイチヨン"),
            ("12.50", "ジューニーテンゴーゼロ"),
            ("価格は100円です", "カカクワヒャクエンデス"),
        ] {
            let reading = dictionary
                .analyze(text)
                .with_context(|| format!("analyze {text}"))
                .unwrap();
            assert_eq!(
                reading.kana, expected,
                "{text}: {:?}",
                reading.number_tokens
            );
            assert!(reading.number_tokens.is_some(), "{text}");
        }
        assert!(dictionary.analyze("123🦄").is_err());
        assert_eq!(
            dictionary.analyze("ＣＣＤー０５００").unwrap().kana,
            "シーシーディーゼロゴーゼロゼロ"
        );
    }
}
