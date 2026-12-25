//! Observed Song v1 container, independent of the adjacent Python project.

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result, bail, ensure};

pub(super) struct Package {
    pub sha256: String,
    pub config: BTreeMap<String, String>,
    pub questions: String,
    pub networks: BTreeMap<String, Vec<u8>>,
    pub vocoder: BTreeMap<String, String>,
    pub context_questions: Option<(String, String)>,
    pub hmms: Vec<Vec<u8>>,
}

pub(super) struct TalkDurationPackage {
    pub sha256: String,
    pub config: BTreeMap<String, String>,
    pub questions: String,
    pub model: Vec<u8>,
    pub pitch_networks: BTreeMap<String, Vec<u8>>,
}

pub(super) struct AccentPackage {
    pub sha256: String,
    pub questions: String,
    pub model: Vec<u8>,
}

impl AccentPackage {
    pub fn open(path: &Path) -> Result<Self> {
        ensure!(
            fs::metadata(path)?.len() <= 64 * 1024 * 1024,
            "accent package exceeds 64 MiB"
        );
        let raw =
            fs::read(path).with_context(|| format!("read Talk accent model {}", path.display()))?;
        let sha256 = super::sha256_hex(&raw);
        let mut outer = Reader {
            bytes: &raw,
            pos: 0,
        };
        ensure!(
            outer.integer(4)? == 1 && outer.integer(4)? == 0 && outer.integer(1)? == 2,
            "expected v1 Japanese Talk naa.bin"
        );
        let mut decoded = Vec::new();
        while outer.pos < raw.len() {
            let length = outer.integer(4)?;
            ensure!(length > 0, "empty accent block");
            decode_block(outer.take(length)?, &mut decoded);
        }
        let mut reader = Reader {
            bytes: &decoded,
            pos: 0,
        };
        ensure!(
            reader.config()?.is_empty(),
            "unsupported accent configuration"
        );
        let questions = std::str::from_utf8(reader.blob()?)?.to_owned();
        reader.config()?;
        ensure!(reader.integer(1)? == 1, "expected one accent network");
        let model = reader.blob()?.to_vec();
        ensure!(
            model.get(4..8) == Some(b"ORTM") && reader.pos == decoded.len(),
            "unsupported accent network layout"
        );
        Ok(Self {
            sha256,
            questions,
            model,
        })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, size: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(size)
            .context("container length overflow")?;
        let bytes = self
            .bytes
            .get(self.pos..end)
            .context("truncated Song container")?;
        self.pos = end;
        Ok(bytes)
    }

    fn integer(&mut self, size: usize) -> Result<usize> {
        let mut value = [0u8; 8];
        value[..size].copy_from_slice(self.take(size)?);
        usize::try_from(u64::from_le_bytes(value)).context("container length exceeds usize")
    }

    fn text(&mut self) -> Result<String> {
        let size = self.integer(4)?;
        ensure!(size <= 1 << 20, "unreasonable configuration string length");
        Ok(std::str::from_utf8(self.take(size)?)?.to_owned())
    }

    fn config(&mut self) -> Result<BTreeMap<String, String>> {
        let count = self.integer(8)?;
        ensure!(count <= 1024, "unreasonable configuration pair count");
        let mut result = BTreeMap::new();
        for _ in 0..count {
            let key = self.text()?;
            let value = self.text()?;
            ensure!(
                result.insert(key, value).is_none(),
                "duplicate configuration key"
            );
        }
        Ok(result)
    }

    fn blob(&mut self) -> Result<&'a [u8]> {
        let size = self.integer(8)?;
        self.take(size)
    }

    fn network(&mut self) -> Result<Option<Vec<u8>>> {
        self.config()?;
        match self.integer(1)? {
            0 => Ok(None),
            1 => {
                let bytes = self.blob()?;
                ensure!(bytes.get(4..8) == Some(b"ORTM"), "model is not ORT format");
                Ok(Some(bytes.to_vec()))
            }
            count => bail!("multiple networks per role are unsupported ({count})"),
        }
    }
}

/// The inverse byte permutation, applied independently to each framed block.
pub(super) fn decode_block(block: &[u8], out: &mut Vec<u8>) {
    for i in 0..block.len() {
        let source = if i % 2 == 0 {
            i / 2
        } else {
            block.len() - 1 - i / 2
        };
        let rotation = [0, 1, 7][i % 3];
        out.push(!block[source].rotate_right(rotation).rotate_right(4));
    }
}

impl Package {
    fn check_header(outer: &mut Reader<'_>) -> Result<&'static str> {
        ensure!(
            outer.integer(4)? == 1,
            "only version-1 Song packages are supported"
        );
        ensure!(outer.integer(4)? == 0, "unsupported Song header flags");
        match outer.integer(1)? {
            0 => Ok("SINGER"),
            5 => Ok("SINGER2"),
            other => bail!("unsupported Song label selector {other}"),
        }
    }

    fn languages(config: &BTreeMap<String, String>) -> Result<Vec<&str>> {
        let Some(value) = config.get("LANGUAGE") else {
            return Ok(Vec::new());
        };
        let languages: Vec<_> = value.split(',').map(str::trim).collect();
        ensure!(
            languages.iter().filter(|&&l| l == "ja_JP").count() == 1,
            "expected one Japanese language branch"
        );
        Ok(languages)
    }

    fn check_runtime(config: &BTreeMap<String, String>) -> Result<Vec<&str>> {
        ensure!(
            config.get("RUNTIME_TYPE").map(String::as_str) == Some("onnxruntime"),
            "this runtime requires an ORT Song voice"
        );
        Self::languages(config)
    }

    // The first block of an ORT voice contains its primary
    // configuration. Leave the much larger network blocks on disk until use.
    pub fn inspect(path: &Path) -> Result<BTreeMap<String, String>> {
        let config = Self::read_config(path)?;
        Self::check_runtime(&config)?;
        Ok(config)
    }

    pub(super) fn read_config(path: &Path) -> Result<BTreeMap<String, String>> {
        use std::io::Read;
        let mut file = fs::File::open(path)?;
        let size = file.metadata()?.len();
        ensure!(size <= 512 * 1024 * 1024, "voice exceeds 512 MiB");
        let mut header = [0; 13];
        file.read_exact(&mut header)?;
        let mut reader = Reader {
            bytes: &header,
            pos: 0,
        };
        let label = Self::check_header(&mut reader)?;
        let n = reader.integer(4)?;
        ensure!(
            (1..=1024 * 1024).contains(&n) && (n + 13) as u64 <= size,
            "invalid voice configuration block"
        );
        let mut raw = vec![0; n];
        file.read_exact(&mut raw)?;
        let mut decoded = Vec::with_capacity(n);
        decode_block(&raw, &mut decoded);
        let config = Reader {
            bytes: &decoded,
            pos: 0,
        }
        .config()?;
        super::expect(&config, "LABEL_TYPE", label)?;
        ensure!(size > (n + 13) as u64, "missing voice network blocks");
        Ok(config)
    }

    pub fn open(path: &Path) -> Result<Self> {
        ensure!(
            fs::metadata(path)?.len() <= 512 * 1024 * 1024,
            "voice exceeds 512 MiB"
        );
        let raw = fs::read(path).with_context(|| format!("read voice {}", path.display()))?;
        let sha256 = super::sha256_hex(&raw);
        let mut outer = Reader {
            bytes: &raw,
            pos: 0,
        };
        let label = Self::check_header(&mut outer)?;
        let mut decoded = Vec::with_capacity(raw.len());
        while outer.pos < raw.len() {
            let size = outer.integer(4)?;
            ensure!(size > 0, "empty encoded block");
            decode_block(outer.take(size)?, &mut decoded);
        }
        let mut reader = Reader {
            bytes: &decoded,
            pos: 0,
        };
        let config = reader.config()?;
        super::expect(&config, "LABEL_TYPE", label)?;
        let languages = Self::check_runtime(&config)?;
        let questions = std::str::from_utf8(reader.blob()?)?.to_owned();
        let mut networks = BTreeMap::new();
        let mut unique = None;
        for &language in &languages {
            let schema = reader.blob()?;
            let model = reader.network()?.context("missing unique CTXNN")?;
            if language == "ja_JP" {
                unique = Some(std::str::from_utf8(schema)?.to_owned());
                networks.insert("UNIQUE_CTXNN".into(), model);
            }
        }
        let context_questions = if let Some(unique) = unique {
            let common = std::str::from_utf8(reader.blob()?)?.to_owned();
            networks.insert(
                "COMMON_CTXNN".into(),
                reader.network()?.context("missing common CTXNN")?,
            );
            Some((unique, common))
        } else {
            None
        };
        for role in ["FFNN", "CNN1", "CNN2", "DURNN"] {
            if let Some(bytes) = reader.network()? {
                networks.insert(role.to_owned(), bytes);
            }
        }
        let mut hmms = Vec::new();
        // A monolingual voice has one default set, regardless of its locale.
        for index in 0..languages.len().max(1) {
            let selected = languages.is_empty() || languages[index] == "ja_JP";
            let count = reader.integer(1)?;
            for _ in 0..count {
                let bytes = reader.blob()?;
                if selected {
                    hmms.push(bytes.to_vec());
                }
            }
        }
        ensure!(!hmms.is_empty(), "missing duration HMMs");
        // Older Song profiles can end after the HMM set and use the MLSA
        // excitation path. Neural vocoder configuration/model sets are optional.
        let vocoder = if reader.pos < decoded.len() {
            let vocoder = reader.config()?;
            if vocoder.get("RUNTIME_TYPE").map(String::as_str) == Some("onnxruntime") {
                let bytes = reader
                    .network()?
                    .context("voice has no neural excitation prenet")?;
                networks.insert("vocoder".to_owned(), bytes);
            } else {
                ensure!(
                    vocoder
                        .get("NEURAL_VOCODER_TYPE")
                        .is_none_or(|value| value == "0"),
                    "external neural vocoders are unsupported"
                );
            }
            vocoder
        } else {
            BTreeMap::new()
        };
        ensure!(
            reader.pos == decoded.len(),
            "unparsed bytes at end of voice"
        );
        Ok(Self {
            sha256,
            config,
            questions,
            networks,
            vocoder,
            context_questions,
            hmms,
        })
    }
}

impl TalkDurationPackage {
    /// The reference Talk v1 uses the same counted configs and block codec,
    /// with label type2 and a zero HMM count after its four NN roles.
    /// Other acoustic networks are skipped without retaining their weights.
    pub fn open(path: &Path, retain_pitch: bool) -> Result<Self> {
        ensure!(
            fs::metadata(path)?.len() <= 512 * 1024 * 1024,
            "Talk voice exceeds 512 MiB"
        );
        let raw = fs::read(path).with_context(|| format!("read Talk voice {}", path.display()))?;
        let sha256 = super::sha256_hex(&raw);
        let mut outer = Reader {
            bytes: &raw,
            pos: 0,
        };
        ensure!(
            outer.integer(4)? == 1 && outer.integer(4)? == 0 && outer.integer(1)? == 2,
            "Talk duration requires a v1 TALKER_ja_JP package"
        );
        let mut decoded = Vec::with_capacity(raw.len());
        while outer.pos < raw.len() {
            let n = outer.integer(4)?;
            ensure!(n > 0, "empty Talk encoded block");
            decode_block(outer.take(n)?, &mut decoded);
        }
        drop(raw);
        let mut reader = Reader {
            bytes: &decoded,
            pos: 0,
        };
        let config = reader.config()?;
        ensure!(
            config.get("LABEL_TYPE").map(String::as_str) == Some("TALKER_ja_JP")
                && config.get("RUNTIME_TYPE").map(String::as_str) == Some("onnxruntime"),
            "unsupported Talk duration profile"
        );
        let questions = std::str::from_utf8(reader.blob()?)?.to_owned();
        // Same explicit role order as Song v1. Keep DURNN and optional FFNN/CNN1.
        let mut model = None;
        let mut pitch_networks = BTreeMap::new();
        for role in ["FFNN", "CNN1", "CNN2", "DURNN"] {
            reader.config()?;
            ensure!(
                reader.integer(1)? == 1,
                "expected one Talk network for {role}"
            );
            let blob = reader.blob()?;
            ensure!(
                blob.get(4..8) == Some(b"ORTM"),
                "Talk network is not ORT format"
            );
            if role == "DURNN" {
                model = Some(blob.to_vec());
            } else if retain_pitch && matches!(role, "FFNN" | "CNN1") {
                pitch_networks.insert(role.to_owned(), blob.to_vec());
            }
        }
        ensure!(reader.integer(1)? == 0, "Talk HMM timing is unsupported");
        reader.config()?; // vocoder configuration
        reader.network()?; // small excitation network; not used for duration
        ensure!(reader.pos == decoded.len(), "unparsed Talk voice data");
        Ok(Self {
            sha256,
            config,
            questions,
            model: model.context("Talk package has no DURNN")?,
            pitch_networks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_selector_does_not_imply_a_language_list() {
        for (selector, label) in [(0, "SINGER"), (5, "SINGER2")] {
            let bytes = [1, 0, 0, 0, 0, 0, 0, 0, selector];
            let mut reader = Reader {
                bytes: &bytes,
                pos: 0,
            };
            assert_eq!(Package::check_header(&mut reader).unwrap(), label);
        }
        let mut config = BTreeMap::new();
        assert!(Package::languages(&config).unwrap().is_empty());
        config.insert("LANGUAGE".into(), "en_US,ja_JP,zh_CN".into());
        assert_eq!(
            Package::languages(&config).unwrap(),
            ["en_US", "ja_JP", "zh_CN"]
        );
        for invalid in ["en_US,zh_CN", "ja_JP,ja_JP"] {
            config.insert("LANGUAGE".into(), invalid.into());
            assert!(Package::languages(&config).is_err());
        }
    }

    #[test]
    fn block_permutation_matches_known_python_decoder_vector() {
        // Independently derived from the documented front/back ordering.
        let mut decoded = Vec::new();
        decode_block(&[0x00, 0x11, 0x22, 0x33, 0x44], &mut decoded);
        assert_eq!(decoded, [0xff, 0xdd, 0xdd, 0xcc, 0xee]);
    }

    #[test]
    fn truncated_and_overflowing_blob_lengths_fail() {
        let mut reader = Reader {
            bytes: &[0xff; 8],
            pos: 0,
        };
        assert!(reader.blob().is_err());
        let mut reader = Reader {
            bytes: &[0; 7],
            pos: 0,
        };
        assert!(reader.integer(8).is_err());
    }

    #[test]
    #[ignore = "requires at least one converted voice and ONNX Runtime"]
    fn repacked_legacy_inventory_loads_and_runs() -> Result<()> {
        use super::super::network::Network;
        let root = std::env::var_os("VOISONA_CONVERTED_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("models/converted"));
        let recipes: serde_json::Value =
            serde_json::from_str(include_str!("../../scripts/legacy/recipes.json"))?;
        let mut tested = 0;
        for row in recipes.as_array().context("missing inventory")? {
            let relative = Path::new(
                row["voice"]["path"]
                    .as_str()
                    .context("missing package path")?,
            )
            .strip_prefix("models")?;
            let path = root.join(relative);
            if !path.is_file() {
                continue;
            }
            tested += 1;
            let package =
                Package::open(&path).with_context(|| format!("read {}", path.display()))?;
            ensure!(!package.hmms.is_empty(), "missing HMM");
            ensure!(!package.networks.contains_key("DURNN"), "unexpected DURNN");
            for (role, blob) in &package.networks {
                let mut model =
                    Network::new(blob, 2).with_context(|| format!("{} {role}", path.display()))?;
                if role != "vocoder" {
                    for (key, actual) in [
                        ("INPUT", &model.input_shapes[0]),
                        ("OUTPUT", &model.output_shape),
                    ] {
                        let frames: usize =
                            package.config[&format!("{role}_SEGMENT_LENGTH")].parse()?;
                        let channels: usize =
                            package.config[&format!("{role}_NUM_{key}_DIMENSIONS")].parse()?;
                        ensure!(
                            *actual == [1, frames, channels],
                            "network configuration mismatch"
                        );
                    }
                }
                let input = model
                    .input_shapes
                    .iter()
                    .map(|s| vec![0.0; s.iter().product()])
                    .collect();
                let actual = model.run(input)?;
                ensure!(
                    actual.len() == model.output_shape.iter().product::<usize>(),
                    "output shape mismatch"
                );
            }
            eprintln!("loaded and ran {}", path.display());
        }
        ensure!(tested > 0, "no converted packages in {}", root.display());
        Ok(())
    }
}
