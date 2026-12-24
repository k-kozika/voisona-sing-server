//! Local Sing inventory and VOICEVOX identifiers.
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use voisona_sing_server::synthesis::Synthesizer;

#[derive(Serialize)]
pub struct Speaker {
    pub speaker_uuid: String,
    pub name: String,
    pub version: String,
    pub styles: Vec<Style>,
}

#[derive(Serialize)]
pub struct Style {
    pub id: u32,
    pub name: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

fn identity(key: &str) -> (String, u32) {
    let hash = Sha256::digest(format!("voisona-sing-server/{key}"));
    let uuid = uuid::Uuid::new_v8(hash[..16].try_into().unwrap()).to_string();
    // Preserve the original server's style ID for Chis-A.
    let id = if key == "nitech-jp_ja_JP_f008_svss" {
        0
    } else {
        1 + u32::from_be_bytes(hash[..4].try_into().unwrap()) % i32::MAX as u32
    };
    (uuid, id)
}

fn names(catalog: &Value) -> BTreeMap<String, String> {
    let mut result = BTreeMap::new();
    for key in ["licenses", "trial_licenses"] {
        for record in catalog[key].as_array().into_iter().flatten() {
            let voices = &record["voices"];
            let entries = voices
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_else(|| std::slice::from_ref(voices));
            for voice in entries {
                let Some(id) = voice["name"].as_str() else {
                    continue;
                };
                let speaker = &voice["speaker"];
                let local = speaker["speakerinformations"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|item| item["language"]["name"] == "ja_JP")
                    .and_then(|item| item["name"].as_str());
                if let Some(name) = local.or_else(|| speaker["name"].as_str()) {
                    result
                        .entry(id.to_string())
                        .or_insert_with(|| name.to_string());
                }
            }
        }
    }
    result
}

fn discover(root: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(root).with_context(|| format!("scan {}", root.display()))? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            discover(&path, files)?;
        } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "tsnvoice") {
            let stem = path.file_stem().unwrap().to_string_lossy();
            if stem.ends_with("_tts") {
                continue;
            }
            if stem.ends_with("_svss") && !stem.contains("_ja_JP_") {
                eprintln!("Skipping {}: non-Japanese voice", path.display());
                continue;
            }
            match Synthesizer::check_profile(&path) {
                Ok(()) => files.push(path),
                Err(error) => eprintln!("Skipping {}: {error:#}", path.display()),
            }
        }
    }
    Ok(())
}

fn version_numbers(version: &str) -> Vec<u32> {
    version
        .split('.')
        .map_while(|part| part.parse().ok())
        .collect()
}

pub fn inventory(
    root: &Path,
    mut paths: Vec<PathBuf>,
) -> Result<(Vec<Speaker>, BTreeMap<u32, PathBuf>)> {
    if paths.is_empty() {
        discover(root, &mut paths)?;
    }
    ensure!(
        !paths.is_empty(),
        "no supported Japanese Sing packages in {}",
        root.display()
    );
    let catalog = root.join("catalog.json");
    let mut labels = if catalog.is_file() {
        match fs::read(&catalog)
            .context("read catalog")
            .and_then(|b| Ok(serde_json::from_slice(&b)?))
        {
            Ok(data) => names(&data),
            Err(e) => {
                eprintln!("Ignoring {}: {e}", catalog.display());
                BTreeMap::new()
            }
        }
    } else {
        BTreeMap::new()
    };
    let mut groups = BTreeMap::<String, Vec<(String, PathBuf)>>::new();
    for path in paths {
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid model filename")?;
        let version = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|v| v.to_str())
            .filter(|s| s.starts_with(|c: char| c.is_ascii_digit()))
            .unwrap_or("unknown");
        groups
            .entry(id.to_owned())
            .or_default()
            .push((version.to_owned(), path));
    }
    let mut speakers = Vec::new();
    let mut models = BTreeMap::new();
    for (key, mut versions) in groups {
        versions.sort_by_cached_key(|(v, _)| std::cmp::Reverse((version_numbers(v), v.clone())));
        ensure!(
            !versions.windows(2).any(|pair| pair[0].0 == pair[1].0),
            "duplicate version of {key}"
        );
        let (speaker_uuid, primary) = identity(&key);
        let version = versions[0].0.clone();
        let multiple = versions.len() > 1;
        let mut styles = Vec::new();
        for (index, (v, path)) in versions.into_iter().enumerate() {
            let id = if index == 0 {
                primary
            } else {
                identity(&format!("{key}@{v}")).1
            };
            ensure!(models.insert(id, path).is_none(), "duplicate style ID {id}");
            styles.push(Style {
                id,
                name: if multiple {
                    format!("v{v}")
                } else {
                    "ノーマル".into()
                },
                kind: "talk",
            });
        }
        speakers.push(Speaker {
            speaker_uuid,
            name: labels.remove(&key).unwrap_or(key),
            version,
            styles,
        });
    }
    Ok((speakers, models))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_share_a_speaker_and_latest_keeps_primary_id() {
        let old = PathBuf::from("2.9.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
        let new = PathBuf::from("2.10.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
        let paths = vec![old.clone(), new.clone()];
        let (speakers, models) = inventory(Path::new(""), paths).unwrap();
        assert_eq!(speakers.len(), 1);
        let styles = &speakers[0].styles;
        assert_eq!(styles.len(), 2);
        assert_eq!(styles[0].name, "v2.10.0");
        assert_eq!(styles[0].id, 0);
        assert_eq!(models[&0], new);
        assert_eq!(models[&styles[1].id], old);
        assert_eq!(inventory(Path::new(""), vec![new, old]).unwrap().1, models);
    }

    #[test]
    fn rejects_duplicate_versions() {
        let path = PathBuf::from("2.0.0/voice.tsnvoice");
        assert!(inventory(Path::new(""), vec![path.clone(), path]).is_err());
    }

    #[test]
    fn catalog_prefers_japanese_and_includes_trials() {
        let labels = names(&serde_json::json!({
            "licenses": [{"voices": [{"name":"a","speaker":{"name":"A","speakerinformations":[{"language":{"name":"ja_JP"},"name":"あ"}]}}]}],
            "trial_licenses": [{"voices":{"name":"b","speaker":{"name":"B"}}}]
        }));
        assert_eq!(labels["a"], "あ");
        assert_eq!(labels["b"], "B");
    }
}
