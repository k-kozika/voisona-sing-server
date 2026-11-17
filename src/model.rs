//! API response shapes and selection rules for Song voice files.

use std::collections::HashSet;
use std::fmt;
use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Named {
    pub name: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    pub fn into_vec(self) -> Vec<T> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoiceFile {
    pub name: String,
    pub version: String,
    #[serde(default)]
    pub hash: Option<String>,
    #[serde(default)]
    pub active_after_this_version: Option<String>,
}

impl VoiceFile {
    pub fn voice_id(&self) -> &str {
        Path::new(&self.name)
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or(&self.name)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoiceRecord {
    pub name: String,
    #[serde(default)]
    pub id: Option<i64>,
    #[serde(rename = "type", default)]
    pub kind: Option<Named>,
    #[serde(default)]
    pub speaker: Option<Named>,
    #[serde(default)]
    pub language: Option<Named>,
    #[serde(default)]
    pub voicefiles: Vec<VoiceFile>,
}

impl VoiceRecord {
    pub fn kind_name(&self) -> Option<&str> {
        self.kind.as_ref().map(|value| value.name.as_str())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LicenseRecord {
    #[serde(default)]
    pub is_valid: Option<bool>,
    #[serde(default)]
    pub purchase_link: Option<String>,
    #[serde(default)]
    pub voices: Option<OneOrMany<VoiceRecord>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StatusResponse {
    #[serde(default)]
    pub licenses: Vec<LicenseRecord>,
    #[serde(default)]
    pub trial_licenses: Vec<LicenseRecord>,
    #[serde(default)]
    pub purchase_flow: serde_json::Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicenseKind {
    License,
    Trial,
}

impl fmt::Display for LicenseKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::License => formatter.write_str("license"),
            Self::Trial => formatter.write_str("trial"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Selection {
    pub kind: LicenseKind,
    pub voice: VoiceRecord,
    pub file: VoiceFile,
}

impl Selection {
    pub fn voice_id(&self) -> &str {
        self.file.voice_id()
    }

    pub fn label(&self) -> String {
        format!(
            "{} {} ({})",
            self.voice.name,
            self.file.version,
            self.voice
                .speaker
                .as_ref()
                .map(|speaker| speaker.name.as_str())
                .unwrap_or("-")
        )
    }
}

/// Return every `TSSinger` voice file, licenses first, then trials.
///
/// Duplicate `(voice name, version)` pairs are collapsed in favour of the
/// license entry. A trial record never replaces a paid license.
pub fn select_song(
    status: &StatusResponse,
    include_trials: bool,
    latest_only: bool,
) -> Vec<Selection> {
    let mut result = Vec::new();
    let mut seen = HashSet::new();

    for (records, kind) in [
        (&status.licenses, LicenseKind::License),
        (&status.trial_licenses, LicenseKind::Trial),
    ] {
        if kind == LicenseKind::Trial && !include_trials {
            continue;
        }
        for record in records {
            if record.is_valid == Some(false) {
                continue;
            }
            let Some(voices) = &record.voices else {
                continue;
            };
            for voice in voices.clone().into_vec() {
                if voice.kind_name() != Some("TSSinger") {
                    continue;
                }
                let files: Vec<VoiceFile> = if latest_only {
                    voice.voicefiles.last().cloned().into_iter().collect()
                } else {
                    voice.voicefiles.clone()
                };
                for file in files {
                    if file.name.is_empty() || file.version.is_empty() {
                        continue;
                    }
                    if seen.insert((voice.name.clone(), file.version.clone())) {
                        result.push(Selection {
                            kind,
                            voice: voice.clone(),
                            file,
                        });
                    }
                }
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(name: &str, kind: &str, versions: &[&str]) -> VoiceRecord {
        VoiceRecord {
            name: name.to_string(),
            id: Some(1),
            kind: Some(Named {
                name: kind.to_string(),
            }),
            speaker: Some(Named {
                name: "Speaker".to_string(),
            }),
            language: Some(Named {
                name: "ja_JP".to_string(),
            }),
            voicefiles: versions
                .iter()
                .map(|version| VoiceFile {
                    name: format!("{name}.tsnvoice"),
                    version: (*version).to_string(),
                    hash: None,
                    active_after_this_version: None,
                })
                .collect(),
        }
    }

    fn record(kind: &str, versions: &[&str]) -> LicenseRecord {
        LicenseRecord {
            is_valid: Some(true),
            purchase_link: None,
            voices: Some(OneOrMany::One(voice(
                "song_ja_JP_f001_svss",
                kind,
                versions,
            ))),
        }
    }

    #[test]
    fn selects_only_song_and_prefers_license_records() {
        let status = StatusResponse {
            licenses: vec![record("TSSinger", &["2.0.0", "2.0.1"])],
            trial_licenses: vec![
                record("TSSinger", &["2.0.1", "2.1.0"]),
                record("TSTalker", &["1.0.0"]),
            ],
            purchase_flow: serde_json::Value::Null,
        };

        let all = select_song(&status, true, false);
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].kind, LicenseKind::License);
        assert_eq!(all[0].file.version, "2.0.0");
        assert_eq!(all[1].file.version, "2.0.1");
        assert_eq!(all[2].file.version, "2.1.0");

        let latest = select_song(&status, true, true);
        assert_eq!(latest.len(), 2);
        assert_eq!(latest[0].file.version, "2.0.1");
        assert_eq!(latest[1].file.version, "2.1.0");
    }

    #[test]
    fn can_exclude_trials() {
        let status = StatusResponse {
            licenses: vec![record("TSSinger", &["2.0.0"])],
            trial_licenses: vec![record("TSSinger", &["1.0.0"])],
            purchase_flow: serde_json::Value::Null,
        };
        let selected = select_song(&status, false, false);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].kind, LicenseKind::License);
    }
}
