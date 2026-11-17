//! Streaming, hash-checked downloads into the installed voice layout.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use md5::{Digest, Md5};
use sha2::Sha256;

use crate::api::VoiSonaClient;
use crate::model::Selection;

#[derive(Debug, Clone)]
pub struct DownloadOutcome {
    pub path: PathBuf,
    pub size: u64,
    pub digest: Option<String>,
    pub skipped: bool,
    pub dry_run: bool,
    pub url: Option<String>,
}

enum Hasher {
    Md5(Md5),
    Sha256(Sha256),
}

impl Hasher {
    fn for_hash(hash: &str) -> Result<Self> {
        match hash.len() {
            32 => Ok(Self::Md5(Md5::new())),
            64 => Ok(Self::Sha256(Sha256::new())),
            _ => bail!("unsupported catalog hash length: {}", hash.len()),
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        match self {
            Self::Md5(hasher) => hasher.update(bytes),
            Self::Sha256(hasher) => hasher.update(bytes),
        }
    }

    fn finish_hex(self) -> String {
        match self {
            Self::Md5(hasher) => format!("{:x}", hasher.finalize()),
            Self::Sha256(hasher) => format!("{:x}", hasher.finalize()),
        }
    }
}

fn safe_component(value: &str) -> String {
    value.replace(['/', '\\'], "_")
}

fn destination_for(output: &Path, selection: &Selection) -> PathBuf {
    let filename = Path::new(&selection.file.name)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(&selection.file.name);
    output
        .join(safe_component(selection.voice_id()))
        .join(safe_component(&selection.file.version))
        .join(filename)
}

fn hash_file(path: &Path, expected: &str) -> Result<String> {
    let mut hasher = Hasher::for_hash(expected)?;
    let mut file =
        File::open(path).with_context(|| format!("could not open {}", path.display()))?;
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("could not read {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finish_hex())
}

pub fn download_selection(
    client: &mut VoiSonaClient,
    selection: &Selection,
    output: &Path,
    verify: bool,
    overwrite: bool,
    dry_run: bool,
) -> Result<DownloadOutcome> {
    let destination = destination_for(output, selection);
    let expected_hash = selection
        .file
        .hash
        .as_deref()
        .filter(|value| !value.is_empty());

    if destination.exists() && !overwrite {
        if !verify {
            return Ok(DownloadOutcome {
                size: destination.metadata()?.len(),
                path: destination,
                digest: None,
                skipped: true,
                dry_run: false,
                url: None,
            });
        }
        if let Some(expected) = expected_hash {
            let actual = hash_file(&destination, expected)?;
            if actual.eq_ignore_ascii_case(expected) {
                return Ok(DownloadOutcome {
                    size: destination.metadata()?.len(),
                    path: destination,
                    digest: Some(actual),
                    skipped: true,
                    dry_run: false,
                    url: None,
                });
            }
            bail!(
                "{} exists but its hash does not match the catalog; pass --overwrite to replace it",
                destination.display()
            );
        }
        return Ok(DownloadOutcome {
            size: destination.metadata()?.len(),
            path: destination,
            digest: None,
            skipped: true,
            dry_run: false,
            url: None,
        });
    }

    let url = client.download_url(&selection.file.name, &selection.file.version)?;
    if dry_run {
        return Ok(DownloadOutcome {
            path: destination,
            size: 0,
            digest: None,
            skipped: false,
            dry_run: true,
            url: Some(url),
        });
    }

    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
    }
    let partial = destination.with_file_name(format!(
        "{}.part",
        destination
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("download")
    ));
    if partial.exists() {
        fs::remove_file(&partial)
            .with_context(|| format!("could not remove stale {}", partial.display()))?;
    }

    let result = (|| -> Result<DownloadOutcome> {
        let mut response = client.get_stream(&url)?;
        let expected_size = response.content_length();
        let mut hasher = if verify {
            expected_hash.map(Hasher::for_hash).transpose()?
        } else {
            None
        };
        let mut file = File::create(&partial)
            .with_context(|| format!("could not create {}", partial.display()))?;
        let mut buffer = [0u8; 1024 * 1024];
        let mut written = 0u64;
        loop {
            let read = response
                .read(&mut buffer)
                .with_context(|| format!("transfer failed for {}", selection.file.name))?;
            if read == 0 {
                break;
            }
            file.write_all(&buffer[..read])
                .with_context(|| format!("could not write {}", partial.display()))?;
            if let Some(hasher) = &mut hasher {
                hasher.update(&buffer[..read]);
            }
            written += read as u64;
        }
        file.flush()?;
        drop(file);

        if let Some(expected) = expected_size
            && written != expected
        {
            bail!(
                "truncated download for {}: wrote {} of {} bytes",
                selection.file.name,
                written,
                expected
            );
        }

        let digest = if let Some(hasher) = hasher {
            let actual = hasher.finish_hex();
            if let Some(expected) = expected_hash
                && !actual.eq_ignore_ascii_case(expected)
            {
                bail!(
                    "hash mismatch for {}: expected {}, got {}",
                    selection.file.name,
                    expected,
                    actual
                );
            }
            Some(actual)
        } else {
            None
        };

        fs::rename(&partial, &destination)
            .with_context(|| format!("could not move {}", destination.display()))?;
        Ok(DownloadOutcome {
            path: destination,
            size: written,
            digest,
            skipped: false,
            dry_run: false,
            url: Some(url),
        })
    })();

    if result.is_err() && partial.exists() {
        let _ = fs::remove_file(&partial);
    }
    result
}
