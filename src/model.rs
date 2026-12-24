use std::{
    cmp::Reverse,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};

use crate::synthesis::TalkDurationModel;

fn collect_talk(root: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(root).with_context(|| format!("scan {}", root.display()))? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            collect_talk(&path, paths)?;
        } else if kind.is_file()
            && entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.contains("_ja_JP_") && name.ends_with("_tts.tsnvoice"))
        {
            paths.push(path);
        }
    }
    Ok(())
}

fn version(path: &Path) -> Vec<u32> {
    path.parent()
        .and_then(Path::file_name)
        .and_then(|v| v.to_str())
        .unwrap_or_default()
        .split('.')
        .map_while(|part| part.parse().ok())
        .collect()
}

fn select_talk<T>(
    roots: &[&Path],
    explicit: Option<&Path>,
    load: impl Fn(&Path) -> Result<T>,
) -> Result<T> {
    if let Some(path) = explicit {
        return load(path).with_context(|| format!("loading Talk {}", path.display()));
    }
    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let mut paths = Vec::new();
        collect_talk(root, &mut paths)?;
        paths.sort_by_cached_key(|path| (Reverse(version(path)), path.clone()));
        for path in paths {
            match load(&path) {
                Ok(model) => {
                    eprintln!("Using Talk {}", path.display());
                    return Ok(model);
                }
                Err(error) => eprintln!("Skipping Talk {}: {error:#}", path.display()),
            }
        }
    }
    bail!("No compatible Japanese Talk package found. Download Talk voices or specify --talk-model")
}

/// Use local models first, then check the installed Talk voices.
pub fn load_talk(
    models: &Path,
    explicit: Option<&Path>,
    threads: usize,
) -> Result<TalkDurationModel> {
    let installed =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../Techno-Speech/VoiSona Talk/voices/Talker");
    select_talk(&[models, &installed], explicit, |path| {
        TalkDurationModel::load_with_pitch(path, threads)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_loadable_japanese_talk_wins() -> Result<()> {
        let root = std::env::temp_dir().join(format!("sing-talk-test-{}", std::process::id()));
        for (id, ver) in [
            ("a_ja_JP_x_tts", "2.9"),
            ("a_ja_JP_x_tts", "2.10"),
            ("b_ja_JP_y_tts", "3.0"),
            ("a_en_US_x_tts", "4.0"),
            ("c_ja_JP_z_svss", "5.0"),
        ] {
            let dir = root.join(id).join(ver);
            fs::create_dir_all(&dir)?;
            fs::write(dir.join(format!("{id}.tsnvoice")), [])?;
        }
        let result = select_talk(&[&root], None, |path| {
            if version(path) == [3, 0] {
                bail!("unsupported");
            }
            Ok(version(path))
        });
        fs::remove_dir_all(root)?;
        assert_eq!(result?, [2, 10]);
        Ok(())
    }

    #[test]
    fn explicit_path_bypasses_discovery() -> Result<()> {
        let file = Path::new("custom.tsnvoice");
        assert_eq!(select_talk(&[], Some(file), |p| Ok(p.to_owned()))?, file);
        assert!(select_talk(&[], None, |_| Ok(())).is_err());
        Ok(())
    }
}
