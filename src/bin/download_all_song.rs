//! Download every TSSinger license file plus all TSSinger trial files.
//!
//! The default is intentionally the full set: two Chis-A licenses (all
//! published versions) and the 41 Song trials on the reference account.
//! Use `--no-trials`, `--latest-only`, `--voice`, or `--limit` to narrow it.

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use clap::Parser;
use voisona_sing_server::api::{Credentials, VoiSonaClient};
use voisona_sing_server::download::download_selection;
use voisona_sing_server::model::{LicenseKind, Selection, select_song};

#[derive(Debug, Parser)]
#[command(
    name = "download_all_song",
    about = "Download all VoiSona TSSinger licenses and trials",
    long_about = "Logs into the VoiSona account in Talker/config.json, reads \
                  licenses/status, selects TSSinger records, and downloads every \
                  voice file into <output>/<voice>/<version>/<file>."
)]
struct Args {
    /// Config path (default: $VOISONA_CONFIG or ./Techno-Speech/VoiSona Talk/Talker/config.json)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Output directory
    #[arg(short, long, default_value = "song-downloads")]
    output: PathBuf,

    /// Do not include trial_licenses
    #[arg(long)]
    no_trials: bool,

    /// Download only the last catalog version of each voice
    #[arg(long)]
    latest_only: bool,

    /// Replace an existing file even when its hash is wrong
    #[arg(long)]
    overwrite: bool,

    /// Skip catalog hash verification
    #[arg(long)]
    no_verify: bool,

    /// Resolve and print URLs without downloading
    #[arg(long)]
    dry_run: bool,

    /// Only voices whose name or speaker contains this text
    #[arg(long)]
    voice: Option<String>,

    /// Stop after this many selected files
    #[arg(long)]
    limit: Option<usize>,

    /// Suppress the per-file start line
    #[arg(short, long)]
    quiet: bool,
}

fn format_bytes(size: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut value = size as f64;
    for unit in UNITS {
        if value < 1024.0 || unit == "GiB" {
            return if unit == "B" {
                format!("{} B", value as u64)
            } else {
                format!("{value:.1} {unit}")
            };
        }
        value /= 1024.0;
    }
    format!("{size} B")
}

fn matches_voice(selection: &Selection, needle: &str) -> bool {
    let needle = needle.to_ascii_lowercase();
    selection.voice.name.to_ascii_lowercase().contains(&needle)
        || selection
            .voice
            .speaker
            .as_ref()
            .is_some_and(|speaker| speaker.name.to_ascii_lowercase().contains(&needle))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let args = Args::parse();
    let credentials = Credentials::from_config(args.config.clone())
        .context("could not load VoiSona credentials")?;
    println!("config: {}", credentials.config_path.display());

    let mut client = VoiSonaClient::new(credentials)?;
    client.login().context("login failed")?;
    let status = client.license_status().context("licenses/status failed")?;

    let mut selections = select_song(&status, !args.no_trials, args.latest_only);
    if let Some(voice) = &args.voice {
        selections.retain(|selection| matches_voice(selection, voice));
    }
    if let Some(limit) = args.limit {
        selections.truncate(limit);
    }
    if selections.is_empty() {
        bail!("no matching TSSinger files");
    }

    let licenses = selections
        .iter()
        .filter(|selection| selection.kind == LicenseKind::License)
        .count();
    let trials = selections.len() - licenses;
    println!(
        "selected {} TSSinger files ({} license, {} trial) into {}",
        selections.len(),
        licenses,
        trials,
        args.output.display()
    );

    let mut downloaded = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;

    for (index, selection) in selections.iter().enumerate() {
        if !args.quiet {
            println!(
                "[{}/{}] {} ({})",
                index + 1,
                selections.len(),
                selection.voice.name,
                selection.file.version
            );
        }
        match download_selection(
            &mut client,
            selection,
            &args.output,
            !args.no_verify,
            args.overwrite,
            args.dry_run,
        ) {
            Ok(outcome) if outcome.dry_run => {
                println!("  url: {}", outcome.url.as_deref().unwrap_or("-"));
                downloaded += 1;
            }
            Ok(outcome) if outcome.skipped => {
                println!(
                    "  exists: {} ({})",
                    outcome.path.display(),
                    format_bytes(outcome.size)
                );
                skipped += 1;
            }
            Ok(outcome) => {
                println!(
                    "  wrote: {} ({}{})",
                    outcome.path.display(),
                    format_bytes(outcome.size),
                    outcome
                        .digest
                        .as_ref()
                        .map(|digest| format!(", digest={digest}"))
                        .unwrap_or_default()
                );
                downloaded += 1;
            }
            Err(error) => {
                eprintln!("  ERROR: {error:#}");
                failed += 1;
            }
        }
    }

    println!("done: downloaded={downloaded}, skipped={skipped}, failed={failed}");
    if failed > 0 {
        bail!("{failed} file(s) failed");
    }
    Ok(())
}
