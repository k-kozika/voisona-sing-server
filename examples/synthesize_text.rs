//! cargo run --release --example synthesize_text -- 'きゃくのこえー'
use anyhow::Result;
use clap::Parser;
use std::{fs, path::PathBuf};
use voisona_sing_server::synthesis::{Synthesizer, TextRequest};

#[derive(Parser)]
#[command(about = "Talk accent/duration/intonation with a selected Sing voice")]
struct Args {
    #[arg(default_value = "きゃくのこえー")]
    text: String,
    /// Sing .tsnvoice (must use a supported label/network/vocoder profile).
    #[arg(long)]
    model: Option<PathBuf>,
    /// Talk .tsnvoice supplying duration and intonation.
    #[arg(long)]
    talk_model: Option<PathBuf>,
    /// Output WAV (defaults to output/chisa-text.wav).
    #[arg(short, long)]
    output: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model = args.model.unwrap_or_else(|| {
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice")
    });
    let mut synth = Synthesizer::load(model, 2)?;
    let mut talk =
        voisona_sing_server::model::load_talk(&root.join("models"), args.talk_model.as_deref(), 2)?;
    let (request, prosody) =
        synth.prepare_text_with_talk_prosody(&TextRequest::new(args.text), &mut talk, 1.)?;
    let result = synth.synthesize(&request)?;
    let output = args
        .output
        .unwrap_or_else(|| root.join("output/chisa-text.wav"));
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let sidecar = |suffix: &str| {
        let mut stem = output.with_extension("").into_os_string();
        stem.push(suffix);
        PathBuf::from(stem)
    };
    result.write_wav(&output)?;
    fs::write(
        sidecar("-prosody.json"),
        serde_json::to_string_pretty(&prosody)?,
    )?;
    fs::write(
        sidecar("-request.json"),
        serde_json::to_string_pretty(&request)?,
    )?;
    fs::write(
        sidecar(".json"),
        serde_json::to_string_pretty(&result.report)?,
    )?;
    println!("{}", output.display());
    println!(
        "Talk accent + duration + pitch: {:.3}s, {:.1}..{:.1} Hz",
        result.report.seconds, prosody.voiced_hz_min, prosody.voiced_hz_max
    );
    Ok(())
}
