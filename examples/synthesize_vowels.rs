//! Run: cargo run --release --example synthesize_vowels
//! Optional arguments: <voice.tsnvoice> <output.wav>

use std::{env, fs, path::PathBuf};

use anyhow::Result;
use voisona_sing_server::synthesis::{SynthesisRequest, Synthesizer};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut args = env::args_os().skip(1);
    let model = args.next().map(PathBuf::from).unwrap_or_else(|| {
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice")
    });
    let output = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("output/chisa-vowels.wav"));
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let request: SynthesisRequest = serde_json::from_str(include_str!("vowels.json"))?;
    let mut synth = Synthesizer::load(model, 2)?;
    let result = synth.synthesize(&request)?;
    result.write_wav(&output)?;
    let report = serde_json::to_string_pretty(&result.report)?;
    fs::write(output.with_extension("json"), format!("{report}\n"))?;
    println!("{report}");
    println!("Wrote {}", output.display());
    Ok(())
}
