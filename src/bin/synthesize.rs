//! Speak Japanese text using Talk prosody and a Sing voice, or replay timed labels.

use std::{fs, path::PathBuf};

use anyhow::{Context, Result};
use clap::{ArgGroup, Parser};
use voisona_sing_server::synthesis::{SynthesisRequest, Synthesizer, TextRequest};

#[derive(Parser)]
#[command(about = "Local Song synthesis from Japanese text or timed labels to WAV")]
#[command(group(ArgGroup::new("source").required(true).args(["input","text"])))]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// Talk package for accent-conditioned duration and intonation prediction.
    /// Defaults to the newest compatible Japanese Talk package.
    #[arg(long, requires = "text")]
    talk_model: Option<PathBuf>,
    /// Talk global speaking speed (higher is faster; independent of Song tempo).
    #[arg(long, default_value_t = 1.0, requires = "text")]
    speech_rate: f64,
    /// Save Talk labels, raw model outputs and transferred note lengths.
    #[arg(long, requires = "text")]
    dump_timing: Option<PathBuf>,
    #[arg(long)]
    input: Option<PathBuf>,
    /// Japanese text; kanji and number readings use the local Talk dictionary.
    #[arg(long)]
    text: Option<String>,
    /// Japanese dict.bin or its directory (sys.dic/matrix.bin/char.bin/unk.dic required).
    #[arg(long)]
    dictionary: Option<PathBuf>,
    /// Save dictionary segmentation, pronunciations and selected features as JSON.
    #[arg(long, requires = "text")]
    dump_reading: Option<PathBuf>,
    #[arg(long, default_value_t = 150.0)]
    tempo: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Save generated labels and five-state durations for inspection/replay.
    #[arg(long)]
    dump_request: Option<PathBuf>,
    #[arg(short, long)]
    output: PathBuf,
    #[arg(long, default_value_t = 2)]
    threads: usize,
    /// Optional JSON synthesis statistics (does not contain model weights).
    #[arg(long)]
    report: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut synth = if let Some(dictionary) = &args.dictionary {
        Synthesizer::load_with_dictionary(&args.model, args.threads, dictionary)?
    } else {
        Synthesizer::load(&args.model, args.threads)?
    };
    let request: SynthesisRequest = if let Some(text) = args.text {
        if let Some(path) = &args.dump_reading {
            fs::write(
                path,
                serde_json::to_string_pretty(&synth.analyze_text(&text)?)?,
            )?;
        }
        let text_request = TextRequest {
            text,
            midi: 60,
            tempo: args.tempo,
            seed: args.seed,
        };
        let mut talk = voisona_sing_server::model::load_talk(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"),
            args.talk_model.as_deref(),
            args.threads,
        )?;
        let (prepared, prosody) =
            synth.prepare_text_with_talk_prosody(&text_request, &mut talk, args.speech_rate)?;
        if let Some(path) = &args.dump_timing {
            fs::write(path, serde_json::to_string_pretty(&prosody)?)?;
        }
        eprintln!(
            "Talk accent + duration + pitch: {:.3}s, voiced {:.1}..{:.1} Hz",
            prosody.timing.seconds, prosody.voiced_hz_min, prosody.voiced_hz_max
        );
        prepared
    } else {
        let path = args.input.as_ref().unwrap();
        serde_json::from_slice(
            &fs::read(path).with_context(|| format!("read {}", path.display()))?,
        )?
    };
    if let Some(path) = args.dump_request {
        fs::write(path, serde_json::to_string_pretty(&request)?)?;
    }
    let result = synth.synthesize(&request)?;
    result.write_wav(&args.output)?;
    let report = serde_json::to_string_pretty(&result.report)?;
    if let Some(path) = args.report {
        fs::write(path, format!("{report}\n"))?;
    }
    println!("{report}");
    eprintln!("Wrote {}", args.output.display());
    Ok(())
}
