use std::{io::Cursor, net::SocketAddr, path::PathBuf, sync::Arc};

use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{Query, State},
    http::{StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
mod speakers;
use speakers::Speaker;
use tokio::sync::{mpsc, oneshot};
use voisona_sing_server::synthesis::{JapaneseDictionary, Synthesizer, TextRequest};

#[derive(Parser)]
struct Args {
    #[arg(short, long, default_value = "127.0.0.1:3000")]
    listen: SocketAddr,
    #[arg(long, default_value = "models")]
    models: PathBuf,
    /// Only serve these Sing files (repeatable). Defaults to all compatible local versions.
    #[arg(long)]
    model: Vec<PathBuf>,
    #[arg(long)]
    talk_model: Option<PathBuf>,
    /// Japanese Talk dictionary directory or dict.bin.
    #[arg(long)]
    dictionary: Option<PathBuf>,
}

// Transparent 1x1 PNG for clients requiring an image even without speaker artwork.
const PLACEHOLDER: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNgYAAAAAMAASsJTYQAAAAASUVORK5CYII=";

#[derive(Deserialize)]
struct InfoParams {
    speaker_uuid: String,
    #[serde(default)]
    resource_format: ResourceFormat,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ResourceFormat {
    #[default]
    Base64,
    Url,
}

#[derive(Deserialize)]
struct QueryParams {
    speaker: u32,
    text: String,
}

#[derive(Deserialize)]
struct SynthesisParams {
    speaker: Option<u32>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AudioQuery {
    speaker: u32,
    text: String,
    speed_scale: f64,
}

struct Job {
    request: AudioQuery,
    reply: oneshot::Sender<Result<Vec<u8>>>,
}

#[derive(Clone)]
struct App {
    speakers: Arc<Vec<Speaker>>,
    jobs: mpsc::Sender<Job>,
}

type ApiError = (StatusCode, Json<Value>);

fn error(status: StatusCode, detail: &str) -> ApiError {
    (status, Json(json!({"detail": detail})))
}

async fn speakers(State(app): State<App>) -> Json<Vec<Value>> {
    Json(
        app.speakers
            .iter()
            .map(|s| {
                json!({
                    "name": s.name, "speaker_uuid": s.speaker_uuid, "version": s.version,
                    "styles": s.styles,
                    "supported_features":{"permitted_synthesis_morphing":"NOTHING"}
                })
            })
            .collect(),
    )
}

async fn speaker_info(
    State(app): State<App>,
    Query(params): Query<InfoParams>,
) -> Result<Json<Value>, ApiError> {
    let speaker = app
        .speakers
        .iter()
        .find(|s| s.speaker_uuid == params.speaker_uuid)
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "Unknown speaker UUID"))?;
    let image = match params.resource_format {
        ResourceFormat::Base64 => PLACEHOLDER.to_owned(),
        ResourceFormat::Url => format!("data:image/png;base64,{PLACEHOLDER}"),
    };
    Ok(Json(json!({
        "policy":"各音源の利用規約をご確認ください。",
        "portrait": image,
        "style_infos":speaker.styles.iter().map(|s| json!({"id":s.id, "icon":image,"portrait":null,"voice_samples":[]})).collect::<Vec<_>>()
    })))
}

impl App {
    fn validate(&self, query: &AudioQuery) -> Result<(), ApiError> {
        if !self
            .speakers
            .iter()
            .any(|s| s.styles.iter().any(|style| style.id == query.speaker))
        {
            return Err(error(StatusCode::NOT_FOUND, "Unknown speaker style ID"));
        }
        if query.text.trim().is_empty() || query.text.chars().count() > 1000 {
            return Err(error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Expected 1 to 1000 characters of text",
            ));
        }
        if !(0.01..=100.).contains(&query.speed_scale) {
            return Err(error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Invalid speedScale",
            ));
        }
        Ok(())
    }
}

async fn audio_query(
    State(app): State<App>,
    Query(params): Query<QueryParams>,
) -> Result<Json<AudioQuery>, ApiError> {
    let query = AudioQuery {
        speaker: params.speaker,
        text: params.text,
        speed_scale: 1.,
    };
    app.validate(&query)?;
    Ok(Json(query))
}

async fn synthesis(
    State(app): State<App>,
    Query(params): Query<SynthesisParams>,
    Json(mut request): Json<AudioQuery>,
) -> Result<Response, ApiError> {
    if let Some(id) = params.speaker {
        request.speaker = id;
    }
    app.validate(&request)?;
    let (reply, rx) = oneshot::channel();
    app.jobs.try_send(Job { request, reply }).map_err(|_| {
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Synthesis queue unavailable",
        )
    })?;
    let wav = rx
        .await
        .map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "Worker stopped"))?
        .map_err(|err| {
            eprintln!("synthesis failed: {err:#}");
            error(StatusCode::UNPROCESSABLE_ENTITY, "Synthesis failed")
        })?;
    Ok(([(header::CONTENT_TYPE, "audio/wav")], wav).into_response())
}

fn router(app: App) -> Router {
    Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../assets/index.html")) }),
        )
        .route("/speakers", get(speakers))
        .route("/speaker_info", get(speaker_info))
        .route("/audio_query", post(audio_query))
        .route("/synthesis", post(synthesis))
        .with_state(app)
}

fn load(args: Args) -> Result<App> {
    let dictionary = args
        .dictionary
        .unwrap_or_else(|| JapaneseDictionary::path_for_models(&args.models));
    let dict = if dictionary.is_dir() {
        dictionary.join("dict.bin")
    } else {
        dictionary
    };
    ensure!(
        dict.with_file_name("naa.bin").is_file(),
        "missing naa.bin beside {}",
        dict.display()
    );
    let mut talk =
        voisona_sing_server::model::load_talk(&args.models, args.talk_model.as_deref(), 2)?;
    let explicit = !args.model.is_empty();
    let (speakers, models) = speakers::inventory(&args.models, args.model)?;
    let mut active = speakers[0].styles[0].id;
    let path = &models[&active];
    let mut synth = Synthesizer::load_with_dictionary(path, 2, &dict)
        .with_context(|| format!("loading Sing {}", path.display()))?;
    let demo = TextRequest::new("こんにちは。今日はいい天気ですね。");
    synth.prepare_text_with_talk_prosody(&demo, &mut talk, 1.)?;
    if explicit {
        for (_, path) in models.iter().filter(|(id, _)| **id != active) {
            Synthesizer::load_literal(path, 2)
                .with_context(|| format!("loading Sing {}", path.display()))?;
        }
    }
    println!(
        "Serving {} speakers, {} styles",
        speakers.len(),
        models.len()
    );

    let (jobs, mut queue) = mpsc::channel::<Job>(16);
    std::thread::Builder::new()
        .name("synthesis".into())
        .spawn(move || {
            while let Some(Job { request, reply }) = queue.blocking_recv() {
                if reply.is_closed() {
                    continue;
                }
                let result = (|| {
                    if request.speaker != active {
                        let path = models.get(&request.speaker).context("unknown voice")?;
                        synth
                            .switch_voice(path, 2)
                            .with_context(|| format!("loading Sing {}", path.display()))?;
                        active = request.speaker;
                    }
                    let (score, _) = synth.prepare_text_with_talk_prosody(
                        &TextRequest::new(request.text),
                        &mut talk,
                        request.speed_scale,
                    )?;
                    let mut output = Cursor::new(Vec::new());
                    synth.synthesize(&score)?.write_wav_to(&mut output)?;
                    Ok(output.into_inner())
                })();
                let _ = reply.send(result);
            }
        })?;
    Ok(App {
        speakers: Arc::new(speakers),
        jobs,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let addr = args.listen;
    let app = load(args)?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("Listening on http://{}", listener.local_addr()?);
    axum::serve(listener, router(app)).await?;
    Ok(())
}
