//! Real-model smoke test, opt-in because the voice weights are not committed.

use std::{fs, path::PathBuf};

use voisona_sing_server::synthesis::{SynthesisRequest, Synthesizer, TextRequest};

// Reference timings for "123円です。" depend on the Japanese accent model.
fn yen_frames(naa_sha256: &str) -> [usize; 11] {
    match naa_sha256 {
        "2090ecb4b2b0631e088381db83d0dfa63d534105d771b88dcdf42334ac04f5a3" => {
            [38, 31, 33, 31, 16, 44, 26, 23, 15, 32, 76]
        }
        "1c201f842c1be2bde870db2aa91a85b458ff4eeb013503210c628fb16598a3d3" => {
            [37, 28, 37, 37, 15, 44, 26, 23, 15, 32, 76]
        }
        _ => panic!("unknown naa.bin: {naa_sha256}"),
    }
}

#[test]
#[ignore = "requires local Chis-A, Talk Japanese dictionary and libonnxruntime"]
fn number_processing_reaches_waveform_with_counter_date_and_decimal() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model =
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
    let dictionary = voisona_sing_server::synthesis::JapaneseDictionary::default_path();
    let mut synth = Synthesizer::load_with_dictionary(model, 2, dictionary).unwrap();
    let text = "20日、1本、0.1";
    let reading = synth.analyze_text(text).unwrap();
    assert_eq!(reading.normalized_text, "２０日、１本、０．１");
    assert_eq!(reading.kana, "ハツカイッポンレーテンイチ");
    assert!(reading.number_tokens.is_some());
    let generated = synth.prepare_text(&TextRequest::new(text)).unwrap();
    synth.disable_dictionary();
    let literal = synth.prepare_text(&TextRequest::new(reading.kana)).unwrap();
    assert_eq!(
        serde_json::to_value(&generated).unwrap(),
        serde_json::to_value(&literal).unwrap()
    );
    let rendered = synth.synthesize(&generated).unwrap();
    // The closure in イッ belongs to the preceding syllable, so 12 notes.
    assert_eq!(rendered.report.frames, 960);
    assert_eq!(rendered.samples.len(), 960 * 240);
    assert!(rendered.samples.iter().all(|s| s.is_finite()));
    assert!(rendered.report.raw_rms > 1.0);
}

#[test]
#[ignore = "requires local Chis-A, Talk Japanese dictionary and libonnxruntime"]
fn dictionary_kanji_reaches_real_waveform_and_matches_explicit_pronunciation() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model =
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
    let dictionary = voisona_sing_server::synthesis::JapaneseDictionary::default_path();
    let mut synth = Synthesizer::load_with_dictionary(model, 2, dictionary).unwrap();
    let reading = synth.analyze_text("私は学生です。").unwrap();
    assert_eq!(reading.kana, "ワタシワガクセーデス");
    assert!(
        reading
            .tokens
            .iter()
            .any(|t| t.surface == "は" && t.pronunciation == "ワ")
    );
    let generated = synth
        .prepare_text(&TextRequest::new("私は学生です。"))
        .unwrap();
    synth.disable_dictionary();
    let literal = synth.prepare_text(&TextRequest::new(reading.kana)).unwrap();
    assert_eq!(
        serde_json::to_value(&generated).unwrap(),
        serde_json::to_value(&literal).unwrap()
    );
    let rendered = synth.synthesize(&generated).unwrap();
    assert_eq!(rendered.report.frames, 800);
    assert_eq!(rendered.samples.len(), 192000);
    assert!(rendered.samples.iter().all(|s| s.is_finite()));
    assert!(rendered.report.raw_rms > 1.0);
}

#[test]
#[ignore = "requires local Chis-A Japanese 2.1.0 and libonnxruntime"]
fn real_voice_crosses_both_cnn_boundaries_and_trims_partial_prenet_tail() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model =
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
    let mut synth = Synthesizer::load_literal(model, 2).unwrap();
    let original: SynthesisRequest =
        serde_json::from_str(include_str!("../examples/vowels.json")).unwrap();
    let generated = synth.prepare_text(&TextRequest::new("あいうえお")).unwrap();
    assert_eq!(
        serde_json::to_value(&generated).unwrap(),
        serde_json::to_value(&original).unwrap()
    );
    let word = synth
        .prepare_text(&TextRequest::new("きゃくのこえー"))
        .unwrap();
    assert_eq!(word.phonemes.len(), 10);
    assert_eq!(
        word.phonemes
            .iter()
            .map(|p| p.state_frames.iter().sum::<usize>())
            .sum::<usize>(),
        480
    );
    assert!(synth.prepare_text(&TextRequest::new("漢字")).is_err());
    let mut non_integral = TextRequest::new("あいうえお");
    non_integral.tempo = 127.0;
    let timed = synth.prepare_text(&non_integral).unwrap();
    assert_eq!(
        timed
            .phonemes
            .iter()
            .map(|p| p.state_frames.iter().sum::<usize>())
            .collect::<Vec<_>>(),
        [94, 95, 94, 95, 94]
    );
    let mut request = original.clone();
    request.phonemes.extend(original.phonemes.iter().cloned());
    request.phonemes.extend(original.phonemes.iter().cloned());
    // 1201 frames crosses 1000/800-frame CNN windows and ends with one valid
    // prenet frame. Removing the graph margins twice would fail this length.
    request.phonemes.last_mut().unwrap().state_frames[4] += 1;
    let rendered = synth.synthesize(&request).unwrap();
    assert_eq!(rendered.report.frames, 1201);
    assert_eq!(rendered.samples.len(), 1201 * 240);
    assert!(rendered.samples.iter().all(|s| s.is_finite()));
    assert!(rendered.report.voiced_frames > 600);
    assert!(rendered.report.latent_rms > 0.01);
    assert!(rendered.report.raw_rms > 1e-5);
    assert_eq!(
        rendered.report.voice_sha256,
        "af4a37f7e011148f28ea84737dd8f648b3c492cc2bbcc9c69fab6ede0c7ff363"
    );
    let path = std::env::temp_dir().join(format!("voisona-synthesis-{}.wav", std::process::id()));
    rendered.write_wav(&path).unwrap();
    let mut reader = hound::WavReader::open(&path).unwrap();
    assert_eq!(reader.spec().sample_rate, 48000);
    assert_eq!(reader.spec().channels, 1);
    assert_eq!(reader.spec().bits_per_sample, 16);
    assert_eq!(reader.duration(), 1201 * 240);
    assert!(reader.samples::<i16>().all(|s| s.is_ok()));
    drop(reader);
    fs::remove_file(path).unwrap();
}

// These regression tests assert a specific model hash and timing.
fn reference_talk(root: &std::path::Path) -> PathBuf {
    let fixture = "techno-sp_ja_JP_f701_tts/2.0.1/techno-sp_ja_JP_f701_tts.tsnvoice";
    let local = root.join("models").join(fixture);
    if local.is_file() {
        local
    } else {
        root.join("../Techno-Speech/VoiSona Talk/voices/Talker")
            .join(fixture)
    }
}

#[test]
#[ignore = "requires local Chis-A, Talk f701 2.0.1, dictionary and libonnxruntime"]
fn talk_duration_drives_song_lengths_speed_and_punctuation() {
    use voisona_sing_server::synthesis::TalkDurationModel;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let song =
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
    let talk_path = reference_talk(&root);
    let mut synth = Synthesizer::load(song, 2).unwrap();
    let mut talk = TalkDurationModel::load(talk_path, 2).unwrap();
    let text = TextRequest::new("123円です。");
    let (prepared, timing) = synth.prepare_text_with_talk(&text, &mut talk, 1.0).unwrap();
    assert_eq!(
        timing.voice_sha256,
        "5f542a47f2e8c3e7e6bee634edd467895b892ba15897748af38c62c5752ee226"
    );
    assert_eq!(timing.emotion_code, [1., 0., 0., 0., 0.]);
    assert!(
        timing
            .pronunciation
            .implementation
            .contains("dict.bin ordered mora/POS/conjugation tables")
    );
    let expected = yen_frames(&timing.accent.as_ref().unwrap().model_sha256);
    assert_eq!(timing.song_note_frames, expected);
    assert!(timing.phones.iter().any(|p| p.phone == "U"));
    for (source, target) in timing
        .phones
        .iter()
        .filter(|p| p.phone != "sil")
        .zip(&prepared.phonemes)
    {
        if matches!(source.phone.as_str(), "A" | "I" | "U" | "E" | "O") {
            assert!(
                target.midi.is_some(),
                "Talk unvoice marks must not force a Sing rest"
            );
            assert!(
                target
                    .label
                    .contains(&format!("-{}+", source.phone.to_ascii_lowercase()))
            );
        }
    }
    let transferred: usize = prepared.phonemes.iter().flat_map(|p| p.state_frames).sum();
    assert_eq!(transferred, timing.song_note_frames.iter().sum::<usize>());
    assert_eq!(transferred, expected.iter().sum::<usize>());
    let fixed = synth.prepare_text(&text).unwrap();
    assert_eq!(
        fixed
            .phonemes
            .iter()
            .flat_map(|p| p.state_frames)
            .sum::<usize>(),
        880
    );
    let (_, faster) = synth.prepare_text_with_talk(&text, &mut talk, 2.0).unwrap();
    assert!(faster.seconds < timing.seconds * 0.6);
    let mut other_tempo = text.clone();
    other_tempo.tempo = 100.;
    let (_, other) = synth
        .prepare_text_with_talk(&other_tempo, &mut talk, 1.0)
        .unwrap();
    assert_eq!(timing.song_note_frames, other.song_note_frames);
    assert!(
        synth
            .prepare_text_with_talk(&text, &mut talk, f64::NAN)
            .is_err()
    );
    // Numeric expansion, closure, long vowel, and two real rests must survive alignment.
    let (paused, pause_timing) = synth
        .prepare_text_with_talk(&TextRequest::new("20日、1本、0.1"), &mut talk, 1.0)
        .unwrap();
    assert_eq!(
        pause_timing
            .phones
            .iter()
            .filter(|p| p.phone == "pau")
            .count(),
        2
    );
    assert_eq!(
        paused.phonemes.iter().filter(|p| p.midi.is_none()).count(),
        2
    );
    let result = synth.synthesize(&paused).unwrap();
    assert_eq!(
        result.report.frames,
        pause_timing.song_note_frames.iter().sum::<usize>()
    );
    assert!(result.samples.iter().all(|s| s.is_finite()));
    assert!(result.report.raw_rms > 1.0);
}

#[test]
#[ignore = "requires local Chis-A and libonnxruntime; no Talk model/dictionary"]
fn sing_hmm_predicts_total_duration_without_talk_model() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let song =
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
    let mut synth = Synthesizer::load_literal(song, 2).unwrap();
    let text = TextRequest::new("きゃくのこえー");
    let natural = synth.prepare_text_with_hmm(&text).unwrap();
    assert_eq!(natural.phonemes.len(), 10);
    let frames: usize = natural.phonemes.iter().flat_map(|p| p.state_frames).sum();
    assert!((50..480).contains(&frames));
    assert!(
        natural
            .phonemes
            .iter()
            .flat_map(|p| p.state_frames)
            .all(|n| n >= 1)
    );
    let mut other_seed = text.clone();
    other_seed.seed = 12345;
    let other = synth.prepare_text_with_hmm(&other_seed).unwrap();
    assert_eq!(
        natural
            .phonemes
            .iter()
            .map(|p| p.state_frames)
            .collect::<Vec<_>>(),
        other
            .phonemes
            .iter()
            .map(|p| p.state_frames)
            .collect::<Vec<_>>()
    );
    let result = synth.synthesize(&natural).unwrap();
    assert_eq!(result.report.frames, frames);
    assert_eq!(result.samples.len(), frames * 240);
    assert!(result.samples.iter().all(|s| s.is_finite()));
    assert!(result.report.raw_rms > 1.0);
}

#[test]
#[ignore = "requires local Chis-A, Talk f701, dictionary and libonnxruntime"]
fn talk_pitch_conditions_sing_models_and_preserves_every_phone_boundary() {
    use voisona_sing_server::synthesis::TalkDurationModel;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let song =
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
    let talk_path = reference_talk(&root);
    let mut synth = Synthesizer::load(song, 2).unwrap();
    let mut talk = TalkDurationModel::load_with_pitch(talk_path, 2).unwrap();
    let text = TextRequest::new("123円です。");
    let (request, prosody) = synth
        .prepare_text_with_talk_prosody(&text, &mut talk, 1.)
        .unwrap();
    let source: Vec<_> = prosody
        .timing
        .phones
        .iter()
        .filter(|p| p.phone != "sil")
        .collect();
    let targets: Vec<_> = source
        .iter()
        .map(|p| p.state_frames.iter().sum::<usize>())
        .collect();
    assert_eq!(
        request
            .phonemes
            .iter()
            .map(|p| p.state_frames.iter().sum::<usize>())
            .collect::<Vec<_>>(),
        targets
    );
    let score = request.score_lf0.as_ref().unwrap();
    let expected = yen_frames(&prosody.timing.accent.as_ref().unwrap().model_sha256);
    assert_eq!(score.len(), expected.iter().sum::<usize>());
    assert_eq!(*score, prosody.score_lf0);
    assert!(prosody.voiced_hz_max / prosody.voiced_hz_min > 1.1);
    assert!(score.iter().all(|x| x.is_finite() && *x > 20f64.ln()));
    let (baseline, _) = synth.prepare_text_with_talk(&text, &mut talk, 1.).unwrap();
    assert!(baseline.score_lf0.is_none());
    assert_eq!(
        baseline
            .phonemes
            .iter()
            .map(|p| p.state_frames.iter().sum::<usize>())
            .collect::<Vec<_>>(),
        targets
    );
    let replay: SynthesisRequest =
        serde_json::from_str(&serde_json::to_string(&request).unwrap()).unwrap();
    assert!(
        request
            .score_lf0
            .as_ref()
            .unwrap()
            .iter()
            .zip(replay.score_lf0.as_ref().unwrap())
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    let rendered = synth.synthesize(&request).unwrap();
    assert!(rendered.report.external_pitch);
    assert!(rendered.report.score_hz_range[1] / rendered.report.score_hz_range[0] > 1.1);
    assert_eq!(rendered.samples.len(), score.len() * 240);
    assert!(rendered.samples.iter().all(|s| s.is_finite()));
    let mut constant = request.clone();
    constant.score_lf0 = Some(vec![440f64.ln(); score.len()]);
    let contrasted = synth.synthesize(&constant).unwrap();
    assert!((contrasted.report.score_hz_range[0] - 440.).abs() < 1e-9);
    let difference = rendered
        .samples
        .iter()
        .zip(&contrasted.samples)
        .map(|(a, b)| (*a - *b).abs())
        .fold(0f32, f32::max);
    assert!(
        difference > 1e-3,
        "external pitch must affect the actual waveform"
    );
    for bad in [
        vec![5.5],
        vec![f64::NAN; score.len()],
        vec![-1e10; score.len()],
    ] {
        let mut invalid = request.clone();
        invalid.score_lf0 = Some(bad);
        assert!(synth.synthesize(&invalid).is_err());
    }
    let (paused, pause_report) = synth
        .prepare_text_with_talk_prosody(&TextRequest::new("20日、1本、0.1"), &mut talk, 1.)
        .unwrap();
    assert_eq!(
        paused.phonemes.iter().filter(|p| p.midi.is_none()).count(),
        2
    );
    let mut offset = 0;
    for p in &paused.phonemes {
        let n = p.state_frames.iter().sum::<usize>();
        if p.midi.is_none() {
            assert!(pause_report.voiced[offset..offset + n].iter().all(|v| !*v));
        }
        offset += n;
    }
    assert_eq!(offset, pause_report.score_lf0.len());
    let paused_wave = synth.synthesize(&paused).unwrap();
    assert_eq!(paused_wave.report.frames, offset);
    assert!(paused_wave.samples.iter().all(|s| s.is_finite()));
}

#[test]
#[ignore = "requires local Chis-A, Talk f701, naa.bin, dictionary and libonnxruntime"]
fn neural_talk_accent_reaches_duration_and_pitch_and_handles_multiple_windows() {
    use voisona_sing_server::synthesis::TalkDurationModel;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let song =
        root.join("models/nitech-jp_ja_JP_f008_svss/2.1.0/nitech-jp_ja_JP_f008_svss.tsnvoice");
    let talk_path = reference_talk(&root);
    let mut synth = Synthesizer::load(song, 2).unwrap();
    let mut talk = TalkDurationModel::load_with_pitch(talk_path, 2).unwrap();
    let text = TextRequest::new("123円です。");
    let (request, prosody) = synth
        .prepare_text_with_talk_prosody(&text, &mut talk, 1.)
        .unwrap();
    let accent = prosody
        .timing
        .accent
        .as_ref()
        .expect("default Talk path must run naa.bin");
    assert_eq!(
        prosody.timing.song_note_frames,
        yen_frames(&accent.model_sha256)
    );
    assert_eq!(accent.hl.len(), 13);
    assert_eq!(accent.chain.len(), 13);
    assert_eq!(accent.labels.len(), 13);
    assert!(accent.labels[1].starts_with("xx^sil-hy%a+k%u=n%i/"));
    assert!(accent.labels[1].contains("/SC13:ja_JP:u/"));
    assert!(
        !accent.labels[1].contains("/WC13:xx/"),
        "dictionary accent type is an NAA input"
    );
    assert_eq!(
        prosody.timing.song_note_frames.iter().sum::<usize>(),
        request.score_lf0.as_ref().unwrap().len()
    );
    let mut mora = 0;
    for phone in &prosody.timing.phones {
        if phone.phone == "sil" {
            continue;
        }
        if phone.label.contains("/PC2:1/") {
            mora += 1;
        }
        let expected = format!("/SC13:ja_JP:{}/", accent.hl.as_bytes()[mora] as char);
        assert!(
            phone.label.contains(&expected),
            "predicted HL must reach every phone in the mora"
        );
    }
    assert_eq!(mora, accent.labels.len() - 2);
    let result = synth.synthesize(&request).unwrap();
    assert!(result.samples.iter().all(|s| s.is_finite()));
    assert!(result.report.external_pitch);
    assert_eq!(result.report.frames, prosody.score_lf0.len());
    let (repeated, repeated_report) = synth
        .prepare_text_with_talk_prosody(&text, &mut talk, 1.)
        .unwrap();
    assert_eq!(request.score_lf0, repeated.score_lf0);
    assert_eq!(accent.hl, repeated_report.timing.accent.unwrap().hl);
    let long = "今日はいい天気ですね、明日も晴れるといいですね。".repeat(5);
    let (_, long_report) = synth
        .prepare_text_with_talk_prosody(&TextRequest::new(long), &mut talk, 1.)
        .unwrap();
    let long_accent = long_report.timing.accent.unwrap();
    assert!(long_accent.labels.len() > 108);
    assert_eq!(long_accent.prediction.len(), long_accent.hl.len());
    assert!(
        long_accent
            .prediction
            .iter()
            .flatten()
            .all(|v| v.is_finite())
    );
    let mut unavailable = synth.analyze_text("こんにちは").unwrap();
    unavailable.dictionary_path = root.join("output/no-such-dictionary/dict.bin");
    assert!(
        talk.predict(&unavailable, 1.).is_err(),
        "missing naa.bin must not silently fall back to NJD"
    );
}

#[test]
#[ignore = "requires the local SINGER2 and multilingual reference packages and ONNX Runtime"]
fn singer2_and_language_selection_reach_waveform() -> anyhow::Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
    // Include Japanese as a non-first language, both flag formats, split MGC
    // and the six-reader Japanese duration set in f702.
    for (id, version, binary) in [
        ("techno-sp_ja_JP_f859_svss", "2.0.0", true),
        ("techno-sp_ja_JP_f712_svss", "2.0.0", true),
        ("nitech-jp_en_US_f008_svss", "2.2.0 Cross-Lingual", false),
        ("techno-sp_zh_TW_f702_svss", "2.2.0 Cross-Lingual", true),
        ("techno-sp_ja_JP_f868_svss", "2.1.0 Cross-Lingual", true),
    ] {
        let path = root.join(id).join(version).join(format!("{id}.tsnvoice"));
        let mut synth = Synthesizer::load_literal(path, 2)?;
        let request = synth.prepare_text(&TextRequest::new("こんにちはせかい"))?;
        assert!(request.phonemes.len() > 10);
        let first = &request.phonemes[0].label;
        let flag = if binary {
            "0".repeat(32)
        } else {
            "00".to_string()
        };
        assert!(first.contains(&format!("^{flag}_")), "{id}");
        assert!(first.contains("@JPN|0/C:"), "{id}");
        let result = synth.synthesize(&request)?;
        assert_eq!(result.samples.len(), result.report.frames * 240);
        assert!(result.samples.iter().all(|v| v.is_finite()));
        assert!(
            result.report.voiced_frames > 0 && result.report.raw_rms > 1.0,
            "{id}"
        );
    }
    Ok(())
}
