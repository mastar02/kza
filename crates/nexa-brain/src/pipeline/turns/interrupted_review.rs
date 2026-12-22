//! RW142-B. Observe eligibility at insertion, without scheduling any review work.
use super::*;
use crate::{
    BrainError, Dependencies,
    clients::{MemoryClient, MlClient, StreamOf, UdsAudio, channel},
};
use nexa_config::{LoadedBundle, NexaConfig, RoomsConfig};
use nexa_household::Clock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use v1::audio_service_client::AudioServiceClient;

#[derive(Debug)]
struct Script {
    start: Instant,
    reads: [AtomicUsize; 2],
}

impl Clock for Script {
    fn now(&self) -> i64 {
        1_800_000_000_000 + self.monotonic().as_millis() as i64
    }

    fn monotonic(&self) -> Duration {
        self.start.elapsed()
    }
}

#[tonic::async_trait]
impl MemoryClient for Script {
    async fn ambient_control(&self) -> Result<v1::AmbientControlStatus, Status> {
        Ok(Default::default())
    }

    async fn query(&self, _: v1::QueryMemoryRequest) -> Result<v1::QueryMemoryResponse, Status> {
        panic!("no memory queries")
    }

    async fn observe_voice(
        &self,
        _: v1::RecordVoiceObservationRequest,
    ) -> Result<v1::VoiceObservationReceipt, Status> {
        panic!("private clips cannot enter legacy memory")
    }
}

#[tonic::async_trait]
impl MlClient for Script {
    async fn transcribe(&self, r: TranscribeRequest) -> Result<TranscribeResponse, Status> {
        assert_eq!(r.mode(), SttMode::Ambient);
        // The sign only selects the scripted transcript. Both inputs have equal energy.
        assert_eq!(r.pcm_f32le.len(), 12_800 * 4);
        let live = r.pcm_f32le.starts_with(&0.0625_f32.to_le_bytes());
        assert!(live || r.pcm_f32le.starts_with(&(-0.0625_f32).to_le_bytes()));
        self.reads[usize::from(live)].fetch_add(1, Relaxed);
        Ok(TranscribeResponse {
            text: if live { "Frase sintética." } else { "" }.into(),
            avg_logprob: -0.2,
            no_speech_prob: 0.05,
            compression_ratio: 1.1,
            ..Default::default()
        })
    }

    async fn embed_speaker(
        &self,
        _: v1::EmbedSpeakerRequest,
    ) -> Result<v1::SpeakerEmbeddingResponse, Status> {
        Ok(Default::default())
    }

    async fn synthesize(
        &self,
        _: v1::SynthesizeRequest,
    ) -> Result<StreamOf<Result<v1::TtsAudioChunk, Status>>, Status> {
        panic!("no synthesis")
    }

    async fn embed_text(
        &self,
        _: v1::EmbedTextRequest,
    ) -> Result<v1::BatchEmbeddingResponse, Status> {
        panic!("no memory lookup")
    }
}

fn capture(room: &str, at: u64, live: bool) -> AudioUtterance {
    let sample = if live { 0.0625_f32 } else { -0.0625 };
    let energy = 2048_u64.pow(2) * 1280;
    AudioUtterance {
        room_id: room.into(),
        utterance_id: format!("{room}-{at}"),
        capture_epoch: 7,
        captured_at_unix_ms: at,
        audio_start_bound_unix_ms: at,
        kind: UtteranceKind::Ambient.into(),
        sample_rate: 16_000,
        pcm_f32le: sample.to_le_bytes().repeat(12_800),
        speech_ratio: 0.8,
        rms: sample.abs(),
        channels: Some(v1::ChannelComparison {
            live_channel: Some(0),
            voice_frames: 8,
            background_frames: 2,
            energy: vec![10 * energy; 2],
            voice_energy: vec![8 * energy; 2],
            background_energy: vec![2 * energy; 2],
            clipped_samples: vec![0; 2],
            zero_frames: vec![0; 2],
        }),
        ..Default::default()
    }
}

// Positions of the four nonempty transcripts in each eight-clip series
// and the expected breaks in conversation continuity, in capture order.
type Sequence = ([u64; 4], [bool; 4]);
const ALTERNATING: Sequence = ([1, 3, 5, 7], [true; 4]);
const LIVE_FIRST: Sequence = ([0, 1, 6, 7], [true, false, true, false]);
const GROUPED: [u64; 4] = [4, 5, 6, 7];

async fn compare((living, gaps): Sequence, pressure: bool) -> Result<(), BrainError> {
    let dir = tempfile::tempdir()?;
    let mut core = NexaConfig::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../config/nexa/nexa.toml"
    )))?;
    core.paths.data_dir = dir.path().join("data");
    core.paths.runtime_dir = dir.path().join("run");
    core.paths.secrets_dir = dir.path().join("secrets");
    let script = Arc::new(Script {
        start: Instant::now(),
        reads: Default::default(),
    });
    let brain = Brain::open(
        LoadedBundle {
            core,
            rooms: RoomsConfig::load_file(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../config/nexa/rooms.example.toml"
            ))?,
            ha_controls: Default::default(),
        },
        Dependencies {
            audio: Arc::new(UdsAudio(AudioServiceClient::new(channel(
                &dir.path().join("unused.sock"),
            )))),
            ml: script.clone(),
            clock: script.clone(),
            memory: Some(script.clone()),
            home: None,
        },
    )
    .await?;
    let prior = brain.review.status(brain.now()).await;
    let consent = brain
        .review
        .configure(
            v1::SetCommandReviewRequest {
                enabled: Some(true),
                consent_confirmed: true,
                conversation_consent_confirmed: true,
                expected_revision: prior.revision,
                ..Default::default()
            },
            script.clone(),
        )
        .await?;
    let (distill, mut receiver) = mpsc::channel(1);
    // The current-thread runtime admits the whole burst before either
    // room runs. Closing both senders drains the actual workers in FIFO order.
    let mut jobs = VoiceJobs::new(brain.config.rooms.rooms.len());
    let mut rooms = HashMap::<String, AmbientRoom>::new();
    let start = brain.now() + 1000;
    tokio::time::advance(Duration::from_secs(18)).await;
    for n in 0..8 {
        let at = start + n * 2000;
        if pressure && n == 6 {
            // Hold all spare slots only for one extra arrival between two live clips.
            let tx = rooms["hall"].tx.clone();
            let _held = tx.try_reserve_many(tx.capacity())?;
            brain.accept(
                capture("hall", at - 1000, true),
                &mut jobs,
                &mut rooms,
                &distill,
                true,
            );
            assert!(rooms["hall"].interrupted);
        }
        for (room, live) in [
            ("living", living.contains(&n)),
            ("hall", GROUPED.contains(&n)),
        ] {
            brain.accept(
                capture(room, at, live),
                &mut jobs,
                &mut rooms,
                &distill,
                true,
            );
        }
    }
    assert_eq!(jobs.tasks.len(), 2);
    drop(rooms);
    while let Some(result) = jobs.tasks.join_next().await {
        result?;
    }
    assert!(receiver.try_recv().is_err());
    assert_eq!(script.reads.each_ref().map(|n| n.load(Relaxed)), [8, 8]);

    let status = brain.review.status(brain.now()).await;
    assert_eq!(status.revision, consent.revision);
    assert_eq!(status.saved_segments, 8);
    assert_eq!(status.saved_requests, 0);
    let sessions = gaps.into_iter().filter(|&gap| gap).count() as u32 + 1 + u32::from(pressure);
    assert_eq!(status.archive_sessions, sessions);
    assert_eq!(status.archive_skipped, 0);
    let retained = status
        .archive_work
        .and_then(|w| w.retained)
        .ok_or("no ledger")?;
    assert_eq!(retained.recheck_pending, 8);
    assert_eq!(retained.comparison_pending, 8);
    assert_eq!(retained.trials_eligible, 8 - sessions);
    assert_eq!(retained.trials_pending, retained.trials_eligible);
    for (room, positions, interrupted) in [
        ("living", living, gaps),
        ("hall", GROUPED, [true, false, pressure, false]),
    ] {
        let query =
            json!({"view":"private_review","room_id":room,"revision":consent.revision,"before":0});
        let page = brain
            .review
            .transcript_page(&query.to_string(), brain.now())?;
        let doc: serde_json::Value = serde_json::from_str(&page)?;
        let rows = doc["rows"].as_array().ok_or("no rows")?;
        assert_eq!(rows.len(), 4);
        for ((row, n), gap) in rows.iter().rev().zip(positions).zip(interrupted) {
            assert_eq!(row["at_ms"], start + n * 2000);
            assert_eq!(row["room_id"], room);
            assert_eq!(row["kind"], "conversation");
            assert_eq!(row["check"], "pending");
            assert_eq!(row["evaluation"]["status"], "pending");
            assert_eq!(row["duration_ms"], 800);
            assert_eq!(row["continues"], false);
            assert!(row["channels"].is_object());
            assert_eq!(row["interrupted"], gap);
            assert_eq!(row.get("signal_trials").is_some(), !gap);
            if !gap {
                for view in ["neutral", "peak", "hp100"] {
                    assert_eq!(row["signal_trials"][view]["status"], "pending");
                }
            }
        }
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn filtered_noise_breaks_signal_eligibility_only_in_its_room() -> Result<(), BrainError> {
    compare(ALTERNATING, false).await
}

#[tokio::test(start_paused = true)]
async fn even_a_first_live_clip_has_no_observed_predecessor() -> Result<(), BrainError> {
    compare(LIVE_FIRST, false).await
}

#[tokio::test(start_paused = true)]
async fn pressure_spares_queued_rows_and_breaks_only_the_next_arrival() -> Result<(), BrainError> {
    // The other room must still offer a trial on its last live pair.
    compare(LIVE_FIRST, true).await
}
