//! AF644. Keep the pressure fixture from saturated_command_queue_keeps_the_active_turn.
//! Both foreground jobs go through accept, command and the real admission decision.
use super::*;
use crate::{
    BrainError, Dependencies,
    clients::{AudioClient, MlClient, StreamOf},
};
use nexa_config::{LoadedBundle, NexaConfig, RoomsConfig};
use nexa_household::Clock;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio_stream::wrappers::ReceiverStream;

const NOW: u64 = 1_800_000_000_000;
const ROOM: &str = "living";

#[derive(Debug)]
struct Script {
    notices: mpsc::UnboundedSender<(v1::ReleaseRejectedWakeRequest, oneshot::Sender<()>)>,
    rejected_inputs: usize,
    reads: AtomicUsize,
    played: AtomicUsize,
}

impl Clock for Script {
    fn now(&self) -> i64 {
        NOW as i64
    }

    fn monotonic(&self) -> Duration {
        Duration::from_secs(10)
    }
}

#[tonic::async_trait]
impl MlClient for Script {
    async fn transcribe(&self, r: TranscribeRequest) -> Result<TranscribeResponse, Status> {
        assert_eq!(r.mode(), SttMode::Command);
        let text = match self.reads.fetch_add(1, Ordering::Relaxed) {
            n if n < self.rejected_inputs => "Apagá la luz",
            n if n == self.rejected_inputs => "Nexa, ¿qué hora es?",
            _ => panic!("capture read twice"),
        };
        Ok(TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        })
    }

    async fn synthesize(
        &self,
        _: v1::SynthesizeRequest,
    ) -> Result<StreamOf<Result<v1::TtsAudioChunk, Status>>, Status> {
        Ok(Box::pin(futures_util::stream::iter([Ok(
            v1::TtsAudioChunk {
                sample_rate: 24_000,
                pcm_f32le: 0.2_f32.to_le_bytes().to_vec(),
                is_final: true,
                ..Default::default()
            },
        )])))
    }

    async fn embed_speaker(
        &self,
        _: v1::EmbedSpeakerRequest,
    ) -> Result<v1::SpeakerEmbeddingResponse, Status> {
        panic!("no speaker profiles")
    }

    async fn embed_text(
        &self,
        _: v1::EmbedTextRequest,
    ) -> Result<v1::BatchEmbeddingResponse, Status> {
        panic!("no memory lookup")
    }
}

#[tonic::async_trait]
impl AudioClient for Script {
    async fn release_rejected_wake(&self, r: v1::ReleaseRejectedWakeRequest) -> Result<(), Status> {
        let (done, wait) = oneshot::channel();
        self.notices.send((r, done)).unwrap();
        wait.await.unwrap();
        Ok(())
    }

    async fn subscribe(&self, _: bool) -> Result<StreamOf<Result<AudioUtterance, Status>>, Status> {
        panic!("only synthetic captures")
    }

    async fn play(
        &self,
        mut chunks: ReceiverStream<v1::PlayAudioChunk>,
    ) -> Result<v1::PlayAudioReceipt, Status> {
        let first = chunks.next().await.unwrap();
        let last = chunks.next().await.unwrap();
        assert!(!first.pcm_f32le.is_empty() && !first.is_final && last.is_final);
        assert_eq!(first.playback_id, last.playback_id);
        self.played.fetch_add(1, Ordering::Relaxed);
        Ok(v1::PlayAudioReceipt {
            playback_id: last.playback_id,
            completed: true,
            ..Default::default()
        })
    }

    async fn cancel(&self, _: v1::CancelPlaybackRequest) -> Result<(), Status> {
        panic!("a rejected capture starts no playback")
    }
}

fn capture(id: &str, age_ms: u64) -> AudioUtterance {
    AudioUtterance {
        room_id: ROOM.into(),
        utterance_id: id.into(),
        capture_epoch: 7,
        kind: UtteranceKind::Command.into(),
        captured_at_unix_ms: NOW - age_ms,
        audio_start_bound_unix_ms: NOW - age_ms - 1_200,
        wake_score: 0.55,
        uncontested_wake: true,
        rms: 0.0625,
        sample_rate: 16_000,
        pcm_f32le: [0.0625_f32.to_le_bytes(), (-0.0625_f32).to_le_bytes()]
            .concat()
            .repeat(16_000),
        ..Default::default()
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Answered,
    QueueFull,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backlog {
    AnsweredReceipt,
    HeldReceipt,
    RealWork,
    AllReceiptsHeld,
}

async fn trial(free: usize, backlog: Backlog) -> Result<Outcome, BrainError> {
    let hold = backlog != Backlog::AnsweredReceipt;
    let fill_last = backlog == Backlog::RealWork;
    let dir = tempfile::tempdir()?;
    let mut core = NexaConfig::from_toml_str(include_str!("../../../../../config/nexa/nexa.toml"))?;
    core.paths.data_dir = dir.path().join("data");
    core.paths.runtime_dir = dir.path().join("run");
    core.paths.secrets_dir = dir.path().join("secrets");
    let config = LoadedBundle {
        core,
        rooms: RoomsConfig::load_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../config/nexa/rooms.example.toml"
        ))?,
        ha_controls: Default::default(),
    };
    let (notices, mut entered) = mpsc::unbounded_channel();
    let rejected_inputs = if backlog == Backlog::AllReceiptsHeld {
        config.rooms.rooms.len() + 1
    } else {
        1
    };
    let script = Arc::new(Script {
        rejected_inputs,
        notices,
        reads: AtomicUsize::new(0),
        played: AtomicUsize::new(0),
    });
    let brain = Brain::open(
        config,
        Dependencies {
            audio: script.clone(),
            ml: script.clone(),
            clock: script.clone(),
            home: None,
            memory: None,
        },
    )
    .await?;
    let (tx, _rx) = mpsc::channel(1);
    let mut rooms = HashMap::new();
    let mut jobs = VoiceJobs::new(brain.config.rooms.rooms.len());
    let capacity = brain.config.rooms.rooms.len() * 4;
    for _ in 0..capacity - free {
        jobs.spawn(std::future::pending());
    }

    let start = Instant::now();
    let mut waiting = Vec::new();
    for i in 0..rejected_inputs {
        let (uid, age) = if rejected_inputs == 1 {
            ("denied".to_owned(), 4_000)
        } else {
            (
                format!("denied-{i}"),
                800 + 1600 * (rejected_inputs - i) as u64,
            )
        };
        let first = capture(&uid, age);
        brain.accept(first.clone(), &mut jobs, &mut rooms, &tx, false);
        if i < jobs.rooms {
            let (notice, reply) = entered.recv().await.unwrap();
            assert_eq!(notice.utterance_id, first.utterance_id);
            assert_eq!(notice.room_id, ROOM);
            assert_eq!(notice.capture_epoch, first.capture_epoch);
            if hold {
                waiting.push(reply);
            } else {
                reply.send(()).unwrap();
                assert!(jobs.tasks.join_next().await.unwrap()?.is_some());
            }
        } else {
            // With every receipt permit in use, only this optional RPC is lost.
            assert!(jobs.tasks.join_next().await.unwrap()?.is_none());
            assert!(entered.is_empty());
        }
        assert_eq!(brain.events.counts().unverified_wake, (i + 1) as u64);
        assert_eq!(script.reads.load(Ordering::Relaxed), i + 1);
        assert_eq!(script.played.load(Ordering::Relaxed), 0);
        assert_eq!(
            brain.active.admission.lock().unwrap().lanes[ROOM]
                .slots
                .available_permits(),
            ROOM_ADMISSIONS
        );
        assert_eq!(
            jobs.receipts.available_permits(),
            jobs.rooms - waiting.len()
        );
        assert!(!jobs.full());
    }
    if fill_last {
        assert_eq!(free, 1);
        jobs.spawn(std::future::pending());
        assert!(jobs.full());
    }

    // All preceding decisions are final. The new command has a fresh ID
    // and a disjoint time interval, even with multiple pending RPCs.
    let next = capture("time", 800);
    brain.accept(next.clone(), &mut jobs, &mut rooms, &tx, false);
    if brain.events.counts().queue_full == 0 {
        assert!(jobs.tasks.join_next().await.unwrap()?.is_none());
    }
    let counts = brain.events.counts();
    let reads = script.reads.load(Ordering::Relaxed);
    let played = script.played.load(Ordering::Relaxed);
    assert_eq!(start.elapsed(), Duration::ZERO);
    eprintln!(
        "AF644 capacity={capacity} free={free} held={hold} rejected={} queue_full={} reads={reads} admitted={} played={played} filled={fill_last}",
        counts.rejected, counts.queue_full, counts.admitted,
    );
    for reply in waiting {
        reply.send(()).unwrap();
        assert!(jobs.tasks.join_next().await.unwrap()?.is_some());
    }
    assert_eq!(jobs.receipts.available_permits(), jobs.rooms);
    assert!(entered.is_empty());
    assert_eq!(
        (counts.rejected, counts.failed),
        (rejected_inputs as u64, 0)
    );
    let outcome = match (counts.queue_full, reads, counts.admitted, played) {
        (0, n, 1, 1) if n == rejected_inputs + 1 => Outcome::Answered,
        (1, 1, 0, 0) => Outcome::QueueFull,
        unexpected => panic!("unexpected progress {unexpected:?}"),
    };
    // Replaying the same ID cannot recover a lost command or repeat a reply.
    brain.accept(next, &mut jobs, &mut rooms, &tx, false);
    assert_eq!(brain.events.counts().duplicate_captures, 1);
    assert_eq!(jobs.tasks.len(), capacity - free + usize::from(fill_last));
    jobs.tasks.shutdown().await;
    Ok(outcome)
}

#[tokio::test(start_paused = true)]
async fn af644_notice_pressure() -> Result<(), BrainError> {
    // Keep Tokio from auto-advancing during the household worker's local DB lookup.
    let run = async {
        assert_eq!(trial(1, Backlog::AnsweredReceipt).await?, Outcome::Answered);
        assert_eq!(trial(2, Backlog::HeldReceipt).await?, Outcome::Answered);
        assert_eq!(trial(1, Backlog::HeldReceipt).await?, Outcome::Answered);
        assert_eq!(trial(1, Backlog::AllReceiptsHeld).await?, Outcome::Answered);
        // An extra foreground task, unlike a held notice, really fills the set.
        assert_eq!(trial(1, Backlog::RealWork).await?, Outcome::QueueFull);
        Ok(())
    };
    let guard = async {
        let started = std::time::Instant::now();
        loop {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "notice test stalled"
            );
            tokio::task::yield_now().await;
        }
    };
    tokio::select! {
        result = run => result,
        () = guard => unreachable!(),
    }
}

#[tokio::test(start_paused = true)]
async fn af642_completed_and_cancelled_notices_are_bounded_and_reaped() {
    // Test the accounting boundary independently of recognizer timing.
    for rooms in [1, 4] {
        let mut jobs = VoiceJobs::new(rooms);
        for _ in 0..rooms * 4 - 1 {
            jobs.spawn(std::future::pending());
        }
        let mut finished = Vec::new();
        for _ in 0..rooms {
            let slots = Arc::clone(&jobs.receipts);
            finished.push(
                jobs.tasks
                    .spawn(async move { Some(slots.try_acquire_owned().unwrap()) }),
            );
        }
        while finished.iter().any(|task| !task.is_finished()) {
            tokio::task::yield_now().await;
        }
        assert_eq!(jobs.receipts.available_permits(), 0);
        assert!(Arc::clone(&jobs.receipts).try_acquire_owned().is_err());
        assert!(
            !jobs.full(),
            "finished replies still in the set cost no voice slot"
        );
        jobs.spawn(std::future::pending());
        assert!(jobs.full());
        for available in 1..=rooms {
            assert!(jobs.tasks.join_next().await.unwrap().unwrap().is_some());
            assert_eq!(jobs.receipts.available_permits(), available);
            assert!(
                jobs.full(),
                "reaping a receipt does not free a voice worker"
            );
        }
        jobs.tasks.shutdown().await;
        assert!(jobs.tasks.is_empty());
        let slots = Arc::clone(&jobs.receipts);
        let (ready, waiting) = oneshot::channel();
        jobs.tasks.spawn(async move {
            let permit = slots.try_acquire_owned().unwrap();
            ready.send(()).unwrap();
            std::future::pending::<()>().await;
            Some(permit)
        });
        waiting.await.unwrap();
        assert_eq!(jobs.receipts.available_permits(), rooms - 1);
        jobs.tasks.shutdown().await;
        assert_eq!(jobs.receipts.available_permits(), rooms);
    }
}
