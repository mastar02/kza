//! RW3. Exercise the actual private review consumer on Tokio's paused clock.
mod metrics;
mod overlap;
mod rv440;
pub(in crate::pipeline::review) mod rv442;
pub(in crate::pipeline::review) mod rv443;
mod rw14;
mod rw15;
mod rw16;
mod rw17;
mod rw19;
mod rw21;
mod rw22;
mod rw27;
mod rw4;
pub(in crate::pipeline::review) mod rw5;
pub(in crate::pipeline::review) mod rw7;
mod rw80;
use super::{all_present, pair::Session, *};
use crate::{
    BrainError, Dependencies,
    clients::{MlClient, StreamOf, UdsAudio, channel},
};
use futures_util::FutureExt;
use nexa_config::{LoadedBundle, NexaConfig, RoomsConfig};
use nexa_proto::{
    pair::{incomplete::seal as seal_incomplete, seal},
    v1::{
        self, AmbientControlStatus, ReviewGrant, ReviewIncomplete, TranscribeResponse,
        audio_service_client::AudioServiceClient,
    },
};
use serde_json::{Value, json};
use tokio::time::{advance, sleep_until};
use zeroize::Zeroizing;

const ROOMS: [&str; 4] = ["living", "hall", "cocina", "escritorio"];
const STAGES: [&str; 4] = ["padding", "second", "cpu", "signal"];
const CPU: usize = 2;
const DIRECT: &str = "command";
const FOLLOW: &str = "follow_up";
const CUT: &str = "incomplete";
const TALK: &str = "conversation";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Clip {
    kind: &'static str,
    room: usize,
    ms: u64,
    due: u64,
}

impl Clip {
    fn new(i: usize, kind: &'static str, due: u64) -> Self {
        let offset = i as u64 * 80;
        let ms = match kind {
            DIRECT => 800 + offset,
            CUT => 5080 + offset,
            TALK => 2880 + offset,
            _ => unreachable!(),
        };
        Self {
            kind,
            room: i % 4,
            ms,
            due,
        }
    }

    // Different synthetic lengths make every RPC attributable without
    // recording its payload. No identifiers or labels enter the consumer.
    fn matches(&self, stage: usize, samples: usize) -> bool {
        let original = self.ms as usize * 16;
        match stage {
            0 => {
                self.kind == DIRECT
                    && [160usize, 320]
                        .into_iter()
                        .any(|p| samples == original + p * 16)
            }
            1 => samples == original + 8000,
            _ => samples == original,
        }
    }

    fn jobs(&self, stage: usize) -> usize {
        match stage {
            0 if self.kind == DIRECT => 2,
            0 => 0,
            3 if self.kind == DIRECT => 4,
            3 => 3,
            _ => 1,
        }
    }
}

#[derive(Debug)]
struct Call {
    row: usize,
    stage: usize,
    start: Instant,
    due: Instant,
    end: Instant,
    result: &'static str,
}

#[derive(Debug)]
struct Lane {
    clips: Vec<Clip>,
    cost: [u64; 4],
    residual: bool,
    calls: Mutex<Vec<Call>>,
}

struct Running<'a> {
    lane: &'a Lane,
    slot: usize,
    outcome: &'static str,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        let mut calls = self.lane.calls.lock().unwrap();
        // A virtual CPU and a nested AMBIENT call can end in either order.
        let call = &mut calls[self.slot];
        assert_eq!(call.result, "running");
        call.end = Instant::now();
        call.result = self.outcome;
        rw5::record(call);
    }
}

#[tonic::async_trait]
impl MlClient for Lane {
    async fn transcribe(
        &self,
        mut request: TranscribeRequest,
    ) -> Result<TranscribeResponse, Status> {
        let pcm = Zeroizing::new(std::mem::take(&mut request.pcm_f32le));
        let stage = match request.mode() {
            SttMode::Command => 0,
            SttMode::Ambient => 1,
            SttMode::Review => CPU,
            SttMode::SignalTrial => 3,
            _ => panic!("unexpected review mode"),
        };
        assert_eq!(request.include_wake_rates, stage == CPU);
        assert_eq!(
            request.include_trial_voice,
            request.mode() == nexa_proto::v1::SttMode::SignalTrial
        );
        let samples = pcm.len() / 4;
        let recipe = request.spanish_pair_recipe;
        drop(pcm);
        drop(request);
        let mut matches = self
            .clips
            .iter()
            .enumerate()
            .filter(|(_, c)| c.matches(stage, samples));
        let row = matches.next().unwrap().0;
        assert!(matches.next().is_none());
        let start = Instant::now();
        let base = rw21::cost(self.cost[stage], stage, self.clips[row].kind);
        let row = rw27::row(stage, row);
        let (busy, due, slot) = {
            let mut calls = self.calls.lock().unwrap();
            let busy = self.residual
                && stage == CPU
                && calls
                    .iter()
                    .any(|c| c.stage == CPU && c.result == "dropped" && c.due > start);
            let due = start + Duration::from_millis(base + rw22::extra(recipe, busy));
            calls.push(Call {
                row,
                stage,
                start,
                due,
                end: start,
                result: "running",
            });
            (busy, due, calls.len() - 1)
        };
        let mut guard = Running {
            lane: self,
            slot,
            outcome: "dropped",
        };
        if busy {
            guard.outcome = "busy";
            // Same refusal as ReviewWhisper._operation before model access.
            return Err(Status::resource_exhausted("review busy"));
        }
        if stage == CPU {
            overlap::cpu_wait(start, due).await;
        } else {
            sleep_until(due).await;
        }
        guard.outcome = "done";
        Ok(TranscribeResponse {
            text: "ensayo".into(),
            compression_ratio: 1.0,
            avg_logprob: -0.2,
            no_speech_prob: 0.1,
            model_id: if stage == CPU {
                "whisper-large-v3-int8-cpu"
            } else {
                "whisper-v3-turbo"
            }
            .into(),
            ..Default::default()
        })
    }

    async fn synthesize(
        &self,
        _: v1::SynthesizeRequest,
    ) -> Result<StreamOf<Result<v1::TtsAudioChunk, Status>>, Status> {
        unreachable!()
    }
    async fn embed_speaker(
        &self,
        _: v1::EmbedSpeakerRequest,
    ) -> Result<v1::SpeakerEmbeddingResponse, Status> {
        unreachable!()
    }
    async fn embed_text(
        &self,
        _: v1::EmbedTextRequest,
    ) -> Result<v1::BatchEmbeddingResponse, Status> {
        unreachable!()
    }
}

#[derive(Debug)]
struct Virtual(Instant);

impl Clock for Virtual {
    fn now(&self) -> i64 {
        1_800_000_000_000 + self.monotonic().as_millis() as i64
    }
    fn monotonic(&self) -> Duration {
        self.0.elapsed()
    }
}

async fn open(dir: &std::path::Path, lane: Arc<dyn MlClient>) -> Result<Arc<Brain>, BrainError> {
    let mut core = NexaConfig::from_toml_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../config/nexa/nexa.toml"
    )))?;
    core.paths.data_dir = dir.join("data");
    core.paths.runtime_dir = dir.join("run");
    core.paths.secrets_dir = dir.join("secrets");
    let config = LoadedBundle {
        core,
        rooms: RoomsConfig::load_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../config/nexa/rooms.example.toml"
        ))?,
        ha_controls: Default::default(),
    };
    let clock = Arc::new(Virtual(Instant::now()));
    let brain = Brain::open(
        config,
        Dependencies {
            audio: Arc::new(UdsAudio(AudioServiceClient::new(channel(
                &dir.join("unused.sock"),
            )))),
            ml: lane,
            clock: clock.clone(),
            memory: None,
            home: None,
        },
    )
    .await?;
    let revision = brain.review.status(brain.now()).await.revision;
    brain
        .review
        .configure(all_present(&revision), clock)
        .await
        .unwrap();
    Ok(brain)
}

fn utterance_id(i: usize) -> String {
    format!("5f80a145-b96e-426c-8b5c-{i:012x}")
}

fn admit(brain: &Brain, session: &mut Session, grant: &ReviewGrant, i: usize, clip: Clip) {
    assert!(deliver(brain, session, grant, i, clip));
}

// RW27 can exhaust the budget for an optional opposite channel. All
// earlier calendars still require the attachment on every direct command.
fn deliver(
    brain: &Brain,
    session: &mut Session,
    grant: &ReviewGrant,
    i: usize,
    clip: Clip,
) -> bool {
    let review = &brain.review;
    let now = brain.now();
    let samples = clip.ms as usize * 16;
    let room = ROOMS[clip.room];
    let id = utterance_id(i);
    let clear = AmbientControlStatus::default();
    if clip.kind == CUT {
        let before = review.lock().last_live;
        let msg = seal_incomplete(
            grant,
            ReviewIncomplete {
                room_id: room.into(),
                utterance_id: id,
                audio_start_bound_unix_ms: now - clip.ms,
                captured_at_unix_ms: now - 5000,
                vad_voice_ms: 240,
                ..Default::default()
            },
            &vec![0.0625; samples],
        )
        .unwrap();
        assert!(session.accept_incomplete(msg, &clear, || brain.now()));
        assert_eq!(review.lock().last_live, before);
        return true;
    }

    let energy = [2048u64, 1024].map(|s| s * s * samples as u64).to_vec();
    let u = AudioUtterance {
        room_id: room.into(),
        utterance_id: id,
        sample_rate: 16_000,
        audio_start_bound_unix_ms: now - clip.ms,
        captured_at_unix_ms: now - clip.ms + 80,
        kind: match clip.kind {
            DIRECT => UtteranceKind::Command,
            FOLLOW => UtteranceKind::FollowUp,
            TALK => UtteranceKind::Ambient,
            _ => unreachable!(),
        }
        .into(),
        follow_up_of: if clip.kind == FOLLOW {
            utterance_id(i - 1)
        } else {
            String::new()
        },
        speech_ratio: 1.0,
        pcm_f32le: 0.0625_f32.to_le_bytes().repeat(samples),
        channels: Some(v1::ChannelComparison {
            live_channel: Some(0),
            voice_frames: (samples / 1280) as u32,
            energy: energy.clone(),
            voice_energy: energy,
            background_energy: vec![0; 2],
            clipped_samples: vec![0; 2],
            zero_frames: vec![0; 2],
            ..Default::default()
        }),
        ..Default::default()
    };
    if matches!(clip.kind, DIRECT | FOLLOW) {
        review.attempt(&u, now);
        review.activity();
        if clip.kind == FOLLOW {
            review.annotate(&u, "ensayo", false, now);
            return true;
        }
        review.retain(&u, "ensayo", now);
        review.annotate(&u, "ensayo", true, now);
        let Some(delivery) = session.next().now_or_never() else {
            return false;
        };
        let fetch = delivery.unwrap();
        assert_eq!(fetch.utterance_id, u.utterance_id);
        let other = Zeroizing::new((-1024i16).to_le_bytes().repeat(samples));
        assert!(session.accept(seal(&fetch, other).unwrap(), &clear, now));
    } else {
        let generation = review.lock().generation.clone();
        assert!(review.speech(
            &u,
            now,
            &generation,
            Speech {
                text: "ensayo",
                vector: &[],
                model: "",
                control: 0,
                interrupted: false,
                reliable: false,
            },
            None
        ));
    }
    true
}

struct Run {
    clips: Vec<Clip>,
    calls: Vec<Call>,
    arrivals: Vec<Instant>,
    cutoff: Instant,
    failures: Vec<Option<String>>,
}

async fn simulate(
    clips: Vec<Clip>,
    seconds: u64,
    cpu: u64,
    signal: u64,
    residual: bool,
) -> Result<Run, BrainError> {
    // The unmodified consumer clocks the outer start, not the nested one.
    // Reject unsupported calendars before any admission, never use future
    // service times to select a job. metrics::verify checks interruptions too.
    if overlap::enabled() {
        assert!(Duration::from_millis(cpu) >= 2 * MIN_GAP, "RW12 CPU budget");
    }
    let lane = Arc::new(Lane {
        clips,
        cost: [215, 215, cpu, signal],
        residual,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let cutoff = start + Duration::from_secs(seconds);
    let mut arrivals = Vec::new();

    let feed = async {
        for tick in 0..seconds {
            sleep_until(start + Duration::from_secs(tick)).await;
            rw5::pulse(&brain.review, tick);
            let grant = session.renew(&clear, brain.now()).unwrap();
            while let Some(&clip) = lane.clips.get(arrivals.len()) {
                if tick < clip.due {
                    break;
                }
                admit(&brain, &mut session, &grant, arrivals.len(), clip);
                arrivals.push(Instant::now());
            }
            if arrivals.len() == lane.clips.len() {
                break;
            }
        }
        sleep_until(cutoff + Duration::from_secs(600)).await;
        brain.shutdown();
    };
    // If a delivery and an RPC complete at the same instant the delivery wins.
    tokio::join!(biased; feed, overlap::consumer(&brain));
    assert_eq!(arrivals.len(), lane.clips.len());
    let calls = std::mem::take(&mut *lane.calls.lock().unwrap());
    let failures = metrics::verify(&brain, &lane.clips, &calls, &arrivals);
    Ok(Run {
        clips: lane.clips.clone(),
        calls,
        arrivals,
        cutoff,
        failures,
    })
}

#[tokio::test(start_paused = true)]
async fn rw3_incomplete_notifications_preserve_a_direct_comparison_in_idle_time()
-> Result<(), BrainError> {
    // RW4. Repeat exactly the same arrivals even if the consumer changes.
    for arrivals in [[13, 22, 31, 40], [9, 11, 18, 21]] {
        let plan = (0..5)
            .map(|i| {
                if i == 0 {
                    Clip::new(0, DIRECT, 0)
                } else {
                    Clip::new(i, CUT, arrivals[i - 1])
                }
            })
            .collect();
        let run = simulate(plan, 90, 4300, 290, false).await?;
        let cpu = run
            .calls
            .iter()
            .filter(|c| c.row == 0 && c.stage == CPU)
            .map(|c| c.result)
            .collect::<Vec<_>>();
        let starts = run
            .calls
            .iter()
            .filter(|c| c.row == 0 && c.stage == CPU)
            .map(|c| (c.start - run.arrivals[0]).as_millis())
            .collect::<Vec<_>>();
        eprintln!(
            "RW4 incomplete_s={arrivals:?} direct_start_ms={starts:?} direct_cpu={cpu:?} cause={:?}",
            run.failures[0]
        );
        assert_eq!(starts, [8000]);
        assert_eq!(cpu, ["done"]);
        assert!(run.failures.iter().all(Option::is_none));
        assert_eq!(run.calls.len(), 8 + 4 * 5);
        assert!(run.calls.iter().all(|c| c.result == "done"));
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw3_timeout_is_terminal_and_does_not_cost_the_other_passes() -> Result<(), BrainError> {
    let run = simulate(vec![Clip::new(0, DIRECT, 0)], 40, 19000, 400, false).await?;
    assert_eq!(run.failures[0].as_deref(), Some("timeout"));
    assert_eq!(run.calls.iter().filter(|c| c.result == "done").count(), 7);
    Ok(())
}

fn grid() -> Vec<(&'static str, u64, u64, u64)> {
    let mut rows = Vec::new();
    for shape in ["even", "together", "burst"] {
        for period in [20u64, 10, 6] {
            for cpu in [4300, 4600] {
                for signal in [290, 400] {
                    rows.push((shape, period, cpu, signal));
                }
            }
        }
    }
    rows
}

fn arrivals(shape: &str, period: u64) -> Vec<Clip> {
    (0..24)
        .map(|i| {
            let slot = i as u64;
            let base = (slot / 3) * 3 * period;
            let due = match shape {
                "even" => slot * period,
                "together" => base,
                _ => base + slot % 3,
            };
            Clip::new(i, [DIRECT, CUT, TALK][i % 3], due)
        })
        .collect()
}

#[tokio::test(start_paused = true)]
#[ignore = "RW3 synthetic capacity grid; prints aggregate JSON only"]
async fn rw3_service_curve() -> Result<(), BrainError> {
    for (shape, period, cpu, signal) in grid() {
        let clips = arrivals(shape, period);
        let run = simulate(clips, 24 * period, cpu, signal, true).await?;
        let report = metrics::summary(&run, shape, period, cpu, signal);
        eprintln!("RW3={report}");
    }
    Ok(())
}
