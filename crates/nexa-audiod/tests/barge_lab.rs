//! Opt-in interruption and retained-audio benchmark for the validated synthetic bank.
//! Real local CPU inference; all audio I/O, speaker, and capture are simulated.
#![cfg(all(target_os = "linux", feature = "hardware"))]
#![allow(clippy::unwrap_used)]

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc as sync};
use std::time::{Duration, Instant};

use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::amp::Ma1260;
use nexa_audiod::hw::onnx::{OpenWakeWord, Silero, init_cpu};
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{
    AudioError, CaptureCounters, CaptureSource, DisabledShadow, VadEngine, WakeEngine,
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{AudioUtterance, Empty, SubscribeUtterancesRequest, UtteranceKind};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tokio_stream::StreamExt;
use tonic::Request;

#[path = "barge_lab/comparison.rs"]
mod comparison;
#[path = "barge_lab/robust.rs"]
mod robust;
#[path = "barge_lab/cancel.rs"]
mod sparse;
use comparison::Route;
#[path = "barge_lab/playback.rs"]
mod playback;
#[path = "barge_lab/signal.rs"]
mod signal;

// Pass owns and times one canceller per replay. Select its implementation
// here, without feeding any trial metadata into either DSP implementation.
#[derive(Clone, Copy, PartialEq)]
enum Filter {
    Sparse,
    Robust,
    Guarded,
    Predictive,
    Motion,
}

tokio::task_local! {
    static FILTER: Filter;
}

mod cancel {
    use super::{FILTER, Filter, robust, sparse};

    pub(super) enum Canceller {
        Sparse(sparse::Canceller),
        Robust(robust::Canceller),
    }

    impl Canceller {
        pub fn new() -> Self {
            match FILTER
                .try_with(|selected| *selected)
                .unwrap_or(Filter::Sparse)
            {
                Filter::Sparse => Self::Sparse(sparse::Canceller::new()),
                Filter::Robust => Self::Robust(robust::Canceller::new()),
                Filter::Guarded => Self::Robust(robust::Canceller::guarded()),
                Filter::Predictive | Filter::Motion => {
                    Self::Robust(robust::Canceller::predictive())
                }
            }
        }

        pub fn process(&mut self, mic: &mut [f32], previous_output: Option<&[f32]>) -> bool {
            match self {
                Self::Sparse(f) => f.process(mic, previous_output),
                Self::Robust(f) => f.process(mic, previous_output),
            }
        }
    }
}

#[tokio::test]
async fn filter_choice_is_local_to_the_requested_replay() {
    use cancel::Canceller;
    assert!(matches!(Canceller::new(), Canceller::Sparse(_)));
    for filter in [
        Filter::Robust,
        Filter::Guarded,
        Filter::Predictive,
        Filter::Motion,
    ] {
        FILTER
            .scope(filter, async {
                let Canceller::Robust(selected) = Canceller::new() else {
                    panic!("wrong canceller");
                };
                assert_eq!(selected.is_guarded(), filter != Filter::Robust);
                assert_eq!(
                    selected.is_predictive(),
                    matches!(filter, Filter::Predictive | Filter::Motion)
                );
            })
            .await;
    }
    assert!(matches!(Canceller::new(), Canceller::Sparse(_)));
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    samples: Vec<signal::Sample>,
    trials: Vec<signal::Trial>,
}

struct Source(mpsc::Receiver<Vec<f32>>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some(frame) = self.0.recv().await {
            assert_eq!(frame.len(), FRAME_SAMPLES);
            producer
                .push(&frame)
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        Ok(())
    }
    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Models {
    vad: Silero,
    wake: OpenWakeWord,
    inference: Duration,
    threshold: f32,
    threshold_frames: usize,
}
type Shared = Arc<Mutex<Models>>;

// Receive one permit per frame on the blocking inference thread. The next
// arrival proves all decisions for the preceding frame have completed,
// including observe_playback, even if the RPC receipt is still in flight.
struct Barrier {
    models: Shared,
    ready: mpsc::UnboundedSender<bool>,
    permit: sync::Receiver<()>,
}

impl VadEngine for Barrier {
    fn reset(&mut self) {
        self.models.lock().unwrap().vad.reset();
    }
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        // The production echo matcher precedes both stateful engines. Mark
        // what they actually saw without running a second detector.
        self.ready
            .send(samples.iter().all(|&x| x == 0.))
            .map_err(|_| AudioError::Unavailable)?;
        self.permit
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| AudioError::Unavailable)?;
        let mut models = self.models.lock().unwrap();
        let start = Instant::now();
        let p = models.vad.speech_probability(samples)?;
        models.inference += start.elapsed();
        Ok(p)
    }
}

struct Primary(Shared);
impl WakeEngine for Primary {
    fn reset(&mut self) {
        self.0.lock().unwrap().wake.reset();
    }
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let mut models = self.0.lock().unwrap();
        let start = Instant::now();
        let score = models.wake.wake_score(samples)?;
        models.inference += start.elapsed();
        if score >= models.threshold {
            models.threshold_frames += 1;
        }
        Ok(score)
    }
}

fn room() -> RoomDefinition {
    RoomDefinition {
        room_id: "escritorio".into(),
        name: "escritorio".into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: 1,
        default_light: None,
        default_climate: None,
        xvf_tuning: XvfTuning {
            pp_agc_max_gain: 16.,
            pp_attns_mode: 1,
            pp_attns_slope: 1.,
            pp_min_nn: 0.51,
        },
    }
}

async fn replay(models: &Shared, mut mix: signal::Mix<'_>, route: Route<'_>) -> Value {
    let mut pass = comparison::Pass::new(route);
    let threshold = {
        let mut m = models.lock().unwrap();
        m.vad.reset();
        m.wake.reset();
        m.inference = Duration::ZERO;
        m.threshold_frames = 0;
        m.threshold
    };
    let mut output = playback::Playback::new(&mix);
    let service = output.service.clone();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (send, source) = mpsc::channel(1);
    let (ready, mut arrived) = mpsc::unbounded_channel();
    let (release, permit) = sync::channel();
    let (stop, shutdown) = watch::channel(false);
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room(),
            Source(source),
            Barrier {
                models: models.clone(),
                ready,
                permit,
            },
            Primary(models.clone()),
            threshold,
        )
        .with_follow_up_window(Duration::ZERO)
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ),
    );
    let mut onset = None;
    let mut cost = None;
    for n in 0..mix.frames() {
        // Delays are at least one block. The microphone only references
        // packets already accepted by the simulated 24 kHz speaker.
        let frame = pass.frame(n, &mut mix, &mut output);
        let nonzero = frame.iter().any(|&x| x != 0.);
        send.send(frame).await.unwrap();
        mix.observe_vad(n, nonzero, arrived.recv().await.unwrap());
        output.advance(&mix, n).await;
        if let Some((at, when)) = output.interrupted
            && at == n * FRAME_SAMPLES
            && let Some((start, prior)) = onset
        {
            let engine = models.lock().unwrap().inference - prior;
            cost = Some((when.duration_since(start).as_micros(), engine.as_micros()));
        }
        if n == mix.source.onset / FRAME_SAMPLES {
            let prior = models.lock().unwrap().inference;
            onset = Some((Instant::now(), prior));
        }
        release.send(()).unwrap();
    }
    assert!(output.finished());
    // A separate parked sentinel makes the last submitted PCM a completed
    // decision. It is never allowed to open another capture.
    send.send(vec![0.; FRAME_SAMPLES]).await.unwrap();
    arrived.recv().await.unwrap();
    let threshold_frames = models.lock().unwrap().threshold_frames;
    let counts = loop {
        let mut snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let mic = snapshot.microphones.remove(0);
        assert_eq!(mic.recoveries, 0);
        assert_eq!(mic.frames_captured as usize, mix.frames() + 1);
        let wake = mic.wake.unwrap();
        if wake.selected <= wake.published + wake.dropped {
            break wake;
        }
        tokio::task::yield_now().await;
    };
    let mut first = None;
    for i in 0..counts.published {
        let u = events.next().await.unwrap().unwrap();
        assert_eq!(u.kind(), UtteranceKind::Command);
        if i == 0 {
            first = Some(u);
        }
    }
    stop.send_replace(true);
    release.send(()).unwrap();
    worker.await.unwrap().unwrap();
    pass.finish(
        &mix,
        first.as_ref(),
        json!({
            "stop_sample":output.interrupted.map(|(at,_)|at),
            "burst_us":cost.map(|(wall,_)|wall),
            "onnx_us":cost.map(|(_,engine)|engine),
            "threshold_frames":threshold_frames,"masked_frames":mix.masked_frames(),
            "guard_blocked":counts.guard_blocked_frames,"incomplete":counts.incomplete,
            "detected":counts.detected,"published":counts.published,"dropped":counts.dropped,
            "no_speech":counts.no_speech,"blocked":counts.playback_blocked_frames,
            "leading_speech_cut":first.as_ref().is_some_and(|u|u.leading_speech_cut),
        }),
    )
}

fn path(name: &str) -> PathBuf {
    PathBuf::from(env::var_os(name).unwrap())
}

async fn measure(
    models: &Shared,
    plan: &Plan,
    signals: &[signal::Signal],
    trial: &signal::Trial,
    route: Route<'_>,
) -> Value {
    let mix = signal::Mix::new(&plan.samples, signals, trial);
    tokio::time::timeout(Duration::from_secs(45), replay(models, mix, route))
        .await
        .unwrap()
}

#[tokio::test]
#[ignore = "Frozen synthetic playback pairs only. Use tests-v2/voice_lab/barge_lab.py"]
async fn synthetic_playback_interruption() {
    let plan: Plan = serde_json::from_reader(File::open(path("NEXA_BARGE_PLAN")).unwrap()).unwrap();
    let bank = path("NEXA_BARGE_BANK");
    init_cpu().unwrap();
    let mut vad = Silero::open(&path("NEXA_BARGE_VAD")).unwrap();
    let wake = OpenWakeWord::open(&path("NEXA_BARGE_WAKE")).unwrap();
    let threshold = env::var("NEXA_BARGE_THRESHOLD")
        .unwrap()
        .parse::<f32>()
        .unwrap();
    assert!((0.01..=1.0).contains(&threshold));
    let signals: Vec<_> = plan
        .samples
        .iter()
        .map(|s| s.load(&bank, &mut vad))
        .collect();
    let models = Arc::new(Mutex::new(Models {
        vad,
        wake,
        threshold,
        threshold_frames: 0,
        inference: Duration::ZERO,
    }));
    let mut out = BufWriter::new(File::create_new(path("NEXA_BARGE_RESULTS")).unwrap());
    let compare = env::var("NEXA_BARGE_CANCEL").is_ok_and(|x| x == "1");
    let filter = match env::var("NEXA_BARGE_FILTER").as_deref() {
        Ok("predictive") => Filter::Predictive,
        Ok("guarded") => Filter::Guarded,
        Ok("robust") => Filter::Robust,
        Ok("sparse") | Err(env::VarError::NotPresent) => Filter::Sparse,
        _ => panic!("unknown laboratory echo filter"),
    };
    let filter = match env::var("NEXA_BARGE_MOTION").as_deref() {
        Ok("1") if filter == Filter::Predictive => Filter::Motion,
        Err(env::VarError::NotPresent) => filter,
        _ => panic!("invalid motion observer"),
    };
    assert!(compare || filter == Filter::Sparse);
    assert!(!plan.trials.is_empty());
    for (index, t) in plan.trials.iter().enumerate() {
        let mut tape = Vec::new();
        let observed = measure(
            &models,
            &plan,
            &signals,
            t,
            Route::Baseline(compare.then_some(&mut tape)),
        )
        .await;
        let mut row = json!({"index":index,"observed":observed});
        if compare {
            match filter {
                Filter::Sparse => {}
                Filter::Robust => row["echo_filter"] = json!("causal_multipath_v2"),
                Filter::Guarded => row["echo_filter"] = json!("causal_guarded_multipath_v3"),
                Filter::Predictive | Filter::Motion => {
                    row["echo_filter"] = json!("causal_predictive_multipath_v4")
                }
            }
            let candidate = FILTER
                .scope(
                    filter,
                    measure(&models, &plan, &signals, t, Route::Live(&tape)),
                )
                .await;
            // Reuse the candidate observation only when both incoming PCM
            // and preceding speaker writes were identical for every frame.
            row["shadow"] = if candidate["cancel"]["same_input"].as_bool().unwrap() {
                Value::Null
            } else {
                FILTER
                    .scope(
                        filter,
                        measure(&models, &plan, &signals, t, Route::Shadow(&tape)),
                    )
                    .await
            };
            // A scope lost during replay must not produce an unobserved
            // predictive row under a request for motion evidence.
            for result in [&candidate, &row["shadow"]] {
                if !result.is_null() {
                    assert_eq!(
                        result["cancel"]["motion"].is_object(),
                        filter == Filter::Motion
                    );
                }
            }
            row["candidate"] = candidate;
        }
        writeln!(out, "{row}").unwrap();
    }
    out.flush().unwrap();
}
