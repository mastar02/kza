//! FJ1-R. A fresh simulated service per home, one reusable set of CPU models.
//! The caller subscribes and queries command tails while play() is running.
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nexa_audiod::arbiter::WakeArbiter;
use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::amp::Ma1260;
use nexa_audiod::hw::onnx::{OpenWakeWord, Parakeet, Silero};
use nexa_audiod::hw::simulation::Simulation;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow, zone_id};
use nexa_audiod::traits::{AudioError, ShadowStt, VadEngine, WakeEngine};
use nexa_audiod::wake_bank::WakeBank;
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{Empty, MicrophoneRoomStatus, MicrophonesSnapshot, ZoneState};
use serde_json::{Value, json};
use tokio::sync::{Notify, watch};
use tokio::task::JoinSet;
use tokio::time::{Instant, timeout};
use tonic::Request;

use crate::support::Result as LabResult;

#[path = "array/feed.rs"]
mod feed;
use feed::{Feed, Launch, Meter, micros};

const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];
const THRESHOLD: f32 = 0.40;
pub(super) type Service = AudioService<Ma1260, Simulation>;
pub(super) type Waves = [Arc<[f32]>; 4];

fn room(i: usize) -> RoomDefinition {
    RoomDefinition {
        room_id: ROOMS[i].into(),
        name: ROOMS[i].into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: (i + 1) as u8,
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

pub(super) fn service() -> Arc<Service> {
    let mut control = CaptureControl::restore(CaptureState::default(), true)
        .unwrap_or_else(|_| panic!("FJ1 invalid initial capture state"));
    control
        .acknowledge_resumed(0)
        .unwrap_or_else(|_| panic!("FJ1 invalid initial epoch"));
    let zones = ROOMS.into_iter().enumerate().map(|(i, id)| ZoneState {
        zone_id: zone_id(id),
        room_id: id.into(),
        ma1260_zone: (i + 1) as u32,
        ..Default::default()
    });
    Arc::new(
        AudioService::new(
            Arc::new(Mutex::new(control)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            zones,
        )
        .unwrap_or_else(|_| panic!("FJ1 invalid simulated zones")),
    )
}

struct Models<V, W> {
    vad: Arc<Mutex<V>>,
    bank: Arc<Mutex<WakeBank<W>>>,
}

impl<V, W: WakeEngine> Models<V, W> {
    fn new(vad: V, primary: W, extra: Option<[W; 2]>) -> Self {
        Self {
            vad: Arc::new(Mutex::new(vad)),
            bank: Arc::new(Mutex::new(WakeBank::new(primary, extra))),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Prefix {
    Original,
    #[cfg(feature = "journey-late-prefix")]
    Margin,
}

impl Prefix {
    fn schema(self) -> &'static str {
        match self {
            Self::Original => "nexa-synthetic-journey-r1",
            #[cfg(feature = "journey-late-prefix")]
            Self::Margin => "nexa-synthetic-journey-lp5-b-r1",
        }
    }
}

struct Sessions<V, W, S> {
    prefix: Prefix,
    rooms: [Models<V, W>; 4],
    verifier: Arc<Mutex<S>>,
    serial: tokio::sync::Mutex<()>,
}

pub(super) struct Rig(Sessions<Silero, OpenWakeWord, Parakeet>);

impl Rig {
    // The launcher authenticates the assets and initializes CPU ORT.
    pub(super) fn open(models: &Path, prefix: Prefix) -> LabResult<Self> {
        let open = |desk: bool| -> Result<_, AudioError> {
            let vad = Silero::open(&models.join("vad/silero_vad.onnx"))?;
            let wake = || OpenWakeWord::open(&models.join("wakeword/nexa.onnx"));
            let primary = wake()?;
            let extra = if desk { Some([wake()?, wake()?]) } else { None };
            Ok(Models::new(vad, primary, extra))
        };
        let verifier = Parakeet::open(&models.join("stt/nemo-parakeet-tdt-0.6b-v3"))?;
        Ok(Self(Sessions {
            prefix,
            rooms: [open(true)?, open(false)?, open(false)?, open(false)?],
            verifier: Arc::new(Mutex::new(verifier)),
            serial: tokio::sync::Mutex::new(()),
        }))
    }

    pub(super) fn schema(&self) -> &'static str {
        self.0.prefix.schema()
    }

    pub(super) async fn play(&self, service: Arc<Service>, waves: Waves) -> LabResult<Value> {
        self.0.play(service, waves).await
    }
}

// All model calls, including resets, occur inside RoomPipeline's blocking jobs.
struct Vad<V>(Arc<Mutex<V>>);

impl<V: VadEngine> VadEngine for Vad<V> {
    fn reset(&mut self) {
        self.0
            .lock()
            .unwrap_or_else(|_| panic!("FJ1 VAD lock"))
            .reset();
    }

    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        self.0
            .lock()
            .map_err(|_| AudioError::Unavailable)?
            .speech_probability(pcm)
    }
}

struct Wake<W> {
    bank: Arc<Mutex<WakeBank<W>>>,
    extra: Option<f32>,
    meter: Arc<Meter>,
}

impl<W: WakeEngine> WakeEngine for Wake<W> {
    fn reset(&mut self) {
        self.bank
            .lock()
            .unwrap_or_else(|_| panic!("FJ1 wake lock"))
            .reset();
        self.extra = None;
        self.meter.ready.notify_one();
    }

    fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        let mut bank = self.bank.lock().map_err(|_| AudioError::Unavailable)?;
        let started = std::time::Instant::now();
        let primary = bank.wake_score(pcm)?;
        self.extra = bank.additional_score();
        self.meter
            .inferred(primary, self.extra, started.elapsed())?;
        Ok(primary)
    }

    fn additional_score(&self) -> Option<f32> {
        self.extra
    }
}

struct Verifier<S> {
    engine: Arc<Mutex<S>>,
    drained: Arc<Notify>,
}

impl<S: ShadowStt> ShadowStt for Verifier<S> {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, pcm: &[f32]) -> Result<String, AudioError> {
        self.engine
            .lock()
            .map_err(|_| AudioError::Unavailable)?
            .transcribe(pcm)
    }
}

impl<S> Drop for Verifier<S> {
    fn drop(&mut self) {
        // A cancelled verifier can still own the native model in spawn_blocking.
        // The per-case wrapper outlives that job, even if it was still queued.
        self.drained.notify_one();
    }
}

async fn snapshot(service: &Service) -> LabResult<MicrophonesSnapshot> {
    Ok(service
        .get_microphones(Request::new(Empty {}))
        .await?
        .into_inner())
}

impl<V: VadEngine + 'static, W: WakeEngine + 'static, S: ShadowStt + 'static> Sessions<V, W, S> {
    async fn play(&self, service: Arc<Service>, waves: Waves) -> LabResult<Value> {
        let frames = feed::validate(&waves)?;
        let _exclusive = self.serial.lock().await;
        // A brand-new service already lists all configured zones as Waiting.
        let before = snapshot(&service).await?;
        if before
            .microphones
            .iter()
            .any(|m| m.frames_captured != 0 || m.recoveries != 0 || m.wake.is_some())
        {
            return Err("FJ1 requires a new service per case".into());
        }

        let arbiter = WakeArbiter::default();
        let launch = Arc::new(Launch::new());
        let meters: [Arc<Meter>; 4] = Default::default();
        let drained = Arc::new(Notify::new());
        let shadow = Arc::new(SharedShadow::new(Verifier {
            engine: self.verifier.clone(),
            drained: drained.clone(),
        }));
        let (stop, shutdown) = watch::channel(false);
        let mut workers = JoinSet::new();
        for (i, pcm) in waves.into_iter().enumerate() {
            let pipe = RoomPipeline::new(
                &room(i),
                Feed::new(launch.clone(), meters[i].clone(), pcm),
                Vad(self.rooms[i].vad.clone()),
                Wake {
                    bank: self.rooms[i].bank.clone(),
                    extra: None,
                    meter: meters[i].clone(),
                },
                THRESHOLD,
            )
            .with_arbiter(arbiter.clone());
            // Use the production capture policy except in the isolated
            // replay that compares the historical late-prefix algorithms.
            #[cfg(not(feature = "journey-late-prefix"))]
            let pipe = pipe.with_quiet_context();
            #[cfg(feature = "journey-late-prefix")]
            let pipe = match self.prefix {
                Prefix::Original => pipe,
                Prefix::Margin => pipe.with_lab_late_prefix(),
            };
            workers.spawn(pipe.run(service.clone(), shadow.clone(), shutdown.clone()));
        }
        drop(shadow);
        let clock = tokio::select! {
            result = launch.observe(frames) => result,
            _ = workers.join_next() => Err("FJ1 worker ended during capture".into()),
        };
        let stopped = Instant::now();
        stop.send_replace(true);
        let failed = timeout(Duration::from_secs(5), async {
            let mut failed = false;
            while let Some(result) = workers.join_next().await {
                failed |= !matches!(result, Ok(Ok(())));
            }
            drained.notified().await;
            failed
        })
        .await?;
        if failed {
            return Err("FJ1 worker failed".into());
        }

        let first_end = clock?;
        let after = snapshot(&service).await?;
        let all = &after.microphones;
        if all.len() != ROOMS.len() {
            return Err("FJ1 missing rooms".into());
        }
        let mut rooms = Vec::new();
        for (i, id) in ROOMS.iter().enumerate() {
            let mic = all
                .iter()
                .find(|m| m.room_id == *id)
                .ok_or("FJ1 missing microphone")?;
            rooms.push(meters[i].report(mic, frames, i == 0)?);
        }
        let wait = stopped.duration_since(first_end);
        Ok(json!({
            "frames":frames, "rooms":rooms,
            "subscribers_at_start":before.command_subscribers,
            "subscribers_at_stop":after.command_subscribers,
            "eof_wait_us":micros(wait), "eof_timeout":wait >= Duration::from_secs(2),
            "shutdown_us":micros(stopped.elapsed()),
        }))
    }
}

#[cfg(test)]
#[path = "array/tests.rs"]
mod tests;
