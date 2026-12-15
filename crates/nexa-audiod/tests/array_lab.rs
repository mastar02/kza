//! Replay a registered synthetic utterance through four real RoomPipeline instances.
//! Only array_lab.py constructs the plan. No hardware, sockets, models or actions.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc as sync};
use std::time::{Duration, Instant};

use nexa_audiod::arbiter::WakeArbiter;
use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::dsp::{FRAME_SAMPLES, frame_rms};
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::{amp::Ma1260, simulation::Simulation};
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{
    AudioError, CaptureCounters, CaptureSource, DisabledShadow, VadEngine, WakeEngine,
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{Empty, SubscribeUtterancesRequest, UtteranceKind};
use ring::digest::{SHA256, digest};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_stream::StreamExt;
use tonic::Request;

const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    samples: Vec<Sample>,
    profiles: BTreeMap<String, Profile>,
    trials: Vec<Trial>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    id: String,
    sha256: String,
    onset: usize,
    end: usize,
    samples: usize,
}

impl Sample {
    fn load(&self, bank: &Path) -> Vec<f32> {
        let id = self.id.as_bytes();
        assert!(
            id.len() == 12
                && id.starts_with(b"tune-")
                && matches!(id[5], b'0'..=b'2')
                && id[6] == b'-'
                && id[7..10].iter().all(u8::is_ascii_digit)
                && id.ends_with(b"-0")
        );
        let file = bank.join(format!("{}.wav", self.id));
        assert!(file.is_file() && !file.is_symlink());
        let bytes = std::fs::read(file).unwrap();
        let hash = digest(&SHA256, &bytes);
        assert_eq!(self.sha256.len(), 64);
        for (pair, byte) in self
            .sha256
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .zip(hash.as_ref())
        {
            assert_eq!(
                u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap(),
                *byte
            );
        }
        let mut wav = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        let spec = wav.spec();
        assert_eq!(
            (spec.sample_rate, spec.channels, spec.bits_per_sample),
            (16_000, 1, 16)
        );
        let pcm: Vec<_> = wav
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.)
            .collect();
        assert_eq!(pcm.len(), self.samples);
        assert!(self.samples.is_multiple_of(FRAME_SAMPLES));
        assert!(
            self.onset >= 16 * FRAME_SAMPLES
                && self.onset < self.end
                && self.end + 66 * FRAME_SAMPLES <= self.samples
        );
        pcm
    }
}

// All factors are integer thousandths. A role is relative to the synthetic
// source; changing a room name must not change the digitized signal.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    signal: [u16; 4],
    gain: [u16; 4],
    delay: [usize; 4],
    wake: [usize; 4],
    score: [u16; 4],
    hit: Option<usize>,
    loss: Option<usize>,
    shared_noise: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    sample: usize,
    profile: String,
    rotation: usize,
    order: [usize; 4],
    seed: u32,
}

struct Input {
    pcm: Vec<f32>,
    voiced: Vec<bool>,
    trigger: usize,
    score: f32,
}

impl Input {
    // Retain only the aggregate levels of the synthetic mixtures. The first
    // 16 frames precede speech on every registered channel, even after delay.
    fn levels(&self) -> Value {
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f64;
        let mut count = 0_usize;
        for (frame, &speech) in self
            .pcm
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .zip(&self.voiced)
        {
            let level = frame_rms(frame);
            peak = peak.max(level);
            if speech {
                energy += f64::from(level).powi(2);
                count += 1;
            }
        }
        let ppm = |v: f64| (v * 1_000_000.).round() as u64;
        json!({
            "frames": self.voiced.len(),
            "trigger": self.trigger,
            "voice_frames": count,
            "voice_rms_ppm": ppm((energy/count.max(1) as f64).sqrt()),
            "peak_rms_ppm": ppm(f64::from(peak)),
            "background_rms_ppm": ppm(f64::from(frame_rms(&self.pcm[..16*FRAME_SAMPLES]))),
        })
    }
}

fn synthesize(sample: &Sample, source: &[f32], p: &Profile, role: usize, seed: u32) -> Input {
    let delay = p.delay[role];
    let trigger = sample.onset / FRAME_SAMPLES + delay + p.wake[role];
    let count = if p.loss == Some(role) {
        trigger + 5
    } else {
        source.len() / FRAME_SAMPLES
    };
    let gain = f32::from(p.gain[role]) / 1000.;
    let signal = f32::from(p.signal[role]) / 1000.;
    let mut rng = seed
        .wrapping_add(if p.shared_noise { 0 } else { role as u32 })
        .max(1);
    let mut pcm = Vec::with_capacity(count * FRAME_SAMPLES);
    let mut voiced = Vec::with_capacity(count);
    let silence = [0.; FRAME_SAMPLES];
    for n in 0..count {
        let frame = n.checked_sub(delay).map_or(silence.as_slice(), |i| {
            &source[i * FRAME_SAMPLES..(i + 1) * FRAME_SAMPLES]
        });
        let impact = p.hit == Some(role) && (trigger..trigger + 2).contains(&n);
        // This is a proxy label from the unperturbed source, not a test of
        // a trained VAD. The artificial impact must not label itself speech.
        let from = n.saturating_sub(delay) * FRAME_SAMPLES;
        let in_source = from < sample.end && from + FRAME_SAMPLES > sample.onset;
        voiced.push(signal > 0. && !impact && in_source && frame_rms(frame) >= 0.003);
        for x in frame {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let sign = if rng & 1 == 0 { 1. } else { -1. };
            let mixed = if impact {
                sign * 0.32
            } else {
                x * signal + sign * 0.002
            };
            pcm.push((gain * mixed).clamp(-1., 1.));
        }
    }
    assert!(trigger + 1 < count);
    Input {
        pcm,
        voiced,
        trigger,
        score: f32::from(p.score[role]) / 1000.,
    }
}

struct Source {
    pcm: Vec<f32>,
    disconnect: oneshot::Receiver<()>,
    stopped: Option<oneshot::Sender<()>>,
}

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        for frame in self.pcm.as_chunks::<FRAME_SAMPLES>().0 {
            producer
                .push(frame)
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        // Remain live until the test explicitly pulls a transport or shuts down.
        let _ = (&mut self.disconnect).await;
        Err(AudioError::Unavailable)
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        if let Some(tx) = self.stopped.take() {
            let _ = tx.send(());
        }
        Ok(())
    }
}

// The call at n+1 is strictly after RoomPipeline has processed n, including
// arbitration. A notification from the end of inference on n would race that
// decision. Only blocking workers wait here; the Tokio driver stays runnable.
struct BarrierVad {
    voiced: Vec<bool>,
    index: usize,
    ready: mpsc::UnboundedSender<usize>,
    step: sync::Receiver<()>,
}

impl VadEngine for BarrierVad {
    fn speech_probability(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        let n = self.index;
        self.index += 1;
        self.ready.send(n).map_err(|_| AudioError::Unavailable)?;
        if self.index < self.voiced.len() {
            self.step
                .recv_timeout(Duration::from_secs(5))
                .map_err(|_| AudioError::Unavailable)?;
        }
        Ok(if self.voiced[n] { 1. } else { 0. })
    }
}

struct TimedWake {
    index: usize,
    trigger: usize,
    score: f32,
}

impl WakeEngine for TimedWake {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        let hit = self.index == self.trigger;
        self.index += 1;
        Ok(if hit { self.score } else { 0. })
    }
}

struct Driver {
    last: usize,
    step: sync::Sender<()>,
    ready: mpsc::UnboundedReceiver<usize>,
    fault: Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>,
    shutdown: watch::Sender<bool>,
    worker: tokio::task::JoinHandle<()>,
}

type Service = AudioService<Ma1260, Simulation>;

impl Driver {
    fn spawn(id: usize, input: Input, service: Arc<Service>, arbiter: WakeArbiter) -> Self {
        let room = RoomDefinition {
            room_id: ROOMS[id].into(),
            name: ROOMS[id].into(),
            mic_usb_port: None,
            mic_serial: None,
            mic_channel: 0,
            ma1260_zone: (id + 1) as u8,
            default_light: None,
            default_climate: None,
            xvf_tuning: XvfTuning {
                pp_agc_max_gain: 16.,
                pp_attns_mode: 1,
                pp_attns_slope: 1.,
                pp_min_nn: 0.51,
            },
        };
        let (step, wait) = sync::channel();
        let (arrive, ready) = mpsc::unbounded_channel();
        let (fault, disconnect) = oneshot::channel();
        let (stopped, retired) = oneshot::channel();
        let (shutdown, stop) = watch::channel(false);
        let last = input.voiced.len() - 1;
        let pipe = RoomPipeline::new(
            &room,
            Source {
                pcm: input.pcm,
                disconnect,
                stopped: Some(stopped),
            },
            BarrierVad {
                voiced: input.voiced,
                index: 0,
                ready: arrive,
                step: wait,
            },
            TimedWake {
                index: 0,
                trigger: input.trigger,
                score: input.score,
            },
            0.4,
        )
        .with_arbiter(arbiter)
        .with_follow_up_window(Duration::ZERO);
        let worker = tokio::spawn(async move {
            pipe.run(service, Arc::new(SharedShadow::new(DisabledShadow)), stop)
                .await
                .unwrap();
        });
        Self {
            last,
            step,
            ready,
            fault: Some((fault, retired)),
            shutdown,
            worker,
        }
    }

    async fn advance(&mut self, n: usize, lose: bool) {
        if n >= self.last {
            return;
        }
        self.step.send(()).unwrap();
        assert_eq!(self.ready.recv().await, Some(n + 1));
        if lose && n + 1 == self.last {
            let (disconnect, retired) = self.fault.take().unwrap();
            disconnect.send(()).unwrap();
            // Stop is reached only once the processing future and its claim
            // have exited. Do not let another role race the withdrawal.
            retired.await.unwrap();
            self.shutdown.send_replace(true);
        }
    }
}

async fn replay(t: &Trial, profile: &Profile, sample: &Sample, pcm: &[f32]) -> Value {
    let mut order = t.order;
    order.sort_unstable();
    assert_eq!(order, [0, 1, 2, 3]);
    let mut control = CaptureControl::restore(CaptureState::default(), true).unwrap();
    control.acknowledge_resumed(0).unwrap();
    let service = Arc::new(
        AudioService::new(
            Arc::new(Mutex::new(control)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap(),
    );
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = match std::env::var("NEXA_ARRAY_RECOVERY").as_deref() {
        Ok("pair") | Err(_) => WakeArbiter::default(),
        #[cfg(feature = "voice-lab")]
        Ok("group") => WakeArbiter::synthetic_group(),
        _ => panic!("unsupported synthetic recovery policy"),
    };
    let mut signals = BTreeMap::new();
    let mut drivers = [0, 1, 2, 3].map(|role| {
        let input = synthesize(sample, pcm, profile, role, t.seed);
        let id = (t.rotation + role) % 4;
        signals.insert(ROOMS[id], input.levels());
        Driver::spawn(id, input, service.clone(), arbiter.clone())
    });
    for d in &mut drivers {
        assert_eq!(d.ready.recv().await, Some(0));
    }
    let start = Instant::now();
    for n in 0..pcm.len() / FRAME_SAMPLES - 1 {
        for role in t.order {
            drivers[role].advance(n, profile.loss == Some(role)).await;
        }
    }
    // Reject a slow host run rather than cross wall-clock arbitration
    // windows. Input durations are measured in frames, not inference time.
    assert!(start.elapsed() < Duration::from_millis(1500));
    let snapshot = loop {
        let rows = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .microphones;
        assert_eq!(rows.len(), 4);
        if rows.iter().all(|m| {
            let w = m.wake.as_ref().unwrap();
            w.selected <= w.published + w.dropped
        }) {
            break rows;
        }
        tokio::task::yield_now().await;
    };
    let mut counts = BTreeMap::new();
    let mut publications = 0;
    for m in snapshot {
        let id = ROOMS.iter().position(|&name| name == m.room_id).unwrap();
        let role = (id + 4 - t.rotation) % 4;
        assert_eq!(m.frames_captured as usize, drivers[role].last + 1);
        if profile.loss != Some(role) {
            assert_eq!(m.recoveries, 0);
        }
        let w = m.wake.unwrap();
        publications += w.published;
        counts.insert(
            m.room_id,
            json!({
                "detected":w.detected, "no_speech":w.no_speech, "incomplete":w.incomplete,
                "selected":w.selected, "yielded":w.yielded, "published":w.published,
                "dropped":w.dropped, "recovered":w.recovered
            }),
        );
    }
    let mut published = Vec::new();
    for _ in 0..publications {
        let u = events.next().await.unwrap().unwrap();
        assert!(matches!(
            u.kind(),
            UtteranceKind::Command | UtteranceKind::RecoveredCommand
        ));
        published.push(json!({
            "room":u.room_id, "recovered":u.kind()==UtteranceKind::RecoveredCommand,
            "solo":u.uncontested_wake, "ambiguous":u.ambiguous_source
        }));
    }
    for d in &drivers {
        d.shutdown.send_replace(true);
    }
    for d in drivers {
        d.worker.await.unwrap();
    }
    json!({"counts":counts,"publications":published,"signals":signals})
}

fn path(name: &str) -> PathBuf {
    PathBuf::from(env::var_os(name).unwrap())
}

#[tokio::test]
#[ignore = "Offline four-room synthetic replay. Run tests-v2/voice_lab/array_lab.py"]
async fn synthetic_array_election() {
    let plan: Plan = serde_json::from_reader(File::open(path("NEXA_ARRAY_PLAN")).unwrap()).unwrap();
    let bank = path("NEXA_ARRAY_BANK");
    let signals: Vec<_> = plan.samples.iter().map(|s| s.load(&bank)).collect();
    let mut file = BufWriter::new(File::create_new(path("NEXA_ARRAY_RESULTS")).unwrap());
    assert!(!plan.trials.is_empty());
    for (index, t) in plan.trials.iter().enumerate() {
        let observed = tokio::time::timeout(
            Duration::from_secs(15),
            replay(
                t,
                &plan.profiles[&t.profile],
                &plan.samples[t.sample],
                &signals[t.sample],
            ),
        )
        .await
        .unwrap();
        writeln!(file, "{}", json!({"index":index,"observed":observed})).unwrap();
    }
    file.flush().unwrap();
}
