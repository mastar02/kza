//! One fresh, single-room session per arm. Observe the public service
//! counters after each completed frame without adding a frame to the tail.
use super::{FRAME_SAMPLES, inputs::Wave, sha};
use futures_util::FutureExt;
use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::{amp::Ma1260, simulation::Simulation};
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{
    AudioError, CaptureCounters, CaptureSource, DisabledShadow, VadEngine, WakeEngine,
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{
    AudioUtterance, Empty, SubscribeUtterancesRequest, UtteranceKind, WakeCounters,
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::task::{Context, Wake, Waker};
use std::time::Duration;
use tokio::sync::{Notify, watch};
use tokio_stream::StreamExt;
use tonic::Request;

type Service = AudioService<Ma1260, Simulation>;

fn snapshot(service: &Service, frame: usize) -> WakeCounters {
    let status = service
        .get_microphones(Request::new(Empty {}))
        .now_or_never()
        .unwrap()
        .unwrap()
        .into_inner();
    let [room] = status.microphones.as_slice() else {
        panic!("expected one room")
    };
    assert_eq!(room.room_id, "escritorio");
    assert_eq!(room.frames_captured as usize, frame);
    assert_eq!(room.recoveries, 0);
    room.wake.unwrap()
}

#[derive(Default)]
struct Fence {
    consumed: Notify,
    drained: Notify,
}

impl Wake for Fence {
    fn wake(self: Arc<Self>) {
        self.drained.notify_one();
    }
}

struct Source(Arc<[f32]>, Arc<Fence>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        for frame in self.0.as_chunks::<FRAME_SAMPLES>().0 {
            producer.push(frame).await.unwrap();
        }
        self.1.consumed.notified().await;
        // Same fence as array_lab/measured.rs: the final frame has left
        // the ring. Register a single wake on consumption of ONE trailing
        // sample. The pending capacity reservation is never written.
        producer.try_push(&[0.0]).unwrap();
        let capacity = producer.capacity();
        let waker = Waker::from(self.1.clone());
        assert!(
            std::pin::pin!(producer.push(&self.0[..capacity]))
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending()
        );
        std::future::pending().await
    }
}

#[derive(Debug, Default, PartialEq)]
enum Phase {
    #[default]
    Start,
    ResetWake,
    Vad,
    Wake,
}

struct Cursor {
    phase: Phase,
    wave: Wave,
    pulse: Option<usize>,
    served: Vec<u8>,
    history: Vec<WakeCounters>,
    service: Arc<Service>,
    fence: Arc<Fence>,
}

impl Cursor {
    fn check(&self, i: usize, samples: &[f32]) {
        let expected = &self.wave.pcm[i * FRAME_SAMPLES..(i + 1) * FRAME_SAMPLES];
        assert_eq!(samples.len(), FRAME_SAMPLES);
        assert!(
            expected
                .iter()
                .zip(samples)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[derive(Clone)]
struct Engine(Arc<Mutex<Cursor>>);

impl VadEngine for Engine {
    fn reset(&mut self) {
        let mut c = self.0.lock().unwrap();
        assert_eq!(c.phase, Phase::Start);
        c.phase = Phase::ResetWake;
    }
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let mut c = self.0.lock().unwrap();
        assert_eq!(c.phase, Phase::Vad);
        let i = c.history.len();
        c.check(i, samples);
        let vad = c.wave.scores[i].vad;
        c.served.extend(vad.to_le_bytes());
        c.phase = Phase::Wake;
        Ok(f32::from_bits(vad))
    }
}

impl WakeEngine for Engine {
    fn reset(&mut self) {
        let mut c = self.0.lock().unwrap();
        assert_eq!(c.phase, Phase::ResetWake);
        c.phase = Phase::Vad;
    }
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let mut c = self.0.lock().unwrap();
        assert_eq!(c.phase, Phase::Wake);
        let i = c.history.len();
        c.check(i, samples);
        // Capture has just posted its heartbeat. This includes the guard
        // observation of i-1, and cannot include an outcome for i yet.
        let counters = snapshot(&c.service, i + 1);
        c.history.push(counters);
        let score = if c.pulse == Some(i) {
            0.99_f32
        } else {
            f32::from_bits(c.wave.scores[i].primary)
        };
        c.served.extend(score.to_le_bytes());
        c.phase = Phase::Vad;
        if i + 1 == c.wave.scores.len() {
            c.fence.consumed.notify_one();
        }
        Ok(score)
    }
}

fn observation(history: &[WakeCounters]) -> Value {
    assert_eq!(history[0], WakeCounters::default());
    let w = history.last().unwrap();
    assert_eq!(w.playback_blocked_frames + w.recovered, 0);
    let changed = |field: fn(&WakeCounters) -> u64| -> Vec<usize> {
        history
            .windows(2)
            .enumerate()
            .filter_map(|(i, pair)| {
                let delta = field(&pair[1]).checked_sub(field(&pair[0])).unwrap();
                assert!(delta <= 1);
                (delta == 1).then_some(i)
            })
            .collect()
    };
    let states: String = history
        .windows(2)
        .map(|pair| {
            let (a, b) = (&pair[0], &pair[1]);
            match (
                b.guard_normal_frames.checked_sub(a.guard_normal_frames),
                b.guard_strict_frames.checked_sub(a.guard_strict_frames),
                b.guard_cooldown_frames.checked_sub(a.guard_cooldown_frames),
            ) {
                (Some(1), Some(0), Some(0)) => 'N',
                (Some(0), Some(1), Some(0)) => 'S',
                (Some(0), Some(0), Some(1)) => 'C',
                _ => panic!("expected one guard observation per model frame"),
            }
        })
        .collect();
    json!({
        "states":states,
        "detected":changed(|x|x.detected), "no_speech":changed(|x|x.no_speech),
        "incomplete":changed(|x|x.incomplete), "selected":changed(|x|x.selected),
        "yielded":changed(|x|x.yielded), "blocked":changed(|x|x.guard_blocked_frames),
        "published":w.published, "dropped":w.dropped,
        "voice":[w.guard_normal_voice_frames,w.guard_strict_voice_frames,w.guard_cooldown_voice_frames],
        "denied":[w.guard_strict_blocked_frames,w.guard_cooldown_blocked_frames],
        "denied_voice":[w.guard_strict_blocked_voice_frames,w.guard_cooldown_blocked_voice_frames]
    })
}

fn clip(pcm: &[f32], u: AudioUtterance) -> Value {
    assert_eq!(u.kind(), UtteranceKind::Command);
    assert_eq!(u.room_id, "escritorio");
    assert_eq!(u.sample_rate, 16000);
    assert!(u.follow_up_of.is_empty() && u.parakeet_shadow_text.is_empty());
    let (bytes, partial) = u.pcm_f32le.as_chunks::<4>();
    assert!(partial.is_empty() && !bytes.is_empty() && bytes.len() <= pcm.len());
    let mut matches = (0..=pcm.len() - bytes.len())
        .step_by(FRAME_SAMPLES)
        .filter(|&i| {
            pcm[i..]
                .iter()
                .zip(bytes)
                .all(|(s, b)| s.to_le_bytes() == *b)
        });
    let start = matches.next().unwrap();
    assert!(matches.next().is_none(), "ambiguous PCM offset");
    json!({
        "start":start,"end": start+bytes.len(),"kind":u.kind,"pcm":sha(&u.pcm_f32le),
        "score":u.wake_score.to_bits(),"rms":u.rms.to_bits(),"solo":u.uncontested_wake,
        "cut":u.leading_speech_cut,"ambiguous":u.ambiguous_source
    })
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

pub(super) async fn arm(wave: &Wave, gap: usize, pulse: Option<usize>, pin: &str) -> Value {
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
    let (stop, shutdown) = watch::channel(false);
    let fence = Arc::new(Fence::default());
    let engine = Engine(Arc::new(Mutex::new(Cursor {
        phase: Phase::Start,
        wave: wave.clone(),
        pulse,
        served: Vec::new(),
        history: Vec::new(),
        service: service.clone(),
        fence: fence.clone(),
    })));
    let pipe = RoomPipeline::new(
        &room(),
        Source(wave.pcm.clone(), fence.clone()),
        engine.clone(),
        engine.clone(),
        0.40,
    )
    .with_follow_up_window(Duration::ZERO);
    let mut worker = tokio::spawn(pipe.run(
        service.clone(),
        Arc::new(SharedShadow::new(DisabledShadow)),
        shutdown,
    ));
    tokio::select! {
        _ = fence.drained.notified() => (),
        result = &mut worker => panic!("unexpected termination: {result:?}"),
    }
    let frames = wave.scores.len();
    loop {
        let w = snapshot(&service, frames);
        if w.selected == w.published {
            break;
        }
        tokio::task::yield_now().await;
    }
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    let last = snapshot(&service, frames);
    let timeline = {
        let mut c = engine.0.lock().unwrap();
        assert_eq!(c.phase, Phase::Vad);
        assert_eq!(c.history.len(), frames);
        assert_eq!(sha(&c.served), pin);
        c.history.push(last);
        observation(&c.history)
    };
    drop(engine);
    drop(service);
    let mut clips = Vec::new();
    while let Some(item) = events.next().await {
        clips.push(clip(&wave.pcm, item.unwrap()));
    }
    assert_eq!(clips.len(), last.published as usize);
    json!({"gap":gap,"p":pulse,"served":pin,"timeline":timeline,"clips":clips})
}
