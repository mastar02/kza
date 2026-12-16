//! Run both arms against the real room pipeline in process. The fence and
//! capture source follow late_pressure/replay, but here the subscriber must
//! inspect the tail before shutdown invalidates observations.
use super::{FRAME_SAMPLES, Signal, sha};
use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::dsp::frame_rms;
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
    AudioUtterance, CommandTailState, Empty, SubscribeUtterancesRequest, UtteranceKind,
    WaitForCommandTailRequest, WakeCounters,
};
use serde::Serialize;
use std::sync::{Arc, Mutex};
use std::task::{Context, Wake, Waker};
use std::time::Duration;
use tokio::sync::{Notify, watch};
use tokio_stream::StreamExt;
use tonic::Request;

type Service = AudioService<Ma1260, Simulation>;

async fn snapshot(service: &Service, frame: usize) -> WakeCounters {
    let status = service
        .get_microphones(Request::new(Empty {}))
        .await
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
    wave: Signal,
    pulse_end: Option<usize>,
    consumed: usize,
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
        let i = c.consumed;
        c.check(i, samples);
        let vad = c.wave.vad[i];
        c.phase = Phase::Wake;
        Ok(vad)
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
        c.check(c.consumed, samples);
        c.consumed += 1;
        c.phase = Phase::Vad;
        if c.consumed == c.wave.vad.len() {
            c.fence.consumed.notify_one();
        }
        Ok(if c.pulse_end == Some(c.consumed * FRAME_SAMPLES) {
            0.95
        } else {
            0.0
        })
    }
}

#[derive(Serialize)]
pub(super) struct Clip {
    pub start: usize,
    pub end: usize,
    pub pcm: String,
    pub tail: &'static str,
    pub cut: bool,
}

async fn tail(service: &Service, u: &AudioUtterance) -> &'static str {
    let request = WaitForCommandTailRequest {
        utterance_id: u.utterance_id.clone(),
        room_id: u.room_id.clone(),
        capture_epoch: u.capture_epoch,
    };
    // No further frame can arrive. An unresolved final observation is
    // unknown, never inferred quiet from the WAV length or the labels.
    let Ok(reply) = tokio::time::timeout(
        Duration::from_millis(250),
        service.wait_for_command_tail(Request::new(request)),
    )
    .await
    else {
        return "unknown";
    };
    match reply.unwrap().into_inner().state() {
        CommandTailState::Quiet => "quiet",
        CommandTailState::Continued => "continued",
        _ => "unknown",
    }
}

fn clip(pcm: &[f32], u: AudioUtterance, pulse_end: usize, tail: &'static str) -> Clip {
    assert_eq!(u.wake_score.to_bits(), 0.95f32.to_bits());
    assert_eq!(u.kind(), UtteranceKind::Command);
    assert!(u.uncontested_wake && !u.ambiguous_source);
    assert_eq!(u.room_id, "escritorio");
    assert_eq!(u.sample_rate, 16000);
    assert!(u.follow_up_of.is_empty() && u.parakeet_shadow_text.is_empty());
    assert_eq!(u.parakeet_latency_ms, 0);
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

    let end = start + bytes.len();
    assert!(start + FRAME_SAMPLES <= pulse_end && pulse_end <= end);
    // EA2 requires exactly the ordinary 15 prior frames plus the wake
    // frame. A rescued prefix would be present in the PCM but excluded
    // from Recording::decision_rms, invalidating the ASR adapter's RMS.
    assert_eq!(start, pulse_end.saturating_sub(16 * FRAME_SAMPLES));
    assert_eq!(u.rms.to_bits(), frame_rms(&pcm[start..end]).to_bits());
    Clip {
        start,
        end,
        pcm: sha(&u.pcm_f32le),
        tail,
        cut: u.leading_speech_cut,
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

pub(super) async fn arm(
    wave: &Signal,
    pulse_end: Option<usize>,
    settle_ms: Option<u64>,
) -> Option<Clip> {
    let frames = wave.vad.len();
    assert_eq!(wave.pcm.len(), frames * FRAME_SAMPLES);
    if let Some(at) = pulse_end {
        assert!(at.is_multiple_of(FRAME_SAMPLES) && (FRAME_SAMPLES..=wave.pcm.len()).contains(&at));
    }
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
        pulse_end,
        consumed: 0,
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
    let pipe = match settle_ms {
        Some(ms) => pipe.with_lab_settle_ms(ms),
        None => pipe,
    };

    let worker = pipe.run(
        service.clone(),
        Arc::new(SharedShadow::new(DisabledShadow)),
        shutdown,
    );
    let observe = async {
        fence.drained.notified().await;
        let w = snapshot(&service, frames).await;
        assert_eq!(w.detected, u64::from(pulse_end.is_some()));
        assert!(w.selected <= w.detected);
        let result = if w.selected == 1 {
            let u = events.next().await.unwrap().unwrap();
            let state = tail(&service, &u).await;
            Some(clip(&wave.pcm, u, pulse_end.unwrap(), state))
        } else {
            None
        };
        stop.send_replace(true);
        result
    };
    // join! keeps teardown inside the caller's bounded timeout even on
    // failure. Nothing detaches a capture task into the next replay.
    let (done, result) = tokio::join!(worker, observe);
    done.unwrap();
    let last = snapshot(&service, frames).await;
    assert_eq!(
        last.guard_normal_frames + last.guard_strict_frames + last.guard_cooldown_frames,
        frames as u64
    );
    assert_eq!(
        last.playback_blocked_frames + last.recovered + last.yielded + last.dropped,
        0
    );
    assert_eq!(last.detected, u64::from(pulse_end.is_some()));
    assert!(last.no_speech + last.incomplete + last.selected <= last.detected);
    assert_eq!(last.selected, last.published);
    assert_eq!(last.published, u64::from(result.is_some()));
    {
        let c = engine.0.lock().unwrap();
        assert_eq!(c.phase, Phase::Vad);
        assert_eq!(c.consumed, frames);
    }
    drop(service);
    assert!(events.next().await.is_none());
    result
}

#[test]
fn adapter_rejects_changed_authority_shadow_rms_or_prefix() {
    let pcm = vec![0.05_f32; 20 * FRAME_SAMPLES];
    let delivery = AudioUtterance {
        room_id: "escritorio".into(),
        kind: UtteranceKind::Command as i32,
        sample_rate: 16000,
        wake_score: 0.95,
        uncontested_wake: true,
        pcm_f32le: pcm.iter().flat_map(|v| v.to_le_bytes()).collect(),
        rms: frame_rms(&pcm),
        ..Default::default()
    };
    let check = |u, frame: usize| clip(&pcm, u, frame * FRAME_SAMPLES, "unknown");
    for frame in [15, 16] {
        assert_eq!(check(delivery.clone(), frame).start, 0);
    }
    // Extra leading PCM is inadmissible even if its energy happens to
    // match the level of the remaining samples exactly.
    assert!(std::panic::catch_unwind(|| check(delivery.clone(), 17)).is_err());
    let changes: [fn(&mut AudioUtterance); 5] = [
        |u| u.uncontested_wake = false,
        |u| u.ambiguous_source = true,
        |u| u.parakeet_latency_ms = 1,
        |u| u.parakeet_shadow_text.push('x'),
        |u| u.rms = f32::from_bits(u.rms.to_bits() + 1),
    ];
    for change in changes {
        let mut bad = delivery.clone();
        change(&mut bad);
        assert!(std::panic::catch_unwind(|| check(bad, 16)).is_err());
    }
}
