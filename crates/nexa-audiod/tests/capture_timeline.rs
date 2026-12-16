//! Compare identical synthetic PCM with and without a delayed VAD result.
//! Real ring, room processor and ambient subscription. No server or devices.
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::dsp::{FRAME_SAMPLES, frame_duration};
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::{amp::Ma1260, simulation::Simulation};
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{AudioError, CaptureCounters, CaptureSource, VadEngine};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{AudioUtterance, SubscribeUtterancesRequest, UtteranceKind};
use tokio::sync::{mpsc as asynchronous, watch};
use tokio_stream::StreamExt;
use tonic::Request;

const FIRST: f32 = 0.125;
const ONSET: f32 = 0.0625;
const BODY: f32 = 0.25;

// One-based: 10 voiced + 8 quiet, then 7 quiet + 7 voiced onset + body.
const FIRST_END: usize = 18;
const BODY_START: usize = FIRST_END + 7 + 7 + 1;

struct Vad {
    frame: usize,
    arrived: asynchronous::UnboundedSender<usize>,
    release: mpsc::Receiver<()>,
}

impl VadEngine for Vad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.frame += 1;
        if matches!(self.frame, FIRST_END | BODY_START) {
            // Inference runs on the blocking pool. Do not stop the producer.
            self.arrived.send(self.frame).unwrap();
            self.release.recv_timeout(Duration::from_secs(3)).unwrap();
        }
        Ok(if samples[0] > 0.01 { 1.0 } else { 0.0 })
    }
}

struct Source {
    delayed: bool,
    arrived: asynchronous::UnboundedReceiver<usize>,
    release: mpsc::Sender<()>,
}

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut sink: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let tick = frame_duration(FRAME_SAMPLES);
        let mut push = |level| sink.try_push(&[level; FRAME_SAMPLES]).unwrap();
        for level in [FIRST; 10].into_iter().chain([0.; 8]) {
            push(level);
        }
        assert_eq!(self.arrived.recv().await, Some(FIRST_END));
        if !self.delayed {
            self.release.send(()).unwrap();
        }
        // Both inputs include another 560 ms of quiet AFTER the first end.
        // In the delayed run the ring holds 14/24 frames before the release.
        for level in [0.; 7].into_iter().chain([ONSET; 7]) {
            tokio::time::sleep(tick).await;
            push(level);
        }
        let release_time = Instant::now();
        if self.delayed {
            self.release.send(()).unwrap();
        }
        tokio::time::sleep(tick).await;
        push(BODY);
        assert_eq!(self.arrived.recv().await, Some(BODY_START));
        // All seven onset frames have completed processing by this barrier.
        // Distinguish scheduler interference from a genuine regression result.
        if self.delayed {
            assert!(
                release_time.elapsed() < Duration::from_millis(500),
                "replay too slow to exercise the cooldown"
            );
        }
        // The same pause in both runs places the next decision past the
        // 500 ms cooldown. Ten fresh body frames can open a second segment.
        for _ in 0..7 {
            tokio::time::sleep(tick).await;
            push(BODY);
        }
        self.release.send(()).unwrap();
        for level in [BODY; 2].into_iter().chain([0.; 8]) {
            push(level);
        }
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

fn voiced_frames(clip: &AudioUtterance) -> Vec<f32> {
    assert_eq!(clip.kind(), UtteranceKind::Ambient);
    assert!(!clip.continues_segment);
    assert_ne!(clip.audio_start_bound_unix_ms, 0);
    let (frames, rest) = clip.pcm_f32le.as_chunks::<{ 4 * FRAME_SAMPLES }>();
    assert!(rest.is_empty());
    frames
        .iter()
        .map(|frame| {
            let level = f32::from_le_bytes(frame[..4].try_into().unwrap());
            assert!(
                frame
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|sample| *sample == level.to_le_bytes())
            );
            level
        })
        .skip_while(|level| *level == 0.)
        .collect()
}

async fn replay(delayed: bool) -> Vec<f32> {
    let room = RoomDefinition {
        room_id: "living".into(),
        name: "living".into(),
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
            pp_min_nn: 0.4,
        },
    };
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    let service = Arc::new(
        AudioService::new(
            Arc::new(Mutex::new(capture)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap(),
    );
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: true,
        }))
        .await
        .unwrap()
        .into_inner();
    let (arrived, gates) = asynchronous::unbounded_channel();
    let (release, wait) = mpsc::channel();
    let source = Source {
        delayed,
        arrived: gates,
        release,
    };
    let vad = Vad {
        frame: 0,
        arrived,
        release: wait,
    };
    let (stop, shutdown) = watch::channel(false);
    let worker = tokio::spawn(RoomPipeline::new(&room, source, vad, Simulation, 0.4).run(
        service,
        Arc::new(SharedShadow::new(Simulation)),
        shutdown,
    ));
    let first = stream.next().await.unwrap().unwrap();
    let second = stream.next().await.unwrap().unwrap();
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert_eq!(voiced_frames(&first), [FIRST; 10]);
    assert_eq!(first.capture_epoch, second.capture_epoch);
    let frames = voiced_frames(&second);
    assert!(frames.ends_with(&[BODY; 10]));
    frames
}

#[tokio::test]
#[ignore = "opt-in regression: a slow ambient close must preserve the next voiced onset"]
async fn queued_frames_after_a_full_quiet_gap_preserve_the_next_ambient_onset() {
    tokio::time::timeout(Duration::from_secs(12), async {
        let paced = replay(false).await;
        assert_eq!(paced, [[ONSET; 7].as_slice(), &[BODY; 10]].concat());
        let queued = replay(true).await;
        assert_eq!(queued, paced, "missing voiced frames, 80 ms per marker");
    })
    .await
    .unwrap();
}
