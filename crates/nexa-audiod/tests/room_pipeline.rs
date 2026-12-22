#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nexa_audiod::capture_seal::{CaptureControl, CapturePhase, CaptureState};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::{amp::Ma1260, simulation::Simulation};
use nexa_audiod::ring::{CaptureProducer, PushError};
use nexa_audiod::runtime::{RoomPipeline, SharedShadow, run_capture_control};
use nexa_audiod::traits::{
    AudioError, CaptureCounters, CaptureSource, DspProbe, RecoveryPermit, ShadowStt, VadEngine,
    WakeEngine,
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{Empty, SubscribeUtterancesRequest, UtteranceKind};
use tokio::sync::{Notify, mpsc, watch};
use tokio_stream::StreamExt;
use tonic::Request;

#[path = "room_pipeline/ambient_floor.rs"]
mod ambient_floor;
#[path = "room_pipeline/channels.rs"]
mod channels;
#[path = "room_pipeline/continuation_path.rs"]
mod continuation_path;
#[path = "room_pipeline/discontinuity.rs"]
mod discontinuity;
#[cfg(feature = "voice-lab")]
#[path = "room_pipeline/frozen_levels.rs"]
mod frozen_levels;
#[path = "room_pipeline/guard_observation.rs"]
mod guard_observation;
#[cfg(feature = "voice-lab")]
#[path = "room_pipeline/late_prefix.rs"]
mod late_prefix;
#[path = "room_pipeline/onset_debt.rs"]
mod onset_debt;
#[path = "room_pipeline/playback.rs"]
mod playback;
#[path = "room_pipeline/primary_boundary.rs"]
mod primary_boundary;
#[path = "room_pipeline/primary_peak.rs"]
mod primary_peak;
#[path = "room_pipeline/publication.rs"]
mod publication;
#[path = "room_pipeline/quiet_pressure.rs"]
mod quiet_pressure;
#[path = "room_pipeline/recovery.rs"]
mod recovery;
#[path = "room_pipeline/secondary_commit.rs"]
mod secondary_commit;
#[path = "room_pipeline/selection.rs"]
mod selection;
#[path = "room_pipeline/vad_mask.rs"]
mod vad_mask;
#[path = "room_pipeline/watchdog.rs"]
mod watchdog;

#[derive(Debug)]
struct Script {
    attempts: Arc<Mutex<Vec<Instant>>>,
    failures: usize,
    utterances: usize,
    sample: f32,
    frame: usize,
    broken: bool,
}

impl CaptureSource for Script {
    async fn start(&mut self) -> Result<(), AudioError> {
        self.attempts.lock().unwrap().push(Instant::now());
        self.broken = self.failures != 0;
        self.failures = self.failures.saturating_sub(1);
        self.frame = 0;
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut buf = [0.0_f32; FRAME_SAMPLES];
        loop {
            if self.broken {
                return Err(AudioError::Unavailable);
            }
            if self.frame == 15 * self.utterances {
                return std::future::pending().await;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
            buf.fill(match self.frame % 15 {
                0 => 0.8,
                1..=4 => self.sample,
                _ => 0.0,
            });
            self.frame += 1;
            match producer.push(&buf).await {
                Ok(()) => (),
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

#[derive(Debug)]
struct Detector;

impl VadEngine for Detector {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] > 0.01 { 1.0 } else { 0.0 })
    }
}

impl WakeEngine for Detector {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] > 0.5 { 0.9 } else { 0.0 })
    }
}

#[derive(Debug)]
struct Shadow;

impl ShadowStt for Shadow {
    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        let is_living = samples.iter().any(|&sample| (sample - 0.2).abs() < 1e-4);
        Ok(if is_living { "living" } else { "hall" }.into())
    }
}

fn room(id: &str) -> RoomDefinition {
    RoomDefinition {
        room_id: id.into(),
        name: id.into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: 1,
        default_light: None,
        default_climate: None,
        xvf_tuning: XvfTuning {
            pp_agc_max_gain: 16.0,
            pp_attns_mode: 1,
            pp_attns_slope: 1.0,
            pp_min_nn: 0.4,
        },
    }
}

fn services() -> (
    Arc<Mutex<CaptureControl>>,
    Arc<AudioService<Ma1260, Simulation>>,
) {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    let capture = Arc::new(Mutex::new(capture));
    let service = AudioService::new(
        capture.clone(),
        Ma1260::new(Ma1260Connection::Simulation),
        Simulation,
        [],
    )
    .unwrap();
    (capture, Arc::new(service))
}

struct FrameSource(mpsc::Receiver<Result<f32, AudioError>>);

// FrameSource pushes bursts, without a hardware buffer or an 80 ms sleep.
fn test_clock_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

struct CountShadow(Arc<AtomicUsize>);

impl ShadowStt for CountShadow {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok("shadow transcript".into())
    }
}

impl CaptureSource for FrameSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut buf = [0.0_f32; FRAME_SAMPLES];
        loop {
            let level = self.0.recv().await.ok_or(AudioError::Unavailable)??;
            buf.fill(level);
            match producer.push(&buf).await {
                Ok(()) => (),
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

async fn frames(sender: &mpsc::Sender<Result<f32, AudioError>>, count: usize, level: f32) {
    for _ in 0..count {
        sender.send(Ok(level)).await.unwrap();
    }
}

async fn wait_for_frames(service: &AudioService<Ma1260, Simulation>, count: u64) {
    wait_for_input(service, None, count).await;
}

async fn wait_for_input<P: nexa_audiod::traits::PlaybackOutput + 'static>(
    service: &AudioService<Ma1260, P>,
    id: Option<&str>,
    count: u64,
) {
    loop {
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        if snapshot
            .microphones
            .iter()
            .any(|room| id.is_none_or(|id| room.room_id == id) && room.frames_captured >= count)
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

async fn assert_quiet(
    stream: &mut <AudioService<Ma1260, Simulation> as AudioRpc>::SubscribeUtterancesStream,
) {
    assert!(
        tokio::time::timeout(Duration::from_millis(40), stream.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn ambient_requires_opt_in_and_never_runs_shadow_stt() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let shadow_calls = Arc::new(AtomicUsize::new(0));
        let mut commands = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                FrameSource(receiver),
                Detector,
                Detector,
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(CountShadow(shadow_calls.clone()))),
                shutdown,
            ),
        );

        // A full segment without ambient demand must not even attempt publication.
        frames(&sender, 12, 0.2).await;
        frames(&sender, 9, 0.0).await;
        wait_for_frames(&service, 21).await;
        assert_quiet(&mut commands).await;
        let health = service
            .get_health(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert!(
            health
                .detail
                .contains("utterances_published=0; utterances_dropped=0;")
        );

        let mut ambient = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        // Let capture observe the opt-in before sending the partial segment.
        frames(&sender, 1, 0.0).await;
        wait_for_frames(&service, 22).await;
        // Switching opt-in streams must discard the departing audience's partial segment.
        frames(&sender, 9, 0.2).await;
        wait_for_frames(&service, 31).await;
        drop(ambient);
        ambient = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        frames(&sender, 1, 0.2).await;
        wait_for_frames(&service, 32).await;
        frames(&sender, 8, 0.0).await;
        wait_for_frames(&service, 40).await;
        assert_quiet(&mut ambient).await;

        frames(&sender, 10, 0.3).await;
        frames(&sender, 8, 0.0).await;
        let utterance = ambient.next().await.unwrap().unwrap();
        assert_eq!(utterance.kind(), UtteranceKind::Ambient);
        assert_eq!(utterance.room_id, "living");
        assert_eq!(utterance.capture_epoch, 0);
        let mut expected = 0.0_f32.to_le_bytes().repeat(6 * FRAME_SAMPLES);
        expected.extend(0.3_f32.to_le_bytes().repeat(10 * FRAME_SAMPLES));
        assert_eq!(utterance.pcm_f32le, expected);
        assert!(utterance.parakeet_shadow_text.is_empty());
        assert_eq!(utterance.parakeet_latency_ms, 0);

        frames(&sender, 12, 0.2).await;
        frames(&sender, 8, 0.0).await;
        wait_for_frames(&service, 78).await;
        assert_quiet(&mut ambient).await; // Cooldown suppresses a second segment.
        assert_quiet(&mut commands).await;
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        assert_eq!(shadow_calls.load(Ordering::Relaxed), 0);
    })
    .await
    .unwrap();
}

// Hold one inference on the blocking pool so the following sample provably
// entered the ring before the old subscription retired.
struct BoundaryDetector {
    arrived: Option<tokio::sync::oneshot::Sender<()>>,
    resume: std::sync::mpsc::Receiver<()>,
}

impl WakeEngine for BoundaryDetector {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if samples[0].to_bits() == 0.004_f32.to_bits() {
            self.arrived.take().unwrap().send(()).unwrap();
            self.resume.recv_timeout(Duration::from_secs(2)).unwrap();
        }
        Detector.wake_score(samples)
    }
}

#[tokio::test]
async fn ambient_preroll_and_continuity_require_eligible_overlapping_audio() {
    tokio::time::timeout(Duration::from_secs(5), async {
        // Quiet frames at the cap are trimmed from the published segment.
        for (tail, gap, resubscribe, continues) in [
            (0, 5, false, true),
            (0, 6, false, false),
            (3, 3, false, false),
            (0, 2, true, false),
        ] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(32);
            let subscribe = || {
                service.subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                    include_ambient: true,
                }))
            };
            let mut stream = subscribe().await.unwrap().into_inner();
            let (arrived, arrived_rx) = tokio::sync::oneshot::channel();
            let (resume, resume_rx) = std::sync::mpsc::channel();
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    FrameSource(receiver),
                    Detector,
                    BoundaryDetector {
                        arrived: Some(arrived),
                        resume: resume_rx,
                    },
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown,
                ),
            );
            frames(&sender, 150 - tail, 0.2).await;
            frames(&sender, tail, 0.001).await;
            let first = stream.next().await.unwrap().unwrap();
            assert_eq!(first.pcm_f32le.len(), (150 - tail) * FRAME_SAMPLES * 4);
            let delayed_prefix = !resubscribe && gap == 6;
            let mut prefix_seen_by = 0;
            if delayed_prefix {
                // Hold the very first eligible prefix frame in the detector.
                // Later frames cannot reuse that frame's original timestamp.
                frames(&sender, 1, 0.004).await;
                arrived_rx.await.unwrap();
                prefix_seen_by = test_clock_ms();
                tokio::time::sleep(Duration::from_millis(25)).await;
                resume.send(()).unwrap();
                frames(&sender, 1, 0.002).await;
                wait_for_frames(&service, 152).await;
            } else if resubscribe {
                frames(&sender, 1, 0.004).await;
                arrived_rx.await.unwrap();
                frames(&sender, 1, 0.003).await;
                // A third send cannot be received until the single producer
                // has pushed the sentinel. The ring has ample free space.
                frames(&sender, 1, 0.001).await;
                while sender.capacity() != sender.max_capacity() {
                    tokio::task::yield_now().await;
                }
                drop(stream);
                stream = subscribe().await.unwrap().into_inner();
                resume.send(()).unwrap();
                wait_for_frames(&service, 153).await;
            }
            frames(&sender, if delayed_prefix { gap - 2 } else { gap }, 0.002).await;
            frames(&sender, 10, 0.3).await;
            frames(&sender, 8, 0.0).await;
            let next = stream.next().await.unwrap().unwrap();
            assert_eq!(
                next.continues_segment, continues,
                "tail={tail} gap={gap} resubscribe={resubscribe}"
            );
            let mut expected = Vec::new();
            if !resubscribe {
                expected.extend(
                    0.2_f32
                        .to_le_bytes()
                        .repeat((6 - gap - tail) * FRAME_SAMPLES),
                );
                expected.extend(0.001_f32.to_le_bytes().repeat(tail * FRAME_SAMPLES));
            }
            if delayed_prefix {
                assert!((1..=prefix_seen_by).contains(&next.audio_start_bound_unix_ms));
                assert!(next.captured_at_unix_ms >= prefix_seen_by + 20);
                expected.extend(0.004_f32.to_le_bytes().repeat(FRAME_SAMPLES));
            }
            expected.extend(
                0.002_f32
                    .to_le_bytes()
                    .repeat((gap - usize::from(delayed_prefix)) * FRAME_SAMPLES),
            );
            expected.extend(0.3_f32.to_le_bytes().repeat(10 * FRAME_SAMPLES));
            assert_eq!(next.pcm_f32le, expected);
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_late_wake_keeps_a_cut_onset_but_not_previous_or_continuous_speech() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for (previous, extra, first, retained) in [
            (0.11, [0., 0., 0., 0.03, 0.03], 0.04, 20),
            (0.001, [0., 0.03, 0.03, 0.03, 0.03], 0.04, 20),
            (0.11, [0., 0.03, 0.03, 0.03, 0.03], 0.04, 15),
            (0.11, [0.03; 5], 0.04, 15),
            (0.11, [0., 0., 0., 0., 0.03], 0.04, 15),
            (0.11, [0., 0.03, 0., 0.03, 0.03], 0.04, 15),
            (0.11, [0., 0., 0., 0.03, 0.03], 0.0, 15),
            (0.11, [0.; 5], 0.04, 15),
        ] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(64);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                    include_ambient: false,
                }))
                .await
                .unwrap()
                .into_inner();
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    FrameSource(receiver),
                    Detector,
                    Detector,
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Shadow)),
                    shutdown,
                ),
            );
            // A distinct earlier frame must never reach the recognizer.
            frames(&sender, 1, previous).await;
            for value in extra {
                frames(&sender, 1, value).await;
            }
            frames(&sender, 1, first).await;
            frames(&sender, 14, 0.04).await;
            frames(&sender, 1, 0.8).await;
            frames(&sender, 4, 0.2).await;
            frames(&sender, 10, 0.0).await;
            let capture = stream.next().await.unwrap().unwrap();
            assert_eq!(capture.kind(), UtteranceKind::Command);
            assert!((1..=capture.captured_at_unix_ms).contains(&capture.audio_start_bound_unix_ms));
            let levels = capture
                .pcm_f32le
                .as_chunks::<{ FRAME_SAMPLES * 4 }>()
                .0
                .iter()
                .map(|frame| f32::from_le_bytes(frame[..4].try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(
                levels.iter().position(|v| *v == 0.8),
                Some(retained),
                "{extra:?} {first}"
            );
            assert!(!levels.contains(&previous));
            let base = &levels[retained - 15..];
            let rms =
                (base.iter().map(|level| level * level).sum::<f32>() / base.len() as f32).sqrt();
            assert!((capture.rms - rms).abs() < 1e-5);
            if retained == 20 {
                assert_eq!(&levels[..5], &extra);
            }
            assert_eq!(levels[retained - 15], first);
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[derive(Default)]
struct SecondView(f32);

impl WakeEngine for SecondView {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.0 = if (samples[0] - 0.3).abs() < 1e-4 {
            0.81
        } else {
            0.
        };
        Detector.wake_score(samples)
    }

    fn additional_score(&self) -> Option<f32> {
        Some(self.0)
    }
}

struct ExtraVerifier(Arc<AtomicUsize>);

impl ShadowStt for ExtraVerifier {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        let pad = 4 * FRAME_SAMPLES;
        assert!(
            samples[..pad]
                .iter()
                .chain(&samples[samples.len() - pad..])
                .all(|x| *x == 0.)
        );
        // The first held frame is real, quiet input. No interpolation in STT.
        assert_eq!(samples[pad], 0.001);
        assert_eq!(samples[pad + 16 * FRAME_SAMPLES], 0.3);
        Ok("verified".into())
    }
}

#[tokio::test]
async fn multi_rate_wake_is_secondary_only_and_never_creates_a_continuation() {
    tokio::time::timeout(Duration::from_secs(6), async {
        for main in [true, false] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(64);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner();
            let calls = Arc::new(AtomicUsize::new(0));
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("escritorio"),
                    FrameSource(receiver),
                    Detector,
                    SecondView::default(),
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(ExtraVerifier(calls.clone()))),
                    shutdown,
                ),
            );
            frames(&sender, 24, 0.001).await;
            frames(&sender, 10, 0.04).await;
            frames(&sender, 1, 0.3).await;
            frames(&sender, 6, 0.04).await;
            // Main fires seven frames after the secondary. It keeps priority.
            frames(&sender, 1, if main { 0.8 } else { 0.04 }).await;
            frames(&sender, 7, 0.04).await;
            frames(&sender, 11, 0.001).await;
            let u = stream.next().await.unwrap().unwrap();
            assert!((1..=u.captured_at_unix_ms).contains(&u.audio_start_bound_unix_ms));
            assert!(u.follow_up_of.is_empty() && u.uncontested_wake);
            if main {
                assert_eq!(u.kind(), UtteranceKind::Command);
                assert!(u.parakeet_shadow_text.is_empty());
                assert_eq!(u.wake_score, 0.9);
                assert_eq!(calls.load(Ordering::Relaxed), 0);
            } else {
                assert_eq!(u.kind(), UtteranceKind::MultiRateWake);
                assert_eq!(u.parakeet_shadow_text, "verified");
                assert_eq!(u.wake_score, 0.81);
                assert_eq!(calls.load(Ordering::Relaxed), 1);
                assert_eq!(u.pcm_f32le[..4], 0.001_f32.to_le_bytes());
                assert_eq!(
                    u.pcm_f32le[16 * FRAME_SAMPLES * 4..][..4],
                    0.3_f32.to_le_bytes()
                );
                frames(&sender, 8, 0.04).await;
                frames(&sender, 10, 0.001).await;
                wait_for_frames(&service, 78).await;
                assert_quiet(&mut stream).await;
            }
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

struct SlowVerifier(Arc<Notify>, bool);

impl ShadowStt for SlowVerifier {
    fn additional_only(&self) -> bool {
        true
    }
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.0.notify_one();
        if self.1 {
            std::thread::sleep(Duration::from_millis(2050));
            return Err(AudioError::Rejected);
        }
        Ok("test".into())
    }
}

async fn synthetic_candidate(tx: &mpsc::Sender<Result<f32, AudioError>>) {
    frames(tx, 24, 0.001).await;
    frames(tx, 10, 0.04).await;
    frames(tx, 1, 0.3).await;
    frames(tx, 14, 0.04).await;
    frames(tx, 11, 0.001).await;
}

#[tokio::test]
async fn multi_rate_wake_cannot_block_a_peer_during_verification_or_on_timeout() {
    use nexa_audiod::arbiter::{ArbitrationOutcome, WakeArbiter};
    tokio::time::timeout(Duration::from_secs(10), async {
        for timeout in [false, true] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(64);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner();
            let started = Arc::new(Notify::new());
            let arbiter = WakeArbiter::default();
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("escritorio"),
                    FrameSource(receiver),
                    Detector,
                    SecondView::default(),
                    0.4,
                )
                .with_arbiter(arbiter.clone())
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SlowVerifier(started.clone(), timeout))),
                    shutdown,
                ),
            );
            synthetic_candidate(&sender).await;
            started.notified().await;
            let now = Instant::now();
            let main = arbiter.begin("hall", now, 0.41, 0.002);
            assert_eq!(main.finish(0.002, now), ArbitrationOutcome::Won);
            // Even a failed verification cannot retire the room publisher.
            loop {
                let status = service
                    .get_microphones(Request::new(Empty {}))
                    .await
                    .unwrap()
                    .into_inner();
                let counts = status.microphones[0].wake.as_ref().unwrap();
                assert_eq!(counts.published, 0);
                if counts.dropped > 0 {
                    assert_eq!(counts.dropped, 1);
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            // The secondary's quiet proof starts before hall. Its expiry
            // cannot separate the next primary from hall's own 1.5 s window.
            // Keep the quiet check beyond the inclusive overlap boundary.
            tokio::time::sleep_until((now + Duration::from_millis(1_500)).into()).await;
            assert_quiet(&mut stream).await;
            frames(&sender, 1, 0.8).await;
            frames(&sender, 7, 0.04).await;
            frames(&sender, 11, 0.001).await;
            let next = stream.next().await.unwrap().unwrap();
            assert_eq!(next.kind(), UtteranceKind::Command);
            assert!(next.parakeet_shadow_text.is_empty());
            let status = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            let mic = &status.microphones[0];
            assert_eq!(mic.recoveries, 0);
            let counts = mic.wake.as_ref().unwrap();
            assert_eq!(
                (counts.detected, counts.selected, counts.yielded),
                (2, 2, 0)
            );
            assert_eq!((counts.published, counts.dropped), (1, 1));
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn multi_rate_wake_drops_empty_or_failed_stt_and_yields_to_same_room_immediately() {
    struct Blocked(Arc<Notify>, Option<std::sync::mpsc::Receiver<()>>, bool);
    impl ShadowStt for Blocked {
        fn additional_only(&self) -> bool {
            true
        }
        fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
            self.0.notify_one();
            if let Some(wait) = self.1.take() {
                wait.recv_timeout(Duration::from_secs(3))
                    .map_err(|_| AudioError::Unavailable)?;
                return Ok("delayed".into());
            }
            if self.2 {
                Ok("    ".into())
            } else {
                Err(AudioError::Rejected)
            }
        }
    }
    tokio::time::timeout(Duration::from_secs(10), async {
        for mode in 0..3 {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(64);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner();
            let started = Arc::new(Notify::new());
            let (release, wait) = std::sync::mpsc::channel();
            let blocked = Blocked(started.clone(), (mode == 2).then_some(wait), mode == 0);
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("escritorio"),
                    FrameSource(receiver),
                    Detector,
                    SecondView::default(),
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(blocked)),
                    shutdown,
                ),
            );
            synthetic_candidate(&sender).await;
            started.notified().await;
            if mode != 2 {
                loop {
                    let status = service
                        .get_microphones(Request::new(Empty {}))
                        .await
                        .unwrap()
                        .into_inner();
                    let counts = status.microphones[0].wake.as_ref().unwrap();
                    if counts.dropped > 0 {
                        assert_eq!(counts.published, 0);
                        break;
                    }
                    assert_eq!(counts.published, 0);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
            frames(&sender, 1, 0.8).await;
            frames(&sender, 7, 0.04).await;
            frames(&sender, 11, 0.001).await;
            let primary = tokio::time::timeout(Duration::from_secs(1), stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(primary.kind(), UtteranceKind::Command);
            assert!(primary.parakeet_shadow_text.is_empty());
            if mode == 2 {
                // Release after the ordinary result, without depending on a sleep.
                release.send(()).unwrap();
            }
            assert_quiet(&mut stream).await;
            let status = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            let counts = status.microphones[0].wake.as_ref().unwrap();
            assert_eq!((counts.dropped, counts.published), (1, 1));
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn multi_rate_wake_preserves_a_later_primary_and_stays_out_of_followups() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(64);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let calls = Arc::new(AtomicUsize::new(0));
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("escritorio"),
                FrameSource(receiver),
                Detector,
                SecondView::default(),
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(ExtraVerifier(calls.clone()))),
                shutdown,
            ),
        );
        frames(&sender, 24, 0.001).await;
        frames(&sender, 10, 0.04).await;
        frames(&sender, 1, 0.3).await;
        frames(&sender, 11, 0.04).await;
        // Secondary recording already open. Retain the prefix for this real hit.
        frames(&sender, 1, 0.8).await;
        frames(&sender, 6, 0.04).await;
        frames(&sender, 10, 0.001).await;
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.kind(), UtteranceKind::Command);
        assert!(
            first
                .pcm_f32le
                .as_chunks::<4>()
                .0
                .contains(&0.3_f32.to_le_bytes())
        );
        synthetic_candidate(&sender).await;
        let follow = stream.next().await.unwrap().unwrap();
        assert_eq!(follow.kind(), UtteranceKind::FollowUp);
        assert_eq!(follow.follow_up_of, first.utterance_id);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_delayed_detector_includes_only_the_current_onset_after_a_quiet_gap() {
    tokio::time::timeout(Duration::from_secs(5), async {
        // Each frame lasts 80 ms. The short quiet gap before this name can
        // lie entirely outside the old 1.6 s buffer.
        for (prior, expected) in [
            ([0., 0., 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03], 24),
            ([0.11, 0.11, 0., 0., 0.03, 0.03, 0.03, 0.03, 0.03], 22),
            ([0., 0., 0., 0., 0., 0., 0.03, 0.03, 0.03], 22),
            // Preceding energy can start before Silero marks the first frame.
            // < 13 quiet frames, so the 0.002 default noise floor applies.
            ([0., 0., 0., 0., 0., 0., 0., 0.009, 0.009], 21),
            ([0.11, 0.11, 0.11, 0., 0.03, 0.03, 0.03, 0.03, 0.03], 15),
            ([0.11; 9], 15),
            ([0., 0., 0., 0., 0., 0., 0., 0., 0.009], 15),
        ] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(64);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner();
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("escritorio"),
                    FrameSource(receiver),
                    Detector,
                    Detector,
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Shadow)),
                    shutdown,
                ),
            );
            frames(&sender, 1, 0.11).await;
            for value in prior {
                frames(&sender, 1, value).await;
            }
            frames(&sender, 15, 0.04).await;
            frames(&sender, 1, 0.8).await;
            // Final 40 ms (of 8 quiet frames) closes the endpoint at its exact 5 s cap.
            frames(&sender, 55, 0.2).await;
            frames(&sender, 8, 0.).await;
            let u = stream.next().await.unwrap().unwrap();
            assert_eq!(u.kind(), UtteranceKind::Command);
            assert_eq!(
                u.pcm_f32le.len(),
                ((expected + 1) * FRAME_SAMPLES + 5 * 16000) * 4
            );
            assert!(u.pcm_f32le.len() <= 7 * 16000 * 4);
            assert!((1..=u.captured_at_unix_ms).contains(&u.audio_start_bound_unix_ms));
            let chunks = u.pcm_f32le.as_chunks::<{ FRAME_SAMPLES * 4 }>().0;
            let levels = chunks
                .iter()
                .map(|frame| f32::from_le_bytes(frame[..4].try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(
                levels.iter().position(|v| *v == 0.8),
                Some(expected),
                "{prior:?}"
            );
            assert!(!levels.contains(&0.11));
            assert_eq!(&levels[..expected - 15], &prior[24 - expected..]);
            // The remaining half frame at the cap is quiet.
            let branch = &levels[expected - 15..];
            let rms =
                (branch.iter().map(|x| x * x).sum::<f32>() / (branch.len() as f32 + 0.5)).sqrt();
            assert!((u.rms - rms).abs() < 0.00001);
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn wake_discards_pending_ambient_and_arms_one_same_epoch_follow_up() {
    let started = test_clock_ms();
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                FrameSource(receiver),
                Detector,
                Detector,
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(Shadow)),
                shutdown,
            ),
        );
        frames(&sender, 11, 0.03).await;
        frames(&sender, 1, 0.8).await;
        frames(&sender, 4, 0.2).await;
        frames(&sender, 9, 0.0).await;
        let command = stream.next().await.unwrap().unwrap();
        assert_eq!(command.kind(), UtteranceKind::Command);
        assert!(command.uncontested_wake);
        assert_eq!(command.parakeet_shadow_text, "living");
        // Command includes bounded wake pre-roll + wake frame (0.8) + post-wake speech (0.2) + trailing silence.
        assert!(command.pcm_f32le.len() > (4 + 9) * 1280 * 4);
        assert!(
            command
                .pcm_f32le
                .as_chunks::<4>()
                .0
                .iter()
                .any(|&b| b == 0.8_f32.to_le_bytes())
        );
        assert!(
            command
                .pcm_f32le
                .as_chunks::<4>()
                .0
                .iter()
                .any(|&b| b == 0.2_f32.to_le_bytes())
        );

        frames(&sender, 3, 0.05).await;
        frames(&sender, 8, 0.0).await;
        let follow_up = stream.next().await.unwrap().unwrap();
        assert_eq!(follow_up.kind(), UtteranceKind::FollowUp);
        assert!(command.follow_up_of.is_empty());
        assert_eq!(follow_up.follow_up_of, command.utterance_id);
        assert_ne!(follow_up.utterance_id, command.utterance_id);
        assert!(
            (started..=follow_up.captured_at_unix_ms)
                .contains(&follow_up.audio_start_bound_unix_ms)
        );
        assert_eq!(follow_up.capture_epoch, command.capture_epoch);
        assert!(!follow_up.uncontested_wake);
        assert_eq!(follow_up.parakeet_shadow_text, "hall");
        assert_eq!(follow_up.pcm_f32le, 0.05_f32.to_le_bytes().repeat(3 * 1280));

        frames(&sender, 10, 0.2).await;
        frames(&sender, 8, 0.0).await;
        let ambient = stream.next().await.unwrap().unwrap();
        assert_eq!(ambient.kind(), UtteranceKind::Ambient);
        assert!(ambient.follow_up_of.is_empty());
        assert!(
            (started..=ambient.captured_at_unix_ms).contains(&ambient.audio_start_bound_unix_ms)
        );
        assert!(!ambient.continues_segment);
        assert_eq!(
            ambient.pcm_f32le,
            0.2_f32.to_le_bytes().repeat(10 * FRAME_SAMPLES)
        );
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(snapshot.command_subscribers, Some(1));
        let wake = snapshot
            .microphones
            .iter()
            .find(|m| m.room_id == "living")
            .unwrap()
            .wake
            .as_ref()
            .unwrap();
        // Neither the follow-up nor ambient capture counts as another acoustic wake.
        assert_eq!(
            (wake.detected, wake.selected, wake.published, wake.dropped),
            (1, 1, 1, 0)
        );
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn each_new_winner_replaces_the_acoustic_parent_before_transcription() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: false,
            }))
            .await
            .unwrap()
            .into_inner();
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                FrameSource(receiver),
                Detector,
                Detector,
                0.4,
            )
            .run(service, Arc::new(SharedShadow::new(Shadow)), shutdown),
        );
        let mut parent = String::new();
        for _ in 0..2 {
            frames(&sender, 1, 0.8).await;
            frames(&sender, 4, 0.2).await;
            frames(&sender, 11, 0.0).await;
            let command = stream.next().await.unwrap().unwrap();
            assert_eq!(command.kind(), UtteranceKind::Command);
            assert_eq!(command.follow_up_of, parent);
            assert_ne!(command.utterance_id, parent);
            parent = command.utterance_id;
        }
        frames(&sender, 4, 0.05).await;
        frames(&sender, 9, 0.0).await;
        let next = stream.next().await.unwrap().unwrap();
        assert_eq!(next.kind(), UtteranceKind::FollowUp);
        assert_eq!(next.follow_up_of, parent);
        frames(&sender, 1, 0.8).await;
        frames(&sender, 4, 0.2).await;
        frames(&sender, 11, 0.0).await;
        let fresh = stream.next().await.unwrap().unwrap();
        assert_eq!(fresh.kind(), UtteranceKind::Command);
        assert!(fresh.follow_up_of.is_empty());
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_rejected_detection_or_expired_window_never_links_a_later_winner() {
    for reject in [true, false] {
        tokio::time::timeout(Duration::from_secs(5), async {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(32);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                    include_ambient: false,
                }))
                .await
                .unwrap()
                .into_inner();
            let window = if reject {
                Duration::from_secs(30)
            } else {
                Duration::ZERO
            };
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    FrameSource(receiver),
                    Detector,
                    Detector,
                    0.4,
                )
                .with_follow_up_window(window)
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Shadow)),
                    shutdown,
                ),
            );
            for first in [true, false] {
                frames(&sender, 1, 0.8).await;
                frames(&sender, 4, 0.2).await;
                frames(&sender, 11, 0.0).await;
                let command = stream.next().await.unwrap().unwrap();
                assert_eq!(command.kind(), UtteranceKind::Command);
                assert!(command.follow_up_of.is_empty());
                if first && reject {
                    frames(&sender, 1, 0.8).await;
                    frames(&sender, 36, 0.0).await;
                }
            }
            let snapshot = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            let counts = snapshot.microphones[0].wake.as_ref().unwrap();
            assert_eq!(counts.no_speech, u64::from(reject));
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn a_subthreshold_peak_is_visible_without_triggering_a_command() {
    struct Score;
    impl WakeEngine for Score {
        fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
            Ok(samples[0])
        }
    }
    tokio::time::timeout(Duration::from_secs(4), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let worker = tokio::spawn(
            RoomPipeline::new(&room("living"), FrameSource(receiver), Detector, Score, 0.4).run(
                service.clone(),
                Arc::new(SharedShadow::new(Shadow)),
                shutdown,
            ),
        );
        for score in [0.15, 0.257, 0.21, 0.07] {
            frames(&sender, 1, score).await;
        }
        wait_for_frames(&service, 4).await;
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let mic = &snapshot.microphones[0];
        let peak = mic.wake_peak.as_ref().unwrap();
        assert_eq!(peak.score.to_bits(), 0.257_f32.to_bits());
        assert_eq!(peak.threshold.to_bits(), 0.4_f32.to_bits());
        assert!(peak.age_ms < 15_000);
        assert_eq!(mic.wake.as_ref().unwrap().detected, 0);
        frames(&sender, 1, 0.5).await;
        // A louder score while the command is open is not a new activation.
        frames(&sender, 2, 0.9).await;
        wait_for_frames(&service, 7).await;
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let mic = &snapshot.microphones[0];
        assert_eq!(
            mic.wake_peak.as_ref().unwrap().score.to_bits(),
            0.5_f32.to_bits()
        );
        assert_eq!(mic.wake.as_ref().unwrap().detected, 1);
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct MarginalWake;

impl WakeEngine for MarginalWake {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if samples[0].to_bits() == 0.001_f32.to_bits() {
            return Ok(0.42);
        }
        Detector.wake_score(samples)
    }
}

#[tokio::test]
async fn strict_guard_counts_only_filtered_frames_and_preserves_a_clear_wake() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: false,
            }))
            .await
            .unwrap()
            .into_inner();
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                FrameSource(receiver),
                Detector,
                MarginalWake,
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(Shadow)),
                shutdown,
            ),
        );
        for _ in 0..3 {
            frames(&sender, 1, 0.8).await;
            frames(&sender, 36, 0.0).await;
        }
        frames(&sender, 5, 0.001).await;
        frames(&sender, 1, 0.8).await;
        // A score over threshold during a capture is not a blocked frame.
        frames(&sender, 1, 0.001).await;
        frames(&sender, 5, 0.2).await;
        frames(&sender, 11, 0.0).await;
        assert_eq!(
            stream.next().await.unwrap().unwrap().kind(),
            UtteranceKind::Command
        );
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let counts = snapshot.microphones[0].wake.as_ref().unwrap();
        assert_eq!(
            (counts.detected, counts.no_speech, counts.published),
            (4, 3, 1)
        );
        assert_eq!(
            (counts.guard_blocked_frames, counts.playback_blocked_frames),
            (5, 0)
        );
        assert_eq!(counts.guard_strict_blocked_frames, 5);
        assert_eq!(counts.guard_strict_blocked_voice_frames, 0);
        assert_eq!(counts.guard_cooldown_frames, 0);
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn wake_diagnostics_distinguish_silence_capped_speech_and_no_subscribers() {
    for (speech, quiet, expected) in [
        (0, 36, (1, 0, 0, 0)),
        (65, 0, (0, 1, 0, 0)),
        (4, 11, (0, 0, 1, 1)),
    ] {
        tokio::time::timeout(Duration::from_secs(5), async {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(16);
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    FrameSource(receiver),
                    Detector,
                    Detector,
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Shadow)),
                    shutdown,
                ),
            );
            frames(&sender, 1, 0.8).await;
            frames(&sender, speech, 0.2).await;
            frames(&sender, quiet, 0.0).await;
            wait_for_frames(&service, (1 + speech + quiet) as u64).await;
            loop {
                let snapshot = service
                    .get_microphones(Request::new(Empty {}))
                    .await
                    .unwrap()
                    .into_inner();
                assert_eq!(snapshot.command_subscribers, Some(0));
                let counts = snapshot.microphones[0].wake.as_ref().unwrap();
                assert_eq!((counts.detected, counts.published), (1, 0));
                if counts.dropped + counts.incomplete + counts.no_speech > 0 {
                    assert_eq!(
                        (
                            counts.no_speech,
                            counts.incomplete,
                            counts.selected,
                            counts.dropped
                        ),
                        expected
                    );
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn capture_seal_drops_partial_ambient_before_muting_and_resuming() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (capture, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let mut ambient = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                FrameSource(receiver),
                Detector,
                Detector,
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(FailedShadow)),
                shutdown.clone(),
            ),
        );
        let coordinator = tokio::spawn(run_capture_control(capture.clone(), shutdown));
        frames(&sender, 11, 0.2).await;
        wait_for_frames(&service, 11).await;
        capture.lock().unwrap().set_muted(true, 0).unwrap();
        while !capture.lock().unwrap().status().total_mute_confirmed {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(capture.lock().unwrap().status().live_capture_owners, 0);
        assert_quiet(&mut ambient).await;
        capture.lock().unwrap().set_muted(false, 1).unwrap();

        frames(&sender, 9, 0.0).await;
        wait_for_frames(&service, 20).await;
        assert_quiet(&mut ambient).await;
        frames(&sender, 10, 0.4).await;
        frames(&sender, 8, 0.0).await;
        let resumed = ambient.next().await.unwrap().unwrap();
        assert_eq!(resumed.kind(), UtteranceKind::Ambient);
        assert_eq!(resumed.capture_epoch, 2);
        let mut expected = 0.0_f32.to_le_bytes().repeat(6 * FRAME_SAMPLES);
        expected.extend(0.4_f32.to_le_bytes().repeat(10 * FRAME_SAMPLES));
        assert_eq!(resumed.pcm_f32le, expected);
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        coordinator.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn ambient_recovery_discards_partial_pcm_and_caps_continuous_speech() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let mut ambient = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                FrameSource(receiver),
                Detector,
                Detector,
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(FailedShadow)),
                shutdown,
            ),
        );
        frames(&sender, 11, 0.2).await;
        wait_for_frames(&service, 11).await;
        sender.send(Err(AudioError::Unavailable)).await.unwrap();
        frames(&sender, 9, 0.0).await;
        wait_for_frames(&service, 20).await;
        assert_quiet(&mut ambient).await;

        frames(&sender, 150, 0.3).await;
        let capped = ambient.next().await.unwrap().unwrap();
        assert_eq!(capped.kind(), UtteranceKind::Ambient);
        assert_eq!(capped.capture_epoch, 0);
        let mut expected = 0.0_f32.to_le_bytes().repeat(6 * FRAME_SAMPLES);
        expected.extend(0.3_f32.to_le_bytes().repeat(144 * FRAME_SAMPLES));
        assert_eq!(capped.pcm_f32le, expected);
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn room_retries_do_not_interrupt_another_rooms_utterances() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (capture, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let shadow = Arc::new(SharedShadow::new(Shadow));
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let healthy_attempts = Arc::new(Mutex::new(Vec::new()));
        let broken_attempts = Arc::new(Mutex::new(Vec::new()));
        let healthy = RoomPipeline::new(
            &room("living"),
            Script {
                attempts: healthy_attempts.clone(),
                failures: 0,
                utterances: 5,
                sample: 0.2,
                frame: 0,
                broken: false,
            },
            Detector,
            Detector,
            0.4,
        );
        let broken = RoomPipeline::new(
            &room("hall"),
            Script {
                attempts: broken_attempts.clone(),
                failures: 2,
                utterances: 2,
                sample: 0.05,
                frame: 0,
                broken: false,
            },
            Detector,
            Detector,
            0.4,
        );
        let first = tokio::spawn(healthy.run(service.clone(), shadow.clone(), shutdown.clone()));
        let second = tokio::spawn(broken.run(service.clone(), shadow, shutdown));

        let mut ids = std::collections::HashSet::new();
        let mut counts = std::collections::BTreeMap::new();
        for index in 0..7 {
            let utterance = stream.next().await.unwrap().unwrap();
            if index == 0 {
                assert_eq!(utterance.room_id, "living");
            }
            assert_eq!(utterance.room_id, utterance.parakeet_shadow_text);
            assert_eq!(utterance.sample_rate, 16_000);
            assert_eq!(utterance.pcm_f32le.len() % (1280 * 4), 0);
            let frame_count = utterance.pcm_f32le.len() / (1280 * 4);
            assert!(
                (14..=24).contains(&frame_count),
                "unexpected frame_count={frame_count}"
            );
            assert!(ids.insert(utterance.utterance_id));
            *counts.entry(utterance.room_id).or_insert(0) += 1;
        }
        assert_eq!(counts.get("living"), Some(&5));
        assert_eq!(counts.get("hall"), Some(&2));
        let attempts = broken_attempts.lock().unwrap().clone();
        assert_eq!(attempts.len(), 3);
        assert!(attempts[1] - attempts[0] >= Duration::from_millis(100));
        assert!(attempts[2] - attempts[1] >= Duration::from_millis(200));
        assert_eq!(healthy_attempts.lock().unwrap().len(), 1);

        let microphones = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let hall = microphones
            .microphones
            .iter()
            .find(|room| room.room_id == "hall")
            .unwrap();
        let living = microphones
            .microphones
            .iter()
            .find(|room| room.room_id == "living")
            .unwrap();
        assert_eq!(hall.recoveries, 2);
        assert_eq!(living.recoveries, 0);

        stop.send_replace(true);
        first.await.unwrap().unwrap();
        second.await.unwrap().unwrap();
        assert_eq!(capture.lock().unwrap().status().live_capture_owners, 0);
    })
    .await
    .unwrap();
}

struct FailedShadow;

impl ShadowStt for FailedShadow {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        std::thread::sleep(Duration::from_millis(5));
        Err(AudioError::Adapter(
            "injected Parakeet inference failure".into(),
        ))
    }
}

#[tokio::test]
async fn shadow_inference_error_preserves_the_command_and_reports_model_latency() {
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let room = RoomPipeline::new(
        &room("living"),
        Script {
            attempts: Arc::default(),
            failures: 0,
            utterances: 1,
            sample: 0.2,
            frame: 0,
            broken: false,
        },
        Detector,
        Detector,
        0.4,
    );
    let worker =
        tokio::spawn(room.run(service, Arc::new(SharedShadow::new(FailedShadow)), shutdown));

    let utterance = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(utterance.room_id, "living");
    assert!(utterance.parakeet_shadow_text.is_empty());
    assert!(utterance.parakeet_latency_ms >= 5);
    assert!(!utterance.pcm_f32le.is_empty());

    stop.send_replace(true);
    worker.await.unwrap().unwrap();
}

struct BlockingShadow {
    entered: Arc<Notify>,
    release: std::sync::mpsc::Receiver<()>,
}

impl ShadowStt for BlockingShadow {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.entered.notify_one();
        self.release.recv_timeout(Duration::from_secs(4)).unwrap();
        Ok("sealed transcript".into())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn total_mute_waits_for_inflight_shadow_work_and_discards_its_result() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (capture, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let entered = Arc::new(Notify::new());
        let (release, wait) = std::sync::mpsc::channel();
        let shadow = Arc::new(SharedShadow::new(BlockingShadow {
            entered: entered.clone(),
            release: wait,
        }));
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let pipeline = RoomPipeline::new(
            &room("living"),
            Script {
                attempts: Arc::default(),
                failures: 0,
                utterances: 1,
                sample: 0.2,
                frame: 0,
                broken: false,
            },
            Detector,
            Detector,
            0.4,
        );
        let worker = tokio::spawn(pipeline.run(service, shadow, shutdown.clone()));
        let coordinator = tokio::spawn(run_capture_control(capture.clone(), shutdown));

        entered.notified().await;
        capture.lock().unwrap().set_muted(true, 0).unwrap();
        let status = capture.lock().unwrap().status();
        assert!(status.ingress_sealed && !status.total_mute_confirmed);
        assert_eq!(status.live_capture_owners, 1);
        release.send(()).unwrap();

        loop {
            if capture.lock().unwrap().status().total_mute_confirmed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            capture.lock().unwrap().status().phase(),
            CapturePhase::Muted
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(30), stream.next())
                .await
                .is_err()
        );
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        coordinator.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct DeadIsochSource {
    reboots: Arc<AtomicUsize>,
    starts: Arc<AtomicUsize>,
    frames: usize,
    fail_forever: bool,
}

impl CaptureSource for DeadIsochSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        self.starts.fetch_add(1, Ordering::Relaxed);
        self.frames = 0;
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut buf = [0.0_f32; FRAME_SAMPLES];
        loop {
            let value = if !self.fail_forever && self.reboots.load(Ordering::Relaxed) >= 1 {
                0.002
            } else {
                0.0
            };
            buf.fill(value);
            self.frames += 1;
            match producer.push(&buf).await {
                Ok(()) => (),
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    fn supports_dead_isoch_watchdog(&self) -> bool {
        true
    }

    fn dsp_probe(&self) -> Option<Arc<dyn DspProbe>> {
        Some(Arc::new(watchdog::Events::unmuted()))
    }

    async fn reboot(&mut self, permit: RecoveryPermit) -> Result<bool, AudioError> {
        assert!(permit());
        self.reboots.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }
}

#[tokio::test]
async fn dead_isochronous_watchdog_reboots_and_enforces_hourly_rate_limit() {
    tokio::time::timeout(Duration::from_secs(8), async {
        let (capture, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let reboots = Arc::new(AtomicUsize::new(0));
        let starts = Arc::new(AtomicUsize::new(0));
        let shadow = Arc::new(SharedShadow::new(CountShadow(Arc::default())));
        let pipeline = RoomPipeline::new(
            &room("living"),
            DeadIsochSource {
                reboots: reboots.clone(),
                starts: starts.clone(),
                frames: 0,
                fail_forever: true,
            },
            Detector,
            Detector,
            0.4,
        );
        let worker = tokio::spawn(pipeline.run(service.clone(), shadow, shutdown.clone()));
        let coordinator = tokio::spawn(run_capture_control(capture, shutdown));

        while starts.load(Ordering::Relaxed) < 5 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        while !service
            .get_health(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .detail
            .contains("capture_zero_runs=5")
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(reboots.load(Ordering::Relaxed), 4);
        assert_eq!(starts.load(Ordering::Relaxed), 5);
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        coordinator.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct FixedAzimuthProbe(Arc<AtomicUsize>);

#[tonic::async_trait]
impl DspProbe for FixedAzimuthProbe {
    async fn read_azimuth(&self) -> Option<f32> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Some(1.0)
    }
}

struct ContinuousDoaSource {
    frames: usize,
    polled: Arc<AtomicUsize>,
}

impl CaptureSource for ContinuousDoaSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut buf = [0.0_f32; FRAME_SAMPLES];
        loop {
            // Advance both the 80 ms audio frames and 500 ms DSP polling on
            // the same simulated clock. Two readings per 12 s are not proof
            // of a stable direction throughout either complete segment.
            tokio::time::sleep(Duration::from_millis(80)).await;
            let val = if self.frames < 5 {
                0.001
            } else if self.frames < 310 {
                0.3
            } else {
                0.0
            };
            buf.fill(val);
            self.frames += 1;
            match producer.push(&buf).await {
                Ok(()) => (),
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    fn dsp_probe(&self) -> Option<Arc<dyn DspProbe>> {
        Some(Arc::new(FixedAzimuthProbe(self.polled.clone())))
    }
}

#[tokio::test(start_paused = true)]
async fn continuous_ambient_speech_chains_without_blind_spot_and_tracks_doa() {
    tokio::time::timeout(Duration::from_secs(30), async {
        let (_, service) = services();
        let polled = Arc::new(AtomicUsize::new(0));
        let (stop, shutdown) = watch::channel(false);
        let mut ambient = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                ContinuousDoaSource {
                    frames: 0,
                    polled: Arc::clone(&polled),
                },
                Detector,
                Detector,
                0.4,
            )
            .run(
                service,
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown,
            ),
        );

        let first = ambient.next().await.unwrap().unwrap();
        let second = ambient.next().await.unwrap().unwrap();
        assert!(!first.continues_segment);
        assert!(second.continues_segment);
        let count = polled.load(Ordering::Relaxed);
        assert!(
            (46..=50).contains(&count),
            "unexpected DSP cadence: {count}"
        );
        for seg in [&first, &second] {
            assert!(seg.has_doa);
            assert!((seg.doa_azimuth_rad - 1.0).abs() < 0.05);
            assert!(seg.doa_stability > 0.9);
            assert!(seg.speech_ratio > 0.8);
        }
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct SilentShadowStub;

impl ShadowStt for SilentShadowStub {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        Ok(String::new())
    }
}

struct LongContinuousSource {
    frames: usize,
    total_frames: usize,
}

impl CaptureSource for LongContinuousSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut buf = [0.0_f32; FRAME_SAMPLES];
        loop {
            if self.frames >= self.total_frames + 16 {
                return std::future::pending().await;
            }
            let val = if self.frames < 5 || self.frames >= self.total_frames {
                0.001
            } else {
                0.3
            };
            buf.fill(val);
            self.frames += 1;
            match producer.push(&buf).await {
                Ok(()) => (),
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

#[tokio::test]
async fn one_hour_continuous_ambient_speech_streams_without_drops_or_unbounded_buffers() {
    tokio::time::timeout(Duration::from_secs(20), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let mut ambient = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        // 45,000 frames * 80 ms = 3,600 seconds (1 hour of continuous speech).
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                LongContinuousSource {
                    frames: 0,
                    total_frames: 45_000,
                },
                Detector,
                Detector,
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown,
            ),
        );

        let mut segments = 0_usize;
        while segments < 300 {
            let seg = ambient.next().await.unwrap().unwrap();
            assert_eq!(seg.kind(), UtteranceKind::Ambient);
            assert!(
                seg.pcm_f32le.len() <= 150 * FRAME_SAMPLES * 4,
                "segment {} exceeded 12s PCM cap: {} bytes",
                segments,
                seg.pcm_f32le.len()
            );
            if segments == 0 {
                assert!(!seg.continues_segment);
            } else {
                assert!(
                    seg.continues_segment,
                    "segment {segments} should chain cleanly"
                );
            }
            segments += 1;
        }
        let health = service
            .get_health(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert!(
            health.detail.contains("utterances_dropped=0"),
            "unexpected dropped utterances: {}",
            health.detail
        );
        assert!(
            health.detail.contains("utterances_lagged=0"),
            "unexpected lagged utterances: {}",
            health.detail
        );

        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct CountingDspProbe(Arc<AtomicUsize>, bool);

#[tonic::async_trait]
impl DspProbe for CountingDspProbe {
    async fn read_azimuth(&self) -> Option<f32> {
        let previous = self.0.fetch_add(1, Ordering::Relaxed);
        (!self.1 || previous == 0).then_some(0.75)
    }
}

struct ProbedFrameSource {
    rx: mpsc::Receiver<Result<f32, AudioError>>,
    probe_calls: Arc<AtomicUsize>,
    fail_after_first: bool,
}

impl CaptureSource for ProbedFrameSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut buf = [0.0_f32; FRAME_SAMPLES];
        loop {
            let level = self.rx.recv().await.ok_or(AudioError::Unavailable)??;
            buf.fill(level);
            match producer.push(&buf).await {
                Ok(()) => (),
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    fn dsp_probe(&self) -> Option<Arc<dyn DspProbe>> {
        Some(Arc::new(CountingDspProbe(
            Arc::clone(&self.probe_calls),
            self.fail_after_first,
        )))
    }
}

async fn single_probe_clip(wait_for_failed_probe: bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let mut ambient = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let calls = Arc::new(AtomicUsize::new(0));
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                ProbedFrameSource {
                    rx: receiver,
                    probe_calls: Arc::clone(&calls),
                    fail_after_first: true,
                },
                Detector,
                Detector,
                0.4,
            )
            .run(
                service,
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown,
            ),
        );
        while calls.load(Ordering::Relaxed) < 1 + usize::from(wait_for_failed_probe) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        frames(&sender, 12, 0.1).await;
        frames(&sender, 8, 0.).await;
        let segment = ambient.next().await.unwrap().unwrap();
        assert_eq!(segment.kind(), UtteranceKind::Ambient);
        assert!(
            !segment.has_doa,
            "one reading was assigned stability {}",
            segment.doa_stability
        );
        assert_eq!(segment.doa_stability, 0.);
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn one_dsp_read_is_not_independent_evidence_on_every_voiced_frame() {
    single_probe_clip(false).await;
}

#[tokio::test]
async fn a_dsp_read_failure_never_leaves_a_stable_direction_behind() {
    single_probe_clip(true).await;
}

#[tokio::test]
async fn dsp_probe_runs_only_with_ambient_demand_and_pauses_during_active_wake_command() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (sender, receiver) = mpsc::channel(32);
        let probe_calls = Arc::new(AtomicUsize::new(0));
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                ProbedFrameSource {
                    rx: receiver,
                    probe_calls: Arc::clone(&probe_calls),
                    fail_after_first: false,
                },
                Detector,
                Detector,
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(Shadow)),
                shutdown,
            ),
        );

        // Without ambient demand, DSP polling must stay completely idle.
        frames(&sender, 5, 0.0).await;
        wait_for_frames(&service, 5).await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(probe_calls.load(Ordering::Relaxed), 0);

        // Subscribing with include_ambient activates the independent DSP poller.
        let mut ambient = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        let deadline = Instant::now() + Duration::from_secs(1);
        while probe_calls.load(Ordering::Relaxed) == 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(probe_calls.load(Ordering::Relaxed) >= 1);

        // Trigger a wake command: capture_busy must become true and pause DSP polling
        // across a >500ms window while the post-wake endpoint is still listening.
        frames(&sender, 1, 0.8).await;
        wait_for_frames(&service, 6).await;
        tokio::time::sleep(Duration::from_millis(10)).await;
        let during_wake = probe_calls.load(Ordering::Relaxed);
        for step in 0..4 {
            tokio::time::sleep(Duration::from_millis(160)).await;
            frames(&sender, 1, 0.2).await;
            wait_for_frames(&service, 7 + step).await;
        }
        assert_eq!(probe_calls.load(Ordering::Relaxed), during_wake);

        frames(&sender, 9, 0.0).await;
        let cmd = ambient.next().await.unwrap().unwrap();
        assert_eq!(cmd.kind(), UtteranceKind::Command);
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct NoAudioFailSource {
    firmware: fn() -> Result<bool, AudioError>,
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl CaptureSource for NoAudioFailSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        self.events.lock().unwrap().push("start");
        Ok(())
    }

    async fn run(
        &mut self,
        _producer: CaptureProducer,
        _counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        Err(AudioError::Unavailable)
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        self.events.lock().unwrap().push("stop");
        Ok(())
    }

    fn supports_dead_isoch_watchdog(&self) -> bool {
        true
    }

    async fn reboot(&mut self, permit: RecoveryPermit) -> Result<bool, AudioError> {
        assert!(permit());
        let result = (self.firmware)();
        self.events
            .lock()
            .unwrap()
            .push(if matches!(result, Ok(false)) {
                "veto"
            } else {
                "reboot"
            });
        result
    }

    async fn reset_stalled_usb(&mut self, permit: RecoveryPermit) -> Result<bool, AudioError> {
        assert!(permit());
        self.events.lock().unwrap().push("reset");
        Ok(true)
    }
}

async fn failed_start_recovery(veto: bool) -> (Vec<&'static str>, String) {
    let (capture, _) = services();
    let service = Arc::new(
        AudioService::new(
            capture,
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [nexa_proto::v1::ZoneState {
                room_id: "living".into(),
                zone_id: "zone_living".into(),
                ma1260_zone: 1,
                ..Default::default()
            }],
        )
        .unwrap(),
    );
    let (stop, shutdown) = watch::channel(false);
    let events = Arc::new(Mutex::new(Vec::new()));
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("living"),
            NoAudioFailSource {
                firmware: if veto {
                    || Ok(false)
                } else {
                    || Err(AudioError::Unavailable)
                },
                events: events.clone(),
            },
            Detector,
            Detector,
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown,
        ),
    );
    tokio::time::timeout(Duration::from_secs(6), async {
        while events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| **e == "reboot" || **e == "veto")
            .count()
            < if veto { 1 } else { 2 }
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    let log = events.lock().unwrap().clone();
    let health = service
        .get_health(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    (log, health.detail)
}

#[tokio::test]
async fn firmware_veto_is_neither_a_reboot_nor_permission_for_usb_reset() {
    let (log, detail) = failed_start_recovery(true).await;
    assert_eq!(
        &log[..7],
        ["start", "stop", "start", "stop", "start", "stop", "veto"]
    );
    assert!(!log.contains(&"reset"));
    assert!(detail.contains("watchdog_reboots=0"));
}

#[tokio::test]
async fn failed_firmware_reboot_can_request_one_device_check_after_three_silent_failures() {
    let (log, detail) = failed_start_recovery(false).await;
    assert_eq!(
        &log[..8],
        [
            "start", "stop", "start", "stop", "start", "stop", "reboot", "reset"
        ]
    );
    assert_eq!(log.iter().filter(|e| **e == "reset").count(), 1);
    assert!(detail.contains("watchdog_reboots=1"));
}

#[tokio::test]
async fn watchdog_stops_before_reboot_and_reboots_after_consecutive_no_audio_failures() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (capture, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let events = Arc::new(Mutex::new(Vec::new()));
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                NoAudioFailSource {
                    firmware: || Ok(true),
                    events: Arc::clone(&events),
                },
                Detector,
                Detector,
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown.clone(),
            ),
        );
        let coordinator = tokio::spawn(run_capture_control(capture, shutdown));

        while !events.lock().unwrap().contains(&"reboot") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let prefix = {
            let log = events.lock().unwrap();
            let pos = log.iter().position(|&ev| ev == "reboot").unwrap();
            log[..=pos].to_vec()
        };
        assert_eq!(
            prefix,
            vec!["start", "stop", "start", "stop", "start", "stop", "reboot"]
        );

        let health = service
            .get_health(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert!(
            health.detail.contains("watchdog_reboots=1"),
            "unexpected health detail: {}",
            health.detail
        );

        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        coordinator.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct PartialZeroSource {
    events: Arc<Mutex<Vec<&'static str>>>,
    chunks_pushed: Arc<AtomicUsize>,
    reboots: Arc<AtomicUsize>,
}

impl CaptureSource for PartialZeroSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        self.events.lock().unwrap().push("start");
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let chunk = if self.reboots.load(Ordering::Relaxed) >= 1 {
            [0.002_f32; 320]
        } else {
            [0.0_f32; 320]
        };
        loop {
            match producer.push(&chunk).await {
                Ok(()) => {
                    self.chunks_pushed.fetch_add(1, Ordering::Relaxed);
                }
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
            tokio::task::yield_now().await;
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        self.events.lock().unwrap().push("stop");
        Ok(())
    }

    fn supports_dead_isoch_watchdog(&self) -> bool {
        true
    }

    fn dsp_probe(&self) -> Option<Arc<dyn DspProbe>> {
        Some(Arc::new(watchdog::Events::unmuted()))
    }

    async fn reboot(&mut self, permit: RecoveryPermit) -> Result<bool, AudioError> {
        assert!(permit());
        self.events.lock().unwrap().push("reboot");
        self.reboots.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }
}

#[tokio::test]
async fn dead_isoch_watchdog_counts_exact_80ms_frames_even_on_partial_chunks() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (capture, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let events = Arc::new(Mutex::new(Vec::new()));
        let chunks_pushed = Arc::new(AtomicUsize::new(0));
        let reboots = Arc::new(AtomicUsize::new(0));
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                PartialZeroSource {
                    events: Arc::clone(&events),
                    chunks_pushed: Arc::clone(&chunks_pushed),
                    reboots: Arc::clone(&reboots),
                },
                Detector,
                Detector,
                0.4,
            )
            .run(
                service,
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown.clone(),
            ),
        );
        let coordinator = tokio::spawn(run_capture_control(capture, shutdown));

        while reboots.load(Ordering::Relaxed) < 1 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // 75 frames * 1280 samples = 300 chunks of 320 samples (must NOT fire at 75 chunks).
        assert!(chunks_pushed.load(Ordering::Relaxed) >= 300);
        let log = events.lock().unwrap().clone();
        let reboot_idx = log.iter().position(|&ev| ev == "reboot").unwrap();
        assert_eq!(&log[..=reboot_idx], &["start", "stop", "reboot"]);

        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        coordinator.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct CounterSource;

impl CaptureSource for CounterSource {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        counters.xruns.fetch_add(2, Ordering::Relaxed);
        counters.ring_overruns.fetch_add(3, Ordering::Relaxed);
        let _ = producer.push(&[0.002_f32; FRAME_SAMPLES]).await;
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

#[tokio::test]
async fn capture_counters_are_reported_in_health_detail() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let worker = tokio::spawn(
            RoomPipeline::new(&room("living"), CounterSource, Detector, Detector, 0.4).run(
                service.clone(),
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown,
            ),
        );
        wait_for_frames(&service, 1).await;
        let health = service
            .get_health(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert!(
            health.detail.contains("capture_xruns=2"),
            "detail={}",
            health.detail
        );
        assert!(
            health.detail.contains("ring_overruns=3"),
            "detail={}",
            health.detail
        );
        assert!(
            health.detail.contains("watchdog_reboots=0"),
            "detail={}",
            health.detail
        );
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

struct IntermittentInput {
    attempts: usize,
    trickle_first: bool,
    reboots: Arc<AtomicUsize>,
}

impl CaptureSource for IntermittentInput {
    async fn start(&mut self) -> Result<(), AudioError> {
        self.attempts += 1;
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        if self.trickle_first && self.attempts == 1 {
            loop {
                producer
                    .push(&[0.01])
                    .await
                    .map_err(|_| AudioError::Unavailable)?;
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
        producer
            .push(&[0.01; FRAME_SAMPLES])
            .await
            .map_err(|_| AudioError::Unavailable)?;
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
    fn supports_dead_isoch_watchdog(&self) -> bool {
        true
    }
    async fn reboot(&mut self, permit: RecoveryPermit) -> Result<bool, AudioError> {
        assert!(permit());
        self.reboots.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }
}

struct IntermittentVad(usize);

impl VadEngine for IntermittentVad {
    fn speech_probability(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        if self.0 == 0 {
            return Ok(0.0);
        }
        self.0 -= 1;
        Err(AudioError::Unavailable)
    }
}

#[tokio::test]
async fn partial_reads_have_one_frame_deadline_and_model_errors_never_reboot_live_input() {
    tokio::time::timeout(Duration::from_secs(7), async {
        for (trickle_first, failures) in [(true, 0), (false, 3)] {
            let (capture, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let reboots = Arc::new(AtomicUsize::new(0));
            let source = IntermittentInput {
                attempts: 0,
                trickle_first,
                reboots: reboots.clone(),
            };
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    source,
                    IntermittentVad(failures),
                    Detector,
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown.clone(),
                ),
            );
            let coordinator = tokio::spawn(run_capture_control(capture, shutdown));
            wait_for_frames(&service, failures as u64 + 1).await;
            let status = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            assert_eq!(
                status.microphones[0].recoveries,
                if trickle_first { 1 } else { 3 }
            );
            assert!(!status.stale);
            assert_eq!(reboots.load(Ordering::Relaxed), 0);
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
            coordinator.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn only_a_discarded_louder_endpoint_releases_the_original_rooms_complete_wake() {
    let started = test_clock_ms();
    use nexa_audiod::arbiter::WakeArbiter;
    tokio::time::timeout(Duration::from_secs(8), async {
        for (speech, quiet, recovered, peer_first) in [
            (0, 36, true, false),
            (65, 0, true, false),
            (4, 11, false, false),
            (0, 36, true, true),
            (65, 0, true, true),
            (4, 11, false, true),
        ] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                    include_ambient: false,
                }))
                .await
                .unwrap()
                .into_inner();
            let arb = WakeArbiter::default();
            let start = |id: &str| {
                let (tx, rx) = mpsc::channel(16);
                let pipe = RoomPipeline::new(&room(id), FrameSource(rx), Detector, Detector, 0.4)
                    .with_arbiter(arb.clone());
                let handle = tokio::spawn(pipe.run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Shadow)),
                    shutdown.clone(),
                ));
                (tx, handle)
            };
            let (peer, hall) = start("hall");
            let (mine, living) = start("living");
            let wait_room =
                |id: &'static str, count: u64| wait_for_input(&service, Some(id), count);
            frames(&peer, 1, 0.95).await;
            frames(&peer, 1, 0.0).await;
            wait_room("hall", 2).await;
            frames(&mine, 1, 0.8).await;
            frames(&mine, 4, 0.2).await;
            wait_room("living", 5).await;
            if !peer_first {
                frames(&mine, 18, 0.).await;
                wait_room("living", 23).await;
                assert_quiet(&mut stream).await;
            }
            frames(&peer, speech, 0.25).await;
            frames(&peer, quiet, 0.).await;
            wait_room("hall", (2 + speech + quiet) as u64).await;
            if peer_first {
                frames(&mine, 18, 0.).await;
                wait_room("living", 23).await;
            }
            frames(&mine, 4, 0.).await;
            let capture = stream.next().await.unwrap().unwrap();
            assert!(!capture.uncontested_wake);
            assert!(
                (started..=capture.captured_at_unix_ms)
                    .contains(&capture.audio_start_bound_unix_ms)
            );
            assert_eq!(capture.room_id, if recovered { "living" } else { "hall" });
            if recovered {
                assert!(capture.ambiguous_source);
            }
            assert_eq!(
                capture.kind(),
                if recovered {
                    UtteranceKind::RecoveredCommand
                } else {
                    UtteranceKind::Command
                }
            );
            assert_eq!(capture.room_id, capture.parakeet_shadow_text);
            wait_room("living", 27).await;
            let snapshot = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            let mut yielded = 0;
            let mut selected = 0;
            let mut released = 0;
            let mut published = 0;
            for row in &snapshot.microphones {
                let wake = row.wake.as_ref().unwrap();
                yielded += wake.yielded;
                selected += wake.selected;
                released += wake.recovered;
                published += wake.published;
                assert_eq!(wake.dropped, 0);
            }
            assert_eq!(yielded, u64::from(!recovered));
            assert_eq!(
                (selected, released, published),
                (1, u64::from(recovered), 1)
            );
            assert_quiet(&mut stream).await;
            stop.send_replace(true);
            hall.await.unwrap().unwrap();
            living.await.unwrap().unwrap();
            assert_quiet(&mut stream).await;
        }
    })
    .await
    .unwrap();
}

/// Exercise a real UDS stream and the room worker together. A quiet user
/// should not have to outshout the speaker or repeat a clipped wake.
#[tokio::test]
async fn local_playback_stops_before_endpoint_and_keeps_only_the_interrupted_command_prefix() {
    use nexa_proto::v1::{PlayAudioChunk, ZoneState};

    tokio::time::timeout(Duration::from_secs(10), async {
        struct Voiced(f32);
        impl VadEngine for Voiced {
            fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
                Detector.speech_probability(samples).map(|p| p * self.0)
            }
        }
        #[derive(Default)]
        struct DualPlayback(SecondView);
        impl WakeEngine for DualPlayback {
            fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
                self.0.wake_score(samples)?;
                MarginalWake.wake_score(samples)
            }
            fn additional_score(&self) -> Option<f32> {
                self.0.additional_score()
            }
        }
        for (lead, confidence, needs_wake, provisional) in [
            (2, 0.86, true, false),
            (3, 0.86, false, false),
            (2, 1., false, false),
            (2, 0.86, true, true),
        ] {
            let (capture, _) = services();
            let service = Arc::new(
                AudioService::new(
                    capture,
                    Ma1260::new(Ma1260Connection::Simulation),
                    Simulation,
                    [ZoneState {
                        zone_id: "zone_living".into(),
                        room_id: "living".into(),
                        ma1260_zone: 1,
                        ..Default::default()
                    }],
                )
                .unwrap(),
            );
            let (mut client, server, _socket) = playback::connect(service.clone()).await;
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                    include_ambient: false,
                }))
                .await
                .unwrap()
                .into_inner();
            let (stop, shutdown) = watch::channel(false);
            let (sender, receiver) = mpsc::channel(64);
            let events = Arc::new(watchdog::Events::unmuted());
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    watchdog::Mic(FrameSource(receiver), events.clone()),
                    Voiced(confidence),
                    DualPlayback::default(),
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Shadow)),
                    shutdown,
                ),
            );
            let prior = if provisional {
                frames(&sender, 24, 0.0008).await;
                frames(&sender, 10, 0.04).await;
                frames(&sender, 1, 0.3).await;
                frames(&sender, 10, 0.04).await;
                wait_for_frames(&service, 45).await;
                45
            } else {
                0
            };
            let response = tokio::spawn(async move {
                // The fake mic encodes detections as constant levels. A constant
                // output correlates perfectly with every level once two 40 ms
                // packets have played. Use a distinct 400 Hz tone at 24 kHz.
                let period: Vec<_> = (0..60)
                    .flat_map(|i| {
                        let phase = std::f32::consts::TAU * i as f32 / 60.0;
                        (0.05 * phase.sin()).to_le_bytes()
                    })
                    .collect();
                client
                    .play_audio_stream(tokio_stream::iter([PlayAudioChunk {
                        playback_id: "a".into(),
                        zone_id: "zone_living".into(),
                        sample_rate: 24_000,
                        pcm_f32le: period.repeat(1_600),
                        barge_in_token: "play".into(),
                        is_final: true,
                        priority: 1,
                    }]))
                    .await
                    .unwrap()
                    .into_inner()
            });
            loop {
                if service
                    .get_zones(Request::new(Empty {}))
                    .await
                    .unwrap()
                    .into_inner()
                    .zones[0]
                    .speaking
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            // Report a frozen raw input, but do not stop capture or reset
            // the USB interface under active playback.
            let frozen = if provisional { 80 } else { 0 };
            if frozen > 0 {
                frames(&sender, frozen, 0.0008).await;
                wait_for_frames(&service, (prior + frozen) as u64).await;
                let health = service
                    .get_health(Request::new(Empty {}))
                    .await
                    .unwrap()
                    .into_inner();
                assert!(
                    health.detail.contains("capture_dc_runs=1"),
                    "{}",
                    health.detail
                );
                assert_eq!(events.reboots.load(Ordering::Relaxed), 0);
                assert_eq!(events.checks.load(Ordering::Relaxed), 0);
            }
            // Two moderate frames need a wake. Three moderate frames or
            // two strong ones should stop TTS before the wake arrives.
            frames(&sender, 1, 0.001).await;
            frames(&sender, lead, 0.017).await;
            wait_for_frames(&service, (prior + frozen + lead + 1) as u64).await;
            if needs_wake {
                assert!(!response.is_finished());
                frames(&sender, 1, 0.65).await;
            }
            let receipt = tokio::time::timeout(Duration::from_secs(1), response)
                .await
                .unwrap()
                .unwrap();
            assert!(receipt.interrupted_by_barge_in && !receipt.completed);
            assert_quiet(&mut stream).await;
            if !needs_wake {
                frames(&sender, 1, 0.65).await;
            }
            frames(&sender, 5, 0.025).await;
            frames(&sender, 11, 0.).await;
            let u = stream.next().await.unwrap().unwrap();
            assert_eq!(u.kind(), UtteranceKind::Command);
            assert!((1..=u.captured_at_unix_ms).contains(&u.audio_start_bound_unix_ms));
            let start = lead * FRAME_SAMPLES * 4;
            assert_eq!(
                &u.pcm_f32le[..start],
                &0.017_f32.to_le_bytes().repeat(lead * FRAME_SAMPLES)
            );
            assert_eq!(&u.pcm_f32le[start..start + 4], &0.65_f32.to_le_bytes());
            let snapshot = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            let counts = snapshot.microphones[0].wake.as_ref().unwrap();
            // The quiet 0.001 frame was marginal while the same output was active.
            assert_eq!(counts.detected, 1 + u64::from(provisional));
            assert_eq!(counts.dropped, u64::from(provisional));
            assert_eq!(counts.published, 1);
            assert_eq!(
                (counts.guard_blocked_frames, counts.playback_blocked_frames),
                (0, 1)
            );
            assert_eq!(counts.guard_strict_blocked_frames, 0);
            assert_eq!(counts.guard_cooldown_blocked_frames, 0);
            assert!(counts.guard_normal_frames > 0);
            let voice = u.pcm_f32le[start..]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect::<Vec<_>>();
            assert!((u.rms - nexa_audiod::dsp::frame_rms(&voice)).abs() < 1.0e-5);
            assert_quiet(&mut stream).await;
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
            server.abort();
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn resumed_vad_at_the_level_cut_can_split_the_first_command_and_its_tail_check() {
    use nexa_proto::v1::{CommandTailState, WaitForCommandTailRequest};

    // Characterize the cut and require a veto on a split VAD pair. The
    // returning VAD follows eight inactive frames, not continuous hangover.
    // Its first block alone straddles the 0.0036 RMS release gate by one
    // S16 step. The loud post-trigger tail had VAD < 0.5, so even with the
    // lab hold there are only 80 ms of VAD evidence at the first close.
    const QUIET: f32 = 32. / 32768.;
    const NAME: f32 = 1024. / 32768.;
    const BODY: f32 = 512. / 32768.;
    struct Vad;
    impl VadEngine for Vad {
        fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
            Ok(if samples[0] == QUIET {
                0.02
            } else if samples[0] == NAME {
                0.25
            } else {
                0.95
            })
        }
    }

    #[cfg(feature = "voice-lab")]
    let waits = [0, 720, 800, 880];
    #[cfg(not(feature = "voice-lab"))]
    let waits = [0];
    tokio::time::timeout(Duration::from_secs(8), async {
        for wait in waits {
            for (wake, level, rest) in [
                (false, 117, 7),
                (false, 118, 7),
                (true, 117, 7),
                (true, 118, 7),
                (true, 117, 1),
                (true, 118, 1),
            ] {
                let (_, service) = services();
                let (stop, shutdown) = watch::channel(false);
                let (tx, rx) = mpsc::channel(8);
                let mut events = service
                    .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                    .await
                    .unwrap()
                    .into_inner();
                let pipeline =
                    RoomPipeline::new(&room("living"), FrameSource(rx), Vad, Detector, 0.4);
                #[cfg(feature = "voice-lab")]
                let pipeline = pipeline.with_lab_settle_ms(wait);
                let worker = tokio::spawn(pipeline.run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown,
                ));
                frames(&tx, 12, QUIET).await;
                frames(&tx, 3, BODY).await;
                frames(&tx, 1, if wake { 0.75 } else { BODY }).await;
                frames(&tx, 4, NAME).await;
                frames(&tx, 8, QUIET).await;
                let first = level as f32 / 32768.;
                frames(&tx, 1, first).await;
                frames(&tx, rest, BODY).await;
                frames(&tx, 40, QUIET).await;
                wait_for_frames(&service, (69 + rest) as u64).await;
                if wake {
                    let u = events.next().await.unwrap().unwrap();
                    assert_eq!(u.kind(), UtteranceKind::Command);
                    assert!(u.follow_up_of.is_empty() && u.uncontested_wake);
                    let (blocks, partial) = u.pcm_f32le.as_chunks::<{ 4 * FRAME_SAMPLES }>();
                    assert!(partial.is_empty());
                    let levels = blocks
                        .iter()
                        .map(|chunk| f32::from_le_bytes(chunk[..4].try_into().unwrap()))
                        .collect::<Vec<_>>();
                    assert_eq!(levels[15], 0.75);
                    assert_eq!(levels[28], first);
                    let kept = levels[29..].iter().take_while(|&&x| x == BODY).count();
                    let tail = service
                        .wait_for_command_tail(Request::new(WaitForCommandTailRequest {
                            capture_epoch: u.capture_epoch,
                            utterance_id: u.utterance_id,
                            room_id: u.room_id,
                        }))
                        .await
                        .unwrap()
                        .into_inner()
                        .state();
                    eprintln!(
                        "settle={wait} first={level} retained={}/{} tail={tail:?}",
                        kept + 1,
                        rest + 1
                    );
                    if level == 117 {
                        // A 1+1 split must veto just as a 1+7 split does.
                        assert_eq!(levels.len(), 29);
                        assert_eq!(tail, CommandTailState::Continued);
                    } else {
                        assert_eq!(kept, rest);
                        assert_eq!(tail, CommandTailState::Quiet);
                    }
                } else {
                    assert_quiet(&mut events).await;
                }
                stop.send_replace(true);
                worker.await.unwrap().unwrap();
            }
        }
    })
    .await
    .unwrap();
}
