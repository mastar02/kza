//! FT57-A. Which synthetic frames reach the opt-in ambient subscription
//! when a brief call never triggers the wake detector? This measures
//! audiod publication only. Speech votes provide no reference for intent.
#![allow(clippy::unwrap_used)]

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::FutureExt;
use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::{amp::Ma1260, simulation::Simulation};
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{
    AudioError, CaptureCounters, CaptureSource, ShadowStt, VadEngine, WakeEngine,
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{AudioUtterance, Empty, SubscribeUtterancesRequest, UtteranceKind};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_stream::StreamExt;
use tonic::Request;

const CALL: i16 = 2048;
const BODY: i16 = 4096;
const TRIGGER: i16 = 24576;
const QUIET: i16 = 32;
const LEAD: usize = 6;
type Service = AudioService<Ma1260, Simulation>;
type Stream = <Service as AudioRpc>::SubscribeUtterancesStream;

fn pcm(mark: i16) -> f32 {
    f32::from(mark) / 32768.
}

struct Source(mpsc::Receiver<(i16, bool, bool)>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut sink: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some((mark, demand, gap)) = self.0.recv().await {
            // Never enqueue the next frame across an unobserved change of audience.
            while sink.comparison_generation().is_some() != demand {
                tokio::task::yield_now().await;
            }
            if gap {
                sink.mark_discontinuity();
            }
            sink.try_push(&[pcm(mark); FRAME_SAMPLES]).unwrap();
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

// Entering inference on frame i proves that the synchronous ambient
// publication decision for i - 1 is final. Keep i blocked while sampling.
struct Vad(mpsc::UnboundedSender<Option<(i16, oneshot::Sender<()>)>>);

impl VadEngine for Vad {
    fn reset(&mut self) {
        self.0.send(None).unwrap();
    }

    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        let (release, wait) = oneshot::channel();
        let mark = (frame[0] * 32768.) as i16;
        self.0.send(Some((mark, release))).unwrap();
        wait.blocking_recv().unwrap();
        Ok(if mark >= CALL { 1. } else { 0. })
    }
}

struct Wake;

impl WakeEngine for Wake {
    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        Ok(if frame[0] == pcm(TRIGGER) { 0.9 } else { 0. })
    }
}

struct Shadow(Arc<AtomicUsize>);

impl ShadowStt for Shadow {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(String::new())
    }
}

async fn subscribe(service: &Service, include_ambient: bool) -> Stream {
    service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest { include_ambient }))
        .await
        .unwrap()
        .into_inner()
}

fn span(u: &AudioUtterance, input: &[i16]) -> Range<usize> {
    assert_eq!(u.room_id, "living");
    assert_eq!(u.sample_rate, 16_000);
    assert_eq!(u.capture_epoch, 0);
    assert_ne!(u.audio_start_bound_unix_ms, 0);
    assert!(!u.continues_segment && !u.uncontested_wake);
    assert_eq!(u.wake_score, 0.);
    let (frames, rest) = u.pcm_f32le.as_chunks::<{ FRAME_SAMPLES * 4 }>();
    assert!(rest.is_empty());
    let start = input
        .iter()
        .position(|&m| frames[0].starts_with(&pcm(m).to_le_bytes()))
        .unwrap();
    for (offset, frame) in frames.iter().enumerate() {
        let expected = pcm(input[start + offset]).to_le_bytes();
        assert!(frame.as_chunks::<4>().0.iter().all(|s| *s == expected));
    }
    let stop = start + frames.len();
    // The ratio counts eight endpoint frames that never reach the PCM
    // and excludes the retained prefix. Internal pauses still count.
    let active = &input[start..stop];
    let onset = active.iter().position(|&m| m >= CALL).unwrap();
    let voiced = active.iter().filter(|&&m| m >= CALL).count();
    assert_eq!(
        u.speech_ratio,
        voiced as f32 / (active.len() - onset + 8) as f32
    );
    start..stop
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Ordinary,
    NoDemand,
    Revoke,
    Gap,
    Parent,
}

// Return the exact half-open interval and the count of frames observed
// at publication. Indices exclude the optional parent and include 6 quiet
// frames of lead. Every input frame in this coordinate system is unique.
async fn replay(n: usize, pause: usize, body: usize, mode: Mode) -> Option<(Range<usize>, usize)> {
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
    let mut commands = subscribe(&service, false).await;
    let mut review = if mode == Mode::NoDemand {
        None
    } else {
        Some(subscribe(&service, true).await)
    };
    let (tx, input) = mpsc::channel(1);
    let (arrived, mut step) = mpsc::unbounded_channel();
    let (stop, shutdown) = watch::channel(false);
    let calls = Arc::new(AtomicUsize::new(0));
    let worker = tokio::spawn(
        RoomPipeline::new(&room, Source(input), Vad(arrived), Wake, 0.4).run(
            service.clone(),
            Arc::new(SharedShadow::new(Shadow(calls.clone()))),
            shutdown,
        ),
    );
    assert!(step.recv().await.unwrap().is_none()); // initial model reset
    let mut parent = None;
    if mode == Mode::Parent {
        for mark in [TRIGGER].into_iter().chain([BODY; 6]).chain([QUIET; 8]) {
            tx.send((mark, true, false)).await.unwrap();
            let (seen, release) = step.recv().await.unwrap().unwrap();
            assert_eq!(seen, mark);
            release.send(()).unwrap();
        }
        let u = commands.next().await.unwrap().unwrap();
        assert_eq!(u.kind(), UtteranceKind::Command);
        assert!(!u.leading_speech_cut && u.uncontested_wake);
        assert!(review.as_mut().unwrap().next().await.unwrap().unwrap() == u);
        parent = Some(u.utterance_id);
    }

    let gap = LEAD + n;
    let end = gap + pause + body;
    let mut marks = vec![QUIET; end + 8 + 1]; // last frame is only a barrier
    marks[LEAD..gap].fill(CALL);
    marks[gap + pause..end].fill(BODY);
    for (i, m) in marks.iter_mut().enumerate() {
        *m += i16::try_from(i).unwrap();
    }
    let mut observed = None;
    for (i, &mark) in marks.iter().enumerate() {
        let lost = mode == Mode::Gap && i == gap + 1;
        tx.send((mark, review.is_some(), lost)).await.unwrap();
        let event = step.recv().await.unwrap();
        if lost {
            assert!(event.is_none()); // discarded before inference, forces reset
            continue;
        }
        let (seen, release) = event.unwrap();
        assert_eq!(seen, mark);
        if let Some(ref mut review) = review {
            // A parent-linked recording takes the asynchronous publisher.
            let next = if mode == Mode::Parent && i == end + 8 {
                Some(review.next().await)
            } else {
                review.next().now_or_never()
            };
            if let Some(next) = next {
                let u = next.unwrap().unwrap();
                if let Some(id) = &parent {
                    assert_eq!(u.kind(), UtteranceKind::FollowUp);
                    assert_eq!(&u.follow_up_of, id);
                    assert!(commands.next().await.unwrap().unwrap() == u);
                } else {
                    assert_eq!(u.kind(), UtteranceKind::Ambient);
                    assert!(u.follow_up_of.is_empty());
                }
                assert!(observed.replace((span(&u, &marks), i)).is_none());
            }
        }
        if mode == Mode::Revoke {
            if i == gap {
                drop(review.take().unwrap());
            } else if i == gap + 1 {
                review = Some(subscribe(&service, true).await);
            }
        }
        release.send(()).unwrap();
    }
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(commands.next().now_or_never().is_none());
    if let Some(mut review) = review {
        assert!(review.next().now_or_never().is_none());
    }
    let expected = usize::from(parent.is_some());
    assert_eq!(calls.load(Ordering::Relaxed), 2 * expected);
    let health = service
        .get_health(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let published = expected + usize::from(observed.is_some());
    assert!(health.detail.contains(&format!(
        "utterances_published={published}; utterances_dropped=0; utterances_lagged=0;"
    )));
    let mics = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let mic = &mics.microphones[0];
    let wake = mic.wake.as_ref().unwrap();
    if mode != Mode::Parent {
        // Frame counters still see all votes, even when there is no clip.
        // The only deliberate gap consumes a quiet frame before inference.
        assert_eq!(
            mic.frames_captured as usize,
            marks.len() - usize::from(mode == Mode::Gap)
        );
        assert_eq!(wake.guard_normal_voice_frames as usize, n + body);
        assert_eq!(wake.guard_blocked_frames, 0);
    }
    assert_eq!(
        (wake.detected, wake.published, wake.incomplete),
        (expected as u64, expected as u64, 0)
    );
    observed
}

#[tokio::test]
async fn ft57a_tenth_vote_and_eighth_quiet_change_which_frames_can_be_reviewed() {
    tokio::time::timeout(Duration::from_secs(12), async {
        use Mode::Ordinary;
        let mut joined = 0;
        let mut body_only = 0;
        for n in 1..=9 {
            assert_eq!(replay(n, 0, 0, Ordinary).await, None);
            for body in 1..=10 {
                // Seven quiet frames leave a single segment. The eighth
                // retires the entire call and two frames of the pause.
                let end = LEAD + n + 7 + body;
                let short = replay(n, 7, body, Ordinary).await;
                let long = replay(n, 8, body, Ordinary).await;
                assert_eq!(
                    short,
                    (n + body >= 10).then_some((0..end, end + 8)),
                    "call={n} quiet=7 body={body}"
                );
                assert_eq!(
                    long,
                    (body == 10).then_some((LEAD + n + 2..end + 1, end + 9)),
                    "call={n} quiet=8 body={body}"
                );
                joined += usize::from(short.is_some());
                body_only += usize::from(long.is_some());
            }
        }
        assert_eq!(replay(10, 0, 0, Ordinary).await, Some((0..16, 24)));
        assert_eq!((joined, body_only), (54, 9));
        println!("FT57A pairs=90 pause7_joined={joined} pause8_body_only={body_only}");
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn ft57a_no_ambient_splice_across_revocation_or_loss_and_no_borrowed_parent() {
    tokio::time::timeout(Duration::from_secs(6), async {
        for mode in [Mode::Gap, Mode::Revoke] {
            // The first two pause frames belong to the old span or are
            // ineligible. Only five can reach the new prefix.
            assert_eq!(replay(9, 7, 10, mode).await, Some((17..32, 40)));
            assert_eq!(replay(9, 7, 9, mode).await, None);
        }
        assert_eq!(replay(9, 7, 10, Mode::NoDemand).await, None);
        assert_eq!(replay(3, 0, 0, Mode::Ordinary).await, None);
        assert_eq!(replay(3, 0, 0, Mode::Parent).await, Some((2..9, 17)));
    })
    .await
    .unwrap();
}
