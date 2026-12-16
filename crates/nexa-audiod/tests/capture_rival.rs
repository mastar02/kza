//! One synthetic onset observed by two room pipelines, or a genuine repeat.
//! The only simulated delay is in the second primary wake engine. Observe
//! arbitration and delivery to a local subscriber, never Brain or a device.
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex, mpsc as blocking};
use std::time::{Duration, Instant};

use nexa_audiod::arbiter::WakeArbiter;
use nexa_audiod::capture_seal::{CaptureControl, CaptureError, CaptureState};
use nexa_audiod::dsp::{FRAME_SAMPLES, frame_duration};
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::{amp::Ma1260, simulation::Simulation};
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{AudioError, CaptureCounters, CaptureSource, VadEngine, WakeEngine};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{Empty, SubscribeUtterancesRequest, UtteranceKind};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_stream::StreamExt;
use tonic::Request;

const ROOMS: [&str; 2] = ["living", "hall"];
const WINDOW: Duration = Duration::from_millis(1500);
const WAKE: f32 = 0.25;
const VOICE: f32 = 0.125;

fn level(index: usize) -> f32 {
    match index {
        0 => WAKE,
        1..=4 => VOICE,
        _ => 0.,
    }
}

type Service = AudioService<Ma1260, Simulation>;
type Frame = (f32, oneshot::Sender<()>);
struct Source(mpsc::Receiver<Frame>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut sink: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some((value, ack)) = self.0.recv().await {
            // Acknowledge only samples actually in the real capture ring.
            sink.try_push(&[value; FRAME_SAMPLES]).unwrap();
            ack.send(()).unwrap();
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Vad(f32);
impl VadEngine for Vad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] > 0. { self.0 } else { 0. })
    }
}

struct Wake {
    score: f32,
    hold_first: bool,
    since: Option<usize>,
    step: mpsc::UnboundedSender<(usize, Instant)>,
    wait: blocking::Receiver<()>,
}

impl WakeEngine for Wake {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if std::mem::take(&mut self.hold_first) {
            assert!(samples.iter().all(|s| *s == 0.));
            self.step.send((usize::MAX, Instant::now())).unwrap();
            self.wait.recv_timeout(Duration::from_secs(4)).unwrap();
        }
        if samples[0] == WAKE {
            self.since = Some(0);
            self.step.send((0, Instant::now())).unwrap();
            self.wait.recv_timeout(Duration::from_secs(4)).unwrap();
            return Ok(self.score);
        }
        if let Some(n) = &mut self.since {
            *n += 1;
            // Frame 1 follows the claim. Frame 14 follows the endpoint:
            // 4 voiced + 9 quiet = 1040 ms of post-trigger audio.
            if matches!(*n, 1 | 14) {
                self.step.send((*n, Instant::now())).unwrap();
            }
        }
        Ok(0.)
    }
}

struct Mic {
    input: mpsc::Sender<Frame>,
    step: mpsc::UnboundedReceiver<(usize, Instant)>,
    release: blocking::Sender<()>,
    task: tokio::task::JoinHandle<Result<(), CaptureError>>,
}

impl Mic {
    async fn push(&self, value: f32) {
        let (ack, sent) = oneshot::channel();
        self.input.send((value, ack)).await.unwrap();
        sent.await.unwrap();
    }

    async fn at(&mut self, index: usize) -> Instant {
        let (n, at) = self.step.recv().await.unwrap();
        assert_eq!(n, index);
        at
    }

    async fn open(&mut self) -> (Instant, Instant) {
        let before = Instant::now();
        self.release.send(()).unwrap();
        (before, self.at(1).await)
    }
}

async fn run(ticks: usize, fresh: bool, queued: bool) -> [u64; 2] {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    let service = Arc::new(
        Service::new(
            Arc::new(Mutex::new(capture)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap(),
    );
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let shadow = Arc::new(SharedShadow::new(Simulation));
    let (stop, shutdown) = watch::channel(false);
    let [mut fast, mut peer] = [0, 1].map(|i| {
        let room = RoomDefinition {
            room_id: ROOMS[i].into(),
            name: ROOMS[i].into(),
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
        let (input, rx) = mpsc::channel(1);
        let (tx, step) = mpsc::unbounded_channel();
        let (release, wait) = blocking::channel();
        let wake = Wake {
            score: [0.94, 0.72][i],
            hold_first: queued && i == 1,
            since: None,
            step: tx,
            wait,
        };
        let pipeline = RoomPipeline::new(&room, Source(rx), Vad([0.95, 0.70][i]), wake, 0.4)
            .with_arbiter(arbiter.clone());
        let task = tokio::spawn(pipeline.run(service.clone(), shadow.clone(), shutdown.clone()));
        Mic {
            input,
            step,
            release,
            task,
        }
    });

    // With the earlier stall, the wake itself has not even been read from
    // the ring when the other room wins. Give both rooms the same prefix.
    if queued {
        fast.push(0.).await;
        peer.push(0.).await;
        peer.at(usize::MAX).await;
    }
    // Queue the first two frames before releasing any inference. In the
    // repeat control the second microphone hears only quiet until later.
    for i in 0..2 {
        fast.push(level(i)).await;
        peer.push(if fresh { 0. } else { level(i) }).await;
    }
    fast.at(0).await;
    if !fresh && !queued {
        peer.at(0).await;
    }
    let (first_lo, first_hi) = fast.open().await;
    let anchor = if ticks == 18 { first_lo } else { first_hi };
    let deadline = |i| (anchor + frame_duration(i * FRAME_SAMPLES)).into();
    for i in 2..ticks {
        tokio::time::sleep_until(deadline(i)).await;
        fast.push(level(i)).await;
        peer.push(if fresh { 0. } else { level(i) }).await;
    }
    let closed = fast.at(14).await;
    tokio::time::sleep_until(deadline(ticks)).await;
    if fresh {
        peer.push(WAKE).await;
        peer.push(VOICE).await;
    }
    if queued {
        peer.release.send(()).unwrap();
    }
    if queued || fresh {
        peer.at(0).await;
    }
    let (second_lo, second_hi) = peer.open().await;
    assert!(closed < second_lo);
    let min = second_lo.duration_since(first_hi);
    let max = second_hi.duration_since(first_lo);
    assert!(max < Duration::from_secs(2), "scheduler stall: {max:?}");
    if ticks == 18 {
        assert!(max <= WINDOW, "missed the early control: {max:?}");
    } else {
        assert!(
            min > WINDOW,
            "did not cross the arbitration window: {min:?}"
        );
    }
    if fresh {
        for i in 2..=14 {
            peer.push(level(i)).await;
        }
    }
    peer.at(14).await;

    // Decisions have already run. Wait for actual publications rather than
    // treating a short receive timeout as evidence that no duplicate exists.
    let selected = loop {
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let counts = ROOMS.map(|id| {
            snapshot
                .microphones
                .iter()
                .find(|m| m.room_id == id)
                .unwrap()
                .wake
                .as_ref()
                .unwrap()
        });
        for c in counts {
            assert_eq!((c.detected, c.selected + c.yielded, c.dropped), (1, 1, 0));
        }
        if counts.iter().all(|c| c.published == c.selected) {
            break counts.map(|c| c.selected);
        }
        tokio::task::yield_now().await;
    };
    let mut published = [0_u64; 2];
    let mut pcm = Vec::new();
    for _ in 0..selected.iter().sum::<u64>() {
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert!(clip.uncontested_wake && !clip.ambiguous_source);
        assert!(clip.follow_up_of.is_empty());
        let role = ROOMS.iter().position(|id| *id == clip.room_id).unwrap();
        let expected_prefix = if fresh && role == 1 {
            15
        } else {
            usize::from(queued)
        };
        let frame_bytes = FRAME_SAMPLES * 4;
        assert_eq!(clip.pcm_f32le.len(), (expected_prefix + 14) * frame_bytes);
        assert!(
            clip.pcm_f32le[..expected_prefix * frame_bytes]
                .iter()
                .all(|b| *b == 0)
        );
        for (index, frame) in clip.pcm_f32le[expected_prefix * frame_bytes..]
            .chunks_exact(frame_bytes)
            .enumerate()
        {
            assert!(
                frame
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|word| *word == level(index).to_le_bytes())
            );
        }
        published[role] += 1;
        pcm.push(clip.pcm_f32le);
    }
    assert_eq!(published, selected);
    if !fresh && pcm.len() == 2 {
        assert!(
            pcm[0] == pcm[1],
            "the two published clips must be byte-identical"
        );
    }
    eprintln!(
        "ticks={ticks} fresh={fresh} queued={queued} start_delta={min:?}..{max:?} selected={selected:?} uncontested={published:?}"
    );
    stop.send_replace(true);
    fast.task.await.unwrap().unwrap();
    peer.task.await.unwrap().unwrap();
    selected
}

#[tokio::test]
#[ignore = "opt-in regression: one acoustic event must not win in two rooms"]
async fn a_late_primary_is_not_a_second_acoustic_event() {
    tokio::time::timeout(Duration::from_secs(15), async {
        assert_eq!(run(18, false, false).await, [1, 0]);
        assert_eq!(run(19, true, false).await, [1, 1]);
        assert_eq!(
            run(19, false, false).await,
            [1, 0],
            "duplicate for the same PCM"
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "opt-in regression: a stalled earlier frame leaves the trigger in the ring"]
async fn a_backlog_before_the_trigger_is_not_a_second_acoustic_event() {
    tokio::time::timeout(Duration::from_secs(12), async {
        assert_eq!(run(19, true, true).await, [1, 1]);
        assert_eq!(run(19, false, true).await, [1, 0], "duplicate from backlog");
    })
    .await
    .unwrap();
}

#[path = "capture_rival/prefix.rs"]
mod prefix;
