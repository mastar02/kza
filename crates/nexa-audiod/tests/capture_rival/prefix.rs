//! Same voiced samples in two rooms, independent trigger positions.
//! A detector can cross on silence while the prefix still holds the command.
//! This isolates that geometry. It does not estimate its acoustic frequency.

use super::*;

const LEAD: usize = 5;
const VOICED: usize = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scene {
    Same15,
    Same19,
    Fresh19,
}

impl Scene {
    fn delay(self) -> usize {
        match self {
            Self::Same15 => 15,
            Self::Same19 | Self::Fresh19 => 19,
        }
    }

    async fn feed(self, fast: &Mic, peer: &Mic, n: usize) {
        let value = sample(n, false);
        fast.push(value).await;
        let other = if self == Self::Fresh19 {
            n.checked_sub(self.delay()).map_or(0., |i| sample(i, true))
        } else {
            value
        };
        peer.push(other).await;
    }
}

// Distinct exact float values per frame to detect a missing beginning,
// splicing, or a different order. Room two hears only quiet before Fresh19.
fn sample(n: usize, fresh: bool) -> f32 {
    if n < VOICED {
        (if fresh { 0.0625 } else { 0.125 }) + n as f32 / 1024.
    } else {
        0.
    }
}

struct Pulse {
    next: usize,
    trigger: usize,
    silent: bool,
    step: mpsc::UnboundedSender<(usize, Instant)>,
    wait: blocking::Receiver<()>,
}

impl WakeEngine for Pulse {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let n = self.next;
        self.next += 1;
        let Some(post) = n.checked_sub(self.trigger) else {
            return Ok(0.);
        };
        // First room completes at frame 14. The other room may settle
        // using only the prefix after 15 quiet frames. Fence one later.
        let fence = if self.trigger == LEAD { 15 } else { 16 };
        if post == 0 || post == 1 || post == fence {
            self.step.send((post, Instant::now())).unwrap();
        }
        if post == 0 {
            assert_eq!(samples.iter().all(|x| *x == 0.), self.silent);
            self.wait.recv_timeout(Duration::from_secs(4)).unwrap();
            return Ok(0.94);
        }
        Ok(0.)
    }
}

fn start(service: &Arc<Service>, shutdown: watch::Receiver<bool>, scene: Scene) -> [Mic; 2] {
    let arbiter = WakeArbiter::default();
    let shadow = Arc::new(SharedShadow::new(Simulation));
    [0, 1].map(|i| {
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
        let wake = Pulse {
            next: 0,
            trigger: LEAD + i * scene.delay(),
            silent: i == 1 && scene != Scene::Fresh19,
            step: tx,
            wait,
        };
        let pipeline = RoomPipeline::new(&room, Source(rx), Vad(0.95), wake, 0.4)
            .with_arbiter(arbiter.clone());
        let task = tokio::spawn(pipeline.run(service.clone(), shadow.clone(), shutdown.clone()));
        Mic {
            input,
            step,
            release,
            task,
        }
    })
}

async fn drive(scene: Scene, fast: &mut Mic, peer: &mut Mic) {
    for _ in 0..LEAD {
        fast.push(0.).await;
        peer.push(0.).await;
    }
    let first_push = Instant::now();
    scene.feed(fast, peer, 0).await;
    let first_ack = Instant::now();
    scene.feed(fast, peer, 1).await;
    fast.at(0).await;
    let (first_lo, first_hi) = fast.open().await;
    for n in 2..=20 {
        tokio::time::sleep_until((first_hi + frame_duration(n * FRAME_SAMPLES)).into()).await;
        let before_push = Instant::now();
        if n == 15 {
            // Submit the first room's barrier before queueing the second
            // trigger. The initial endpoint is already decided at that point.
            fast.push(0.).await;
            fast.at(15).await;
            peer.push(0.).await;
        } else {
            scene.feed(fast, peer, n).await;
        }
        if n == scene.delay() {
            let queued = Instant::now();
            peer.at(0).await;
            if scene == Scene::Same15 {
                assert!(queued.duration_since(first_push) <= WINDOW);
            } else {
                assert!(before_push.duration_since(first_ack) > WINDOW);
            }
        }
    }
    let (second_lo, second_hi) = peer.open().await;
    assert!(second_lo.duration_since(first_hi) > WINDOW);
    assert!(second_hi.duration_since(first_lo) < Duration::from_secs(2));
    for n in 21..=scene.delay() + 16 {
        scene.feed(fast, peer, n).await;
    }
    peer.at(16).await;
}

async fn deliveries(service: &Service) -> [u64; 2] {
    loop {
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let counts = ROOMS.map(|room| {
            snapshot
                .microphones
                .iter()
                .find(|m| m.room_id == room)
                .unwrap()
                .wake
                .as_ref()
                .unwrap()
        });
        for c in counts {
            assert_eq!((c.detected, c.selected + c.yielded, c.dropped), (1, 1, 0));
        }
        if counts.iter().all(|c| c.published == c.selected) {
            return counts.map(|c| c.published);
        }
        tokio::task::yield_now().await;
    }
}

fn verify_clip(pcm: &[u8], fresh: bool) {
    let (frames, tail) = pcm.as_chunks::<{ FRAME_SAMPLES * 4 }>();
    assert!(tail.is_empty());
    let start = frames
        .iter()
        .position(|f| f.iter().any(|v| *v != 0))
        .unwrap();
    assert!(frames.len() >= start + VOICED);
    for (n, frame) in frames.iter().enumerate() {
        let value = n.checked_sub(start).map_or(0., |i| sample(i, fresh));
        assert!(
            frame
                .as_chunks::<4>()
                .0
                .iter()
                .all(|w| *w == value.to_le_bytes())
        );
    }
}

async fn exercise(scene: Scene) {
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
    let (stop, shutdown) = watch::channel(false);
    let [mut fast, mut peer] = start(&service, shutdown, scene);
    drive(scene, &mut fast, &mut peer).await;
    let counts = deliveries(&service).await;
    let mut received = [0u64; 2];
    for _ in 0..counts.iter().sum::<u64>() {
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert!(clip.follow_up_of.is_empty());
        let i = ROOMS.iter().position(|id| *id == clip.room_id).unwrap();
        verify_clip(&clip.pcm_f32le, i == 1 && scene == Scene::Fresh19);
        received[i] += 1;
    }
    stop.send_replace(true);
    fast.task.await.unwrap().unwrap();
    peer.task.await.unwrap().unwrap();
    assert_eq!(received, counts);
    eprintln!(
        "{scene:?} verified voiced frames per published clip={VOICED} delivered={received:?}"
    );
    assert_eq!(received, [1, u64::from(scene == Scene::Fresh19)]);
}

#[tokio::test]
#[ignore = "opt-in control: independent later PCM with no earlier voice"]
async fn fresh_speech_at_1520_ms_is_a_second_event() {
    tokio::time::timeout(Duration::from_secs(8), exercise(Scene::Fresh19))
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "opt-in control: disjoint trigger intervals can share all speech"]
async fn silent_trigger_at_1200_ms_keeps_the_whole_first_phrase() {
    tokio::time::timeout(Duration::from_secs(8), exercise(Scene::Same15))
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "opt-in regression: shared speech outside both trigger margins"]
async fn silent_trigger_at_1520_ms_must_not_republish_the_first_phrase() {
    tokio::time::timeout(Duration::from_secs(8), exercise(Scene::Same19))
        .await
        .unwrap();
}
