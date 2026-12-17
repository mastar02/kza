//! HF5/HF6/HF10 races at the capture / private worker boundary. The signal, listener
//! and review grant are synthetic. Use the real encrypted ring and worker.
use super::*;
use crate::grpc::AmbientDemand;
use crate::runtime::{AmbientStamp, PrimaryStep};
use nexa_proto::v1::{PrivateChannelFloor, PrivatePeerVoice};
use std::sync::mpsc as sync;

mod activity;
mod mixed;
mod reset;
mod soft;

const GENERATION: u64 = 9;
const PID: i32 = 123;

// The worker acknowledges each barrier from *inside* the native call.
// Finish deliberately returns the supplied result even after revocation.
// Inspect keeps the call open, distinct from a terminal missing assessment.
enum Check {
    Inspect,
    Finish(Option<bool>),
}

struct Gate(sync::Sender<(Check, oneshot::Sender<bool>)>);

impl Gate {
    async fn step(&self, finish: Option<bool>) -> bool {
        self.check(match finish {
            None => Check::Inspect,
            Some(_) => Check::Finish(finish),
        })
        .await
    }

    async fn check(&self, action: Check) -> bool {
        let (tx, rx) = oneshot::channel();
        self.0.send((action, tx)).unwrap();
        rx.await.unwrap()
    }
}

fn prior(ms: u64) -> AmbientStamp {
    let mut stamp = AmbientStamp::now();
    stamp.at -= Duration::from_millis(ms);
    stamp.unix_ms -= ms;
    stamp.source_bound_ms = stamp.unix_ms;
    stamp
}

struct InputFrames {
    tx: CaptureProducer,
    rx: CaptureConsumer,
    source: Arc<Registration>,
    _room: watch::Sender<bool>,
    demand: watch::Sender<AmbientDemand>,
    entered: mpsc::UnboundedReceiver<(i16, Gate)>,
    peer: i16,
    number: u64,
}

impl InputFrames {
    fn new() -> Self {
        let [only] = Self::install([(ROOM, 512)]);
        only
    }

    // One hub and callback for all rooms. A distinct constant on the
    // paired channel routes each authenticated read to its own barrier.
    fn install<const COUNT: usize>(rooms: [(&str, i16); COUNT]) -> [Self; COUNT] {
        Self::install_signals(rooms, None)
    }

    // Only HF20 supplies an independent check for the second PCM. Its
    // single-room fixture must also verify which reader reached each gate.
    fn install_signals<const COUNT: usize>(
        rooms: [(&str, i16); COUNT],
        active: Option<fn(&[u8])>,
    ) -> [Self; COUNT] {
        let mut readers = Vec::new();
        let pending = rooms.map(|(id, peer)| {
            let (entered, pending) = mpsc::unbounded_channel();
            readers.push((peer, entered));
            (id, peer, pending)
        });
        let hub = Hub {
            peer: Some(Arc::new(move |pcm, valid| {
                assert!(valid());
                assert_eq!(pcm.len(), 25 * N * 2);
                let sample = i16::from_le_bytes(*pcm.first_chunk().unwrap());
                let entered = if let Some((_, entered)) =
                    readers.iter().find(|(level, _)| *level == sample)
                {
                    assert!(
                        pcm.as_chunks::<2>()
                            .0
                            .iter()
                            .all(|x| *x == sample.to_le_bytes())
                    );
                    entered
                } else {
                    assert_eq!(COUNT, 1);
                    active.unwrap()(pcm);
                    &readers[0].1
                };
                let (tx, rx) = sync::channel();
                entered.send((sample, Gate(tx))).unwrap();
                loop {
                    // Bound even a regression that blocks the capture thread.
                    let (action, checked) = rx.recv_timeout(Duration::from_secs(3)).unwrap();
                    checked.send(valid()).unwrap();
                    if let Check::Finish(result) = action {
                        return result;
                    }
                }
            })),
            ..Default::default()
        };
        pending.map(|(id, peer, entered)| {
            let (mut tx, mut rx) = capture_ring();
            let (room, closed) = watch::channel(false);
            let source = hub.register(&mut tx, id, 0, closed).unwrap();
            rx.compare_during(Some(GENERATION));
            Self {
                tx,
                rx,
                source: Arc::new(source),
                _room: room,
                demand: watch::channel(AmbientDemand::for_test(GENERATION)).0,
                entered,
                peer,
                number: 0,
            }
        })
    }

    // Hold the listener, open stream, status and keys for exactly this window.
    fn open(&self, nonce: u8) -> impl Send + 'static + use<> {
        let rooms = self
            .source
            .hub
            .sources
            .lock()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        self.open_for(nonce, rooms)
    }

    fn open_for(&self, nonce: u8, room_ids: Vec<String>) -> impl Send + 'static + use<> {
        let hub = &self.source.hub;
        let subscription = hub.add(PID).unwrap();
        let (state, status) = watch::channel(CaptureControlStatus {
            phase: CapturePhase::Running.into(),
            ..Default::default()
        });
        let (tx, rx) = mpsc::channel(1);
        let (mut sink, output) = incomplete::outgoing(rx, || true);
        sink.scope = Some(incomplete::Scope::new(
            subscription.instance.clone(),
            status,
        ));
        let mut window = Window::new(hub.clone(), 0);
        window.incomplete = Some(sink);
        // Leave room for a frame already 500 ms old, still inside its
        // 2 s frame and grant budgets, with both clocks kept in sync.
        let opened = prior(750);
        let mut permit = ReviewGrant {
            session: vec![nonce; 16],
            room_ids,
            since_unix_ms: opened.unix_ms - 1,
            issued_at_unix_ms: opened.unix_ms,
            ..grant()
        };
        let keys = pair::incomplete::issue(&mut permit).unwrap();
        window.refresh_at(permit, opened.unix_ms, opened).unwrap();
        (window, subscription, tx, output, state, keys)
    }

    fn frames(&mut self, n: usize, low: bool, bound: AmbientStamp) {
        self.feed(n, low.then_some(0), bound);
    }

    // Only the measured streaks need stereo PCM. Other eligible frames
    // advance the real permit, warm-up and block counter without a pair.
    fn feed(&mut self, n: usize, sample: Option<i16>, bound: AmbientStamp) {
        let demand = self.demand.subscribe();
        for _ in 0..n {
            let probe = self.probe(bound, &demand).unwrap();
            let Some(live) = sample else {
                probe.finish(Some(bound), 0., Some(false));
                continue;
            };
            assert!(probe.active());
            let pair = self.stereo(live);
            probe.finish_frame(
                Some(bound),
                0.,
                Some(false),
                PrimaryStep::Idle,
                true,
                Some((pair.floor(live.unsigned_abs() <= 1), pair, &self.source)),
            );
        }
    }

    fn probe(
        &mut self,
        bound: AmbientStamp,
        demand: &watch::Receiver<AmbientDemand>,
    ) -> Option<PrivateProbe> {
        self.number += 1;
        let position = Position {
            number: self.number,
            span: 1,
            bound,
        };
        self.source.probe(position, 0, GENERATION, demand)
    }

    fn stereo(&mut self, live: i16) -> crate::channel_comparison::Frame {
        self.stereo_samples(live).0
    }

    fn stereo_samples(&mut self, live: i16) -> (crate::channel_comparison::Frame, [f32; N]) {
        let before = self.tx.stereo_snapshot(Some(0));
        self.tx
            .try_push_compared(
                &[f32::from(live) / 32768.; N],
                [[live, self.peer]; N].as_flattened(),
                0,
                before,
            )
            .unwrap();
        let mut pcm = [0.; N];
        assert_eq!(self.rx.try_read(&mut pcm), N);
        (self.rx.take_channels(Some(GENERATION)).unwrap(), pcm)
    }

    async fn gate(&mut self) -> Gate {
        self.gate_for(self.peer).await
    }

    async fn gate_for(&mut self, expected: i16) -> Gate {
        let (sample, gate) = timeout(Duration::from_secs(2), self.entered.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(sample, expected, "wrong channel or read order");
        gate
    }

    async fn joined(&mut self) {
        // Poll exactly once to completion, without holding the lock across
        // await. Only capture itself can reclaim the finished slot.
        let job = std::future::poll_fn(|cx| {
            let mut slot = self.source.peer_job.lock().unwrap();
            std::pin::Pin::new(slot.as_mut().unwrap()).poll(cx)
        });
        timeout(Duration::from_secs(2), job).await.unwrap().unwrap();
        self.no_entry();
    }

    fn no_entry(&mut self) {
        // The finished handle remains installed until the next opportunity.
        assert!(
            self.source
                .peer_job
                .lock()
                .unwrap()
                .as_ref()
                .is_none_or(|job| job.is_finished())
        );
        // A disconnected test double is not evidence of an empty queue.
        assert!(matches!(
            self.entered.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    async fn early_windows(&mut self) {
        for _ in 0..2 {
            self.frames(25, true, prior(0));
            let gate = self.gate().await;
            assert!(gate.step(Some(false)).await);
            self.joined().await;
        }
    }

    fn closed(&self, frames: u64, early: [u64; 3], sustained: [u64; 3]) {
        self.report(frames, early, sustained, [0; 3]);
    }

    fn report(
        &self,
        frames: u64,
        early: [u64; 3],
        sustained: [u64; 3],
        soft: [u64; 3],
    ) -> PrivateChannelFloor {
        let current = self
            .source
            .hub
            .coverage(&self.source.room, 0, GENERATION)
            .unwrap();
        assert_eq!(current.measured_frames, frames);
        let floor = current.channel_floor.unwrap();
        let counts = |[opportunities, assessed, speech_like]: [u64; 3]| {
            Some(PrivatePeerVoice {
                opportunities,
                assessed,
                speech_like,
            })
        };
        assert_eq!(floor.early_voice, counts(early));
        assert_eq!(floor.peer_voice, counts(sustained));
        assert_eq!(floor.soft_voice, counts(soft));
        floor
    }
}

#[tokio::test]
async fn busy_slot_does_not_queue_or_block_capture_or_rewrite_a_closed_block() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    input.early_windows().await;
    input.frames(25, true, prior(0));
    let gate = input.gate().await;
    input.frames(25, true, prior(0));
    input.frames(650, false, prior(0));
    input.closed(750, [2, 2, 0], [2, 0, 0]);
    assert!(gate.step(Some(true)).await);
    input.joined().await;
    input.closed(750, [2, 2, 0], [2, 0, 0]);
    input.frames(750, false, prior(0));
    input.closed(1500, [2, 2, 0], [2, 1, 1]);
}

#[tokio::test]
async fn revoked_in_flight_cannot_charge_an_opportunity_of_the_next_grant() {
    let mut input = InputFrames::new();
    let old = input.open(7);
    input.frames(32 + 675, false, prior(0));
    input.early_windows().await;
    let bound = prior(0);
    input.frames(25, true, bound);
    let gate = input.gate().await;
    input.closed(750, [2, 2, 0], [1, 0, 0]);
    assert!(gate.step(None).await);
    // Remove just the witness first. The epoch, demand, lease and task
    // are unchanged, so the clock and the ring cannot explain this veto.
    let _replacement = input.source.hub.add(PID).unwrap();
    assert!(!gate.step(None).await);
    assert!(bound.at.elapsed() < Duration::from_millis(500));
    assert!(input.source.hub.coverage(ROOM, 0, GENERATION).is_none());
    drop(old);
    let _new = input.open(8);
    assert!(input.source.hub.coverage(ROOM, 0, GENERATION).is_none());
    input.frames(32 + 675, false, prior(0));
    input.frames(75, true, prior(0));
    input.closed(750, [2, 0, 0], [1, 0, 0]);
    assert!(!gate.step(Some(true)).await);
    input.joined().await;

    input.frames(25, true, prior(0));
    let fresh = input.gate().await;
    assert!(fresh.step(Some(false)).await);
    input.joined().await;
    input.frames(725, false, prior(0));
    input.closed(1500, [2, 0, 0], [2, 1, 0]);
}

#[tokio::test]
async fn deadline_is_charged_to_the_source_before_and_during_the_call() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    let aged = prior(500);
    input.frames(32, false, aged);
    // Both early workers and the first sustained worker return
    // before entering the model. Never race an expired worker.
    for _ in 0..3 {
        input.frames(25, true, aged);
        input.joined().await;
    }
    let bound = prior(0);
    input.frames(25, true, bound);
    let gate = input.gate().await;
    assert!(gate.step(None).await);
    // Wait only for the absolute deadline under test. The grant stays live.
    let deadline = bound.at + Duration::from_millis(500);
    while Instant::now() < deadline {
        tokio::time::sleep_until(deadline.into()).await;
    }
    assert!(!gate.step(Some(true)).await);
    input.joined().await;
    input.frames(25, true, prior(0));
    let fresh = input.gate().await;
    assert!(fresh.step(Some(true)).await);
    input.joined().await;
    input.frames(625, false, prior(0));
    input.closed(750, [2, 0, 0], [3, 1, 1]);
}

#[tokio::test]
async fn an_early_worker_cannot_spend_a_later_band_or_modify_a_closed_block() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    input.frames(25, true, prior(0));
    let gate = input.gate().await;
    // Keep the first call busy beyond the next three opportunities.
    // They must be counted without inferring, queuing or blocking.
    input.frames(75, true, prior(0));
    input.frames(650, false, prior(0));
    input.closed(750, [2, 0, 0], [2, 0, 0]);
    assert!(gate.step(Some(true)).await);
    input.joined().await;
    input.closed(750, [2, 0, 0], [2, 0, 0]);
    input.frames(750, false, prior(0));
    input.closed(1500, [2, 1, 1], [2, 0, 0]);
}

#[tokio::test]
async fn an_early_window_ending_the_block_is_credited_only_to_the_next_snapshot() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32 + 725, false, prior(0));
    input.frames(25, true, prior(0));
    let gate = input.gate().await;
    input.closed(750, [1, 0, 0], [0, 0, 0]);
    assert!(gate.step(Some(true)).await);
    input.joined().await;
    input.closed(750, [1, 0, 0], [0, 0, 0]);
    input.frames(25, true, prior(0));
    let second = input.gate().await;
    assert!(second.step(Some(false)).await);
    input.joined().await;
    input.frames(725, false, prior(0));
    input.closed(1500, [2, 2, 1], [0, 0, 0]);
}

#[tokio::test]
async fn replacing_the_source_cancels_an_early_result_even_with_the_same_room_and_epoch() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32 + 725, false, prior(0));
    input.frames(25, true, prior(0));
    let gate = input.gate().await;
    input.closed(750, [1, 0, 0], [0, 0, 0]);
    assert!(gate.step(None).await);
    let (mut replacement, _rx) = capture_ring();
    let (_room, closed) = watch::channel(false);
    let _new = input
        .source
        .hub
        .register(&mut replacement, ROOM, 0, closed)
        .unwrap();
    assert!(!gate.step(Some(true)).await);
    input.joined().await;
    assert!(input.source.hub.coverage(ROOM, 0, GENERATION).is_none());
}
