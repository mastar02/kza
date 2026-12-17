//! Accelerate the synthetic 80 ms frames only. The 500 ms deadline, permit,
//! scheduling, nonblocking locks and job completion use actual elapsed time.
use super::*;
use crate::channel_comparison::Frame;
use crate::grpc::AmbientDemand;
use crate::paired::{Window, incomplete};
use crate::ring::{CaptureConsumer, CaptureProducer, capture_ring};
use crate::runtime::{PrimaryStep, reset::ResetFixture};
use nexa_proto::v1::{CaptureControlStatus, CapturePhase, ReviewGrant};
use ring::digest::{SHA256, digest};
use tokio::sync::{mpsc, watch};

const GENERATION: u64 = 9;

pub(super) fn open(hub: &Hub, rooms: usize) -> impl Send + 'static + use<> {
    let subscription = hub.add(123).unwrap();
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
    // Make the synthetic grant strictly older than the earliest sample,
    // including millisecond rounding, without sleeping or relaxing expiry.
    let mut opened = AmbientStamp::now();
    opened.at -= Duration::from_millis(50);
    opened.unix_ms -= 50;
    opened.source_bound_ms = opened.unix_ms;
    let mut permit = ReviewGrant {
        session: vec![11; 16],
        room_ids: ROOMS[..rooms].iter().map(|s| (*s).to_owned()).collect(),
        capture_epoch: Some(0),
        issued_at_unix_ms: opened.unix_ms,
        since_unix_ms: opened.unix_ms - 1,
        incomplete_keys: Vec::new(),
        cap_levels: false,
    };
    let keys = nexa_proto::pair::incomplete::issue(&mut permit).unwrap();
    window.refresh_at(permit, opened.unix_ms, opened).unwrap();
    (subscription, tx, output, state, window, keys)
}

#[derive(Default)]
struct Audit {
    calls: AtomicUsize,
    mismatch: AtomicUsize,
}

pub(super) struct Room {
    room: usize,
    window: usize,
    tx: CaptureProducer,
    rx: CaptureConsumer,
    source: Registration,
    _closed: watch::Sender<bool>,
    audit: Arc<Audit>,
}

impl Room {
    pub(super) fn new(
        hub: &Hub,
        room: usize,
        window: usize,
        study: &Study,
        load: Arc<Concurrency>,
    ) -> Self {
        // Clones share the source directory and listeners. Only the test
        // witness (one digest and expected result per room) differs.
        let mut hub = hub.clone();
        let expected = digest(&SHA256, study.raw(window));
        let detected = study.reference[window];
        let model = study.model.clone();
        let audit = Arc::new(Audit::default());
        let capture = audit.clone();
        hub.peer = Some(Arc::new(move |pcm, valid| {
            capture.calls.fetch_add(1, SeqCst);
            if digest(&SHA256, pcm).as_ref() != expected.as_ref() {
                capture.mismatch.fetch_add(1, SeqCst);
                return None;
            }
            let busy = load.active.fetch_add(1, SeqCst) + 1;
            load.peak.fetch_max(busy, SeqCst);
            let result = model.assess(pcm, valid);
            load.active.fetch_sub(1, SeqCst);
            if result.is_some_and(|value| value != detected) {
                capture.mismatch.fetch_add(1, SeqCst);
            }
            result
        }));
        let (mut tx, mut rx) = capture_ring();
        let (owner, closed) = watch::channel(false);
        let source = hub.register(&mut tx, ROOMS[room], 0, closed).unwrap();
        rx.compare_during(Some(GENERATION));
        Self {
            room,
            window,
            tx,
            rx,
            source,
            _closed: owner,
            audit,
        }
    }

    fn stereo(&mut self, pcm: &[u8], mono: &mut [f32; FRAME_SAMPLES]) -> Frame {
        let mut pairs = Zeroizing::new([[0_i16; 2]; FRAME_SAMPLES]);
        for ((sample, pair), raw) in mono
            .iter_mut()
            .zip(pairs.iter_mut())
            .zip(pcm.as_chunks::<2>().0)
        {
            let x = i16::from_le_bytes(*raw);
            *sample = f32::from(x) / 32768.;
            *pair = [x; 2];
        }
        let before = self.tx.stereo_snapshot(Some(0));
        self.tx
            .try_push_compared(mono, pairs.as_flattened(), self.room % 2, before)
            .unwrap();
        assert_eq!(self.rx.try_read(mono), FRAME_SAMPLES);
        self.rx.take_channels(Some(GENERATION)).unwrap()
    }

    pub(super) async fn measure(
        mut self,
        study: Arc<Study>,
        group: Arc<Barrier>,
        reset: bool,
    ) -> Trial {
        let (_owner, demand) = watch::channel(AmbientDemand::for_test(GENERATION));
        let grant = self.source.hub.diagnostics.read(&self.source.room).unwrap();
        let position = |number| Position {
            number,
            span: 1,
            bound: AmbientStamp::now(),
        };
        for n in 1..=u64::from(WARM) {
            let p = position(n);
            let probe = self.source.probe(p, 0, GENERATION, &demand).unwrap();
            probe.finish(Some(p.bound), 0., Some(false));
        }
        let mut history = ResetFixture::default();
        let mut samples = Zeroizing::new([0.; FRAME_SAMPLES]);
        let mut start = None;
        for (i, raw) in study
            .raw(self.window)
            .as_chunks::<BYTES>()
            .0
            .iter()
            .enumerate()
        {
            let last = i + 1 == FRAMES;
            if last {
                group.wait().await;
            }
            let peak = study.peaks[self.window][i];
            let frame = self.stereo(raw, &mut samples);
            if last {
                start = Some(Instant::now());
            }
            let p = position(u64::from(WARM) + i as u64 + 1);
            let probe = self.source.probe(p, 0, GENERATION, &demand).unwrap();
            assert!(probe.active());
            let window = history.push(p, frame.classify(peak, false), &samples);
            assert_eq!(window.is_some(), last);
            // Only replace the band input: arbitrary grid levels must reach
            // one homogeneous opportunity. All counters and both worker
            // invocations still go through finish_observation and try_peer.
            probe.finish_observation(
                Some(p.bound),
                0.,
                Some(false),
                PrimaryStep::Idle,
                true,
                Some((
                    frame.floor(true),
                    frame.with_private_activity(peak, false),
                    &self.source,
                    window.filter(|_| reset),
                )),
            );
        }
        let start = start.unwrap();
        let prep = start.elapsed();
        // One opportunity only. No following frame can reclaim this job.
        // Include prep, spawn overhead, checksum verification and joining
        // in a conservative end-to-end worker bound, never just ORT time.
        let handle = self.source.peer_job.lock().unwrap().take();
        let worker = if let Some(handle) = handle {
            handle.await.unwrap();
            Some(start.elapsed())
        } else {
            None
        };
        let mut meter = grant.coverage.lock().unwrap();
        meter.collect_reset();
        Trial {
            room: self.room,
            window: self.window,
            prep,
            worker,
            calls: self.audit.calls.load(SeqCst),
            mismatch: self.audit.mismatch.load(SeqCst),
            floor: meter.floor.totals,
        }
    }
}
