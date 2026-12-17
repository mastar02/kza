//! All grants, rooms and samples here belong to this isolated fixture.
#![allow(clippy::unwrap_used)]
use super::*;
use crate::{
    paired::{Hub, Window, Witness},
    ring::capture_ring,
};
use futures_util::{FutureExt, StreamExt};
use nexa_proto::v1::{CaptureControlStatus, CapturePhase};
use std::pin::Pin;

mod coverage;
mod levels;

type Output = Pin<Box<dyn Stream<Item = ReviewFrame> + Send>>;

struct Case {
    tx: mpsc::Sender<ReviewFrame>,
    output: Output,
    window: Window,
    source: Registration,
    room: watch::Sender<bool>,
    live: Arc<AtomicBool>,
    end: AmbientStamp,
    pcm: Vec<f32>,
    levels: bool,
    status: watch::Sender<CaptureControlStatus>,
    listener: Witness,
    audience: watch::Sender<crate::grpc::AmbientDemand>,
}

fn prior(mut now: AmbientStamp, ms: u64) -> AmbientStamp {
    now.at -= Duration::from_millis(ms);
    now.unix_ms -= ms;
    now
}

impl Case {
    fn new() -> Self {
        let hub = Hub::default();
        let (room, closed) = watch::channel(false);
        let (mut producer, _rx) = capture_ring();
        let source = hub.register(&mut producer, ROOMS[0], 42, closed).unwrap();
        let (tx, rx) = mpsc::channel(1);
        let live = Arc::new(AtomicBool::new(true));
        let witness = live.clone();
        let (mut sink, output) = outgoing(rx, move || witness.load(Ordering::Acquire));
        let listener = Witness(Arc::new(AtomicBool::new(true)));
        let (status, state) = watch::channel(CaptureControlStatus {
            phase: CapturePhase::Running.into(),
            revision: 42,
            ..Default::default()
        });
        sink.scope = Some(Scope::new(listener.clone(), state));
        let mut window = Window::new(hub, 42);
        window.incomplete = Some(sink);
        Self {
            tx,
            output: Box::pin(output),
            window,
            source,
            room,
            live,
            end: AmbientStamp::now(),
            pcm: vec![0.125; 7_000 * 16],
            levels: false,
            status,
            listener,
            audience: watch::channel(crate::grpc::AmbientDemand::for_test(3)).0,
        }
    }

    fn grant(&self, ms_ago: u64) -> ReviewGrant {
        ReviewGrant {
            capture_epoch: Some(42),
            cap_levels: self.levels,
            issued_at_unix_ms: self.end.unix_ms - ms_ago,
            since_unix_ms: self.end.unix_ms - 12_000,
            session: vec![7; 16],
            room_ids: vec![ROOMS[0].into(), ROOMS[1].into()],
            ..Default::default()
        }
    }

    fn renew(&mut self, ms_ago: u64) -> incomplete::Keys {
        let mut grant = self.grant(ms_ago);
        let keys = incomplete::issue(&mut grant).unwrap();
        self.window
            .refresh_at(grant, self.end.unix_ms - ms_ago, prior(self.end, ms_ago))
            .unwrap();
        keys
    }

    fn open(&mut self) -> incomplete::Keys {
        for seconds in (2..=9).rev() {
            self.renew(1_000 * seconds);
        }
        self.renew(1_000)
    }

    fn clip(&self) -> Rejected<'_> {
        let first = prior(self.end, 7_000);
        Rejected {
            epoch: 42,
            id: uuid::Uuid::new_v4(),
            first: first.at,
            start: first.unix_ms,
            captured: self.end.unix_ms - 5_000,
            vad_voice_ms: 240,
            pcm: &self.pcm,
            audience: Audience::observe(
                42,
                &self.status.subscribe(),
                Some(3),
                &self.audience.subscribe(),
            ),
            energy: None,
        }
    }

    fn submit(&self) -> bool {
        self.source.review_incomplete(self.clip()).is_some()
    }

    fn poll(&mut self) -> Option<Frame> {
        self.output.next().now_or_never().flatten()?.body
    }
}

#[test]
fn one_slot_per_room_and_renewal_outside_the_paired_queue() {
    let mut c = Case::new();
    let (mut producer, _rx) = capture_ring();
    let (_open, closed) = watch::channel(false);
    let other = c
        .window
        .hub
        .register(&mut producer, ROOMS[1], 42, closed)
        .unwrap();
    assert!(!c.submit());
    let mut keys = c.open();
    c.tx.try_send(ReviewFrame {
        body: Some(Frame::Hello(Default::default())),
    })
    .unwrap();
    assert!(c.submit());
    assert!(!c.submit());
    assert!(other.review_incomplete(c.clip()).is_some());
    assert!(other.review_incomplete(c.clip()).is_none());
    // A new heartbeat must not lose freshly queued observations.
    let mut next = c.renew(0);
    assert!(c.submit());
    assert!(matches!(c.poll(), Some(Frame::Hello(_))));
    for (i, room) in [ROOMS[0], ROOMS[1], ROOMS[0]].into_iter().enumerate() {
        let Some(Frame::Incomplete(mut msg)) = c.poll() else {
            panic!("missing sealed observation")
        };
        assert_eq!(msg.room_id, room);
        let opener = if i < 2 { &mut keys } else { &mut next };
        assert_eq!(msg.body.len(), c.pcm.len() * 2 + 16);
        let decoded = opener.open(&mut msg).unwrap();
        let (samples, extra) = decoded.as_chunks::<2>();
        assert!(extra.is_empty());
        assert!(samples.iter().all(|s| *s == 4096_i16.to_le_bytes()));
    }
    assert!(c.poll().is_none());
}

#[test]
fn exact_consent_and_try_only_access_even_under_pressure() {
    let mut c = Case::new();
    c.open();
    let opened = prior(c.end, 9_000);
    for invalid in [
        Rejected {
            epoch: 43,
            ..c.clip()
        },
        Rejected {
            first: opened.at,
            ..c.clip()
        },
        Rejected {
            start: opened.unix_ms,
            ..c.clip()
        },
    ] {
        assert!(c.source.review_incomplete(invalid).is_none());
    }
    {
        let _busy = c.source.incomplete.0.lock().unwrap();
        assert!(!c.submit());
    }
    let tx = c.window.incomplete.as_ref().unwrap().tx.clone();
    let mut slots = Vec::new();
    while let Ok(slot) = tx.try_reserve() {
        slots.push(slot);
    }
    assert_eq!(slots.len(), 2 * ROOMS.len());
    assert!(!c.submit());
    drop(slots);
    assert!(!c.submit()); // no retry, even after capacity returns
    c.renew(0);
    let _busy = c.window.hub.sources.lock().unwrap();
    assert!(c.submit()); // independent of the source registry lock
}

#[test]
fn expired_or_replaced_sources_do_not_retain_pending_observations() {
    for close in 0..6 {
        let mut c = Case::new();
        c.open();
        assert!(c.submit());
        match close {
            0 => {
                c.room.send_replace(true);
            }
            1 => {
                c.live.store(false, Ordering::Release);
            }
            2 => {
                let (mut tx, _rx) = capture_ring();
                c.window
                    .hub
                    .register(&mut tx, ROOMS[0], 42, c.room.subscribe())
                    .unwrap();
            }
            3 => {
                c.window = Window::new(Hub::default(), 42);
            }
            4 => {
                c.renew(500);
                c.renew(0);
            }
            _ => {
                let invalid = c.grant(0); // legacy renewal
                c.window.refresh_at(invalid, c.end.unix_ms, c.end).unwrap();
            }
        }
        assert!(c.poll().is_none());
        c.live.store(true, Ordering::Release);
        assert!(c.poll().is_none());
    }
}

#[test]
fn wall_time_and_monotonic_time_both_spend_the_transit_budget() {
    let now = AmbientStamp::now();
    let received = prior(now, 1_500);
    assert!(fresh(now.unix_ms - 1_999, received, now));
    assert!(!fresh(now.unix_ms - 2_000, received, now));
    let mut earlier_wall = now;
    earlier_wall.unix_ms -= 1;
    assert!(!fresh(now.unix_ms - 2_000, received, earlier_wall));
    let mut jump = now;
    jump.unix_ms += 3;
    assert!(!fresh(now.unix_ms - 1_500, received, jump));
    assert!(!fresh(received.unix_ms + 1, received, now));
    assert!(!fresh(received.unix_ms, received, prior(now, 1_501)));
}

#[test]
fn disabled_missing_reused_or_discontinuous_keys_require_reconnection() {
    for invalid in 0..4 {
        let mut c = Case::new();
        let mut g = c.grant(9_000);
        if invalid != 0 {
            let _keys = incomplete::issue(&mut g).unwrap();
        }
        c.window
            .refresh_at(g.clone(), g.issued_at_unix_ms, prior(c.end, 9_000))
            .unwrap();
        match invalid {
            0 | 1 => (), // legacy or 2 s between grants
            2 => {
                g.issued_at_unix_ms += 1000;
                c.window
                    .refresh_at(g, c.end.unix_ms - 8_000, prior(c.end, 8_000))
                    .unwrap();
            }
            _ => {
                let mut bad = c.grant(8_000);
                let _keys = incomplete::issue(&mut bad).unwrap();
                bad.incomplete_keys.pop();
                c.window
                    .refresh_at(bad, c.end.unix_ms - 8_000, prior(c.end, 8_000))
                    .unwrap();
            }
        }
        for seconds in (0..=7).rev() {
            c.renew(1_000 * seconds);
        }
        assert!(c.window.lease.is_some());
        assert!(c.window.incomplete.is_none());
        assert!(!c.submit());
    }
}
