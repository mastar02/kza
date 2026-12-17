//! HF25 in-memory transport end to end. No devices, sockets or real capture.
use super::*;
use crate::{
    channel_comparison::{Frame as Measurement, Totals},
    dsp::FRAME_SAMPLES as N,
    grpc::AmbientDemand,
    ring::{CaptureConsumer, CaptureProducer},
};

const GENERATION: u64 = 3;

struct Sample {
    c: Case,
    keys: incomplete::Keys,
    tx: CaptureProducer,
    rx: CaptureConsumer,
    prior: Totals,
    tail: Measurement,
}

impl Sample {
    fn new(levels: bool, live: usize, pair: [i16; 2], short: bool) -> Self {
        let mut c = Case::new();
        c.levels = levels;
        let (mut tx, mut rx) = capture_ring();
        c.source = c
            .window
            .hub
            .register(&mut tx, ROOMS[0], 42, c.room.subscribe())
            .unwrap();
        rx.compare_during(Some(GENERATION));
        let keys = c.open();
        if short {
            c.pcm.truncate(5080 * 16);
        }
        let active = f32::from(pair[live]) / 32768.;
        c.pcm.fill(active);
        let mut prior = Totals::default();
        let mut stereo = [pair; N];
        let mut mono = [active; N];
        let mut tail = None;
        for part in c.pcm.chunks(N) {
            if part.len() != N {
                // A different physical right half must never affect the levels.
                stereo[N / 2..].fill([8192; 2]);
                mono[N / 2..].fill(0.25);
            }
            let snapshot = tx.stereo_snapshot(Some(0));
            tx.try_push_compared(&mono, stereo.as_flattened(), live, snapshot)
                .unwrap();
            assert_eq!(rx.try_read(&mut mono), N);
            let frame = rx.take_channels(Some(GENERATION)).unwrap();
            if part.len() == N {
                prior = prior.append(frame, N).unwrap();
            } else {
                tail = Some(frame);
            }
        }
        Self {
            c,
            keys,
            tx,
            rx,
            prior,
            tail: tail.unwrap(),
        }
    }

    fn measured(&self) -> Rejected<'_> {
        let mut clip = self.c.clip();
        clip.measure(self.prior, self.tail, clip.pcm.len() - N / 2);
        assert_eq!(
            format!("{:?}", clip.energy.as_ref().unwrap()),
            "[private review]"
        );
        clip
    }

    fn submit(&self) -> bool {
        self.c.source.review_incomplete(self.measured()).is_some()
    }

    fn expect(&mut self, levels: Option<[u8; 3]>) {
        let Some(Frame::Incomplete(mut packet)) = self.c.poll() else {
            panic!("missing observation");
        };
        assert_eq!(format!("{packet:?}"), "[private review]");
        assert_eq!(
            packet.body.len(),
            self.c.pcm.len() * 2 + 16 + usize::from(levels.is_some()) * 3
        );
        let opened = self.keys.open_with_levels(&mut packet).unwrap();
        assert_eq!(format!("{opened:?}"), "[private review]");
        assert_eq!(opened.pcm.len(), self.c.pcm.len() * 2);
        assert!(
            opened
                .pcm
                .as_chunks::<2>()
                .0
                .iter()
                .zip(&self.c.pcm)
                .all(|(&raw, &value)| i16::from_le_bytes(raw) == (value * 32768.) as i16)
        );
        assert_eq!(opened.levels.as_deref(), levels.as_ref());
        assert!(self.c.poll().is_none());
    }
}

#[test]
fn negotiated_extremes_and_silence_use_one_ticket_in_physical_order() {
    for live in 0..=1 {
        for (pair, bands) in [([i16::MIN, 4096], [1, 19]), ([0; 2], [0, 0])] {
            for short in [true, false] {
                let mut s = Sample::new(true, live, pair, short);
                assert!(s.submit());
                assert!(!s.submit());
                s.expect(Some([live as u8, bands[0], bands[1]]));
            }
        }
    }
}

#[test]
fn revocation_before_poll_cannot_leave_a_measured_packet_in_flight() {
    for reason in 0..17 {
        let mut s = Sample::new(true, 0, [4096, 8192], false);
        assert!(s.submit());
        match reason {
            0 => s.tx.mark_discontinuity(),
            1 => s.rx.compare_during(Some(GENERATION)),
            2 => s.c.listener.revoke(),
            3 => s.c.status.send_modify(|state| state.revision += 1),
            4 => s.c.status.send_modify(|state| state.ingress_sealed = true),
            5 => s.c.audience.send_modify(|v| *v = AmbientDemand::default()),
            6 => {
                s.c.audience
                    .send_modify(|v| *v = AmbientDemand::for_test(GENERATION))
            }
            7 => drop(s.tx),
            8 => drop(s.rx),
            9 => s.c.audience = watch::channel(AmbientDemand::for_test(GENERATION)).0,
            10 => s.c.status = watch::channel(CaptureControlStatus::default()).0,
            11 => s.c.room.send_modify(|flag| *flag = true),
            12 => s.c.source.peer_live.revoke(),
            13 => s.c.window.incomplete = None,
            14 => {
                let (mut producer, _rx) = capture_ring();
                let _replacement =
                    s.c.window
                        .hub
                        .register(&mut producer, ROOMS[0], 42, s.c.room.subscribe())
                        .unwrap();
            }
            15 => {
                s.c.audience.send_replace(AmbientDemand::default());
                s.c.audience
                    .send_replace(AmbientDemand::for_test(GENERATION));
            }
            _ => {
                s.c.levels = false;
                s.c.renew(0);
            }
        }
        assert!(s.c.poll().is_none(), "revocation {reason}");
    }
}

#[test]
fn legacy_missing_or_mismatched_evidence_preserves_only_the_mono() {
    for cause in 0..6 {
        let mut s = Sample::new(cause != 0, 1, [0, 8192], true);
        match cause {
            0 => (), // no negotiation
            1 => s.tx.mark_discontinuity(),
            2 => s.c.source.incomplete.1 = Default::default(), // missed Tap refresh
            3 => s.c.pcm[0] = 0.5, // protocol verifies exact live energy
            4 => {
                // Even matching session bytes, room, generation, channel,
                // length and live samples do not identify a physical source.
                let other = Sample::new(true, 1, [i16::MIN, 8192], true);
                s.prior = other.prior;
                s.tail = other.tail;
            }
            _ => {
                assert!(s.c.submit()); // no stereo evidence from the outset
                s.expect(None);
                continue;
            }
        }
        assert!(s.submit());
        assert!(!s.submit());
        s.expect(None);
    }
}

#[test]
fn one_normal_renewal_keeps_only_the_original_ticket_and_deadline() {
    for count in [1, 2] {
        let mut s = Sample::new(true, 1, [4096, 8192], true);
        assert!(s.submit());
        s.c.renew(500);
        if count == 1 {
            s.expect(Some([1, 19, 13]));
        } else {
            s.c.renew(0);
            assert!(s.c.poll().is_none());
        }
    }

    let mut s = Sample::new(true, 0, [4096, 8192], true);
    assert!(s.submit());
    s.keys = s.c.renew(0);
    // At +1s the initial grant is 2s old. The newer one still has 1s.
    let limit = s.c.end.at + Duration::from_millis(1_000);
    std::thread::sleep(limit.saturating_duration_since(Instant::now()));
    assert!(s.c.poll().is_none());
    assert!(s.submit());
    s.expect(Some([0, 19, 13]));
}

#[test]
fn changing_capability_never_unlocks_or_reactivates_an_existing_stream() {
    for initial in [true, false] {
        let mut s = Sample::new(initial, 0, [4096, i16::MIN], false);
        for (levels, age) in [(!initial, 500), (true, 0)] {
            s.c.levels = levels;
            s.keys = s.c.renew(age);
            assert!(s.submit());
            s.expect(None);
        }
        // The main window and ordinary paired channel remain available.
        assert!(s.c.window.lease.is_some());
        let rooms = s.c.window.hub.sources.lock().unwrap();
        assert!(rooms[ROOMS[0]].ring.still_current(&s.prior));
    }
}

#[test]
fn audience_and_source_must_still_be_authorized_before_sealing() {
    for fault in 0..6 {
        let mut s = Sample::new(true, 1, [4096, 8192], true);
        let mut clip = s.c.clip();
        clip.measure(s.prior, s.tail, clip.pcm.len() - N / 2);
        assert!(clip.energy.is_some());
        match fault {
            0 => s.c.listener.revoke(),
            1 => {
                s.c.status
                    .send_modify(|status| status.ingress_sealed = true)
            }
            2 => {
                s.c.audience
                    .send_modify(|value| *value = AmbientDemand::default())
            }
            3 => {
                s.c.audience
                    .send_modify(|value| *value = AmbientDemand::for_test(GENERATION + 1))
            }
            4 => clip.audience = None,
            _ => {
                let foreign = Sample::new(true, 1, [4096, 8192], true);
                *s.c.source.incomplete.0.lock().unwrap() =
                    foreign.c.source.incomplete.0.lock().unwrap().clone();
                assert!(s.c.source.review_incomplete(clip).is_none());
                assert!(s.c.poll().is_none());
                continue;
            }
        }
        assert!(s.c.source.review_incomplete(clip).is_none());
        assert!(s.c.poll().is_none());
    }
}

#[test]
fn pressure_cannot_retry_a_spent_slot_or_steal_a_paired_reply() {
    let mut s = Sample::new(true, 0, [4096, 8192], true);
    let send = s.c.window.incomplete.as_ref().unwrap().tx.clone();
    let held: Vec<_> = std::iter::from_fn(|| send.try_reserve().ok()).collect();
    assert_eq!(held.len(), 2 * ROOMS.len());
    assert!(!s.submit());
    drop(held);
    assert!(!s.submit());
    assert!(s.c.poll().is_none());
    s.keys = s.c.renew(0);
    s.c.tx
        .try_send(ReviewFrame {
            body: Some(Frame::Sealed(Default::default())),
        })
        .unwrap();
    {
        let _busy = s.c.window.hub.sources.lock().unwrap();
        assert!(s.submit());
    }
    assert!(matches!(s.c.poll(), Some(Frame::Sealed(_))));
    s.expect(Some([0, 19, 13]));
}

#[test]
fn reconnect_on_the_same_microphone_cannot_reuse_a_seal_or_a_span() {
    let mut s = Sample::new(true, 0, [4096, 8192], false);
    assert!(s.submit());
    // Keep an in-flight borrower across the disconnect, then establish
    // a new session on the same capture epoch, subscription and room.
    let old = s.c.source.incomplete.0.lock().unwrap().upgrade().unwrap();
    s.c.window = Window::new(s.c.window.hub.clone(), 42);
    assert!(!old.valid());
    assert!(s.c.poll().is_none());
    let (tx, rx) = mpsc::channel(1);
    let (mut sink, output) = outgoing(rx, || true);
    sink.scope = Some(Scope::new(s.c.listener.clone(), s.c.status.subscribe()));
    s.c.tx = tx;
    s.c.output = Box::pin(output);
    s.c.window.incomplete = Some(sink);
    let mut fresh = s.c.grant(500);
    fresh.session.fill(9);
    let _key = incomplete::issue(&mut fresh).unwrap();
    let received = prior(s.c.end, 500);
    s.c.window
        .refresh_at(fresh, received.unix_ms, received)
        .unwrap();
    let current = s.c.source.incomplete.0.lock().unwrap().upgrade().unwrap();
    assert!(current.registered(&s.c.source));
    assert!(
        !current
            .source
            .upgrade()
            .unwrap()
            .ring
            .still_current(&s.prior)
    );
    assert!(!s.submit());
    assert!(s.c.poll().is_none());
}

#[test]
fn sealing_does_not_wait_for_capture_or_demand_watch_writers() {
    use std::{sync::mpsc as sync, thread};
    let mut s = Sample::new(true, 0, [4096, 8192], true);
    let status = s.c.status.clone();
    let audience = s.c.audience.clone();
    let clip = s.measured();
    thread::scope(|scope| {
        let (ready, entered) = sync::channel();
        let (done, release) = sync::channel();
        let busy = scope.spawn(move || {
            status.send_if_modified(|_| {
                audience.send_if_modified(|_| {
                    ready.send(()).unwrap();
                    release.recv_timeout(Duration::from_secs(2)).unwrap();
                    false
                })
            })
        });
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(s.c.source.review_incomplete(clip).is_some());
        done.send(()).unwrap();
        assert!(!busy.join().unwrap());
    });
    s.expect(Some([0, 19, 13]));
}

#[test]
fn another_owner_starting_before_the_endpoint_does_not_censor_this_source() {
    let mut s = Sample::new(true, 1, [8192, 4096], true);
    s.c.status
        .send_modify(|state| state.live_capture_owners += 1);
    assert!(s.submit());
    s.expect(Some([1, 13, 19]));
}

#[test]
fn equal_epoch_on_a_different_gate_or_a_stale_generation_are_not_consent() {
    let mut s = Sample::new(true, 0, [4096, 8192], true);
    let state = s.c.status.subscribe();
    let demand = s.c.audience.subscribe();
    let current = Some(GENERATION);
    assert!(Audience::observe(42, &state, None, &demand).is_none());
    assert!(Audience::observe(42, &state, Some(GENERATION + 1), &demand).is_none());
    assert!(Audience::observe(41, &state, current, &demand).is_none());
    let (_owner, other) = watch::channel(*state.borrow());
    let mut clip = s.measured();
    clip.audience = Audience::observe(42, &other, current, &demand);
    assert!(clip.audience.is_some());
    assert!(s.c.source.review_incomplete(clip).is_none());
    assert!(s.c.poll().is_none());
    s.c.status.send_modify(|state| state.ingress_sealed = true);
    assert!(Audience::observe(42, &state, current, &demand).is_none());
}
