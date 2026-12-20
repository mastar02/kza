//! Check the in-flight ticket against real, expiring grants. The clock is
//! backdated only for issuing prior renewals. No sleeps, models or sockets.
use super::*;
use crate::grpc::AmbientDemand;
use crate::paired::Witness;
use nexa_proto::v1::{CaptureControlStatus, CapturePhase};

mod access;
mod age;
mod gaps;

fn position(c: &Case, number: u64) -> Position {
    Position {
        bound: c.end,
        span: 1,
        number,
    }
}

fn running() -> CaptureControlStatus {
    CaptureControlStatus {
        revision: 42,
        phase: CapturePhase::Running.into(),
        ..Default::default()
    }
}

fn authorize(c: &mut Case, state: watch::Receiver<CaptureControlStatus>) -> Witness {
    let live = Witness(Arc::new(AtomicBool::new(true)));
    c.window.incomplete.as_mut().unwrap().scope = Some(Scope::new(live.clone(), state));
    c.open();
    live
}

#[test]
fn both_clocks_source_epoch_and_consent_must_precede_the_measured_history() {
    let mut c = Case::new();
    let (_state, capture) = watch::channel(running());
    let (_tx, demand) = watch::channel(AmbientDemand::for_test(3));
    let probe = |c: &Case, p| c.source.probe(p, 42, 3, &demand);
    let p = position(&c, 1);
    assert!(probe(&c, p).is_none());
    authorize(&mut c, capture);
    assert!(!probe(&c, p).unwrap().active());
    assert!(c.source.probe(p, 41, 3, &demand).is_none());
    assert!(c.source.probe(p, 42, 4, &demand).is_none());
    for source in [0, c.end.unix_ms - 9_000, c.end.unix_ms + 1] {
        let mut bad = p;
        bad.bound.source_bound_ms = source;
        assert!(probe(&c, bad).is_none());
    }
    let mut skew = p;
    skew.bound.at -= Duration::from_millis(6);
    assert!(probe(&c, skew).is_none());
    for n in 1..=32 {
        let p = position(&c, n);
        let work = probe(&c, p).unwrap();
        assert!(!work.active());
        work.finish(Some(p.bound), 0.0, None);
    }
    let p = position(&c, 33);
    assert!(probe(&c, p).unwrap().active());
    // A different stamp after inference censors the result and its history.
    probe(&c, p)
        .unwrap()
        .finish(Some(skew.bound), 0.9, Some(true));
    assert!(!probe(&c, position(&c, 34)).unwrap().active());
}

#[test]
fn revocation_in_flight_or_expired_grant_drops_the_final_frame() {
    for stop in 0..10 {
        let mut c = Case::new();
        let (state, capture) = watch::channel(running());
        let (tx, demand) = watch::channel(AmbientDemand::for_test(3));
        let listener = authorize(&mut c, capture);
        let probe = |c: &Case, p| c.source.probe(p, 42, 3, &demand).unwrap();
        for n in 1..782 {
            let p = position(&c, n);
            let work = probe(&c, p);
            work.finish(Some(p.bound), 0.0, Some(false));
        }
        let p = position(&c, 782);
        let work = probe(&c, p);
        assert!(work.active());
        match stop {
            0 => listener.revoke(),
            1 => state.send_modify(|s| s.ingress_sealed = true),
            2 => state.send_modify(|s| s.revision += 1),
            3 => drop(state),
            4 => tx.send_modify(|d| *d = AmbientDemand::for_test(4)),
            5 => drop(tx),
            6 => c.room.send_modify(|v| *v = true),
            7 => c.window.incomplete = None,
            8 => {
                let (mut producer, _rx) = capture_ring();
                let _new = c
                    .window
                    .hub
                    .register(&mut producer, ROOMS[0], 42, c.room.subscribe())
                    .unwrap();
            }
            _ => {
                // Hold the already acquired ticket while withdrawing the
                // grant owner, exactly as an outstanding model job could.
                let mut rooms = c.window.hub.sources.lock().unwrap();
                rooms.get_mut(ROOMS[0]).unwrap().incomplete.clear();
            }
        }
        if stop == 7 {
            // The source owns a sender, too. Withdraw the receiving end.
            drop(c.output);
        }
        assert!(!work.active(), "stop {stop}");
        work.finish(Some(p.bound), 0.99, Some(true));
        assert!(c.window.hub.coverage(ROOMS[0], 42, 3).is_none());
    }

    let mut c = Case::new();
    c.end = prior(c.end, 3_000);
    c.end.source_bound_ms = c.end.unix_ms;
    let (_state, capture) = watch::channel(running());
    let (_tx, demand) = watch::channel(AmbientDemand::for_test(3));
    authorize(&mut c, capture);
    let mut p = position(&c, 1);
    p.bound = AmbientStamp::now();
    assert!(c.source.probe(p, 42, 3, &demand).is_none());
}

#[test]
fn an_expiry_and_reconnect_on_the_same_subscription_cannot_restore_a_block() {
    let mut c = Case::new();
    let (state, capture) = watch::channel(running());
    let (_tx, demand) = watch::channel(AmbientDemand::for_test(3));
    let listener = authorize(&mut c, capture);
    let one = |c: &Case, n| {
        let p = position(c, n);
        let work = c.source.probe(p, 42, 3, &demand).unwrap();
        let active = work.active();
        work.finish(Some(p.bound), 0.0, Some(n == 60));
        active
    };
    for n in 1..=782 {
        one(&c, n);
    }
    let view = |c: &Case| c.window.hub.coverage(ROOMS[0], 42, 3);
    assert_eq!(view(&c).unwrap().probe_alone, 1);
    // The last renewal is backdated 1000 ms, so the next one is at
    // exactly the refused 2000 ms boundary. No real-time delay required.
    let mut stamp = c.end;
    stamp.at += Duration::from_millis(1_000);
    stamp.unix_ms += 1_000;
    let mut g = c.grant(0);
    g.issued_at_unix_ms = stamp.unix_ms;
    let _keys = incomplete::issue(&mut g).unwrap();
    c.window.refresh_at(g, stamp.unix_ms, stamp).unwrap();
    assert!(c.window.incomplete.is_none());
    assert!(view(&c).is_none());
    // A different connection needs a fresh nonce. The ring keeps the
    // expired lease spent, even with the same listener and capture epoch.
    c.window = Window::new(c.window.hub.clone(), 42);
    let mut spent = c.grant(500);
    let _old = incomplete::issue(&mut spent).unwrap();
    assert!(
        c.window
            .refresh_at(spent, c.end.unix_ms - 500, prior(c.end, 500))
            .is_none()
    );
    c.window = Window::new(c.window.hub.clone(), 42);
    let (_sender, rx) = mpsc::channel(1);
    let (mut sink, output) = outgoing(rx, || true);
    c.output = Box::pin(output);
    sink.scope = Some(Scope::new(listener, state.subscribe()));
    c.window.incomplete = Some(sink);
    let mut fresh = c.grant(500);
    fresh.session.fill(8);
    let _new = incomplete::issue(&mut fresh).unwrap();
    c.window
        .refresh_at(fresh, c.end.unix_ms - 500, prior(c.end, 500))
        .unwrap();
    for n in 783..=815 {
        assert_eq!(one(&c, n), n == 815);
    }
    assert!(view(&c).is_none());
}

#[test]
fn renewal_preserves_a_block_and_reports_do_not_borrow_the_submission_locks() {
    let mut c = Case::new();
    // The submission below must observe the same watches as the session.
    let capture = c.status.subscribe();
    let demand = c.audience.subscribe();
    let listener = authorize(&mut c, capture);
    for n in 1..=782 {
        if n == 510 {
            c.renew(0);
        }
        let p = position(&c, n);
        let _busy = c.source.incomplete.0.lock().unwrap();
        let work = c.source.probe(p, 42, 3, &demand).unwrap();
        assert_eq!(work.active(), n > 32);
        work.finish(Some(p.bound), 0.0, Some(n == 60));
    }
    let _busy = c.window.hub.sources.lock().unwrap();
    let report = c.window.hub.coverage(ROOMS[0], 42, 3).unwrap();
    assert_eq!((report.measured_frames, report.probe_alone), (750, 1));
    assert!(c.window.hub.coverage(ROOMS[0], 42, 4).is_none());
    assert!(c.window.hub.coverage(ROOMS[1], 42, 3).is_none());
    assert!(c.window.hub.coverage(ROOMS[0], 43, 3).is_none());
    assert!(c.submit());
    listener.revoke();
    assert!(c.window.hub.coverage(ROOMS[0], 42, 3).is_none());
}
