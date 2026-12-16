//! A missing private block does not imply that a microphone stopped. All
//! clocks and crossings below belong to this in-memory, two-room fixture.
use super::*;

fn current(source: &Registration) -> Arc<Permit> {
    source.incomplete.0.try_lock().unwrap().upgrade().unwrap()
}

#[test]
fn a_busy_meter_can_hide_one_room_without_a_missed_frame_or_revocation() {
    let mut c = Case::new();
    let (_state, capture) = watch::channel(running());
    let (_tx, demand) = watch::channel(AmbientDemand::for_test(3));
    let listener = authorize(&mut c, capture);
    c.renew(0);
    for n in 1..=782 {
        let p = position(&c, n);
        let work = c.source.probe(p, 42, 3, &demand).unwrap();
        work.finish(Some(p.bound), 0.0, Some(n == 60));
    }
    let view = || c.window.hub.coverage(ROOMS[0], 42, 3);
    let first = view().unwrap();
    assert_eq!(first.measured_frames, 750);
    assert!(first.starts.is_some());

    let p = position(&c, 783);
    let permit = current(&c.source);
    let in_flight = c.source.probe(p, 42, 3, &demand).unwrap();
    // Freeze the interleaving at the lock held by a frame. This is one
    // failed read, never a prescription to repeat a diagnostic RPC.
    let frame = permit.coverage.try_lock().unwrap();
    assert!(in_flight.active());
    assert_eq!(view(), None);
    assert!(in_flight.active());
    drop(frame);
    in_flight.finish(Some(p.bound), 0.0, Some(false));
    assert!(
        c.source
            .probe(position(&c, 784), 42, 3, &demand)
            .unwrap()
            .active()
    );
    assert_eq!(view(), Some(first));

    listener.revoke();
    assert_eq!(view(), None);
}

#[test]
fn excluded_frames_age_only_the_private_position_under_continuous_renewals() {
    let mut c = Case::new();
    let (_state, capture) = watch::channel(running());
    let (_tx, demand) = watch::channel(AmbientDemand::for_test(3));
    let (mut producer, _rx) = capture_ring();
    let other = c
        .window
        .hub
        .register(&mut producer, ROOMS[1], 42, c.room.subscribe())
        .unwrap();
    let listener = Witness(Arc::new(AtomicBool::new(true)));
    c.window.incomplete.as_mut().unwrap().scope = Some(Scope::new(listener.clone(), capture));

    // Model 66 seconds of uninterrupted grants. Seed the historical frames
    // in the meter directly: they cannot be resubmitted through a live grant.
    // In one room the last 26 positions are excluded, as during playback or
    // a follow-up. Frame reception in both rooms continues every 80 ms.
    let mut previous_age = None;
    for n in 1..=825u64 {
        let ms = (825 - n) * 80;
        let age = ms.next_multiple_of(1_000);
        if previous_age != Some(age) {
            let mut g = c.grant(age);
            g.since_unix_ms = c.end.unix_ms - 70_000;
            let _keys = incomplete::issue(&mut g).unwrap();
            let at = prior(c.end, age);
            c.window.refresh_at(g, at.unix_ms, at).unwrap();
            previous_age = Some(age);
        }
        let mut p = position(&c, n);
        p.bound = prior(c.end, ms);
        p.bound.source_bound_ms = p.bound.unix_ms;
        for source in [&c.source, &other] {
            if source.room == ROOMS[0] && ms < 2_080 {
                continue;
            }
            let grant = current(source);
            assert!(p.bound.same_clock(grant.received));
            grant.coverage.try_lock().unwrap().advance(
                3,
                p,
                Some((source.room == ROOMS[0] && n == 50, false)),
            );
        }
    }
    let view = |room| c.window.hub.coverage(room, 42, 3);
    let live = view(ROOMS[1]).unwrap();
    assert_eq!((live.measured_frames, live.primary_frames), (750, 0));
    assert_eq!(view(ROOMS[0]), None);
    assert!(listener.live());

    // One genuinely new eligible frame makes the source fresh again.
    // Its earlier complete block remains valid, but the detector must
    // still wait for a full new warm-up before comparing another frame.
    for number in 826..=858 {
        let p = position(&c, number);
        let work = c.source.probe(p, 42, 3, &demand).unwrap();
        assert_eq!(work.active(), number == 858);
        work.finish(Some(p.bound), 0.0, Some(false));
        let block = view(ROOMS[0]).unwrap();
        assert_eq!((block.measured_frames, block.primary_frames), (750, 1));
    }
    listener.revoke();
    assert_eq!(view(ROOMS[0]), None);
    assert_eq!(view(ROOMS[1]), None);
}
