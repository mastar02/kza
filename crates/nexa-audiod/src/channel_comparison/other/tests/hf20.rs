//! Synthetic only. The regular peer path supplies the span in every test.
use super::*;

const COUNT: usize = 25;
const LENGTH: usize = COUNT * N * 2;

fn active() -> Zeroizing<Vec<u8>> {
    Zeroizing::new(123_i16.to_le_bytes().repeat(COUNT * N))
}

fn interval(tx: &mut CaptureProducer, rx: &mut CaptureConsumer) -> Totals {
    let frames: [_; COUNT] = std::array::from_fn(|_| write(tx, rx, -87));
    totals(&frames)
}

#[test]
fn in_place_across_renewal_and_interleaved_fragments_on_both_channels() {
    for live in 0..2 {
        let (ring, mut tx, mut rx) = setup();
        let mut pair = [-87; 2];
        pair[live] = 123;
        let stereo = pair.repeat(N);
        let mut t = Totals::default();
        for _ in 0..COUNT {
            let before = tx.stereo_snapshot(Some(0));
            tx.try_push_compared(&[123. / 32768.; N], &stereo, live, before)
                .unwrap();
            assert_eq!(rx.try_read(&mut [0.; N]), N);
            let frame = rx.take_channels(DEMAND).unwrap();
            t = t.append(frame, N).unwrap();
        }
        let pcm = active();
        let ptr = pcm.as_ptr();
        let first = ring.seal_live(t, LEASE, pcm).unwrap();
        assert_eq!(first.counter, 1);
        assert_ne!(
            live::live_nonce(first.counter).as_ref(),
            nonce(first.counter).as_ref()
        );
        assert!(
            std::ptr::eq(first.bytes.as_ptr(), ptr)
                && first.bytes.as_slice() != active().as_slice()
        );
        assert!(ring.grant(LEASE));

        // The independent peer sequence continues with counters 26, 27.
        for n in [319, N - 319] {
            let before = tx.stereo_snapshot(Some(0));
            tx.try_push_compared(&[123. / 32768.; N][..n], &stereo[..2 * n], live, before)
                .unwrap();
        }
        assert_eq!(rx.try_read(&mut [0.; N]), N);
        let next = totals(&[rx.take_channels(DEMAND).unwrap()]);
        let second = ring.seal_live(t, LEASE, active()).unwrap();
        assert_eq!(second.counter, 2);
        assert!(first.bytes.as_slice() != second.bytes.as_slice());
        assert!(ring.open_live(t, LEASE, second).unwrap().as_slice() == active().as_slice());
        let plain = ring.open_live(t, LEASE, first).unwrap();
        assert!(std::ptr::eq(plain.as_ptr(), ptr) && plain.as_slice() == active().as_slice());
        assert!(
            ring.read(t, LEASE).unwrap().as_slice() == (-87_i16).to_le_bytes().repeat(COUNT * N)
        );
        assert!(ring.read(next, LEASE).unwrap().as_slice() == (-87_i16).to_le_bytes().repeat(N));
        let state = ring.0.state.lock().unwrap();
        assert_eq!(state.counter, 27);
        assert_eq!(state.slots.len(), CAPACITY);
        assert_eq!(state.slots[26].counter, 27);
    }
}

#[test]
fn wrong_size_lease_or_incomplete_span_cannot_start_a_seal() {
    let (ring, mut tx, mut rx) = setup();
    let t = interval(&mut tx, &mut rx);
    for n in [0, LENGTH - 1, LENGTH + 1] {
        assert!(
            ring.seal_live(t, LEASE, Zeroizing::new(vec![0; n]))
                .is_none()
        );
    }
    let mut short = t;
    short.other.as_mut().unwrap().end -= 1;
    for invalid in [
        short,
        Totals { frames: 24, ..t },
        Totals { frames: 26, ..t },
        Totals { generation: 0, ..t },
        Totals { live: 2, ..t },
        Totals { other: None, ..t },
    ] {
        assert!(ring.seal_live(invalid, LEASE, active()).is_none());
    }
    for wrong in [0, LEASE + 1] {
        assert!(ring.seal_live(t, wrong, active()).is_none());
    }
    assert_eq!(ring.0.state.lock().unwrap().counter, COUNT as u64);
    assert!(ring.read(t, LEASE).is_some());
}

#[test]
fn payload_tag_nonce_and_issuance_are_authenticated() {
    let (ring, mut tx, mut rx) = setup();
    let t = interval(&mut tx, &mut rx);
    let corrupt: [fn(&mut SealedLive); 8] = [
        |s| s.bytes[LENGTH - 1] ^= 1,
        |s| s.bytes.truncate(LENGTH - 2),
        |s| s.counter -= 1,
        |s| {
            let mut tag = [0; 16];
            tag.copy_from_slice(s.tag.as_ref());
            tag[0] ^= 1;
            s.tag = Tag::from(tag);
        },
        |s| s.issued.monotonic += Duration::from_nanos(1),
        |s| s.issued.started -= Duration::from_nanos(1),
        |s| {
            s.issued.started -= Duration::from_nanos(1);
            s.issued.before -= Duration::from_nanos(1);
        },
        |s| s.issued.wall += Duration::from_micros(1),
    ];
    for change in corrupt {
        let mut s = ring.seal_live(t, LEASE, active()).unwrap();
        change(&mut s);
        assert!(ring.open_live(t, LEASE, s).is_none());
    }
    // The usual peer AAD must fail even for the right key, end and nonce.
    let mut s = ring.seal_live(t, LEASE, active()).unwrap();
    let block = Block {
        span: t.other.unwrap(),
        generation: t.generation,
        live: t.live,
    };
    let state = ring.0.state.lock().unwrap();
    assert!(
        state
            .cipher()
            .unwrap()
            .open_in_place_separate_tag(
                live::live_nonce(s.counter),
                block.aad(),
                s.tag,
                s.bytes.as_mut_slice(),
                0..
            )
            .is_err()
    );
}

#[test]
fn no_crossing_between_intervals_generations_leases_or_keys() {
    let (ring, mut tx, mut rx) = setup();
    let t = interval(&mut tx, &mut rx);
    let later = interval(&mut tx, &mut rx);
    for wrong in [
        later,
        Totals { live: 1, ..t },
        Totals {
            generation: t.generation + 1,
            ..t
        },
        Totals { frames: 24, ..t },
    ] {
        let s = ring.seal_live(t, LEASE, active()).unwrap();
        assert!(ring.open_live(wrong, LEASE, s).is_none());
    }
    let s = ring.seal_live(t, LEASE, active()).unwrap();
    assert!(ring.open_live(t, LEASE + 1, s).is_none());
    let s = ring.seal_live(t, LEASE, active()).unwrap();
    assert!(ring.grant(LEASE + 1));
    let fresh = interval(&mut tx, &mut rx);
    assert!(ring.open_live(fresh, LEASE + 1, s).is_none());
    assert!(ring.seal_live(t, LEASE + 1, active()).is_none());
    let s = ring.seal_live(fresh, LEASE + 1, active()).unwrap();
    let different = Credential::fresh().unwrap();
    ring.0.live.lock().unwrap().as_mut().unwrap().key = Arc::downgrade(&different);
    assert!(ring.open_live(fresh, LEASE + 1, s).is_none());
}

#[test]
fn invalidation_revoke_and_paused_permission_fail_closed() {
    let (ring, mut tx, mut rx) = setup();
    let t = interval(&mut tx, &mut rx);
    let s = ring.seal_live(t, LEASE, active()).unwrap();
    rx.compare_during(None);
    rx.compare_during(DEMAND);
    assert!(ring.open_live(t, LEASE, s).is_none());
    assert!(ring.seal_live(t, LEASE, active()).is_none());
    let current = interval(&mut tx, &mut rx);
    let s = ring.seal_live(current, LEASE, active()).unwrap();
    ring.clear();
    assert!(!ring.grant(LEASE));
    assert!(ring.open_live(current, LEASE, s).is_none());
    assert!(ring.grant(LEASE + 1));
    let t = interval(&mut tx, &mut rx);
    let s = ring.seal_live(t, LEASE + 1, active()).unwrap();
    {
        let mut state = ring.0.state.lock().unwrap();
        state.window.as_mut().unwrap().1.wall -= Duration::from_secs(1);
        state.publish(&ring.0.live);
    }
    assert!(ring.open_live(t, LEASE + 1, s).is_none());
    assert!(!ring.grant(LEASE + 1));
    assert!(ring.0.state.lock().unwrap().key.is_none());
    assert!(ring.grant(LEASE + 2));
    let t = interval(&mut tx, &mut rx);
    let s = ring.seal_live(t, LEASE + 2, active()).unwrap();
    {
        let mut state = ring.0.state.lock().unwrap();
        let (_, refreshed) = state.window.as_mut().unwrap();
        refreshed.age_monotonic(TTL);
        refreshed.wall -= TTL;
        state.publish(&ring.0.live);
    }
    assert!(ring.open_live(t, LEASE + 2, s).is_none());
    assert!(!ring.grant(LEASE + 2));
}

#[test]
fn neither_a_refresh_nor_a_clock_discrepancy_buys_more_time() {
    let issued = ClockSample::now().unwrap().clock();
    let deadline = Duration::from_millis(500);
    let later = |elapsed, wall| Clock {
        monotonic: issued.monotonic + elapsed,
        wall: issued.wall + wall,
    };
    let last = deadline - Duration::from_nanos(1);
    assert!(issued.live_at(later(last, last)));
    assert!(!issued.live_at(later(deadline, deadline)));
    assert!(!issued.live_at(later(last, deadline)));
    assert!(!issued.live_at(later(deadline, last)));
    assert!(!issued.live_at(later(Duration::ZERO, Duration::from_millis(3))));
    assert!(!later(last, last).live_at(issued));
    let (ring, mut tx, mut rx) = setup();
    let t = interval(&mut tx, &mut rx);
    // Build a genuinely authenticated stale window with its own nonce.
    // Tampering with the timestamp on a fresh blob would only prove AEAD.
    let s = {
        let mut state = ring.0.state.lock().unwrap();
        state.window.as_mut().unwrap().0 -= deadline;
        state.publish(&ring.0.live);
        let access = ring.access(LEASE).unwrap();
        let mut issued = ClockSample::now().unwrap();
        issued.age_monotonic(deadline);
        issued.wall -= deadline;
        let counter = access.key.reserve().unwrap();
        let mut bytes = active();
        let tag = state
            .cipher()
            .unwrap()
            .seal_in_place_separate_tag(
                live::live_nonce(counter),
                access.live_aad(&t, issued).unwrap(),
                bytes.as_mut_slice(),
            )
            .unwrap();
        SealedLive {
            issued,
            counter,
            tag,
            bytes,
        }
    };
    assert!(ring.grant(LEASE));
    assert!(ring.open_live(t, LEASE, s).is_none());
    assert!(ring.read(t, LEASE).is_some());
}

#[test]
fn contention_and_counter_exhaustion_never_rewind_or_consume_peer_slots() {
    let (ring, mut tx, mut rx) = setup();
    let t = interval(&mut tx, &mut rx);
    let s = ring.seal_live(t, LEASE, active()).unwrap();
    {
        let _busy = ring.0.live.lock().unwrap();
        assert!(ring.seal_live(t, LEASE, active()).is_none());
        assert!(ring.open_live(t, LEASE, s).is_none());
        let state = ring.0.state.lock().unwrap();
        assert_eq!(state.counter, 25);
        state.key.as_ref().unwrap().set_counter(u64::MAX - 1);
    }
    let last = ring.seal_live(t, LEASE, active()).unwrap();
    assert_eq!(last.counter, u64::MAX);
    assert!(ring.grant(LEASE));
    assert!(ring.seal_live(t, LEASE, active()).is_none());
    assert!(write(&mut tx, &mut rx, -87).other.is_some());
    assert_eq!(ring.0.state.lock().unwrap().counter, 26);
    assert!(ring.open_live(t, LEASE, last).unwrap().as_slice() == active().as_slice());
    assert!(ring.read(t, LEASE).is_some());
}

#[test]
fn an_in_flight_borrow_is_invalidated_even_if_the_view_is_busy() {
    let (ring, mut tx, mut rx) = setup();
    let t = interval(&mut tx, &mut rx);
    let access = ring.access(LEASE).unwrap();
    let packet = ring.seal_live(t, LEASE, active()).unwrap();
    let weak = Arc::downgrade(&access.key);
    assert!(access.current(&ring, &t).is_some());
    let _busy = ring.0.live.lock().unwrap();
    ring.clear();
    assert!(access.key.cipher().is_none());
    assert!(access.current(&ring, &t).is_none());
    // A missed announcement cannot hold up the producer or restore access.
    assert!(ring.grant(LEASE + 1));
    let new = interval(&mut tx, &mut rx);
    assert!(ring.read(new, LEASE + 1).is_some());
    drop(_busy);
    assert!(ring.open_live(t, LEASE, packet).is_none());
    assert!(ring.seal_live(new, LEASE + 1, active()).is_none());
    drop(access);
    assert!(weak.upgrade().is_none());
    assert!(ring.grant(LEASE + 1));
    let next = ring.seal_live(new, LEASE + 1, active()).unwrap();
    assert_eq!(next.counter, 1);
    assert!(ring.open_live(new, LEASE + 1, next).is_some());
}

#[test]
fn producer_expiry_without_rekey_retires_all_reset_access() {
    let (ring, mut tx, mut rx) = setup();
    let t = interval(&mut tx, &mut rx);
    let packet = ring.seal_live(t, LEASE, active()).unwrap();
    let access = ring.access(LEASE).unwrap();
    {
        let mut state = ring.0.state.lock().unwrap();
        let refresh = &mut state.window.as_mut().unwrap().1;
        refresh.age_monotonic(TTL);
        refresh.wall -= TTL;
    }
    assert!(ring.snapshot(0).is_none());
    assert!(!ring.still_current(&t));
    assert!(access.key.cipher().is_none());
    assert!(ring.open_live(t, LEASE, packet).is_none());
    assert!(ring.seal_live(t, LEASE, active()).is_none());
    assert!(!ring.grant(LEASE));
}
