//! PC7. The only owner of pending work in these tests is the real registry.
//! No shadow, publisher, delivery queue or grants that could mask its state.
use super::super::probe_tails::Meter;
use super::*;

fn key(id: u128) -> WaitForCommandTailRequest {
    WaitForCommandTailRequest {
        utterance_id: Uuid::from_u128(id).to_string(),
        room_id: ROOM.into(),
        capture_epoch: EPOCH,
    }
}

fn open<'a>(lab: &'a Lab, name: &str) -> Monitor<'a> {
    let Some(monitor) = lab.tails.open_metered(
        name,
        EPOCH,
        &lab.status,
        lab.room.subscribe(),
        lab.shutdown.subscribe(),
    ) else {
        panic!("missing source at registration")
    };
    monitor
}

fn attach(lab: &Lab, monitor: &Monitor<'_>) -> Meter {
    let Some(meter) = Meter::attach(monitor, lab.status.subscribe()) else {
        panic!("missing initial proof")
    };
    meter
}

fn check(meter: &mut Meter, index: u64, pending: u32, occupied: bool) {
    assert_eq!(
        meter.observe(index, Instant::now),
        Some((pending, occupied))
    );
}

#[tokio::test(start_paused = true)]
async fn cancelled_reader_does_not_end_a_tail_and_a_late_reader_does_not_hold_it() {
    let lab = Lab::new();
    let monitor = open(&lab, ROOM);
    let mut meter = attach(&lab, &monitor);
    let request = key(1);
    check(&mut meter, 1, 0, false);
    monitor.begin(Uuid::from_u128(1));
    {
        let mut waiter = pin!(lab.wait(&request));
        assert_pending(waiter.as_mut());
    }
    check(&mut meter, 2, 1, true);
    quiet(&monitor, 23);
    check(&mut meter, 3, 1, true);
    // Duplicate before completion: neither restart nor a second owner.
    monitor.begin(Uuid::from_u128(1));
    check(&mut meter, 4, 1, true);
    quiet(&monitor, 1);
    check(&mut meter, 5, 0, true);
    check(&mut meter, 6, 0, false);
    // Duplicate after completion: retained Quiet can still be read, but
    // it does not belong to a new observation.
    monitor.begin(Uuid::from_u128(1));
    check(&mut meter, 7, 0, false);
    assert_eq!(lab.wait(&request).await, State::Quiet);
    check(&mut meter, 8, 0, false);
}

#[tokio::test(start_paused = true)]
async fn a_never_polled_wait_can_bind_to_a_replacement_but_the_meter_cannot() {
    let lab = Lab::new();
    let old = open(&lab, ROOM);
    let mut first = attach(&lab, &old);
    let request = key(1);
    old.begin(Uuid::from_u128(1));
    let late = lab.tails.wait(&request, lab.status.subscribe());
    let mut watching = pin!(lab.wait(&request));
    assert_pending(watching.as_mut());
    check(&mut first, 1, 1, true);

    let new = open(&lab, ROOM);
    assert!(Meter::attach(&old, lab.status.subscribe()).is_none());
    let mut second = attach(&lab, &new);
    new.begin(Uuid::from_u128(1));
    quiet(&new, 24);
    new.begin(Uuid::from_u128(2));
    old.gap();
    drop(old);
    assert_eq!(watching.await, State::Unspecified);
    let answer = late.await;
    assert_eq!(answer, State::Quiet);
    assert_eq!(first.observe(2, Instant::now), None);
    // Mistaking the late result for the end of all work gives a false
    // free. This is the only outstanding observation, no delivery exists.
    let other = key(2);
    let mut waiting = pin!(lab.wait(&other));
    assert_pending(waiting.as_mut());
    check(&mut second, 1, 1, true);
    quiet(&new, 24);
    assert_eq!(waiting.await, State::Quiet);
    check(&mut second, 2, 0, true);
    check(&mut second, 3, 0, false);
    assert_eq!(first.observe(3, Instant::now), None);
}

#[tokio::test(start_paused = true)]
async fn capacity_rejects_instead_of_evicting_and_expired_decisions_free_slots() {
    let lab = Lab::new();
    let room = open(&lab, ROOM);
    let mut meter = attach(&lab, &room);
    assert_eq!(PER_ROOM, 32);
    for id in 1..=32 {
        room.begin(Uuid::from_u128(id));
    }
    room.begin(Uuid::from_u128(33));
    check(&mut meter, 1, 32, true);
    assert_eq!(lab.wait(&key(33)).await, State::Unspecified);
    quiet(&room, 24);
    check(&mut meter, 2, 0, true);
    for id in (1..=32).rev() {
        assert_eq!(lab.wait(&key(id)).await, State::Quiet);
    }
    // No live observations, but all 32 retained decisions still take space.
    advance(RETAIN - Duration::from_millis(1)).await;
    room.begin(Uuid::from_u128(33));
    check(&mut meter, 3, 0, false);
    assert_eq!(lab.wait(&key(33)).await, State::Unspecified);
    advance(Duration::from_millis(1)).await;
    room.begin(Uuid::from_u128(1));
    room.begin(Uuid::from_u128(33));
    check(&mut meter, 4, 2, true);
    room.frame(0.6, 0.01, false);
    check(&mut meter, 5, 2, true);
    room.frame(0.6, 0.01, false);
    check(&mut meter, 6, 0, true);
    check(&mut meter, 7, 0, false);
    assert_eq!(lab.wait(&key(33)).await, State::Continued);
    assert_eq!(lab.wait(&key(1)).await, State::Continued);
}

#[tokio::test(start_paused = true)]
async fn per_room_lifetimes_survive_opposite_completion_and_read_orders() {
    let lab = Lab::new();
    let first = open(&lab, ROOM);
    let other = open(&lab, "fixture");
    let mut a = attach(&lab, &first);
    let mut b = attach(&lab, &other);
    first.begin(Uuid::from_u128(7));
    check(&mut a, 1, 1, true);
    check(&mut b, 1, 0, false);
    other.begin(Uuid::from_u128(7));
    other.frame(0.8, 0.03, false);
    check(&mut b, 2, 1, true);
    other.frame(0.8, 0.03, false);
    check(&mut b, 3, 0, true);
    check(&mut b, 4, 0, false);
    check(&mut a, 2, 1, true);
    quiet(&first, 24);
    check(&mut a, 3, 0, true);
    check(&mut a, 4, 0, false);
    assert_eq!(lab.wait(&key(7)).await, State::Quiet);
    drop(first);
    assert_eq!(a.observe(5, Instant::now), None);
    let second = WaitForCommandTailRequest {
        room_id: "fixture".into(),
        ..key(7)
    };
    assert_eq!(lab.wait(&second).await, State::Continued);
    check(&mut b, 5, 0, false);
}

#[tokio::test(start_paused = true)]
async fn expiry_without_a_frame_and_every_lazy_purge_fail_closed() {
    enum Expiry {
        Uncollected,
        Lookup,
        NextFrame,
        NextAdmission,
    }
    use Expiry::*;
    for action in [Uncollected, Lookup, NextFrame, NextAdmission] {
        let lab = Lab::new();
        let room = open(&lab, ROOM);
        let mut meter = attach(&lab, &room);
        room.begin(Uuid::from_u128(1));
        advance(PENDING - Duration::from_millis(1)).await;
        check(&mut meter, 1, 1, true);
        advance(Duration::from_millis(1)).await;
        match action {
            Uncollected => (),
            Lookup => assert_eq!(lab.wait(&key(1)).await, State::Unspecified),
            NextFrame => quiet(&room, 1),
            NextAdmission => room.begin(Uuid::from_u128(2)),
        }
        assert_eq!(meter.observe(2, Instant::now), None);
        assert_eq!(lab.wait(&key(1)).await, State::Unspecified);
        assert!(Meter::attach(&room, lab.status.subscribe()).is_none());
        room.begin(Uuid::from_u128(3));
        quiet(&room, 24);
        assert_eq!(lab.wait(&key(3)).await, State::Quiet);
        assert_eq!(meter.observe(3, Instant::now), None);
    }
}

#[tokio::test(start_paused = true)]
async fn gaps_revocations_replaced_epochs_and_unknown_endings_are_not_free() {
    enum Loss {
        Gap,
        Mask,
        Blank,
        Pause,
        Epoch,
        Closed,
        Shutdown,
        Monitor,
    }
    use Loss::*;
    for action in [Gap, Mask, Blank, Pause, Epoch, Closed, Shutdown, Monitor] {
        let lab = Lab::new();
        let room = open(&lab, ROOM);
        let mut meter = attach(&lab, &room);
        if !matches!(action, Gap) {
            room.begin(Uuid::from_u128(1));
            check(&mut meter, 1, 1, true);
        } else {
            check(&mut meter, 1, 0, false);
        }
        match action {
            Gap => room.gap(),
            Mask => room.frame(0., 0.001, true),
            Blank => {
                room.frame(0., 0., false);
                quiet(&room, 23);
            }
            Pause => {
                lab.status
                    .send_modify(|s| s.phase = CapturePhase::Muting as i32);
                lab.status
                    .send_modify(|s| s.phase = CapturePhase::Running as i32);
            }
            Epoch => lab.status.send_modify(|s| s.revision += 1),
            Closed => {
                lab.room.send_replace(true);
            }
            Shutdown => {
                lab.shutdown.send_replace(true);
            }
            Monitor => drop(room),
        }
        assert_eq!(meter.observe(2, Instant::now), None);
        assert_eq!(meter.observe(3, Instant::now), None);
    }
}

#[tokio::test(start_paused = true)]
async fn sampling_never_needs_the_registry_lock_and_detects_interleavings() {
    let lab = Lab::new();
    let room = open(&lab, ROOM);
    let mut meter = attach(&lab, &room);
    {
        let Ok(_registry) = lab.tails.0.try_lock() else {
            panic!("fixture lock unavailable")
        };
        assert!(Meter::attach(&room, lab.status.subscribe()).is_none());
        check(&mut meter, 1, 0, false);
    }
    let result = meter.observe(2, || {
        // A complete ABA cycle occurs between the two word reads.
        room.begin(Uuid::from_u128(1));
        quiet(&room, 24);
        Instant::now()
    });
    assert_eq!(result, None);
    assert_eq!(meter.observe(3, Instant::now), None);
    let mut gap = attach(&lab, &room);
    assert_eq!(gap.observe(2, Instant::now), None);
    assert_eq!(gap.observe(1, Instant::now), None);
    let mut interrupted = attach(&lab, &room);
    let result = interrupted.observe(1, || {
        lab.shutdown.send_replace(true);
        Instant::now()
    });
    assert_eq!(result, None);
    assert!(Meter::attach(&room, lab.status.subscribe()).is_none());
}

#[tokio::test(start_paused = true)]
async fn interval_oracle_counts_one_lifetime_per_accepted_start_only() {
    let mut cases = 0;
    let mut intervals = 0;
    let mut false_free = [0, 0];
    let orders = [[1, 2], [2, 1]];
    for offset in [0, 1, 23, 24, 25, 48] {
        for admission in orders {
            for reading in orders {
                for stride in [1, 8, 80] {
                    cases += 1;
                    let lab = Lab::new();
                    let room = open(&lab, ROOM);
                    let mut meter = attach(&lab, &room);
                    let starts = [1, 1 + offset];
                    let mut index = 0;
                    let mut occupied = false;
                    for frame in 1_u64..=80 {
                        advance(Duration::from_millis(80)).await;
                        quiet(&room, 1); // frame precedes any new start
                        for (&at, id) in starts.iter().zip(admission) {
                            if at == frame {
                                room.begin(Uuid::from_u128(id));
                            }
                        }
                        // Independent of the registry: a quiet observation
                        // starting after frame i ends at frame i + 24.
                        let live = starts
                            .iter()
                            .filter(|&&at| (at..at + 24).contains(&frame))
                            .count();
                        occupied |= live != 0;
                        if !frame.is_multiple_of(stride) {
                            continue;
                        }
                        index += 1;
                        intervals += 1;
                        let Some((pending, observed)) = meter.observe(index, Instant::now) else {
                            panic!("missing proof {offset}/{stride}/{frame}");
                        };
                        assert_eq!(pending as usize, live);
                        false_free[0] += usize::from(occupied && pending == 0);
                        false_free[1] += usize::from(occupied && !observed);
                        assert_eq!(observed, occupied);
                        occupied = live != 0; // include the left endpoint
                    }
                    for id in reading {
                        assert_eq!(lab.wait(&key(id)).await, State::Quiet);
                    }
                    check(&mut meter, index + 1, 0, false);
                }
            }
        }
    }
    assert_eq!((cases, intervals), (72, 2184));
    assert!(false_free[0] > 0);
    assert_eq!(false_free[1], 0);
    println!("pc7 cases={cases} intervals={intervals} false_free={false_free:?}");
}

#[tokio::test(start_paused = true)]
async fn pc7b_same_epoch_from_another_source_cannot_prove_free() {
    let lab = Lab::new();
    let foreign = Lab::new();
    let room = open(&lab, ROOM);
    // Try the wrong channel first. The first observer must not choose the
    // capture authority of this room, even with identical initial status.
    let mut wrong = Meter::attach(&room, foreign.status.subscribe());
    let mut own = attach(&lab, &room);
    check(&mut own, 1, 0, false);
    lab.status
        .send_modify(|s| s.phase = CapturePhase::Muting as i32);
    assert_eq!(own.observe(2, Instant::now), None);
    if let Some(meter) = &mut wrong {
        assert_eq!(meter.observe(1, Instant::now), None);
    }
    assert!(wrong.is_none());
}

#[tokio::test(start_paused = true)]
async fn pc7b_clone_before_running_covers_capacity_and_close() {
    let lab = Lab::new();
    lab.status
        .send_modify(|s| s.phase = CapturePhase::Muting as i32);
    let early = lab.status.subscribe();
    let observer = early.clone();
    lab.status
        .send_modify(|s| s.phase = CapturePhase::Running as i32);
    let room = open(&lab, ROOM);
    let Some(mut meter) = Meter::attach(&room, observer) else {
        panic!("same source, running before this registration")
    };
    check(&mut meter, 1, 0, false);
    for id in 1..=PER_ROOM + 1 {
        room.begin(Uuid::from_u128(id as u128));
    }
    check(&mut meter, 2, PER_ROOM as u32, true);
    assert_eq!(
        lab.wait(&key(PER_ROOM as u128 + 1)).await,
        State::Unspecified
    );
    quiet(&room, usize::from(FRAMES));
    check(&mut meter, 3, 0, true);
    check(&mut meter, 4, 0, false);
    lab.room.send_replace(true);
    assert_eq!(meter.observe(5, Instant::now), None);
    assert!(Meter::attach(&room, early).is_none());
}

#[tokio::test(start_paused = true)]
async fn pc7b_fresh_subscription_cannot_hide_a_pause_since_room_open() {
    let lab = Lab::new();
    let room = open(&lab, ROOM);
    lab.status
        .send_modify(|s| s.phase = CapturePhase::Muting as i32);
    lab.status
        .send_modify(|s| s.phase = CapturePhase::Running as i32);
    assert!(Meter::attach(&room, lab.status.subscribe()).is_none());
    let next = open(&lab, ROOM);
    let mut meter = attach(&lab, &next);
    check(&mut meter, 1, 0, false);
}

#[tokio::test(start_paused = true)]
async fn pc7b_unbound_room_can_decide_but_has_no_capture_proof() {
    let lab = Lab::new();
    // Normal registry API. A matching epoch and even the intended source
    // supplied on attachment cannot retroactively bind the registration.
    let plain = lab.open();
    assert!(Meter::attach(&plain, lab.status.subscribe()).is_none());
    let request = begin(&plain);
    quiet(&plain, usize::from(FRAMES));
    assert_eq!(lab.wait(&request).await, State::Quiet);
    assert!(Meter::attach(&plain, lab.status.subscribe()).is_none());
}

#[tokio::test(start_paused = true)]
async fn pc7b_mismatched_epoch_or_inactive_source_cannot_register() {
    let lab = Lab::new();
    let try_open = |epoch| {
        lab.tails.open_metered(
            ROOM,
            epoch,
            &lab.status,
            lab.room.subscribe(),
            lab.shutdown.subscribe(),
        )
    };
    assert!(try_open(EPOCH + 1).is_none());
    lab.status
        .send_modify(|s| s.phase = CapturePhase::Muting as i32);
    assert!(try_open(EPOCH).is_none());
}

#[tokio::test(start_paused = true)]
async fn pc7c_contended_registration_does_not_replace_or_detach_the_current_room() {
    let lab = Lab::new();
    let room = open(&lab, ROOM);
    let request = begin(&room);
    {
        let Ok(_busy) = lab.tails.0.try_lock() else {
            panic!("expected free registry")
        };
        assert!(
            lab.tails
                .open_metered(
                    ROOM,
                    EPOCH,
                    &lab.status,
                    lab.room.subscribe(),
                    lab.shutdown.subscribe()
                )
                .is_none()
        );
    }
    let mut meter = attach(&lab, &room);
    check(&mut meter, 1, 1, true);
    quiet(&room, usize::from(FRAMES));
    assert_eq!(lab.wait(&request).await, State::Quiet);
    check(&mut meter, 2, 0, true);
    check(&mut meter, 3, 0, false);
}

#[tokio::test(start_paused = true)]
async fn pc7c_invalid_replacement_cannot_evict_a_live_tail() {
    for which in 0..6 {
        let lab = Lab::new();
        let room = open(&lab, ROOM);
        let mut meter = attach(&lab, &room);
        let request = begin(&room);
        check(&mut meter, 1, 1, true);
        let (close, closed) = watch::channel(false);
        let (stop, shutdown) = watch::channel(false);
        match which {
            0 => {
                close.send_replace(true);
            }
            1 => {
                stop.send_replace(true);
            }
            2 => drop(close),
            3 => drop(stop),
            4 => {
                close.send_replace(true);
                close.send_replace(false);
            }
            _ => {
                stop.send_replace(true);
                stop.send_replace(false);
            }
        }
        assert!(
            lab.tails
                .open_metered(ROOM, EPOCH, &lab.status, closed, shutdown)
                .is_none()
        );
        quiet(&room, usize::from(FRAMES));
        assert_eq!(lab.wait(&request).await, State::Quiet);
        check(&mut meter, 2, 0, true);
        check(&mut meter, 3, 0, false);
    }
}

#[tokio::test(start_paused = true)]
async fn pc7b_capture_sender_closed_during_read_invalidates_attachments() {
    let lab = Lab::new();
    let Some(monitor) = lab.tails.open_metered(
        ROOM,
        EPOCH,
        &lab.status,
        lab.room.subscribe(),
        lab.shutdown.subscribe(),
    ) else {
        panic!("missing source at registration")
    };
    let mut meter = attach(&lab, &monitor);
    let clone = lab.status.subscribe();
    check(&mut meter, 1, 0, false);
    let status = lab.status;
    assert_eq!(
        meter.observe(2, || {
            drop(status);
            Instant::now()
        }),
        None
    );
    assert_eq!(meter.observe(3, Instant::now), None);
    assert!(Meter::attach(&monitor, clone).is_none());
}
