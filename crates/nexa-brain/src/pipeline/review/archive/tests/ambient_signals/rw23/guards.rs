//! Synthetic reservation boundaries. Set up only completed first views.
use super::*;

fn take(a: &mut Archive) -> (u64, SignalTicket) {
    let expiry = a.next_deadline(NOW, Instant::now()).unwrap();
    let job = a.next_work("es", NOW, expiry).unwrap();
    let Purpose::Signal(t) = job.purpose else {
        panic!("expected signal")
    };
    assert!(a.signal_current(job.id, t, NOW));
    (job.id, t)
}

fn queue() -> Archive {
    let mut a = Archive::new().unwrap();
    for id in 1..=10 {
        stage(&mut a, id, usize::from(id > 8), NOW, K::Ambient);
        a.order.ambient_originals = 0;
        let (row, t) = take(&mut a);
        assert_eq!(row, id as u64);
        a.finish_signal(row, t, Ok(&trial::result("ensayo")));
    }
    a.order.ambient_originals = 3;
    a.order.ambient_variant_position = 6;
    a.order.ambient_variant_at = Some(Instant::now() - Duration::from_secs(6));
    a
}

#[tokio::test(start_paused = true)]
async fn rw23_closure_checks_both_clocks_again_and_forget_invalidates_the_ticket() {
    for cause in ["present", "clock", "wall", "forget"] {
        let mut a = queue();
        // Both have room one. Favor row ten under the smaller of the two
        // remaining lifetimes, even with the same arrival and eligibility.
        a.rows[8].deadline = Instant::now() + Duration::from_secs(10);
        let (id, peak) = take(&mut a);
        assert_eq!(id, 10);
        if cause == "forget" {
            a.forget("clip-10");
            assert!(!a.signal_current(id, peak, NOW));
        }
        a.finish_signal(id, peak, Ok(&trial::result("ensayo")));
        assert!(!a.signal_current(id, peak, NOW));
        match cause {
            "clock" => a.rows[9].deadline = Instant::now() + PAGE_MARGIN,
            "wall" => a.rows[9].until = NOW + PAGE_MARGIN.as_millis() as u64,
            "forget" => assert_eq!(a.retained_rows(), 9),
            _ => a.rows[0].until = NOW + PAGE_MARGIN.as_millis() as u64 + 1,
        }
        a.order.ambient_originals = 3;
        let (chosen, close) = take(&mut a);
        assert_eq!(chosen, if cause == "present" { id } else { 1 });
        a.finish_signal(chosen, close, Ok(&trial::result("ensayo")));
        let r = a.rows.iter().find(|r| r.index == chosen).unwrap();
        assert_eq!(
            json!(acoustic_coverage(r).unwrap().0)[if cause == "present" { 3 } else { 2 }]["trial_state"],
            "done"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rw23_a_busy_peak_still_yields_and_second_retries_cannot_jump() {
    let mut a = queue();
    let (id, t) = take(&mut a);
    assert_eq!(id, 9);
    a.finish_signal(id, t, Err(Failure::Busy));
    // No new arrival yet. Even a fresh reservation must respect defer.
    a.order.ambient_originals = 3;
    a.order.ambient_variant_position = 6;
    a.order.ambient_variant_room = 0;
    let (other, turn) = take(&mut a);
    assert_eq!(other, 10);
    a.finish_signal(other, turn, Err(Failure::Interrupted));
    stage(&mut a, 11, 0, NOW, K::Ambient);
    a.order.ambient_originals = 3;
    a.order.ambient_variant_position = 6;
    a.order.ambient_variant_room = 0;
    let (retry, t) = take(&mut a);
    assert_eq!(retry, id);
    a.finish_signal(retry, t, Err(Failure::Interrupted));
    stage(&mut a, 12, 0, NOW, K::Ambient);
    a.order.ambient_originals = 3;
    a.order.ambient_variant_position = 6;
    a.order.ambient_variant_room = 0;
    assert_eq!(take(&mut a).0, other);
}

// Only a peak can advance at opening. Finish the ordinary winner's hp100
// first. A failed reservation still consumes the turn, even before the RPC.
#[tokio::test(start_paused = true)]
async fn rw23_fifo_closure_precedes_a_pair_and_failed_open_consumes_the_turn() {
    let mut a = queue();
    a.order.ambient_variant_position = 0;
    let (first, peak) = take(&mut a);
    assert_eq!(first, 1);
    a.finish_signal(first, peak, Ok(&trial::result("ensayo")));
    a.order.ambient_originals = 3;
    a.order.ambient_variant_position = 6;
    let (id, close) = take(&mut a);
    assert_eq!(id, first);
    a.finish_signal(id, close, Ok(&trial::result("ensayo")));
    assert_eq!(a.order.ambient_variant_position, 6);
    a.order.ambient_originals = 3;
    a.rows[8].audio = a
        .cipher
        .seal(9, 1, Part::Alternative, b"invalid domain")
        .unwrap();
    let expiry = a.next_deadline(NOW, Instant::now()).unwrap();
    assert!(a.next_work("es", NOW, expiry).is_none());
    assert_eq!(a.order.ambient_variant_position, 7);
    let (other, _) = take(&mut a);
    assert_eq!(other, 2);
    assert_eq!(a.order.ambient_variant_position, 0);
}

#[tokio::test(start_paused = true)]
async fn rw23_competing_closures_use_the_reserved_room_then_six_ordinary_grants() {
    let mut a = queue();
    let (id, peak) = take(&mut a);
    assert_eq!(id, 9);
    a.finish_signal(id, peak, Ok(&trial::result("ensayo")));
    // Seed a second ready hp100 with a barely visible FIFO winner.
    // Resume the closing position with both rows eligible.
    a.order.ambient_variant_position = 0;
    let (id, peak) = take(&mut a);
    assert_eq!(id, 1);
    a.finish_signal(id, peak, Ok(&trial::result("ensayo")));
    a.rows[0].until = NOW + PAGE_MARGIN.as_millis() as u64 + 1;
    a.order.ambient_variant_position = 7;
    for (position, expected) in [9, 1, 2, 2, 3, 3, 4].into_iter().enumerate() {
        a.order.ambient_originals = 3;
        let (chosen, t) = take(&mut a);
        assert_eq!(chosen, expected);
        assert_eq!(usize::from(a.order.ambient_variant_position), position);
        a.finish_signal(chosen, t, Ok(&trial::result("ensayo")));
    }
}
