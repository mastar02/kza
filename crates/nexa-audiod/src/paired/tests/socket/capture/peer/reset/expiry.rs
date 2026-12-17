//! HF20. A positive result from the native double is not sufficient if
//! eligibility expired while checking permission or processing the open PCM.
use super::*;

const WATCHDOG: Duration = Duration::from_secs(2);

async fn only_the_peer_counts(input: &mut InputFrames, valid_in_callback: bool) {
    input.joined().await;
    input.frames(725, false, prior(0));
    let floor = input.report(750, [1, 1, 1], NONE, NONE);
    // Distinguish a stale guard inside the reader from a vote accepted at
    // publication. The worker rechecks after the double returns Some(true).
    let counted = floor
        .reset_pairs
        .unwrap()
        .early
        .unwrap()
        .quiet
        .unwrap()
        .known;
    assert_eq!((valid_in_callback, counted), (false, 0));
    rows(floor, [([1, 1], [0; 4]), EMPTY, EMPTY]);
}

#[tokio::test]
async fn producer_expiry_inside_the_second_reader_invalidates_the_open_interval() {
    let mut input = source();
    let _grant = input.open(7);
    let bound = prior(0);
    let second = hold(&mut input, bound, true).await;
    let ring = input.source.hub.sources.lock().unwrap()[ROOM].ring.clone();
    ring.expire_producer_for_test();
    let valid = timeout(WATCHDOG, second.step(Some(true))).await.unwrap();
    assert!(bound.at.elapsed() < Duration::from_millis(500));
    only_the_peer_counts(&mut input, valid).await;
}

#[tokio::test]
async fn checking_unchanged_demand_cannot_extend_the_source_deadline() {
    let mut input = source();
    // Observe the exact call to the worker's guard, not just the time at
    // which an instruction was queued for the double.
    let (entered, mut starts) = mpsc::unbounded_channel();
    let hook = &mut Arc::get_mut(&mut input.source).unwrap().hub.peer;
    let check = hook.take().unwrap();
    *hook = Some(Arc::new(move |pcm, valid| {
        check(pcm, &|| {
            entered.send(Instant::now()).unwrap();
            valid()
        })
    }));
    let _grant = input.open(7);
    let bound = prior(200);
    let deadline = bound.at + Duration::from_millis(500);
    let second = hold(&mut input, bound, true).await;
    // hold acknowledged all preceding checks. The reader is waiting for
    // the next instruction and cannot start another check on its own.
    while starts.try_recv().is_ok() {}

    let demand = input.demand.clone();
    let (checked, answer) = oneshot::channel();
    let (unlock, release) = sync::channel();
    let writer = tokio::task::spawn_blocking(move || {
        let changed = demand.send_if_modified(|_| {
            // Start the check only after taking the watch write guard.
            second.0.send((Check::Finish(Some(true)), checked)).unwrap();
            release.recv_timeout(WATCHDOG).unwrap();
            false
        });
        assert!(!changed);
    });
    let started = timeout(WATCHDOG, starts.recv()).await.unwrap().unwrap();
    assert!(started < deadline);
    while Instant::now() < deadline {
        tokio::time::sleep_until(deadline.into()).await;
    }
    unlock.send(()).unwrap();
    timeout(WATCHDOG, writer).await.unwrap().unwrap();
    let valid = timeout(WATCHDOG, answer).await.unwrap().unwrap();
    assert_eq!(input.demand.borrow().generation(), Some(GENERATION));
    only_the_peer_counts(&mut input, valid).await;
}
