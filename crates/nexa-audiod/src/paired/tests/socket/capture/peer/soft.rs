//! HF10 on the same sealed capture, permission and worker path as HF5/HF6.
use super::*;
use nexa_proto::v1::PrivateSoftPairs;

#[tokio::test]
async fn four_rooms_can_hold_one_soft_read_each_and_only_close_complete_blocks() {
    let mut sources = InputFrames::install([
        ("escritorio", 0),
        ("living", 2),
        ("cocina", 132),
        ("hall", 512),
    ]);
    let _grant = sources[0].open(7);
    for (i, input) in sources.iter_mut().enumerate() {
        input.frames(32 + 750 - 25 * (i + 1), false, prior(0));
        input.feed(24, Some(131), prior(0));
        assert!(input.source.peer_job.lock().unwrap().is_none());
        assert!(
            input
                .source
                .hub
                .coverage(&input.source.room, 0, GENERATION)
                .is_none()
        );
    }
    // Keep all four workers inside the callback. Each room should retain
    // exactly its own 1..4 opportunities, even for a silent other channel.
    let mut gates = Vec::new();
    for (i, input) in sources.iter_mut().enumerate() {
        input.feed(1, Some(-131), prior(0));
        gates.push(input.gate().await);
        input.feed(25 * i, Some(2), prior(0));
        let count = i as u64 + 1;
        let floor = input.report(750, [0; 3], [0; 3], [count, 0, 0]);
        let frames = 25 * count;
        assert_eq!((floor.paired_frames, floor.low_frames), (frames, 0));
        assert_eq!(
            floor.soft,
            Some(PrivateSoftPairs {
                frames,
                peer_raised: if i >= 2 { frames } else { 0 },
                peer_strong: if i == 3 { frames } else { 0 },
            })
        );
    }
    for (i, (input, gate)) in sources.iter_mut().zip(gates).enumerate() {
        let count = i as u64 + 1;
        let speech = i >= 2;
        assert!(gate.step(Some(speech)).await);
        input.joined().await;
        input.frames(749, false, prior(0));
        input.report(750, [0; 3], [0; 3], [count, 0, 0]);
        input.frames(1, false, prior(0));
        input.report(1500, [0; 3], [0; 3], [count, 1, u64::from(speech)]);
    }
}

#[tokio::test]
async fn only_granted_rooms_offer_soft_reads_even_with_the_same_listener_and_demand() {
    let [mut allowed, mut omitted] = InputFrames::install([(ROOM, 512), ("cocina", 513)]);
    let grant = allowed.open_for(7, vec![ROOM.into()]);
    let demand = omitted.demand.subscribe();
    let bound = prior(0);
    allowed.frames(32 + 725, false, bound);
    allowed.feed(25, Some(2), bound);
    let gate = allowed.gate().await;
    // Same clock, warm-up, soft level and block boundary. Registration and
    // ordinary stereo capture are live, but this room has no private lease.
    for i in 0..32 + 750 {
        assert!(omitted.probe(bound, &demand).is_none());
        if i >= 32 + 725 {
            assert!(
                omitted
                    .stereo(2)
                    .soft_peer(crate::channel_comparison::Floor::Above)
                    .is_some()
            );
        }
    }
    assert!(
        omitted.source.hub.sources.lock().unwrap()["cocina"]
            .lease
            .is_none()
    );
    assert!(
        omitted
            .source
            .hub
            .coverage("cocina", 0, GENERATION)
            .is_none()
    );
    assert!(omitted.source.peer_job.lock().unwrap().is_none());
    omitted.no_entry();
    assert!(gate.step(Some(true)).await);
    allowed.joined().await;
    allowed.report(750, [0; 3], [0; 3], [1, 0, 0]);
    drop(grant);

    // Grant the previously omitted source, without replacing either mic.
    let _next = omitted.open_for(8, vec!["cocina".into()]);
    assert!(allowed.source.hub.coverage(ROOM, 0, GENERATION).is_none());
    omitted.frames(32 + 725, false, prior(0));
    omitted.feed(25, Some(2), prior(0));
    let gate = omitted.gate().await;
    assert!(gate.step(Some(true)).await);
    omitted.joined().await;
    omitted.frames(750, false, prior(0));
    omitted.report(1500, [0; 3], [0; 3], [1, 1, 1]);
    allowed.no_entry();
}

#[tokio::test]
async fn an_inconclusive_soft_check_is_not_silence_and_releases_the_slot() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    input.feed(25, Some(2), prior(0));
    let gate = input.gate().await;
    assert!(gate.check(Check::Finish(None)).await);
    input.joined().await;
    // Finish before closing the block to rule out a merely deferred credit.
    input.frames(725, false, prior(0));
    input.report(750, [0; 3], [0; 3], [1, 0, 0]);
    input.feed(25, Some(2), prior(0));
    let next = input.gate().await;
    assert!(next.step(Some(false)).await);
    input.joined().await;
    input.frames(725, false, prior(0));
    input.report(1500, [0; 3], [0; 3], [2, 1, 0]);
}

#[tokio::test]
async fn a_busy_soft_worker_neither_queues_nor_spends_other_bands() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    input.feed(25, Some(2), prior(0));
    let gate = input.gate().await;
    input.frames(75, true, prior(0));
    input.feed(25, Some(2), prior(0));
    input.frames(625, false, prior(0));
    input.report(750, [2, 0, 0], [1, 0, 0], [2, 0, 0]);
    assert!(gate.step(Some(true)).await);
    input.joined().await;
    input.frames(750, false, prior(0));
    input.report(1500, [2, 0, 0], [1, 0, 0], [2, 1, 1]);
    input.no_entry();

    // Exercise the reverse direction, including both early windows and
    // the first sustained one. Only a fresh soft interval may follow it.
    input.early_windows().await;
    input.frames(25, true, prior(0));
    let sustained = input.gate().await;
    input.feed(25, Some(2), prior(0));
    assert!(sustained.step(Some(true)).await);
    input.joined().await;
    input.feed(24, Some(2), prior(0));
    input.no_entry();
    input.feed(1, Some(2), prior(0));
    let fresh = input.gate().await;
    assert!(fresh.step(Some(false)).await);
    input.joined().await;
    input.frames(625, false, prior(0));
    input.report(2250, [4, 2, 0], [2, 1, 1], [4, 2, 1]);
    input.no_entry();
}

#[tokio::test]
async fn revocation_during_a_soft_read_blocks_the_result_even_after_reopening() {
    let mut input = InputFrames::new();
    let old = input.open(7);
    input.frames(32 + 725, false, prior(0));
    let bound = prior(0);
    input.feed(25, Some(2), bound);
    let gate = input.gate().await;
    input.report(750, [0; 3], [0; 3], [1, 0, 0]);
    assert!(gate.step(None).await);
    let _replacement = input.source.hub.add(PID).unwrap();
    assert!(!gate.step(None).await);
    assert!(bound.at.elapsed() < Duration::from_millis(500));
    assert!(input.source.hub.coverage(ROOM, 0, GENERATION).is_none());
    drop(old);
    let _new = input.open(8);
    assert!(input.source.hub.coverage(ROOM, 0, GENERATION).is_none());
    input.frames(32 + 725, false, prior(0));
    input.feed(25, Some(2), prior(0));
    input.report(750, [0; 3], [0; 3], [1, 0, 0]);
    assert!(!gate.step(Some(true)).await);
    input.joined().await;
    input.feed(25, Some(2), prior(0));
    let fresh = input.gate().await;
    assert!(fresh.step(Some(false)).await);
    input.joined().await;
    input.frames(725, false, prior(0));
    input.report(1500, [0; 3], [0; 3], [2, 1, 0]);
}

#[tokio::test]
async fn expired_soft_span_is_counted_and_partial_runs_do_not_join() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    let aged = prior(500);
    input.frames(32, false, aged);
    input.feed(25, Some(2), aged);
    input.joined().await;
    // Break a soft streak with a low frame, a frame above 0.004 full
    // scale, then a missing pair. Only the last 25 should be read.
    for interruption in [Some(1), Some(132), None] {
        input.feed(24, Some(2), prior(0));
        input.feed(1, interruption, prior(0));
    }
    input.feed(25, Some(2), prior(0));
    let gate = input.gate().await;
    assert!(gate.step(Some(true)).await);
    input.joined().await;
    input.frames(625, false, prior(0));
    let floor = input.report(750, [0; 3], [0; 3], [2, 1, 1]);
    assert_eq!((floor.paired_frames, floor.low_frames), (124, 1));
    assert_eq!(floor.soft.unwrap().frames, 122);
}

#[tokio::test]
async fn a_contended_empty_reader_slot_skips_only_that_soft_window() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32 + 725, false, prior(0));
    input.feed(24, Some(2), prior(0));
    let source = input.source.clone();
    // Distinguish lock contention from a busy reader. Capture must finish
    // frame 25 while the empty slot is locked. Only a regression that waits
    // for that lock can reach the watchdog, which bounds the failed test.
    std::thread::scope(|scope| {
        let (locked, ready) = sync::channel();
        let (release, done) = sync::channel();
        scope.spawn(move || {
            let slot = source.peer_job.lock().unwrap();
            assert!(slot.is_none());
            locked.send(()).unwrap();
            done.recv_timeout(Duration::from_secs(3)).unwrap();
            drop(slot);
        });
        ready.recv().unwrap();
        input.feed(1, Some(2), prior(0));
        release.send(()).unwrap();
    });
    assert!(input.source.peer_job.lock().unwrap().is_none());
    input.report(750, [0; 3], [0; 3], [1, 0, 0]);
    input.feed(25, Some(2), prior(0));
    let gate = input.gate().await;
    assert!(gate.step(Some(true)).await);
    input.joined().await;
    input.frames(725, false, prior(0));
    input.report(1500, [0; 3], [0; 3], [2, 1, 1]);
}
