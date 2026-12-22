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

fn reader_id(input: &InputFrames) -> Option<tokio::task::Id> {
    input
        .source
        .peer_job
        .lock()
        .unwrap()
        .as_ref()
        .map(tokio::task::JoinHandle::id)
}

fn assert_excluded(input: &mut InputFrames, previous: Option<tokio::task::Id>) {
    // joined() can leave a finished handle installed. Even a new worker
    // that exits before entering the callback would replace that handle.
    input.no_entry();
    assert_eq!(reader_id(input), previous);
    let hub = &input.source.hub;
    let room = &input.source.room;
    assert!(hub.coverage(room, 0, GENERATION).is_none());
    let rooms = hub.sources.lock().unwrap();
    let source = &rooms[room];
    assert!(source.lease.is_none());
    assert!(source.incomplete.latest().is_none());
    assert!(source.ring.snapshot(0).is_none());
}

async fn one_room_only(
    allowed: &mut InputFrames,
    excluded: &mut InputFrames,
    nonce: u8,
    speech: bool,
) {
    use crate::channel_comparison::Floor;

    let previous = reader_id(excluded);
    let _grant = allowed.open_for(nonce, vec![allowed.source.room.clone()]);
    let demand = excluded.demand.subscribe();
    assert_excluded(excluded, previous);
    assert!(
        allowed
            .source
            .hub
            .coverage(&allowed.source.room, 0, GENERATION)
            .is_none()
    );

    let bound = prior(0);
    allowed.frames(32 + 725, false, bound);
    for _ in 0..32 + 725 {
        assert!(excluded.probe(bound, &demand).is_none());
    }
    // Deliver the same eligible streak through both capture rings. Check
    // every probe, including the frame that would trigger an opportunity.
    for _ in 0..25 {
        let bound = prior(0);
        let pair = excluded.stereo(2);
        assert_eq!(pair.soft_peer(pair.floor(false)), Some(Floor::StrongPeer));
        assert!(excluded.probe(bound, &demand).is_none());
        allowed.feed(1, Some(2), bound);
    }
    let gate = allowed.gate().await;
    assert_excluded(excluded, previous);
    assert!(gate.step(Some(speech)).await);
    allowed.joined().await;
    allowed.report(750, [0; 3], [0; 3], [1, 0, 0]);

    let bound = prior(0);
    allowed.frames(750, false, bound);
    for _ in 0..750 {
        assert!(excluded.probe(bound, &demand).is_none());
    }
    allowed.report(1500, [0; 3], [0; 3], [1, 1, u64::from(speech)]);
    assert_excluded(excluded, previous);
}

#[tokio::test]
async fn only_granted_rooms_offer_soft_reads_even_with_the_same_listener_and_demand() {
    let [mut living, mut kitchen] = InputFrames::install([(ROOM, 512), ("cocina", 513)]);
    one_room_only(&mut living, &mut kitchen, 7, true).await;
    one_room_only(&mut kitchen, &mut living, 8, true).await;
    // Same registration and demand, new grant. Neither the old positive
    // assessment nor the excluded streak may enter this room's new totals.
    one_room_only(&mut living, &mut kitchen, 9, false).await;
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
    // scale, then a missing pair. Only the last 25 make a soft read.
    // The second transition closes the preceding 24 soft + one low
    // as a separate mixed read. Neither interval borrows from the other.
    input.feed(24, Some(2), prior(0));
    input.feed(1, Some(1), prior(0));
    input.feed(1, Some(2), prior(0));
    let mixed = input.gate().await;
    assert!(mixed.step(Some(false)).await);
    input.joined().await;
    input.feed(23, Some(2), prior(0));
    input.feed(1, Some(132), prior(0));
    input.feed(24, Some(2), prior(0));
    input.feed(1, None, prior(0));
    input.feed(25, Some(2), prior(0));
    let gate = input.gate().await;
    assert!(gate.step(Some(true)).await);
    input.joined().await;
    input.frames(625, false, prior(0));
    let floor = input.report(750, [0; 3], [0; 3], [2, 1, 1]);
    assert_eq!((floor.paired_frames, floor.low_frames), (124, 1));
    assert_eq!(floor.soft.unwrap().frames, 122);
    assert_eq!(
        floor.mixed_voice,
        Some(PrivatePeerVoice {
            opportunities: 1,
            assessed: 1,
            speech_like: 0,
        })
    );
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

#[tokio::test]
async fn a_fresh_soft_vote_requires_the_meter_at_commit_even_after_a_valid_read() {
    for busy in [false, true] {
        let mut input = InputFrames::new();
        let _grant = input.open(7);
        input.frames(32, false, prior(0));
        let bound = prior(0);
        input.feed(25, Some(2), bound);
        let first = input.gate().await;
        // Hold the real meter only while the first (negative) vote returns.
        // The slot was available and both checks of the permit succeed.
        let (entered, ready) = oneshot::channel();
        let (unlock, release) = sync::channel();
        let mut reader = input.source.hold_test_coverage(entered, release);
        let before = timeout(Duration::from_secs(2), ready)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(before.soft_voice.unwrap().opportunities, 1);
        if !busy {
            unlock.send(()).unwrap();
            (&mut reader).await.unwrap();
        }
        assert!(first.step(Some(false)).await);
        input.joined().await;
        if busy {
            assert!(!reader.is_finished());
            unlock.send(()).unwrap();
            reader.await.unwrap();
        }
        assert!(bound.at.elapsed() < Duration::from_millis(500));
        for i in 1..17 {
            input.feed(25, Some(2), prior(0));
            assert!(input.gate().await.step(Some(i % 2 == 1)).await);
            input.joined().await;
        }
        input.frames(750 - 17 * 25, false, prior(0));
        input.report(750, [0; 3], [0; 3], [17, 17 - u64::from(busy), 8]);
    }
}
