//! HF16 through the encrypted peer ring, real permit and one-slot worker.
use super::*;

const LOW: i16 = 1;
const SOFT: i16 = -131;
const NONE: [u64; 3] = [0; 3];

fn prefix(input: &mut InputFrames, stamp: AmbientStamp) {
    input.feed(10, Some(LOW), stamp);
    input.feed(15, Some(SOFT), stamp);
}

fn mixed(floor: PrivateChannelFloor, [opportunities, assessed, speech_like]: [u64; 3]) {
    assert!(floor.raw_pairs.is_some());
    assert_eq!(
        floor.mixed_voice,
        Some(PrivatePeerVoice {
            opportunities,
            assessed,
            speech_like
        }),
    );
}

// Select the physical channel and the presence of a real encryption ticket
// independently. The ordinary probe and generation still govern the frame.
fn tagged(input: &mut InputFrames, channel: usize, live: i16, marker: i16, sealed: bool) {
    let stamp = prior(0);
    let demand = input.demand.subscribe();
    let probe = input.probe(stamp, &demand).unwrap();
    assert!(probe.active());
    let before = input.tx.stereo_snapshot(sealed.then_some(0));
    let mut stereo = [[marker; 2]; N];
    for pair in &mut stereo {
        pair[channel] = live;
    }
    input
        .tx
        .try_push_compared(
            &[f32::from(live) / 32768.; N],
            stereo.as_flattened(),
            channel,
            before,
        )
        .unwrap();
    assert_eq!(input.rx.try_read(&mut [0.; N]), N);
    let frame = input.rx.take_channels(Some(GENERATION)).unwrap();
    probe.finish_frame(
        Some(stamp),
        0.,
        Some(false),
        PrimaryStep::Idle,
        true,
        Some((frame.floor(live.unsigned_abs() <= 1), frame, &input.source)),
    );
}

#[tokio::test]
async fn both_edges_read_exactly_the_last_25_peers_before_the_witness() {
    for (channel, first, second) in [(0, LOW, SOFT), (1, SOFT, LOW)] {
        let mut input = InputFrames::new();
        // Number all 29 frames. The first three and the final witness must
        // be absent, with every other sample in its original time order.
        Arc::get_mut(&mut input.source).unwrap().hub.peer = Some(Arc::new(|pcm, valid| {
            assert!(valid());
            assert_eq!(pcm.len(), 25 * N * 2);
            for (marker, frame) in (503_i16..528).zip(pcm.as_chunks::<{ 2 * N }>().0) {
                assert!(
                    frame
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|s| *s == marker.to_le_bytes())
                );
            }
            Some(true)
        }));
        let _grant = input.open(7);
        input.frames(32, false, prior(0));
        for i in 0..28 {
            tagged(
                &mut input,
                channel,
                if i < 14 { first } else { second },
                500 + i,
                true,
            );
            assert!(input.source.peer_job.lock().unwrap().is_none());
        }
        tagged(&mut input, channel, first, 528, true);
        let job = input.source.peer_job.lock().unwrap().take().unwrap();
        timeout(Duration::from_secs(2), job).await.unwrap().unwrap();
        input.frames(750 - 29, false, prior(0));
        let floor = input.report(750, NONE, NONE, NONE);
        assert_eq!(floor.paired_frames, 29);
        assert_eq!(floor.low_frames, 14 + u64::from(first == LOW));
        assert_eq!(floor.soft.unwrap().frames, 29 - floor.low_frames);
        mixed(floor, [1, 1, 1]);
    }
}

#[tokio::test]
async fn witness_closes_only_a_real_edge_at_either_side_of_a_block() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    // The last included frame is already 500 ms old, but the witness
    // starting the assessment is fresh. The older ring is still valid.
    let older = prior(500);
    input.frames(32 + 724, false, older);
    prefix(&mut input, older);
    input.no_entry();
    assert!(input.source.hub.coverage(ROOM, 0, GENERATION).is_none());
    input.feed(1, Some(LOW), prior(0)); // measured frame 750
    let gate = input.gate().await;
    mixed(input.report(750, NONE, NONE, NONE), [1, 0, 0]);
    assert!(gate.step(Some(true)).await);
    input.joined().await;
    mixed(input.report(750, NONE, NONE, NONE), [1, 0, 0]);

    input.frames(725, false, prior(0));
    prefix(&mut input, prior(0));
    input.no_entry();
    mixed(input.report(1500, NONE, NONE, NONE), [1, 1, 1]);
    input.feed(1, Some(LOW), prior(0)); // measured frame 1501
    let gate = input.gate().await;
    assert!(gate.check(Check::Finish(None)).await);
    input.joined().await;
    input.frames(749, false, prior(0));
    // An inconclusive read consumed the interval without assessing it.
    mixed(input.report(2250, NONE, NONE, NONE), [2, 1, 1]);
}

#[tokio::test]
async fn busy_mixed_slot_preserves_the_three_existing_schedules_without_reuse() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    input.feed(10, Some(SOFT), prior(0));
    input.feed(15, Some(LOW), prior(0));
    input.feed(1, Some(SOFT), prior(0));
    let busy = input.gate().await;
    // The witness starts the next run. All 24+1 soft and all 75 low
    // pairs must be consumed on schedule despite the occupied reader.
    input.feed(24, Some(SOFT), prior(0));
    input.frames(75, true, prior(0));
    prefix(&mut input, prior(0));
    input.feed(1, Some(LOW), prior(0)); // second mixed, busy
    assert!(busy.step(Some(true)).await);
    input.joined().await;
    input.feed(1, Some(SOFT), prior(0)); // cannot recycle spent pairs
    input.no_entry();
    input.feed(24, Some(SOFT), prior(0));
    let fresh = input.gate().await;
    assert!(fresh.step(Some(false)).await);
    input.joined().await;
    input.frames(750 - 176, false, prior(0));
    let floor = input.report(750, [2, 0, 0], [1, 0, 0], [2, 1, 0]);
    assert_eq!(floor.paired_frames, 176);
    mixed(floor, [2, 1, 1]);
}

#[tokio::test]
async fn a_gap_or_above_soft_frame_does_not_close_or_bridge_a_mixed_span() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    for interruption in [None, Some(132)] {
        prefix(&mut input, prior(0));
        input.feed(1, interruption, prior(0));
        input.feed(1, Some(LOW), prior(0));
        input.frames(1, false, prior(0));
    }
    prefix(&mut input, prior(0));
    input.number += 1; // loss of continuity requires a new warm-up
    input.frames(32, false, prior(0));
    input.feed(1, Some(LOW), prior(0));
    input.no_entry();
    input.frames(750 - 2 * 28 - 26, false, prior(0));
    let floor = input.report(750, NONE, NONE, NONE);
    assert_eq!(floor.paired_frames, 26 + 27 + 26);
    mixed(floor, NONE);
}

#[tokio::test]
async fn a_500ms_old_witness_or_missing_ciphertext_costs_an_opportunity_only() {
    for missing in [None, Some(7), Some(25)] {
        let mut input = InputFrames::new();
        let _grant = input.open(7);
        if let Some(hole) = missing {
            input.frames(32, false, prior(0));
            for i in 0..26 {
                let live = if (10..25).contains(&i) { SOFT } else { LOW };
                tagged(&mut input, 0, live, 512, i != hole);
            }
        } else {
            let aged = prior(500);
            input.frames(32, false, aged);
            prefix(&mut input, aged);
            input.feed(1, Some(LOW), aged);
        }
        // The check can expire before the worker starts or in the worker.
        if input.source.peer_job.lock().unwrap().is_some() {
            input.joined().await;
        }
        input.no_entry();
        input.frames(750 - 26, false, prior(0));
        mixed(input.report(750, NONE, NONE, NONE), [1, 0, 0]);
        prefix(&mut input, prior(0));
        input.feed(1, Some(LOW), prior(0));
        let gate = input.gate().await;
        assert!(gate.step(Some(true)).await);
        input.joined().await;
        input.frames(750 - 26, false, prior(0));
        mixed(input.report(1500, NONE, NONE, NONE), [2, 1, 1]);
    }
}

#[tokio::test]
async fn a_channel_change_at_the_witness_invalidates_only_mixed_support() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    prefix(&mut input, prior(0));
    tagged(&mut input, 1, LOW, 512, true);
    input.no_entry();
    input.frames(750 - 26, false, prior(0));
    let floor = input.report(750, NONE, NONE, NONE);
    assert!(floor.raw_pairs.is_some());
    assert_eq!(floor.paired_frames, 26);
    assert!(floor.mixed_voice.is_none());
}

#[tokio::test]
async fn absent_peer_support_is_not_a_measured_zero_on_a_real_edge() {
    let mut input = InputFrames::new();
    Arc::get_mut(&mut input.source).unwrap().hub.peer = None;
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    prefix(&mut input, prior(0));
    input.feed(1, Some(LOW), prior(0));
    input.frames(750 - 26, false, prior(0));
    assert!(input.source.peer_job.lock().unwrap().is_none());
    let snapshot = input.source.hub.coverage(ROOM, 0, GENERATION).unwrap();
    let floor = snapshot.channel_floor.unwrap();
    assert_eq!((snapshot.measured_frames, floor.paired_frames), (750, 26));
    assert!(floor.mixed_voice.is_none());
    assert!(floor.soft_voice.is_none());
    assert!(floor.raw_pairs.is_none());
}

#[tokio::test]
async fn an_excluded_room_with_identical_edges_has_no_lease_probe_or_read() {
    let [mut allowed, mut other] = InputFrames::install([(ROOM, 512), ("cocina", 513)]);
    let _grant = allowed.open_for(7, vec![ROOM.into()]);
    let demand = other.demand.subscribe();
    let start = prior(0);
    allowed.frames(32, false, start);
    for _ in 0..32 {
        assert!(other.probe(start, &demand).is_none());
    }
    for i in 0..26 {
        let live = if (10..25).contains(&i) { SOFT } else { LOW };
        let frame = other.stereo(live);
        let level = frame.floor(live == LOW);
        assert_eq!(frame.soft_peer(level).is_some(), live == SOFT);
        assert!(other.probe(prior(0), &demand).is_none());
        allowed.feed(1, Some(live), prior(0));
    }
    assert!(allowed.gate().await.step(Some(true)).await);
    allowed.joined().await;
    allowed.frames(750 - 26, false, prior(0));
    mixed(allowed.report(750, NONE, NONE, NONE), [1, 1, 1]);
    other.no_entry();
    assert!(other.source.peer_job.lock().unwrap().is_none());
    let hub = &other.source.hub;
    assert!(hub.coverage("cocina", 0, GENERATION).is_none());
    let rooms = hub.sources.lock().unwrap();
    assert!(rooms["cocina"].lease.is_none());
    assert!(rooms["cocina"].ring.snapshot(0).is_none());
}

#[tokio::test]
async fn revocation_discards_both_inflight_results_and_untriggered_prefixes() {
    let mut input = InputFrames::new();
    let old = input.open(7);
    input.frames(32, false, prior(0));
    prefix(&mut input, prior(0));
    input.feed(1, Some(LOW), prior(0));
    let gate = input.gate().await;
    input.frames(1, false, prior(0));
    prefix(&mut input, prior(0));
    assert!(gate.step(None).await);
    drop(old);
    assert!(!gate.step(None).await);
    assert!(input.source.hub.coverage(ROOM, 0, GENERATION).is_none());
    let _new = input.open(8);
    input.frames(32, false, prior(0));
    input.feed(1, Some(LOW), prior(0));
    // Observe a new opportunity while the revoked worker still owns the
    // slot. Its positive result must never be credited to the new grant.
    input.frames(723, false, prior(0));
    prefix(&mut input, prior(0));
    input.feed(1, Some(LOW), prior(0));
    mixed(input.report(750, NONE, NONE, NONE), [1, 0, 0]);
    assert!(!gate.step(Some(true)).await);
    input.joined().await;
    input.frames(1, false, prior(0));
    prefix(&mut input, prior(0));
    input.feed(1, Some(LOW), prior(0));
    let fresh = input.gate().await;
    assert!(fresh.step(Some(false)).await);
    input.joined().await;
    input.frames(750 - 27, false, prior(0));
    mixed(input.report(1500, NONE, NONE, NONE), [2, 1, 0]);
}
