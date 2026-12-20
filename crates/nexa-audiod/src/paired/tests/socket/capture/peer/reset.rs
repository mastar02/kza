//! HF20. Real ring, grant, sealing, worker and observation boundary. The signals,
//! grant and VAD results are synthetic. Late callbacks must not earn credit.
use super::*;
use crate::runtime::reset::ResetFixture;
use nexa_proto::v1::{PrivateResetCell, PrivateVoiceMatch};

mod directory;
mod expiry;
mod hf118;
mod startup;

const LOW: i16 = 1;
const SOFT: i16 = -131;
const NONE: [u64; 3] = [0; 3];
type Row = ([u64; 2], [u64; 4]);
const EMPTY: Row = ([0; 2], [0; 4]);

// The alternate channel is constant +512. The live channel has an ordered
// S16 pattern within each band, including a distinct final frame.
fn signal(first: i16) -> [i16; 25] {
    std::array::from_fn(|i| match first {
        LOW => {
            if matches!(i, 4 | 17 | 24) {
                -1
            } else {
                1
            }
        }
        SOFT => SOFT + i as i16,
        _ => panic!("unexpected live marker"),
    })
}

fn check_active(pcm: &[u8]) {
    let marker = i16::from_le_bytes(*pcm.first_chunk().unwrap());
    for (frame, expected) in pcm.as_chunks::<{ 2 * N }>().0.iter().zip(signal(marker)) {
        assert!(
            frame
                .as_chunks::<2>()
                .0
                .iter()
                .all(|x| *x == expected.to_le_bytes())
        );
    }
}

fn source() -> InputFrames {
    let [input] = InputFrames::install_signals([(ROOM, 512)], Some(check_active));
    input
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum History {
    Complete,
    Short,
    Gap,
    BeforeGrant,
    BadSample,
    Echo,
}

fn observe(
    input: &mut InputFrames,
    history: &mut ResetFixture,
    samples: &[i16],
    peaks: usize,
    bound: AmbientStamp,
    case: History,
) {
    let demand = input.demand.subscribe();
    for (i, &live) in samples.iter().enumerate() {
        let probe = input.probe(bound, &demand).unwrap();
        assert!(probe.active());
        let mut position = Position {
            number: input.number,
            span: 1,
            bound,
        };
        let (pair, mut pcm) = input.stereo_samples(live);
        let vad = if i < peaks { 0.5 } else { 0. };
        let echo = i == 12 && case == History::Echo;
        // Vary a single property of the pre-roll. Except for echo, HF18
        // still has complete continuous marks and authentic peer frames.
        if i == 12 {
            match case {
                History::Gap => position.number -= 1,
                History::BeforeGrant => position.bound.source_bound_ms = 0,
                History::BadSample => pcm[N - 1] = pcm[N - 1].next_up(),
                _ => (),
            }
        }
        let window = if i == 0 && case == History::Short {
            None
        } else {
            history.push(position, pair.classify(vad, echo), &pcm)
        };
        probe.finish_observation(
            Some(bound),
            0.,
            Some(false),
            PrimaryStep::Idle,
            true,
            Some((
                pair.floor(live.unsigned_abs() <= 1),
                pair.with_private_activity(vad, echo),
                &input.source,
                window,
            )),
        );
    }
}

fn window(input: &mut InputFrames, history: &mut ResetFixture, live: i16, peaks: usize) {
    observe(
        input,
        history,
        &signal(live),
        peaks,
        prior(0),
        History::Complete,
    );
}

// Deliberately assign different continuous rows to the three homogeneous
// bands. Check all nine cells, including the six explicit measured zeros.
fn rows(floor: PrivateChannelFloor, expected: [Row; 3]) {
    let live = floor.voice_pairs.unwrap();
    let reset = floor.reset_pairs.unwrap();
    let pairs = [
        (live.early, reset.early),
        (live.sustained, reset.sustained),
        (live.soft, reset.soft),
    ];
    for (i, (prior, row)) in pairs.into_iter().enumerate() {
        let ([n, p], [known, peer_known, active, both]) = expected[i];
        assert_eq!(
            prior,
            Some(PrivateVoiceMatch {
                known: n,
                peer_known: p,
                quiet: if i == 0 { n } else { 0 },
                peer_quiet: if i == 0 { p } else { 0 },
                sustained: if i == 2 { n } else { 0 },
                both: if i == 2 { p } else { 0 },
            })
        );
        let mut cells = [Some(PrivateResetCell::default()); 3];
        cells[i] = Some(PrivateResetCell {
            known,
            peer_known,
            active,
            both,
        });
        let row = row.unwrap();
        assert_eq!([row.quiet, row.brief, row.sustained], cells);
    }
}

#[tokio::test]
async fn all_six_partitions_are_disjoint_in_each_homogeneous_band() {
    for (peer, active, cell) in [
        (true, Some(true), [1, 1, 1, 1]),
        (false, Some(true), [1, 0, 1, 0]),
        (true, Some(false), [1, 1, 0, 0]),
        (false, Some(false), [1, 0, 0, 0]),
        (true, None, [0; 4]),
        (false, None, [0; 4]),
    ] {
        let mut input = source();
        let _grant = input.open(7);
        let mut history = ResetFixture::default();
        input.frames(32, false, prior(0));
        for (level, peaks) in [(LOW, 0), (LOW, 0), (LOW, 1), (SOFT, 3)] {
            window(&mut input, &mut history, level, peaks);
            assert!(input.gate().await.step(Some(peer)).await);
            assert!(
                input
                    .gate_for(level)
                    .await
                    .check(Check::Finish(active))
                    .await
            );
            input.joined().await;
        }
        input.frames(650, false, prior(0));
        let p = u64::from(peer);
        let floor = input.report(750, [2, 2, p * 2], [1, 1, p], [1, 1, p]);
        assert_eq!(floor.mixed_voice, Some(PrivatePeerVoice::default()));
        assert_eq!(floor.paired_frames, 100);
        rows(
            floor,
            [
                ([2, p * 2], cell.map(|v| v * 2)),
                ([1, p], cell),
                ([1, p], cell),
            ],
        );
    }
}

#[tokio::test]
async fn missing_or_inexact_history_never_turns_a_peer_vote_into_a_reset() {
    let mut input = source();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    for case in [
        History::Short,
        History::Gap,
        History::BeforeGrant,
        History::BadSample,
        History::Echo,
        History::Complete,
    ] {
        observe(
            &mut input,
            &mut ResetFixture::default(),
            &signal(SOFT),
            3,
            prior(0),
            case,
        );
        // Complement the missing active results with a missing peer result.
        let vote = (case != History::Complete).then_some(true);
        assert!(input.gate().await.check(Check::Finish(vote)).await);
        input.joined().await;
    }
    input.frames(600, false, prior(0));
    // Echo also removes the continuous mark. No second check in any case.
    let floor = input.report(750, NONE, NONE, [6, 5, 5]);
    rows(floor, [EMPTY, EMPTY, ([4, 4], [0; 4])]);
}

#[tokio::test]
async fn mixed_uses_only_the_peer_and_its_witness_can_begin_a_complete_reset() {
    let mut input = source();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    let mut history = ResetFixture::default();
    let mut mixed = [SOFT; 25];
    mixed[..10].fill(LOW);
    observe(
        &mut input,
        &mut history,
        &mixed,
        3,
        prior(0),
        History::Complete,
    );
    input.no_entry();
    let next = signal(LOW);
    observe(
        &mut input,
        &mut history,
        &next[..1],
        0,
        prior(0),
        History::Complete,
    );
    assert!(input.gate().await.step(Some(true)).await);
    input.joined().await;
    observe(
        &mut input,
        &mut history,
        &next[1..],
        0,
        prior(0),
        History::Complete,
    );
    assert!(input.gate().await.step(Some(false)).await);
    assert!(input.gate_for(LOW).await.step(Some(true)).await);
    input.joined().await;
    input.frames(700, false, prior(0));
    let floor = input.report(750, [1, 1, 0], NONE, NONE);
    assert_eq!(
        floor.mixed_voice,
        Some(PrivatePeerVoice {
            opportunities: 1,
            assessed: 1,
            speech_like: 1
        })
    );
    assert_eq!(
        floor.voice_pairs.unwrap().mixed,
        Some(PrivateVoiceMatch {
            known: 1,
            sustained: 1,
            peer_known: 1,
            both: 1,
            ..Default::default()
        })
    );
    rows(floor, [([1, 0], [1, 0, 1, 0]), EMPTY, EMPTY]);
}

#[tokio::test]
async fn a_busy_second_call_keeps_peer_credit_and_cannot_rewrite_the_closed_block() {
    let mut input = source();
    let _grant = input.open(7);
    input.frames(32 + 700, false, prior(0));
    let mut history = ResetFixture::default();
    window(&mut input, &mut history, LOW, 0);
    assert!(input.gate().await.step(Some(true)).await);
    let second = input.gate_for(LOW).await;
    window(&mut input, &mut history, SOFT, 3);
    let closed = input.report(750, [1, 1, 1], NONE, [1, 0, 0]);
    rows(closed, [([1, 1], [0; 4]), EMPTY, EMPTY]);
    assert!(second.step(Some(true)).await);
    input.joined().await;
    assert_eq!(input.report(750, [1, 1, 1], NONE, [1, 0, 0]), closed);
    input.frames(750, false, prior(0));
    rows(
        input.report(1500, [1, 1, 1], NONE, [1, 0, 0]),
        [([1, 1], [1, 1, 1, 1]), EMPTY, EMPTY],
    );
}

// Stop *inside* the selected inference. Before the second call the
// independent HF18 result must already have been committed.
async fn hold(input: &mut InputFrames, bound: AmbientStamp, second: bool) -> Gate {
    input.frames(32, false, bound);
    observe(
        input,
        &mut ResetFixture::default(),
        &signal(LOW),
        0,
        bound,
        History::Complete,
    );
    let peer = input.gate().await;
    let gate = if second {
        assert!(peer.step(Some(true)).await);
        input.gate_for(LOW).await
    } else {
        peer
    };
    assert!(gate.step(None).await);
    gate
}

#[tokio::test]
async fn the_original_source_deadline_applies_before_and_during_the_second_read() {
    for second in [false, true] {
        let mut input = source();
        let _grant = input.open(7);
        let bound = prior(200);
        let gate = hold(&mut input, bound, second).await;
        let entered = Instant::now();
        let deadline = bound.at + Duration::from_millis(500);
        // Use only the actual expiry boundary. A fresh 500 ms allowance
        // measured from entering the callback would still accept the result.
        while Instant::now() < deadline {
            tokio::time::sleep_until(deadline.into()).await;
        }
        assert!(!gate.step(Some(true)).await);
        assert!(entered.elapsed() < Duration::from_millis(500));
        input.joined().await;
        input.frames(725, false, prior(0));
        let n = u64::from(second);
        rows(
            input.report(750, [1, n, n], NONE, NONE),
            [([n, n], [0; 4]), EMPTY, EMPTY],
        );
    }
}

#[tokio::test]
async fn a_new_ring_incarnation_during_the_reset_keeps_only_the_first_credit() {
    let mut input = source();
    let _grant = input.open(7);
    let bound = prior(0);
    let gate = hold(&mut input, bound, true).await;
    input.tx.mark_discontinuity();
    assert!(!gate.step(Some(true)).await);
    assert!(bound.at.elapsed() < Duration::from_millis(500));
    input.joined().await;
    input.frames(725, false, prior(0));
    rows(
        input.report(750, [1, 1, 1], NONE, NONE),
        [([1, 1], [0; 4]), EMPTY, EMPTY],
    );
}

#[tokio::test]
async fn revoked_work_before_or_during_a_reset_cannot_spend_the_next_grant() {
    for second in [false, true] {
        let mut input = source();
        let old = input.open(7);
        let bound = prior(0);
        let gate = hold(&mut input, bound, second).await;
        // Isolate revocation from a ring change or the ordinary expiry.
        let _replacement = input.source.hub.add(PID).unwrap();
        assert!(!gate.step(None).await);
        assert!(bound.at.elapsed() < Duration::from_millis(500));
        drop(old);
        let _next = input.open(8);
        input.frames(32, false, prior(0));
        window(&mut input, &mut ResetFixture::default(), LOW, 0);
        assert!(!gate.step(Some(true)).await);
        input.joined().await;
        input.frames(725, false, prior(0));
        rows(input.report(750, [1, 0, 0], NONE, NONE), [EMPTY; 3]);
        // A genuine pair in the new grant still works after the stale call exits.
        window(&mut input, &mut ResetFixture::default(), LOW, 0);
        assert!(input.gate().await.step(Some(true)).await);
        assert!(input.gate_for(LOW).await.step(Some(false)).await);
        input.joined().await;
        input.frames(725, false, prior(0));
        rows(
            input.report(1500, [2, 1, 1], NONE, NONE),
            [([1, 1], [1, 1, 0, 0]), EMPTY, EMPTY],
        );
    }
}

#[tokio::test]
async fn a_completed_reset_awaiting_collection_cannot_cross_a_grant_change() {
    let mut input = source();
    let old = input.open(7);
    let second = hold(&mut input, prior(0), true).await;
    assert!(second.step(Some(true)).await);
    input.joined().await;
    // No subsequent capture in this grant. Even a fully successful result
    // must not follow the room and generation into a new coverage meter.
    drop(old);
    let _next = input.open(8);
    let second = hold(&mut input, prior(0), true).await;
    assert!(second.check(Check::Finish(None)).await);
    input.joined().await;
    input.frames(725, false, prior(0));
    rows(
        input.report(750, [1, 1, 1], NONE, NONE),
        [([1, 1], [0; 4]), EMPTY, EMPTY],
    );
}

#[tokio::test]
async fn a_busy_meter_cannot_erase_a_completed_live_reset() {
    let mut input = source();
    let _grant = input.open(7);
    let bound = prior(0);
    let second = hold(&mut input, bound, true).await;
    let (entered, ready) = oneshot::channel();
    let (unlock, release) = sync::channel();
    let reader = input.source.hold_test_coverage(entered, release);
    let before = timeout(Duration::from_secs(2), ready)
        .await
        .unwrap()
        .unwrap();
    rows(before, [([1, 1], [0; 4]), EMPTY, EMPTY]);

    // The peer vote is already final. Deliver the live vote and join the
    // worker entirely inside the collision, while the grant is still fresh.
    assert!(second.step(Some(true)).await);
    input.joined().await;
    assert!(!reader.is_finished());
    assert!(bound.at.elapsed() < Duration::from_millis(500));
    unlock.send(()).unwrap();
    reader.await.unwrap();

    // No further paired frame or model opportunity. Ordinary observations
    // must collect the result exactly once and leave all HF18 counts intact.
    input.frames(725, false, prior(0));
    let closed = input.report(750, [1, 1, 1], NONE, NONE);
    assert_eq!(
        PrivateChannelFloor {
            reset_pairs: before.reset_pairs,
            ..closed
        },
        before
    );
    rows(closed, [([1, 1], [1, 1, 1, 1]), EMPTY, EMPTY]);
    input.frames(750, false, prior(0));
    assert_eq!(input.report(1500, [1, 1, 1], NONE, NONE), closed);
}
