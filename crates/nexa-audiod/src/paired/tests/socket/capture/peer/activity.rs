//! HF18. Exercise the HF16 windows and encrypted worker with synthetic live
//! VAD marks. The peer verdict comes independently from the gated callback.
use super::*;
use nexa_proto::v1::{PrivateVoiceMatch, PrivateVoicePairs};

type Mark = Option<(f32, bool)>;
const QUIET: Mark = Some((0.5_f32.next_down(), false));
const PEAK: Mark = Some((0.50, false));
const LOW: i16 = 1;
const SOFT: i16 = -131;
const NONE: [u64; 6] = [0; 6];

fn marked(input: &mut InputFrames, live: i16, stamp: AmbientStamp, marks: &[Mark]) {
    let demand = input.demand.subscribe();
    for &mark in marks {
        let probe = input.probe(stamp, &demand).unwrap();
        assert!(probe.active());
        let mut pair = input.stereo(live);
        if let Some((peak, echo)) = mark {
            pair = pair.with_private_activity(peak, echo);
        }
        probe.finish_frame(
            Some(stamp),
            0.,
            Some(false),
            PrimaryStep::Idle,
            true,
            Some((pair.floor(live.unsigned_abs() <= 1), pair, &input.source)),
        );
    }
}

fn window(input: &mut InputFrames, live: i16, peaks: &[usize]) {
    let mut marks = [QUIET; 25];
    for &i in peaks {
        marks[i] = PEAK;
    }
    marked(input, live, prior(0), &marks);
}

async fn finish(input: &mut InputFrames, peer: Option<bool>) {
    let gate = input.gate().await;
    assert!(gate.check(Check::Finish(peer)).await);
    input.joined().await;
}

// In band order early, sustained, soft, mixed. First check the original
// opportunities, assessments and peer votes, including any unknown live
// windows. A measured zero in HF18 must not be represented by absence.
fn report(
    input: &InputFrames,
    frames: u64,
    [early, sustained, soft, mixed]: [[u64; 3]; 4],
    expected: [[u64; 6]; 4],
) {
    let floor = input.report(frames, early, sustained, soft);
    let [opportunities, assessed, speech_like] = mixed;
    assert_eq!(
        floor.mixed_voice,
        Some(PrivatePeerVoice {
            opportunities,
            assessed,
            speech_like
        })
    );
    let [early, sustained, soft, mixed] =
        expected.map(|[known, quiet, sustained, peer_known, peer_quiet, both]| {
            Some(PrivateVoiceMatch {
                known,
                quiet,
                sustained,
                peer_known,
                peer_quiet,
                both,
            })
        });
    assert_eq!(
        floor.voice_pairs,
        Some(PrivateVoicePairs {
            early,
            sustained,
            soft,
            mixed
        })
    );
}

#[tokio::test]
async fn low_windows_pair_the_correct_live_run_with_each_peer_vote() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    // Peaks exactly on the threshold count, even at either window edge.
    for (peaks, peer) in [
        (&[][..], true),
        (&[0, 1], false),
        (&[0, 1, 2], false),
        (&[22, 23, 24], true),
    ] {
        window(&mut input, LOW, peaks);
        finish(&mut input, Some(peer)).await;
    }
    input.frames(650, false, prior(0));
    report(
        &input,
        750,
        [[2, 2, 1], [2, 2, 1], [0; 3], [0; 3]],
        [[2, 1, 0, 1, 1, 0], [2, 0, 2, 1, 0, 1], NONE, NONE],
    );
}

#[tokio::test]
async fn short_or_scattered_soft_peaks_are_neither_quiet_nor_sustained() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    // Two peaks at the end and one at the start may not join across
    // assessments. Three separated peaks in one window are not a run.
    for (peaks, peer) in [
        (&[23, 24][..], true),
        (&[0], true),
        (&[0, 12, 24], false),
        (&[], false),
        (&[10, 11, 12], true),
    ] {
        window(&mut input, SOFT, peaks);
        finish(&mut input, Some(peer)).await;
    }
    input.frames(625, false, prior(0));
    report(
        &input,
        750,
        [[0; 3], [0; 3], [5, 5, 3], [0; 3]],
        [NONE, NONE, [5, 1, 1, 3, 0, 1], NONE],
    );
}

#[tokio::test]
async fn one_missing_echo_or_invalid_peak_preserves_the_peer_vote_only() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    for (index, invalid) in [
        (0, None),
        (24, Some((0.0, true))),
        (8, Some((-0.001, false))),
        (9, Some((1.001, false))),
        (10, Some((f32::NAN, false))),
        (11, Some((f32::NEG_INFINITY, false))),
        (12, Some((f32::INFINITY, false))),
    ] {
        let mut marks = [Some((0.0, false)); 25];
        // A full run early in the window cannot excuse echo in the last frame.
        if index == 24 {
            marks[..3].fill(PEAK);
        }
        marks[index] = invalid;
        marked(&mut input, SOFT, prior(0), &marks);
        finish(&mut input, Some(true)).await;
    }
    // Invalid marks cannot poison a new window. Both endpoints are valid.
    let mut valid = [Some((0.0, false)); 25];
    valid[22..].fill(Some((1.0, false)));
    marked(&mut input, SOFT, prior(0), &valid);
    finish(&mut input, Some(false)).await;
    input.frames(550, false, prior(0));
    report(
        &input,
        750,
        [[0; 3], [0; 3], [8, 8, 7], [0; 3]],
        [NONE, NONE, [1, 0, 1, 0, 0, 0], NONE],
    );
}

#[tokio::test]
async fn mixed_uses_the_previous_25_marks_and_leaves_the_witness_for_the_next_run() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    // Discard the first two marks, then start the retained suffix with
    // exactly three peaks. The unknown witness belongs only to early.
    let mut low = [QUIET; 12];
    low[0] = None;
    low[1] = None;
    low[2..5].fill(PEAK);
    marked(&mut input, LOW, prior(0), &low);
    marked(&mut input, SOFT, prior(0), &[QUIET; 15]);
    input.no_entry();
    marked(&mut input, LOW, prior(0), &[None]);
    finish(&mut input, Some(true)).await;
    marked(&mut input, LOW, prior(0), &[QUIET; 24]);
    finish(&mut input, Some(true)).await;
    input.frames(750 - 52, false, prior(0));
    report(
        &input,
        750,
        [[1, 1, 1], [0; 3], [0; 3], [1, 1, 1]],
        [NONE, NONE, NONE, [1, 0, 1, 1, 0, 1]],
    );
}

#[tokio::test]
async fn a_soft_witness_cannot_complete_a_short_run_in_the_mixed_window() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32, false, prior(0));
    marked(&mut input, SOFT, prior(0), &[QUIET; 10]);
    marked(&mut input, LOW, prior(0), &[QUIET; 13]);
    marked(&mut input, LOW, prior(0), &[PEAK; 2]);
    input.no_entry();
    marked(&mut input, SOFT, prior(0), &[PEAK]);
    finish(&mut input, Some(true)).await;
    marked(&mut input, SOFT, prior(0), &[PEAK; 2]);
    marked(&mut input, SOFT, prior(0), &[QUIET; 22]);
    finish(&mut input, Some(true)).await;
    input.frames(700, false, prior(0));
    report(
        &input,
        750,
        [[0; 3], [0; 3], [1, 1, 1], [1, 1, 1]],
        [NONE, NONE, [1, 0, 1, 1, 0, 1], [1, 0, 0, 1, 0, 0]],
    );
}

#[tokio::test]
async fn stale_or_inconclusive_peer_work_is_not_a_quiet_assessment() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    let aged = prior(500);
    input.frames(32, false, aged);
    marked(&mut input, LOW, aged, &[QUIET; 25]);
    input.joined().await;
    window(&mut input, LOW, &[3, 4, 5]);
    finish(&mut input, None).await;
    window(&mut input, LOW, &[]);
    finish(&mut input, Some(false)).await;
    input.frames(675, false, prior(0));
    report(
        &input,
        750,
        [[2, 0, 0], [1, 1, 0], [0; 3], [0; 3]],
        [NONE, [1, 1, 0, 0, 0, 0], NONE, NONE],
    );
}

#[tokio::test]
async fn a_deferred_vote_keeps_the_original_band_and_marks_across_block_closure() {
    let mut input = InputFrames::new();
    let _grant = input.open(7);
    input.frames(32 + 700, false, prior(0));
    window(&mut input, LOW, &[2, 3, 4]);
    let busy = input.gate().await;
    window(&mut input, SOFT, &[]);
    let pending = [[1, 0, 0], [0; 3], [1, 0, 0], [0; 3]];
    report(&input, 750, pending, [NONE; 4]);
    assert!(busy.step(Some(true)).await);
    input.joined().await;
    report(&input, 750, pending, [NONE; 4]);
    input.frames(750, false, prior(0));
    report(
        &input,
        1500,
        [[1, 1, 1], [0; 3], [1, 0, 0], [0; 3]],
        [[1, 0, 1, 1, 0, 1], NONE, NONE, NONE],
    );
}
