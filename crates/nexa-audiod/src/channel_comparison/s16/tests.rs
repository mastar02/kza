//! Synthetic stereo through the same comparison queue and live watchdog.
use super::{Channel, Floor, Frame, S16Floor, S16Pair};
use crate::dsp::FRAME_SAMPLES as N;
use crate::ring::{capture_ring, capture_ring_with_frames};
use crate::signal_watchdog::SignalWatchdog;

const GRANT: Option<u64> = Some(7);
type Stereo = [[i16; 2]; N];

fn observed(pairs: &Stereo, live: usize, stride: usize) -> (Frame, Floor, S16Pair) {
    let (mut tx, mut rx) = capture_ring();
    rx.compare_during(GRANT);
    let mono = pairs.map(|p| f32::from(p[live]) / 32768.);
    for (pcm, stereo) in mono.chunks(stride).zip(pairs.chunks(stride)) {
        assert!(
            tx.try_push_stereo(pcm, stereo.as_flattened(), live, GRANT)
                .is_ok()
        );
    }
    let mut played = [0.; N];
    assert_eq!(rx.try_read(&mut played), N);
    assert_eq!(played, mono);
    let Some(frame) = rx.take_channels(GRANT) else {
        panic!("missing comparison")
    };
    let mut watchdog = SignalWatchdog::default();
    assert!(
        watchdog
            .capture(&played, false, &mut Default::default(), false)
            .is_none()
    );
    let level = frame.floor(watchdog.at_floor());
    let Some(pair) = frame.s16(level) else {
        panic!("missing HF12")
    };
    assert!(!pair.mismatch);
    (frame, level, pair)
}

fn counts(c: Channel) -> (S16Floor, u8, u8, u8) {
    (c.floor, c.varying, c.raised, c.strong)
}

#[test]
fn hf12_signed_unit_edges_include_both_ends_of_the_frame_and_both_orientations() {
    for i in [0, 319, 320, 959, N - 1] {
        for (x, floor) in [
            (0, S16Floor::Zero),
            (1, S16Floor::Unit),
            (-1, S16Floor::Unit),
            (2, S16Floor::Above),
            (-2, S16Floor::Above),
            (35, S16Floor::Above),
        ] {
            let mut pairs = [[0; 2]; N];
            pairs[i][0] = x;
            let (frame, _, pair) = observed(&pairs, 0, 319);
            assert_eq!(counts(pair.live), (floor, u8::from(x != 0), 0, 0));
            assert_eq!(counts(pair.peer), (S16Floor::Zero, 0, 0, 0));
            // A counter must see an inconsistent post-ring bit, not force agreement.
            let swapped = frame.floor(floor == S16Floor::Above);
            assert!(frame.s16(swapped).is_some_and(|p| p.mismatch));
            let (_, level, other) = observed(&pairs, 1, 321);
            assert!(other.live == pair.peer && other.peer == pair.live);
            // Even the isolated 35 LSB outlier averages below 1 LSB RMS.
            assert_eq!(level, Floor::QuietPeer);
        }
    }
}

#[test]
fn hf12_dc_removal_is_per_block_and_does_not_change_hf4_or_archive_totals() {
    let dc = [i16::MIN, i16::MAX, -400, 400];
    let pairs: Stereo = std::array::from_fn(|i| [0, dc[i / 320]]);
    for stride in [1, 127, 320, 641, N] {
        let (frame, level, pair) = observed(&pairs, 0, stride);
        assert_eq!(level, Floor::StrongPeer);
        assert_eq!(counts(pair.peer), (S16Floor::Above, 0, 0, 0));
        let Some(stamp) = frame.classify(0.6, false) else {
            panic!("missing stamp")
        };
        assert!(stamp.s16(level).is_none());
        let Some(report) = super::super::Totals::default()
            .append(stamp, N)
            .and_then(|t| t.report(N))
        else {
            panic!("missing totals")
        };
        let power: u64 = dc
            .map(|x| u64::from(x.unsigned_abs()).pow(2) * 320)
            .iter()
            .sum();
        assert_eq!(report.energy, [0, power]);
        assert_eq!(report.voice_energy, report.energy);
        assert_eq!(report.clipped_samples, [0, 640]);
        assert_eq!(report.zero_frames, [1, 0]);
    }
}

#[test]
fn hf12_ac_thresholds_survive_opposite_bias_and_extreme_swings() {
    // Both readings have exactly the same AC amplitude, near opposite rails.
    for (v, raised, strong) in [
        (1, 0, 0),
        (131, 0, 0),
        (132, 4, 0),
        (393, 4, 0),
        (394, 4, 4),
    ] {
        let pairs: Stereo = std::array::from_fn(|i| {
            let d = if i.is_multiple_of(2) { 2 * v } else { 0 };
            [i16::MIN + d, i16::MAX - d]
        });
        let (_, _, pair) = observed(&pairs, 0, 117);
        assert_eq!(counts(pair.live), (S16Floor::Above, 4, raised, strong));
        assert!(pair.live == pair.peer);
    }
    let mixed: Stereo = std::array::from_fn(|i| {
        let s = if i.is_multiple_of(2) { -1 } else { 1 };
        let rail = if s == -1 { i16::MIN } else { i16::MAX };
        [s * [0, 1, 132, 394][i / 320], rail]
    });
    let (_, _, pair) = observed(&mixed, 1, 641);
    assert_eq!(counts(pair.live), (S16Floor::Above, 4, 4, 4));
    assert_eq!(counts(pair.peer), (S16Floor::Above, 3, 2, 1));
}

#[test]
fn hf12_crossing_a_frame_in_one_read_keeps_the_two_intervals_separate() {
    let (mut tx, mut rx) = capture_ring_with_frames(2);
    rx.compare_during(GRANT);
    let mono = [0.; 2 * N];
    let pairs: [[i16; 2]; 2 * N] = std::array::from_fn(|i| {
        [
            0,
            if i < N {
                1
            } else if i.is_multiple_of(2) {
                400
            } else {
                -400
            },
        ]
    });
    for (pcm, stereo) in mono.chunks(777).zip(pairs.chunks(777)) {
        assert!(
            tx.try_push_stereo(pcm, stereo.as_flattened(), 0, GRANT)
                .is_ok()
        );
    }
    for expected in [(S16Floor::Unit, 0, 0, 0), (S16Floor::Above, 4, 4, 4)] {
        assert_eq!(rx.try_read(&mut [0.; N]), N);
        let Some(frame) = rx.take_channels(GRANT) else {
            panic!("missing frame")
        };
        assert!(
            frame
                .s16(frame.floor(true))
                .is_some_and(|p| counts(p.peer) == expected)
        );
    }
}

#[test]
fn hf12_drop_incomplete_misaligned_changed_or_revoked_without_losing_live_audio() {
    assert!(Frame::default().s16(Floor::Above).is_none());
    let (mut tx, mut rx) = capture_ring();
    let mono = [0.; N];
    let mut out = [1.; N];
    for (source, before, live, mismatch) in [
        (None, GRANT, 0, false),      // revoked during the read
        (Some(8), Some(8), 0, false), // two individually valid generations
        (GRANT, GRANT, 1, false),     // channel changed but both have zeros
        (GRANT, GRANT, 0, true),      // last mono sample disagrees
    ] {
        rx.compare_during(GRANT);
        let mut raw = [[0_i16; 2]; N];
        raw[318][1] = i16::MAX;
        assert!(
            tx.try_push_stereo(&mono[..319], raw[..319].as_flattened(), 0, GRANT)
                .is_ok()
        );
        assert_eq!(rx.try_read(&mut out[..319]), 319);
        assert!(rx.take_channels(GRANT).is_none());
        if source != GRANT {
            rx.compare_during(source);
        }
        if mismatch {
            raw[N - 1][0] = 1;
        }
        assert!(
            tx.try_push_stereo(&mono[319..], raw[319..].as_flattened(), live, before)
                .is_ok()
        );
        assert_eq!(rx.try_read(&mut out[319..]), N - 319);
        assert_eq!(out, mono);
        assert!(rx.take_channels(source).is_none());
    }
    // Purge a complete measurement which is still in flight, then start
    // fresh. Neither the old pair nor its running sum may appear again.
    let raw = [0, i16::MAX].repeat(N);
    assert!(tx.try_push_stereo(&mono, &raw, 0, GRANT).is_ok());
    rx.compare_during(None);
    assert_eq!(rx.try_read(&mut out), N);
    assert!(rx.take_channels(GRANT).is_none());
    rx.compare_during(Some(9));
    assert!(tx.try_push_stereo(&mono, &[0; 2 * N], 0, Some(9)).is_ok());
    assert_eq!(rx.try_read(&mut out), N);
    let Some(pair) = rx
        .take_channels(Some(9))
        .and_then(|f| f.s16(Floor::QuietPeer))
    else {
        panic!("missing clean new pair")
    };
    assert_eq!(counts(pair.peer), (S16Floor::Zero, 0, 0, 0));
}

#[test]
fn hf12_discontinuity_discards_partial_dc_sum_and_reanchors_subblocks() {
    let (mut tx, mut rx) = capture_ring();
    rx.compare_during(GRANT);
    let old = [0, i16::MIN].repeat(633);
    assert!(tx.try_push_stereo(&[0.; 633], &old, 0, GRANT).is_ok());
    assert_eq!(rx.try_read(&mut [0.; 17]), 17);
    tx.mark_discontinuity();
    assert_eq!(rx.discard_if_discontinuous(), Ok(Some(633 - 17)));
    assert!(rx.take_channels(GRANT).is_none());
    let fresh: Stereo = std::array::from_fn(|i| {
        [
            0,
            if (i / 320).is_multiple_of(2) {
                400
            } else {
                -400
            },
        ]
    });
    assert!(
        tx.try_push_stereo(&[0.; N], fresh.as_flattened(), 0, GRANT)
            .is_ok()
    );
    assert_eq!(rx.try_read(&mut [0.; N]), N);
    let Some(pair) = rx
        .take_channels(GRANT)
        .and_then(|f| f.s16(Floor::StrongPeer))
    else {
        panic!("no re-anchored frame")
    };
    // Each new block is independently constant. Even a one-sample shift
    // would put two different values in one of the measured blocks.
    assert_eq!(counts(pair.peer), (S16Floor::Above, 0, 0, 0));
}
