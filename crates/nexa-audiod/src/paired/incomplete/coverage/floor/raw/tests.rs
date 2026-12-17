//! Synthetic fragments only. Exercise the same frame, comparison queue
//! and grant-bound coverage meter as the private diagnostic.
use super::super::{Band, Meter};
use crate::channel_comparison::{Floor, Frame};
use crate::dsp::FRAME_SAMPLES;
use crate::ring::capture_ring;
use nexa_proto::v1::PrivateRawPairs;

// Positive values alternate by sample, nonpositive values are DC.
// Each argument lists exactly four independently centred 20 ms blocks.
fn paired(generation: u64, live: usize, a: [i16; 4], b: [i16; 4]) -> Frame {
    let (mut tx, mut rx) = capture_ring();
    rx.compare_during(Some(generation));
    let stereo: [[i16; 2]; FRAME_SAMPLES] = std::array::from_fn(|i| {
        let sample = |x: i16| if x > 0 && i.is_multiple_of(2) { -x } else { x };
        let mut pair = [sample(b[i / 320]); 2];
        pair[live] = sample(a[i / 320]);
        pair
    });
    let mono = stereo.map(|p| f32::from(p[live]) / 32768.);
    assert!(
        tx.try_push_stereo(&mono, stereo.as_flattened(), live, Some(generation))
            .is_ok()
    );
    assert_eq!(rx.try_read(&mut [0.; FRAME_SAMPLES]), FRAME_SAMPLES);
    let Some(frame) = rx.take_channels(Some(generation)) else {
        panic!("missing pair")
    };
    frame
}

#[test]
fn hf12_counts_dc_free_blocks_by_raw_floor_even_if_watchdog_disagrees() {
    for live in 0..2 {
        let mut m = Meter::default();
        // First and third post-ring flags intentionally disagree in opposite
        // directions. Both totals of low frames are four, but X is two.
        for (a, b, low) in [
            ([0; 4], [1, 132, 394, -400], false),
            ([1, 0, 1, -1], [0, 1, -1, 0], true),
            ([132, 394, 2, -400], [0; 4], true),
            ([2, 0, 0, 0], [394; 4], false),
            ([0; 4], [0; 4], true),
            ([1; 4], [394, 132, 132, 1], true),
        ] {
            let f = paired(7, live, a, b);
            assert!(m.interval(Some((f.floor(low), Some(f)))).is_none());
            // No admitted pair means no contribution to either denominator.
            assert!(m.interval(None).is_none());
        }
        assert_eq!((m.totals.paired_frames, m.totals.low_frames), (6, 4));
        assert_eq!(
            m.totals.raw_pairs,
            Some(PrivateRawPairs {
                live_zero: 2,
                live_unit: 2,
                peer_zero: 2,
                peer_unit: 1,
                both_floor: 2,
                mismatch: 2,
                live_varying: 10,
                live_raised: 2,
                live_strong: 1,
                peer_varying: 12,
                peer_raised: 9,
                peer_strong: 6,
                during_floor_varying: 8,
                during_floor_raised: 5,
                during_floor_strong: 2,
                during_zero_varying: 3,
            })
        );
    }
}

#[test]
fn hf12_missing_raw_is_sticky_without_changing_any_window_or_voice_counts() {
    let soft = paired(7, 0, [2; 4], [394; 4]);
    let low = paired(7, 0, [0; 4], [1; 4]);
    for missing in [1, 24, 25, 50, 51, 75, 125] {
        let mut control = Meter::default();
        let mut m = Meter::default();
        for i in 1..=150 {
            let f = if i <= 50 { soft } else { low };
            let level = f.floor(i > 50);
            let baseline = control.interval(Some((level, Some(f))));
            let frame = if i == missing {
                f.classify(0.2, false)
            } else {
                Some(f)
            };
            assert!(frame.is_some());
            let observed = m.interval(Some((level, frame)));
            let band = |w: Option<(Band, crate::channel_comparison::Totals)>| w.map(|(b, _)| b);
            assert_eq!(band(observed), band(baseline));
            let mut expected = control.totals;
            assert!(expected.raw_pairs.is_some());
            assert!(expected.mixed_voice.is_some());
            assert!(expected.reset_pairs.is_some());
            if i >= missing {
                expected.raw_pairs = None;
                expected.mixed_voice = None;
                expected.voice_pairs = None;
                expected.reset_pairs = None;
            }
            assert_eq!(m.totals, expected);
        }
    }
}

#[test]
fn hf12_completed_block_is_immutable_and_fresh_generation_restores_coverage() {
    use super::super::super::{
        AmbientStamp, BLOCK, Meter as Coverage, Position, PrimaryStep, WARM,
    };
    let mut m = Coverage::default();
    let mut p = Position {
        span: 1,
        number: 0,
        bound: AmbientStamp::now(),
    };
    for generation in [7, 8] {
        let f = paired(generation, 1, [0; 4], [394; 4]);
        for i in 1..=u64::from(WARM) + 2 * BLOCK {
            p.number += 1;
            let broken = generation == 7 && i == u64::from(WARM) + BLOCK + 1;
            let observation = Some((f.floor(true), (!broken).then_some(f)));
            let _ = m.measure(
                generation,
                p,
                Some((false, false)),
                PrimaryStep::Idle,
                false,
                observation,
            );
            if i <= u64::from(WARM) {
                assert!(m.closed.is_none());
            }
            if broken {
                let old = m
                    .closed
                    .and_then(|c| c.channel_floor)
                    .and_then(|f| f.raw_pairs);
                assert_eq!(old.map(|r| r.live_zero), Some(BLOCK));
                assert!(
                    m.closed
                        .and_then(|c| c.channel_floor)
                        .and_then(|f| f.reset_pairs)
                        .is_some()
                );
                assert!(m.floor.totals.raw_pairs.is_none());
                assert!(m.floor.totals.reset_pairs.is_none());
            }
        }
        let Some(floor) = m.closed.and_then(|c| c.channel_floor) else {
            panic!("no complete block")
        };
        assert_eq!(floor.paired_frames, 2 * BLOCK);
        assert_eq!(floor.reset_pairs.is_some(), generation == 8);
        assert_eq!(
            floor.raw_pairs.map(|r| r.during_zero_varying),
            (generation == 8).then_some(8 * BLOCK)
        );
    }
}

#[test]
fn hf12_counter_overflow_invalidates_only_the_extension() {
    let mut m = Meter::default();
    let f = paired(7, 0, [0; 4], [394; 4]);
    let pair = Some((Floor::StrongPeer, Some(f)));
    assert!(m.interval(pair).is_none());
    let Some(raw) = m.totals.raw_pairs.as_mut() else {
        panic!("missing initial measurement")
    };
    raw.during_zero_varying = u64::MAX - 3;
    assert!(m.interval(pair).is_none());
    assert!(m.interval(pair).is_none());
    assert_eq!(m.totals.raw_pairs, None);
    assert_eq!(m.totals.reset_pairs, None);
    assert_eq!((m.totals.paired_frames, m.totals.low_frames), (3, 3));
    assert!(m.totals.soft_voice.is_some());
}

#[test]
fn hf20_unknown_continuous_activity_does_not_create_a_quiet_row() {
    use super::super::{Activity, activity};
    let f = paired(9, 0, [0; 4], [394; 4]);
    let mut m = Meter::default();
    assert_eq!(m.totals.reset_pairs, None);
    for i in 1_usize..=50 {
        let frame = f.with_private_activity(0.0, i == 13);
        let slot = m.interval(Some((f.floor(true), Some(frame))));
        assert_eq!(
            slot.map(|(band, _)| band),
            i.is_multiple_of(25).then_some(Band::Early)
        );
        if i == 25 {
            assert_eq!(m.live_in(Band::Early), None);
        }
    }
    assert_eq!(m.live_in(Band::Early), Some(Activity::Quiet));
    assert_eq!(m.totals.reset_pairs, Some(activity::empty_resets()));
    m.gap();
    assert_eq!(m.live_in(Band::Early), None);
    assert_eq!(m.totals.reset_pairs, Some(activity::empty_resets()));
    assert!(m.interval(Some((f.floor(true), None))).is_none());
    assert!(m.interval(Some((f.floor(true), Some(f)))).is_none());
    assert_eq!((m.totals.voice_pairs, m.totals.reset_pairs), (None, None));
}
