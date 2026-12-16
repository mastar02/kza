//! HF9. Exercise the actual S16 pair reader, instantaneous watchdog and
//! coverage meter without a model, device, grant, peer ring or speech label.
//! The synthetic meter is fed admitted detector pairs after a full warm-up.
use super::*;
use crate::dsp::FRAME_SAMPLES as N;
use crate::ring::capture_ring;
use crate::signal_watchdog::SignalWatchdog;
use nexa_proto::v1::PrivateChannelFloor;

#[derive(Clone, Copy)]
struct Pair {
    level: Floor,
    frame: Frame,
    oracle: [bool; 3],
}

fn sample(live: usize, active: [i16; N], other: i16) -> Pair {
    stereo_sample(live, active, [other; N])
}

fn stereo_sample(live: usize, active: [i16; N], other: [i16; N]) -> Pair {
    let mono = active.map(|x| f32::from(x) / 32768.);
    let stereo: [[i16; 2]; N] = std::array::from_fn(|i| {
        let mut pair = [other[i]; 2];
        pair[live] = active[i];
        pair
    });
    let (mut tx, mut rx) = capture_ring();
    rx.compare_during(Some(5));
    tx.try_push_stereo(&mono, stereo.as_flattened(), live, Some(5))
        .unwrap();
    let mut observed = [0.; N];
    assert_eq!(rx.try_read(&mut observed), N);
    assert_eq!(observed, mono);
    let frame = rx.take_channels(Some(5)).unwrap();
    let mut watchdog = SignalWatchdog::default();
    assert!(
        watchdog
            .capture(&observed, false, &mut Default::default(), false)
            .is_none()
    );
    // Independent RMS oracle on the original synthetic samples. A single
    // outlier above one LSB suffices, even if RMS stays below one LSB.
    let rms = |x: &[i16]| {
        (x.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / N as f64).sqrt() / 32768.
    };
    let soft = active.iter().any(|&s| s.unsigned_abs() > 1) && rms(&active) <= 0.004;
    let other = rms(&other);
    Pair {
        level: frame.floor(watchdog.at_floor()),
        frame,
        oracle: [soft, soft && other >= 0.004, soft && other >= 0.012],
    }
}

fn block(pattern: &[Pair]) -> (PrivateChannelFloor, [u64; 3]) {
    let mut m = Meter::default();
    let mut p = point(0);
    let mut expected = [0; 3];
    for i in 0..u64::from(WARM) + BLOCK {
        p.number += 1;
        p.bound.at += Duration::from_millis(80);
        p.bound.unix_ms += 80;
        p.bound.source_bound_ms += 80;
        // Keep warm-up independent of the phase under test.
        let index = i.saturating_sub(u64::from(WARM));
        let pair = pattern[index as usize % pattern.len()];
        if i >= u64::from(WARM) {
            for (count, hit) in expected.iter_mut().zip(pair.oracle) {
                *count += u64::from(hit);
            }
        }
        assert!(m.closed.is_none());
        let _ = m.measure(
            5,
            p,
            Some((false, false)),
            PrimaryStep::Idle,
            false,
            Some((pair.level, Some(pair.frame))),
        );
    }
    let counts = m.closed.unwrap().channel_floor.unwrap();
    assert_eq!(counts.paired_frames, BLOCK);
    let soft = counts.soft.unwrap();
    assert_eq!([soft.frames, soft.peer_raised, soft.peer_strong], expected);
    assert!(soft.frames <= counts.paired_frames - counts.low_frames);
    (counts, expected)
}

fn opportunities(c: PrivateChannelFloor) -> (u64, u64) {
    (
        c.early_voice.unwrap().opportunities,
        c.peer_voice.unwrap().opportunities,
    )
}

#[test]
fn hf9_one_sample_breaks_the_floor_even_when_rms_is_below_one_lsb() {
    let low = sample(1, [1; N], 394);
    let (floor, expected) = block(&[low]);
    assert_eq!(expected, [0; 3]);
    assert_eq!(
        (floor.low_frames, floor.sustained, floor.peer_strong),
        (750, 676, 676)
    );
    assert_eq!(opportunities(floor), (2, 28));

    let mut impulse = [0; N];
    impulse[N - 1] = -2;
    let mut disrupted = [low; 25];
    disrupted[24] = sample(1, impulse, 394);
    let (floor, expected) = block(&disrupted);
    assert_eq!(expected, [30; 3]);
    assert_eq!((floor.low_frames, floor.sustained, floor.runs), (720, 0, 0));
    assert_eq!(opportunities(floor), (0, 0));
}

#[test]
fn hf9_non_floor_frames_have_no_previous_peer_measurement_across_thresholds() {
    for live in 0..=1 {
        for (a, b, expected) in [
            (2, -394, [750; 3]),
            (131, 131, [750, 0, 0]),
            (-131, 132, [750, 750, 0]),
            (131, -393, [750, 750, 0]),
            (131, 394, [750; 3]),
            (132, 394, [0; 3]),
            (i16::MIN, i16::MIN, [0; 3]),
        ] {
            let (c, oracle) = block(&[sample(live, [a; N], b)]);
            assert_eq!(oracle, expected);
            assert_eq!(
                (c.low_frames, c.sustained, c.peer_raised, c.peer_strong),
                (0, 0, 0, 0)
            );
            assert_eq!(opportunities(c), (0, 0));
        }
    }
}

#[test]
fn hf9_same_channel_totals_do_not_fix_the_count_of_simultaneous_contrasts() {
    let signal = |a, b| sample(0, [a; N], b);
    let opposite = [signal(64, 420), signal(420, 64)];
    let aligned = [signal(64, 64), signal(420, 420)];
    let aggregate = |pair: [Pair; 2]| {
        let totals = pair
            .into_iter()
            .fold(Totals::default(), |t, p| t.append(p.frame, N).unwrap());
        totals.report(2 * N).unwrap()
    };
    assert_eq!(aggregate(opposite), aggregate(aligned));
    for (pattern, expected) in [(opposite, [375; 3]), (aligned, [375, 0, 0])] {
        let (c, oracle) = block(&pattern);
        assert_eq!(oracle, expected);
        assert_eq!(
            (c.low_frames, c.sustained, c.peer_raised, c.peer_strong),
            (0, 0, 0, 0)
        );
        assert_eq!(opportunities(c), (0, 0));
    }
}

#[test]
fn hf9_one_unit_of_squared_energy_decides_each_edge() {
    // Threshold energies are 21,990,232.55552 and 197,912,092.99968.
    // Both RMS values next to the upper edge round to the same f32.
    // At the lower edge they differ, but one rounds to the threshold.
    let mut weak = [0; N];
    weak[..5].copy_from_slice(&[4689, 59, 5, 2, 1]);
    let mut raised = weak;
    raised[5] = 1;
    let mut high = [0; N];
    high[..4].copy_from_slice(&[14068, 58, 10, 2]);
    let mut strong = high;
    strong[4] = 1;
    for (live, other, oracle) in [
        (weak, weak, [750, 0, 0]),
        (weak, raised, [750, 750, 0]),
        (weak, high, [750, 750, 0]),
        (weak, strong, [750; 3]),
        (raised, strong, [0; 3]),
    ] {
        assert_eq!(block(&[stereo_sample(0, live, other)]).1, oracle);
    }
}

#[test]
fn hf9_keeps_unpaired_frames_out_and_incomplete_support_unknown() {
    let pair = sample(1, [32; N], 394);
    let valid = Some((pair.level, Some(pair.frame)));
    let unsupported = Some((pair.level, None));
    let mut m = floor::Meter::default();
    for step in [valid, None, valid] {
        assert!(m.interval(step).is_none());
    }
    assert_eq!(m.totals.paired_frames, 2);
    assert_eq!(m.totals.soft.unwrap().frames, 2);
    for lost in [0, 1, 2] {
        let mut m = floor::Meter::default();
        for i in 0..3 {
            assert!(
                m.interval(if i == lost { unsupported } else { valid })
                    .is_none()
            );
        }
        assert_eq!(m.totals.paired_frames, 3);
        assert!(m.totals.soft.is_none());
        assert_eq!(opportunities(m.totals), (0, 0));
    }
}

#[test]
fn hf9_saturates_and_drops_previous_evidence_at_generation_change() {
    let pair = sample(0, [32; N], 394);
    let input = Some((pair.level, Some(pair.frame)));
    let mut m = Meter::default();
    let mut p = point(0);
    for generation in [5, 6] {
        for _ in 0..=WARM {
            p.number += 1;
            let _ = m.measure(
                generation,
                p,
                Some((false, false)),
                PrimaryStep::Idle,
                false,
                input,
            );
        }
        assert_eq!(m.floor.totals.paired_frames, 1);
        assert_eq!(m.floor.totals.soft.unwrap().peer_strong, 1);
        assert!(m.closed.is_none());
        m.floor.totals.paired_frames = u64::MAX;
        m.floor.totals.soft = Some(nexa_proto::v1::PrivateSoftPairs {
            frames: u64::MAX,
            peer_raised: u64::MAX,
            peer_strong: u64::MAX,
        });
        let before = m.floor.totals;
        assert!(m.floor.interval(input).is_none());
        assert_eq!(m.floor.totals, before);
    }
}
