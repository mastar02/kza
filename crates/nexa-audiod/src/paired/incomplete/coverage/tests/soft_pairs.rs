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
    stereo_at(5, live, active, other)
}

fn stereo_at(generation: u64, live: usize, active: [i16; N], other: [i16; N]) -> Pair {
    let mono = active.map(|x| f32::from(x) / 32768.);
    let stereo: [[i16; 2]; N] = std::array::from_fn(|i| {
        let mut pair = [other[i]; 2];
        pair[live] = active[i];
        pair
    });
    let (mut tx, mut rx) = capture_ring();
    rx.compare_during(Some(generation));
    tx.try_push_stereo(&mono, stereo.as_flattened(), live, Some(generation))
        .unwrap();
    let mut observed = [0.; N];
    assert_eq!(rx.try_read(&mut observed), N);
    assert_eq!(observed, mono);
    let frame = rx.take_channels(Some(generation)).unwrap();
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

fn unassessed(opportunities: u64) -> Option<nexa_proto::v1::PrivatePeerVoice> {
    Some(nexa_proto::v1::PrivatePeerVoice {
        opportunities,
        ..Default::default()
    })
}

#[test]
fn hf10_mixed_block_matches_a_disjoint_window_oracle_on_both_channels() {
    use floor::Band::{Early, Soft, Sustained};

    // Positions are one-based, independent of the implementation's counters.
    // Neither 24+24 across bands nor 99+1 across a loud frame makes a window.
    let runs = [
        (64, 24),
        (1, 24),
        (132, 1),
        (1, 76),
        (2, 76),
        (1, 100),
        (-131, 99),
        (-132, 1),
        (64, 150),
        (1, 49),
        (2, 150),
    ];
    for live in 0..=1 {
        let mut m = floor::Meter::default();
        let mut pairs = Vec::new();
        let mut peers = Vec::new();
        for (active, n) in runs {
            let quiet = sample(live, [active; N], 0);
            let strong = sample(live, [active; N], -394);
            for i in 0..n {
                // Include whole opportunities on a silent peer as well as
                // windows straddling a level change on that channel.
                let high = (36..79).contains(&i);
                let p = if high { strong } else { quiet };
                pairs.push(p);
                peers.push(if high { 394_u64.pow(2) } else { 0 });
                let at = pairs.len();
                let expected = match at {
                    74 | 99 | 226 | 251 | 576 => Some(Early),
                    124 | 276 | 301 => Some(Sustained),
                    150 | 175 | 200 | 326 | 351 | 376 | 426 | 451 | 476 | 501 | 526 | 551 | 625
                    | 650 | 675 | 700 | 725 | 750 => Some(Soft),
                    _ => None,
                };
                let result = m.interval(Some((p.level, Some(p.frame))));
                assert_eq!(result.map(|(band, _)| band), expected, "frame {at}");
                if let Some((_, totals)) = result {
                    let actual = totals.report(25 * N).unwrap();
                    assert_eq!(actual.live_channel, Some(live as u32));
                    assert_eq!(
                        actual.energy[live],
                        u64::from(active.unsigned_abs()).pow(2) * 25 * N as u64
                    );
                    assert_eq!(
                        actual.energy[1 - live],
                        peers[at - 25..].iter().sum::<u64>() * N as u64
                    );
                }
            }
        }
        assert_eq!(pairs.len() as u64, BLOCK);
        let (closed, oracle) = block(&pairs);
        assert_eq!(m.totals, closed);
        assert_eq!(oracle[0], 499);
        assert_eq!(
            (closed.low_frames, closed.sustained, closed.runs),
            (249, 28, 2)
        );
        assert_eq!(closed.early_voice, unassessed(5));
        assert_eq!(closed.peer_voice, unassessed(3));
        assert_eq!(closed.soft_voice, unassessed(18));
    }
}

#[test]
fn hf10_soft_eligibility_is_exactly_hf9_including_sparse_outliers() {
    let mut sparse = [0; N];
    sparse[N - 1] = -2;
    for (active, count) in [([1; N], 0), (sparse, 30), ([-131; N], 30), ([132; N], 0)] {
        for peer in [0, 131, 132, 394] {
            let (c, _) = block(&[sample(0, active, peer)]);
            assert_eq!(c.soft_voice, unassessed(count));
        }
    }
}

#[test]
fn hf10_incomplete_support_or_mixed_live_input_cannot_report_a_zero() {
    let a = sample(0, [2; N], 0);
    let valid = Some((a.level, Some(a.frame)));
    for missing in [0, 24, 25, 49] {
        let mut m = floor::Meter::default();
        assert!(m.interval(None).is_none());
        assert!(m.totals.soft_voice.is_none());
        for i in 0..100 {
            let pair = if i == missing {
                Some((a.level, None))
            } else {
                valid
            };
            let sent = m.interval(pair);
            if i >= missing {
                assert!(sent.is_none());
                assert!(m.totals.soft_voice.is_none());
                assert!(m.totals.soft.is_none());
            }
        }
        assert_eq!(m.totals.paired_frames, 100);
    }

    // Each individual pair is valid for HF9. They cannot constitute
    // one continuous HF10 interval with different live sides or demands.
    for b in [sample(1, [2; N], 0), stereo_at(6, 0, [2; N], [0; N])] {
        let mut m = floor::Meter::default();
        for i in 1..=75 {
            let pair = if i == 25 {
                Some((b.level, Some(b.frame)))
            } else {
                valid
            };
            assert!(m.interval(pair).is_none());
        }
        assert_eq!(m.totals.soft.unwrap().frames, 75);
        assert!(m.totals.soft_voice.is_none());
        assert_eq!(opportunities(m.totals), (0, 0));
    }
}

#[test]
fn hf10_gaps_and_generation_changes_require_a_fresh_window() {
    let input = |generation| {
        let p = stereo_at(generation, 1, [2; N], [0; N]);
        Some((p.level, Some(p.frame)))
    };
    for cut in ["stereo", "detector", "ordinal", "span", "generation"] {
        let mut m = Meter::default();
        let mut pos = point(0);
        let mut generation = 5;
        let frame = input(generation);
        let next = |m: &mut Meter, pos: &mut Position, generation, pair, floor| {
            pos.number += 1;
            m.measure(generation, *pos, pair, PrimaryStep::Idle, false, floor)
                .map(|(band, _)| band)
        };
        let pair = Some((false, false));
        for i in 1..=u64::from(WARM) + 49 {
            let expected = (i == u64::from(WARM) + 25).then_some(floor::Band::Soft);
            assert_eq!(next(&mut m, &mut pos, generation, pair, frame), expected);
        }
        match cut {
            "stereo" => assert_eq!(next(&mut m, &mut pos, generation, pair, None), None),
            "detector" => assert_eq!(next(&mut m, &mut pos, generation, None, frame), None),
            "ordinal" => pos.number += 1,
            "span" => pos.span += 1,
            "generation" => generation += 1,
            _ => unreachable!(),
        }
        let frame = input(generation);
        let warm = if cut == "stereo" { 0 } else { WARM };
        for i in 1..=warm + 25 {
            let expected = (i == warm + 25).then_some(floor::Band::Soft);
            assert_eq!(
                next(&mut m, &mut pos, generation, pair, frame),
                expected,
                "{cut} {i}"
            );
        }
        let old = cut != "generation";
        assert_eq!(m.floor.totals.soft_voice, unassessed(1 + u64::from(old)));
        assert_eq!(
            m.floor.totals.soft.unwrap().frames,
            if old { 74 } else { 25 }
        );
        assert!(m.closed.is_none());
    }
}

#[test]
fn hf10_a_lost_capability_invalidates_only_future_snapshots_in_the_grant() {
    let p = sample(0, [32; N], 394);
    let mut m = Meter::default();
    let mut pos = point(0);
    for i in 1..=u64::from(WARM) + 2 * BLOCK {
        pos.number += 1;
        let support = i != u64::from(WARM) + BLOCK + 1;
        let _ = m.measure(
            5,
            pos,
            Some((false, false)),
            PrimaryStep::Idle,
            false,
            Some((p.level, support.then_some(p.frame))),
        );
        if i == u64::from(WARM) + BLOCK + 1 {
            assert_eq!(
                m.closed.unwrap().channel_floor.unwrap().soft_voice,
                unassessed(30)
            );
            assert!(m.floor.totals.soft_voice.is_none());
        }
    }
    let final_counts = m.closed.unwrap().channel_floor.unwrap();
    assert_eq!(final_counts.paired_frames, 2 * BLOCK);
    assert!(final_counts.soft_voice.is_none());
    assert!(final_counts.soft.is_none());
    assert_eq!(opportunities(final_counts), (0, 0));
}
