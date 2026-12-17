//! Compare online admission to slices of complete synthetic histories.
//! This reference never uses the producer's run or circular buffer state.
use super::*;
use floor::Band;
use floor::Band::{Early, Mixed, Soft, Sustained};

const LOW: u8 = b'f';
const DIM: u8 = b's';
const LOUD: u8 = b'x';
const MISSING: u8 = b'-';

fn reference(bands: &[u8]) -> Vec<Option<(Band, usize)>> {
    let mut slots = vec![None; bands.len()];
    let mut spent = 0;
    let mut i = 0;
    // Walk whole runs, paying for every full homogeneous interval before
    // examining the transition into the next run. The suffix is untrusted
    // if even its last frame crosses a gap.
    for run in bands.chunk_by(|a, b| a == b) {
        let band = run[0];
        if !matches!(band, LOW | DIM) {
            i += run.len();
            spent = i;
            continue;
        }
        if i - spent >= 25 {
            let prior = &bands[i - 25..i];
            assert!(prior.contains(&LOW) && prior.contains(&DIM));
            assert!(prior.iter().all(|v| matches!(*v, LOW | DIM)));
            assert_ne!(bands[i - 1], band);
            slots[i] = Some((Mixed, i));
            spent = i;
        }
        for k in 1..=run.len() / 25 {
            let end = i + k * 25;
            let class = if band == DIM {
                Soft
            } else if k <= 2 {
                Early
            } else {
                Sustained
            };
            assert!(end >= spent + 25);
            slots[end - 1] = Some((class, end));
            spent = end;
        }
        i += run.len();
    }
    slots
}

fn bank(live: usize) -> Vec<[Pair; 3]> {
    // Prime period, longer than one window. The peer value alone allows
    // independent checks of both the window end and every wraparound.
    (0..53)
        .map(|i| {
            let peer = if i == 11 { i16::MIN } else { 33 + i };
            [1, -131, 132].map(|a| sample(live, [a; N], peer))
        })
        .collect()
}

fn verify(bands: &[u8], live: usize, bank: &[[Pair; 3]]) -> usize {
    let mut m = floor::Meter::default();
    let mut count = [0u64; 4];
    let mut checks = 0;
    for (i, expected) in reference(bands).into_iter().enumerate() {
        let at = match bands[i] {
            LOW => Some(0),
            DIM => Some(1),
            LOUD => Some(2),
            MISSING => None,
            _ => unreachable!(),
        };
        let result = m.interval(at.map(|index| {
            let p = bank[i % bank.len()][index];
            (p.level, Some(p.frame))
        }));
        assert_eq!(
            result.map(|r| r.0),
            expected.map(|r| r.0),
            "frame {i} {bands:?}"
        );
        if let Some((kind, end)) = expected {
            let observed = result.unwrap().1.report(25 * N).unwrap();
            assert_eq!(observed.live_channel, Some(live as u32));
            let positions = end - 25..end;
            let power = |s: i16| u64::from(s.unsigned_abs()).pow(2) * N as u64;
            let voice = positions
                .clone()
                .map(|k| power(if bands[k] == DIM { -131 } else { 1 }))
                .sum::<u64>();
            let peer = positions
                .clone()
                .map(|k| {
                    power(if k % 53 == 11 {
                        i16::MIN
                    } else {
                        33 + (k % 53) as i16
                    })
                })
                .sum::<u64>();
            assert_eq!(observed.energy[live], voice);
            assert_eq!(observed.energy[1 - live], peer);
            assert_eq!(
                observed.clipped_samples[1 - live],
                if positions.into_iter().any(|k| k % 53 == 11) {
                    N as u32
                } else {
                    0
                }
            );
            count[match kind {
                Early => 0,
                Sustained => 1,
                Soft => 2,
                Mixed => 3,
            }] += 1;
            checks += 1;
        }
    }
    let t = m.totals;
    let spent = count.iter().sum::<u64>() * 25;
    assert!(spent <= t.low_frames + t.soft.unwrap().frames);
    assert_eq!(
        [t.early_voice, t.peer_voice, t.soft_voice, t.mixed_voice],
        count.map(unassessed),
    );
    checks
}

#[test]
fn hf16_matches_all_fourteen_hf15_patterns_without_losing_an_earlier_result() {
    for live in 0..=1 {
        let bank = bank(live);
        let mut checks = 0;
        for &(f, s, reverse, gap) in &[
            (100, 0, false, false),
            (0, 100, false, false),
            (1, 1, false, false),
            (4, 8, false, false),
            (12, 13, false, false),
            (1, 24, false, false),
            (24, 1, false, false),
            (25, 25, false, false),
            (24, 25, false, false),
            (26, 25, false, false),
            (34, 41, true, false),
            (12, 12, false, true),
            (10, 14, false, true),
            (49, 1, true, false),
        ] {
            let mut motif = vec![LOW; f];
            motif.extend(std::iter::repeat_n(DIM, s));
            if reverse {
                motif.reverse();
            }
            if (f, s) == (10, 14) {
                motif.push(LOW);
            }
            if gap {
                motif.push(LOUD);
            }
            let tape: Vec<_> = motif.into_iter().cycle().take(100).collect();
            checks += verify(&tape, live, &bank);
        }
        assert!(checks >= 24);
    }
}

#[test]
fn hf16_every_boundary_and_period_including_repeated_suffix_wraps() {
    for live in 0..=1 {
        let bank = bank(live);
        for f in 1..=25 {
            for s in 1..=25 {
                let mut period = vec![LOW; f];
                period.extend(std::iter::repeat_n(DIM, s));
                let mut pattern = period.repeat(5);
                pattern.extend([MISSING, DIM, LOUD]);
                pattern.extend([LOW; 76]);
                pattern.extend([DIM; 74]);
                pattern.extend([LOW; 24]);
                pattern.push(DIM);
                pattern.extend([LOW; 25]);
                assert!(verify(&pattern, live, &bank) >= 7);
            }
        }
    }
}

#[test]
fn hf16_invalid_boundaries_and_discontinuities_never_seal_a_window() {
    let low = sample(0, [0; N], 350);
    let soft = sample(0, [2; N], 200);
    let offered = |p: Pair| Some((p.level, Some(p.frame)));
    for changed in [stereo_at(8, 0, [0; N], [350; N]), sample(1, [0; N], 350)] {
        for inconsistent_at in [0, 11, 12, 24, 25] {
            let mut m = floor::Meter::default();
            for i in 0..=25 {
                let p = if i == inconsistent_at {
                    if (12..25).contains(&i) {
                        // Keep the same band. Only the source is wrong.
                        stereo_at(8, 0, [2; N], [200; N])
                    } else {
                        changed
                    }
                } else if (12..25).contains(&i) {
                    soft
                } else {
                    low
                };
                assert!(m.interval(offered(p)).is_none());
            }
            assert!(m.totals.mixed_voice.is_none());
            assert!(m.totals.raw_pairs.is_some());
            m.gap();
            for p in [low, soft].into_iter().cycle().take(78) {
                assert!(m.interval(offered(p)).is_none());
            }
            assert!(m.totals.mixed_voice.is_none());
        }
    }
    for missing in 0..=25 {
        for kind in 0..3 {
            let mut m = floor::Meter::default();
            for i in 0..=25 {
                let p = if i % 2 == 0 { low } else { soft };
                if i == missing {
                    match kind {
                        0 => m.gap(),
                        1 => assert!(m.interval(None).is_none()),
                        _ => assert!(m.interval(Some((p.level, None))).is_none()),
                    }
                } else {
                    assert!(m.interval(offered(p)).is_none());
                }
            }
            assert_eq!(
                m.totals.mixed_voice,
                if kind == 2 { None } else { unassessed(0) }
            );
        }
    }
}

#[test]
fn hf16_mixed_opportunity_saturates_and_is_not_treated_as_a_negative() {
    let low = sample(0, [1; N], 0);
    let soft = sample(0, [-2; N], 0);
    let mut m = floor::Meter::default();
    let mut f = [low, soft]
        .into_iter()
        .cycle()
        .map(|p| Some((p.level, Some(p.frame))));
    for p in f.by_ref().take(25) {
        assert!(m.interval(p).is_none());
    }
    m.totals.mixed_voice = unassessed(u64::MAX);
    assert_eq!(m.interval(f.next().unwrap()).unwrap().0, Mixed);
    assert_eq!(m.totals.mixed_voice, unassessed(u64::MAX));
}
