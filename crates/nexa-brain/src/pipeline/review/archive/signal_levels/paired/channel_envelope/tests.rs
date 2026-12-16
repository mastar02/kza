//! Synthetic levels only. No files, inference, playback or archive access.

use super::*;
use std::hint::black_box;
use std::time::Instant;

const TICKS: usize = 87 * 8;
const MID: usize = TICKS / 2;

fn next(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}

fn irregular(mut seed: u32) -> Vec<i16> {
    let mut levels = Vec::with_capacity(TICKS);
    let mut high = false;
    while levels.len() < TICKS {
        let n = 2 + (next(&mut seed) % 6) as usize;
        let level = if high {
            1600 + 4 * (next(&mut seed) % 401) as i16
        } else {
            160 + 4 * (next(&mut seed) % 21) as i16
        };
        levels.extend(std::iter::repeat_n(level, n));
        high = !high;
    }
    levels.truncate(TICKS);
    levels[MID - 20..MID + 20].fill(2048);
    levels
}

fn signal(levels: &[i16], ticks: i8, twice_gain: i16, floor: u32) -> Vec<i16> {
    let mut out = Vec::with_capacity(levels.len() * HALF);
    let mut seed = 17;
    for i in 0..levels.len() {
        let source = i.checked_add_signed(-isize::from(ticks));
        let level = source.and_then(|t| levels.get(t)).copied().unwrap_or(160);
        let amplitude = level * twice_gain / 2;
        for j in 0..HALF {
            let carrier = if j % 20 < 10 { amplitude } else { -amplitude };
            let noise = if floor == 0 {
                0
            } else {
                (next(&mut seed) % (2 * floor + 1)) as i16 - floor as i16
            };
            out.push(carrier + noise);
        }
    }
    out
}

fn live(a: &[i16]) -> Vec<u8> {
    a.iter()
        .flat_map(|&x| (f32::from(x) / 32768.0).to_le_bytes())
        .collect()
}

fn other(b: &[i16]) -> Vec<u8> {
    b.iter().copied().flat_map(i16::to_le_bytes).collect()
}

fn evaluate(a: &[i16], b: &[i16]) -> Assessment {
    let Some(found) = assess(&live(a), &other(b)) else {
        panic!("expected a canonical pair");
    };
    found
}

fn identified(a: &[i16], b: &[i16], lag: i8) -> Contrast {
    let found = evaluate(a, b);
    assert_eq!(found.confident_halves, 2, "expected {lag}");
    let Some(contrast) = found.contrast else {
        panic!("expected matching votes for {lag}");
    };
    assert_eq!(contrast.ticks_10ms, lag);
    if lag == 0 {
        assert_eq!(found.strong_at_zero, 2);
        assert_eq!(counts(contrast.zero), counts(contrast.corrected));
    }
    for [zero, corrected] in [
        [contrast.zero.aligned, contrast.corrected.aligned],
        [contrast.zero.shifted, contrast.corrected.shifted],
    ] {
        assert_eq!(zero.blocks, corrected.blocks);
    }
    contrast
}

fn counts(pair: PairWindows) -> [[u16; 6]; 2] {
    [pair.aligned, pair.shifted].map(|p| {
        [
            p.blocks,
            p.both_quiet,
            p.live_quiet_other_strong,
            p.other_quiet_live_strong,
            p.live_gap,
            p.other_gap,
        ]
    })
}

fn oracle(a: &[i16], b: &[i16]) -> [[u16; 6]; 2] {
    // Independent of the estimated offset. Construct both expected crops
    // directly from the original simultaneous and undelayed source arrays.
    let left = HALF * LIMIT;
    let right = a.len() - left;
    let Some(reference) = PairWindows::measure(&live(&a[left..right]), &other(&b[left..right]))
    else {
        panic!("whole central frames expected");
    };
    counts(reference)
}

#[test]
fn entire_search_grid_and_sign_reversal() {
    let levels = irregular(20261216);
    let a = signal(&levels, 0, 2, 0);
    for lag in -12..=12 {
        for (gain, noise) in [(2, 0), (1, 0), (-4, 0), (-2, 64)] {
            let b = signal(&levels, lag, gain, noise);
            identified(&a, &b, lag);
            identified(&b, &a, -lag);
        }
    }
}

#[test]
fn same_drop_displaced_past_pw1_support_is_not_two_unilateral_gaps() {
    let levels = irregular(20261217);
    let mut dip = levels.clone();
    dip[MID - 2..MID + 2].fill(16);
    for lag in [-10, 0, 10] {
        for (missing_a, missing_b) in [(true, true), (true, false), (false, true)] {
            let a = signal(if missing_a { &dip } else { &levels }, 0, 2, 0);
            let b_levels = if missing_b { &dip } else { &levels };
            let b = signal(b_levels, lag, -2, 0);
            let aligned_b = signal(b_levels, 0, -2, 0);
            let comparison = identified(&a, &b, lag);
            let before = counts(comparison.zero);
            let after = counts(comparison.corrected);
            assert_eq!(before, oracle(&a, &b));
            assert_eq!(after, oracle(&a, &aligned_b));
            for phase in 0..2 {
                assert_eq!(before[phase][0], 336 - phase as u16);
                let ticks = 2 - phase as u16;
                if lag != 0 && missing_a && missing_b {
                    assert_eq!(&before[phase][4..], &[ticks, ticks]);
                }
                assert_eq!(after[phase][4], u16::from(missing_a && !missing_b) * ticks);
                assert_eq!(after[phase][5], u16::from(missing_b && !missing_a) * ticks);
            }
        }
    }
}

fn abstain(a: &[i16], b: &[i16]) {
    assert!(evaluate(a, b).contrast.is_none());
    assert!(evaluate(b, a).contrast.is_none());
}

#[test]
fn short_weak_stationary_periodic_or_clipped() {
    let levels = irregular(7);
    let a = signal(&levels, 0, 2, 0);
    let short = &a[..29 * 1280];
    abstain(short, short);
    let weak: Vec<_> = a.iter().map(|v| v / 8).collect();
    abstain(&a, &weak);
    let periodic: Vec<_> = (0..TICKS)
        .map(|i| if i % 16 < 8 { 160 } else { 2400 })
        .collect();
    let mut isolated = vec![0; TICKS];
    isolated[MID - 20..MID + 20].fill(2400);
    for levels in [vec![0; TICKS], vec![2400; TICKS], periodic, isolated] {
        let b = signal(&levels, 0, 2, 0);
        abstain(&b, &b);
        abstain(&a, &b);
    }
    for v in [32441, -32441, i16::MIN, i16::MAX] {
        let mut b = a.clone();
        // Even one clipped sample in the omitted margin vetoes the crop.
        b[0] = v;
        abstain(&a, &b);
    }
}

#[test]
fn no_winner_for_noise_interferers_or_outside_guard() {
    let x = irregular(11);
    let y = irregular(73);
    let a = signal(&x, 0, 2, 0);
    let b = signal(&y, 0, 2, 0);
    let mixed: Vec<_> = a.iter().zip(&b).map(|(u, v)| u + v).collect();
    abstain(&a, &b);
    abstain(&a, &mixed);
    let noise = |mut seed| {
        (0..a.len())
            .map(|_| (next(&mut seed) % 8192) as i16 - 4096)
            .collect::<Vec<_>>()
    };
    abstain(&noise(1), &noise(2));
    abstain(&a, &noise(3));
    for offset in [-13, 13] {
        abstain(&a, &signal(&x, offset, 2, 0));
    }
}

#[test]
fn high_broad_peaks_and_flat_correlations_do_not_force_zero() {
    // Correlation is one at zero and all nearby displacements.
    let ramp: Vec<_> = (0..240).map(f64::from).collect();
    assert_eq!(correlation(&ramp, &ramp), Some(1.0));
    assert_eq!(peak(&ramp, &ramp), None);
    assert!(correlation(&ramp, &[0.0; 240]).is_none());
    let periodic: Vec<_> = (0..240)
        .map(|i| if i % 32 < 16 { 32.0 } else { 1600.0 })
        .collect();
    assert!(varied(&periodic));
    assert!(!aperiodic(&periodic));
}

#[test]
fn shortest_admissible_support_and_last_unclipped_magnitude() {
    let mut a = signal(&irregular(7), 0, 2, 0);
    a.truncate(30 * 1280);
    a[0] = 32440;
    let contrast = identified(&a, &a, 0);
    assert_eq!(contrast.zero.aligned.blocks, 108);
    assert_eq!(contrast.zero.shifted.blocks, 107);
}

#[test]
fn a_half_tick_on_this_envelope_is_ambiguous() {
    let a = signal(&irregular(305), 0, 2, 0);
    let mut b = vec![0; a.len()];
    b[HALF / 2..].copy_from_slice(&a[..a.len() - HALF / 2]);
    abstain(&a, &b);
}

#[test]
fn timing_agreement_alone_cannot_identify_speech() {
    // Unrelated signs at every sample, but the same irregular amplitude.
    // These carriers agree on timing even though neither is speech.
    let levels = irregular(337);
    let random_signs = |ticks, mut seed| {
        signal(&levels, ticks, 2, 0)
            .into_iter()
            .map(|v| if next(&mut seed) & 1 == 0 { v } else { -v })
            .collect::<Vec<_>>()
    };
    let a = random_signs(0, 3131);
    let b = random_signs(4, 11);
    identified(&a, &b, 4);
}

#[test]
fn two_strong_disagreeing_halves_are_an_abstention() {
    let levels = irregular(1024);
    let a = signal(&levels, 0, 2, 0);
    let mut b = signal(&levels, 6, 2, 0);
    let early = signal(&levels, -6, 2, 0);
    let middle = a.len() / 2;
    b[middle..].copy_from_slice(&early[middle..]);
    for (x, y) in [(&a, &b), (&b, &a)] {
        let result = evaluate(x, y);
        assert_eq!(result.confident_halves, 2);
        assert!(result.contrast.is_none());
    }
}

#[test]
fn malformed_inputs_rejected_even_at_short_or_clipped_edges() {
    for frames in [0, 1, 87, 88] {
        let mut a = live(&vec![i16::MAX; frames * 1280]);
        let b = other(&vec![0; frames * 1280]);
        if frames == 0 || frames == 88 {
            assert!(assess(&a, &b).is_none());
            continue;
        }
        assert!(assess(&a, &b).is_some());
        assert!(assess(&a[..a.len() - 4], &b[..b.len() - 2]).is_none());
        assert!(assess(&a, &b[..b.len() - 1]).is_none());
        for invalid in [f32::NEG_INFINITY, f32::NAN, 0.1, -0.0, 1.0] {
            let last = a.len() - 4;
            a[last..].copy_from_slice(&invalid.to_le_bytes());
            assert!(assess(&a, &b).is_none());
        }
    }
}

#[test]
#[ignore = "AC1 release timing on constructed samples only"]
fn envelope_cost() {
    let levels = irregular(20261216);
    let a = signal(&levels, 0, 2, 0);
    let b = signal(&levels, 10, -2, 64);
    let live = live(&a);
    for (kind, right, positive) in [
        ("delayed", other(&b), true),
        (
            "independent",
            other(&signal(&irregular(970), 0, 2, 0)),
            false,
        ),
        ("silence", other(&vec![0; a.len()]), false),
    ] {
        let run = || {
            let Some(result) = assess(black_box(&live), black_box(&right)) else {
                panic!("expected a synthetic pair");
            };
            assert_eq!(result.contrast.is_some(), positive);
            black_box(result)
        };
        for _ in 0..10 {
            run();
        }
        let mut clocks = [0_u128; 201];
        for elapsed in &mut clocks {
            let start = Instant::now();
            run();
            *elapsed = start.elapsed().as_nanos();
        }
        clocks.sort_unstable();
        eprintln!(
            "{kind} samples={} n=201 p50_ns={} p95_ns={} p99_ns={} max_ns={} output_bytes={}",
            a.len(),
            clocks[100],
            clocks[190],
            clocks[198],
            clocks[200],
            size_of::<Assessment>()
        );
    }
}
