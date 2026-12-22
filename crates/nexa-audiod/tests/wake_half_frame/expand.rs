//! WA574. Independent 9/8 views of one synthetic S16 frame.
//! Both views finish on the same input clock. No overlap crosses a frame edge.

const HOP: usize = 160;
const WIDTH: usize = 2 * HOP;
const LAST_HOP: usize = 7; // Eight overlapping windows produce nine hops.

// The reference energy is common. Compare only positive dot products,
// breaking exact ties by proximity to the center, then by the lower index.
fn best(frame: &[i16; 1280], reference: &[i16], center: usize, lo: usize, hi: usize) -> usize {
    let mut chosen = center.clamp(lo, hi);
    let (mut numerator, mut denominator) = (0_i128, 1_i128);
    for i in lo..=hi {
        let mut dot = 0_i64;
        let mut energy = 0_i64;
        for (&a, &b) in reference.iter().zip(&frame[i..i + HOP]) {
            let b = i64::from(b);
            dot += i64::from(a) * b;
            energy += b * b;
        }
        if dot <= 0 {
            continue;
        }
        // |dot| and energy <= 160 * 2^30 < 2^38. Each cross product fits 114 bits.
        let square = i128::from(dot).pow(2);
        let energy = i128::from(energy);
        let delta = square * denominator - numerator * energy;
        if delta > 0 || (delta == 0 && i.abs_diff(center) < chosen.abs_diff(center)) {
            (chosen, numerator, denominator) = (i, square, energy);
        }
    }
    chosen
}

fn starts(frame: &[i16; 1280]) -> [usize; LAST_HOP + 1] {
    let mut offsets = [0; LAST_HOP + 1];
    let last = frame.len() - WIDTH;
    for hop in 1..LAST_HOP {
        let previous = offsets[hop - 1];
        let center = (8 * hop * HOP + 4) / 9;
        let remaining = LAST_HOP - hop;
        // Every stride must stay in 1..=WIDTH all the way to the final anchor.
        let lo = (center - HOP / 2)
            .max(previous + 1)
            .max(last.saturating_sub(WIDTH * remaining));
        let hi = (center + HOP / 2)
            .min(previous + WIDTH)
            .min(last - remaining);
        let reference = &frame[previous + HOP..previous + WIDTH];
        offsets[hop] = best(frame, reference, center, lo, hi);
    }
    offsets[LAST_HOP] = last;
    offsets
}

// Convex S16 blend with odd denominator (9 or 161). No half ties.
// Euclidean division rounds down even on the negative side of zero.
fn blend(a: i16, b: i16, weight: i32, scale: i32) -> i16 {
    let mix = (scale - weight) * i32::from(a) + weight * i32::from(b);
    (mix + scale / 2).div_euclid(scale) as i16
}

/// AC8 WSOLA with anchors local to this frame, including its final 160 samples.
pub(super) fn expand(frame: &[i16; 1280]) -> [i16; 1440] {
    let mut out = [0; 1440];
    out[..HOP].copy_from_slice(&frame[..HOP]);
    for (i, pair) in starts(frame).windows(2).enumerate() {
        for j in 0..HOP {
            out[(i + 1) * HOP + j] = blend(
                frame[pair[0] + HOP + j],
                frame[pair[1] + j],
                (j + 1) as i32,
                (HOP + 1) as i32,
            );
        }
    }
    out[8 * HOP..].copy_from_slice(&frame[frame.len() - HOP..]);
    out
}

/// At output j sample the input at 8*j/9, holding the last value at the edge.
pub(super) fn linear(frame: &[i16; 1280]) -> [i16; 1440] {
    std::array::from_fn(|j| {
        let i = 8 * j / 9;
        let next = (i + 1).min(frame.len() - 1);
        blend(frame[i], frame[next], (8 * j % 9) as i32, 9)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_positive_match_uses_the_nearest_admissible_offset() {
        let mut frame = [0; 1280];
        frame[4] = -1;
        let mut reference = [0; HOP];
        reference[0] = 1;
        // Offset five is silent and four has opposite sign.
        for (center, want) in [(4, 4), (2, 4), (7, 5)] {
            assert_eq!(best(&frame, &reference, center, 4, 5), want);
        }
    }

    #[test]
    fn silence_and_constant_rails_choose_the_centers() {
        for level in [0, i16::MIN, i16::MAX] {
            let frame = [level; 1280];
            assert_eq!(starts(&frame), [0, 142, 284, 427, 569, 711, 853, 960]);
            assert_eq!(expand(&frame), [level; 1440]);
            assert_eq!(linear(&frame), [level; 1440]);
        }
    }

    #[test]
    fn periodic_ties_prefer_the_lower_start_at_equal_distance() {
        let frame = std::array::from_fn(|i| if i % 2 == 0 { 1 } else { -1 });
        assert_eq!(starts(&frame), [0, 142, 284, 426, 568, 710, 852, 960]);
        let sine = [0, 23170, 32767, 23170, 0, -23170, -32767, -23170];
        let tone = std::array::from_fn(|i| sine[i % 8]);
        assert_eq!(expand(&tone), std::array::from_fn(|i| sine[i % 8]));
    }

    #[test]
    fn louder_partial_match_cannot_beat_a_quiet_exact_match() {
        let mut frame = [0; 1280];
        frame[..2].copy_from_slice(&[100, 1]);
        // The first dot is 100 times larger, but only the second window
        // contains the reference impulse without any trailing energy.
        assert_eq!(best(&frame, &frame[1..=HOP], 0, 0, 1), 1);
    }

    #[test]
    fn a_nearer_rounded_cosine_tie_cannot_beat_an_exact_match() {
        // AC8 adversary. The first candidate differs by one in 159 samples.
        // Rounding squared dot products and energy products to f64 hides it.
        let mut frame = [0; 1280];
        frame[..HOP - 1].fill(32766);
        frame[HOP - 1] = 1;
        frame[HOP..WIDTH - 1].fill(32767);
        frame[WIDTH - 1] = 1;
        assert_eq!(best(&frame, &frame[HOP..WIDTH], 0, 0, HOP), HOP);
    }

    #[test]
    fn seeded_noise_matches_ac8_starts_mix_and_anchors() {
        let mut state = 0x5263_5819_u32;
        let frame = std::array::from_fn(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as i32 - 32768) as i16
        });
        let expected = [0, 160, 320, 480, 640, 707, 867, 960];
        assert_eq!(starts(&frame), expected);
        let out = expand(&frame);
        assert_eq!(&out[..160], &frame[..160]);
        assert_eq!(&out[1280..], &frame[1120..]);
        for (i, pair) in expected.windows(2).enumerate() {
            for j in 0..160 {
                let a = f64::from(frame[pair[0] + 160 + j]);
                let b = f64::from(frame[pair[1] + j]);
                let interpolated = a + (b - a) * (j + 1) as f64 / 161.;
                assert_eq!(out[(i + 1) * 160 + j], interpolated.round() as i16);
            }
        }
    }

    #[test]
    fn linear_starts_at_zero_rounds_signed_values_and_holds_last_sample() {
        let ramp = std::array::from_fn(|i| 9 * i as i16 - 5000);
        let out = linear(&ramp);
        for (j, &sample) in out.iter().enumerate() {
            assert_eq!(sample, (8 * j as i16 - 5000).min(ramp[1279]));
        }
        let rails = std::array::from_fn(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX });
        assert_eq!(
            &linear(&rails)[..9],
            &[
                -32768, 25485, -18205, 10922, -3641, -3641, 10922, -18205, 25485
            ]
        );
    }
}
