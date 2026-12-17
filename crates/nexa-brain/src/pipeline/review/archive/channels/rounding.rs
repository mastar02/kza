//! AC10. Bound only the effect of rounding the same samples to S16. This
//! cannot certify speech, absence of other distortion or a better microphone.
use super::{FRAME, Paired};

const HALF: u128 = 1 << 31;

struct Bounds {
    low: u128,
    high: u128,
}

// Dividing the norm bounds sqrt(E) +/- sqrt(n)/2 by sqrt(n) gives
// sqrt(E/n) +/- 1/2 LSB. Represent RMS in units of 2^-32 LSB, rounding
// outwards. The original contrast already excluded empty classes.
fn rms(energy: u64, frames: u32) -> Bounds {
    let n = u128::from(frames) * u128::from(FRAME);
    let scaled = u128::from(energy) << 64;
    let floor = (scaled / n).isqrt();
    // Even an exact square after division may have discarded a remainder.
    // floor^2 * n <= scaled, so the reconstruction also fits in u128.
    let ceil = floor + u128::from(floor * floor * n != scaled);
    Bounds {
        low: floor.saturating_sub(HALF),
        high: ceil + HALF,
    }
}

pub(super) fn survives(pair: &Paired, candidate: usize) -> bool {
    let voice = pair.speech_energy.map(|e| rms(e, pair.voice));
    let floor = pair.floor_energy.map(|e| rms(e, pair.background));
    let rival = 1 - candidate;
    // Every validated RMS is at most 32768. Even with the half-step,
    // each Q32 endpoint is below 2^48. Touching intervals cannot decide.
    voice[candidate].low * floor[rival].low > voice[rival].high * floor[candidate].high
}

#[cfg(test)]
mod tests {
    use super::*;

    // Repeat each pair of absolute S16 codes in every frame of its class.
    // No samples need to be retained to calculate the totals.
    type Codes = [u64; 2];
    fn pair(speech: [Codes; 2], floor: [Codes; 2], [voice, background]: [u32; 2]) -> Paired {
        let energy = |[a, b]: Codes, frames| (a * a + b * b) * u64::from(frames * FRAME / 2);
        let near = |[a, b]: Codes, frames| {
            (u32::from(a >= 32_441) + u32::from(b >= 32_441)) * frames * (FRAME / 2)
        };
        let speech_energy = speech.map(|s| energy(s, voice));
        let floor_energy = floor.map(|s| energy(s, background));
        Paired {
            live: 0,
            frames: voice + background,
            voice,
            background,
            speech_energy,
            floor_energy,
            energy: std::array::from_fn(|i| speech_energy[i] + floor_energy[i]),
            clipped: std::array::from_fn(|i| near(speech[i], voice) + near(floor[i], background)),
            zero: std::array::from_fn(|i| {
                u32::from(speech_energy[i] == 0) * voice
                    + u32::from(floor_energy[i] == 0) * background
            }),
        }
    }

    #[test]
    fn weak_floor_can_change_the_sign_but_separated_floors_survive_in_either_order() {
        let speech = [[1024; 2]; 2];
        let weak = pair(speech, [[0, 1], [1, 1]], [2, 3]);
        assert_eq!(weak.contrast(), "live");
        assert_eq!(weak.rounding_contrast(), "indeterminate");
        for frames in [[1, 149], [149, 1], [1, 1]] {
            let mut strong = pair(speech, [[16; 2], [32; 2]], frames);
            assert_eq!(strong.rounding_contrast(), "live");
            strong.live = 1;
            assert_eq!(strong.rounding_contrast(), "other");
            let mut swapped = pair(speech, [[32; 2], [16; 2]], frames);
            swapped.live = 1;
            assert_eq!(swapped.rounding_contrast(), "live");
        }
    }

    #[test]
    fn neither_an_equal_sign_nor_touching_intervals_decide() {
        let equal = pair([[2; 2], [4; 2]], [[1; 2], [2; 2]], [1, 1]);
        assert_eq!(equal.contrast(), "equal");
        assert_eq!(equal.rounding_contrast(), "indeterminate");
        let mut touch = pair([[2; 2], [1; 2]], [[1; 2], [2; 2]], [1, 1]);
        assert_eq!(touch.contrast(), "live");
        assert_eq!(touch.rounding_contrast(), "indeterminate");
        // Replacing two codes of 2 by 0 and 3 adds one unit of energy.
        touch.speech_energy[0] += 1;
        touch.energy[0] += 1;
        assert_eq!(touch.rounding_contrast(), "live");
    }

    #[test]
    fn missing_class_zero_energy_and_near_limit_have_distinct_diagnostics() {
        let both = [[16; 2]; 2];
        let rail = [[32_768; 2]; 2];
        let zero = [[0; 2]; 2];
        assert_eq!(pair(rail, zero, [1, 0]).rounding_contrast(), "unclassified");
        assert_eq!(pair(rail, zero, [1, 1]).rounding_contrast(), "zero");
        for frames in [[1, 0], [0, 1]] {
            assert_eq!(pair(both, both, frames).rounding_contrast(), "unclassified");
        }
        for channel in [0, 1] {
            for (code, cause) in [
                (0, "zero"),
                (32_441, "clipped"),
                (32_767, "clipped"),
                (32_768, "clipped"),
            ] {
                let mut group = both;
                group[channel] = [code; 2];
                for (speech, floor) in [(group, both), (both, group)] {
                    assert_eq!(pair(speech, floor, [1, 1]).rounding_contrast(), cause);
                }
            }
        }
        let near = [[32_440; 2], [32_436; 2]];
        assert_eq!(
            pair(near, [near[1], near[0]], [75, 75]).rounding_contrast(),
            "live"
        );
        // A single near-limit code outside the classified frames is enough.
        let mut crop = pair(both, [[16; 2], [32; 2]], [1, 1]);
        assert_eq!(crop.rounding_contrast(), "live");
        crop.frames += 1;
        crop.energy[0] += 32_441_u64.pow(2);
        crop.clipped[0] += 1;
        crop.zero[1] += 1;
        assert_eq!(crop.contrast(), "live");
        assert_eq!(crop.rounding_contrast(), "clipped");
    }

    #[test]
    fn endpoints_round_outward_even_when_the_quotient_is_a_perfect_square() {
        assert_eq!(rms(1, 1).low, 0);
        let full = rms(u64::from(150 * FRAME) << 30, 150);
        assert_eq!(full.low, (1 << 47) - HALF);
        assert_eq!(full.high, (1 << 47) + HALF);
        let energy = 8_191_152_280_521;
        let n = u128::from(31 * FRAME);
        let scaled = u128::from(energy) << 64;
        let root = (scaled / n).isqrt();
        assert_eq!(root * root, scaled / n);
        assert_ne!(scaled % n, 0);
        assert_eq!(rms(energy, 31).high, root + HALF + 1);
    }

    #[test]
    fn every_decision_agrees_with_independent_per_sample_limits_on_small_codes() {
        // Exact extrema of the sum of squares in half-LSB units. The common
        // repetitions per class cancel. Unlike the implementation this oracle
        // knows the individual codes and can sometimes resolve more signs.
        let low =
            |[a, b]: Codes| (2 * a).saturating_sub(1).pow(2) + (2 * b).saturating_sub(1).pow(2);
        let high = |[a, b]: Codes| (2 * a + 1).pow(2) + (2 * b + 1).pow(2);
        // 15^4 combinations, excluding only the all-zero pair in each slot.
        let (mut stable, mut deferred) = (0, 0);
        for mut index in 0..15_u64.pow(4) {
            let codes: [Codes; 4] = std::array::from_fn(|_| {
                let digit = index % 15 + 1;
                index /= 15;
                [digit % 4, digit / 4]
            });
            let [a, b, c, d] = codes;
            let exact = if low(a) * low(d) > high(b) * high(c) {
                "live"
            } else if low(b) * low(c) > high(a) * high(d) {
                "other"
            } else {
                "indeterminate"
            };
            let result = pair([a, b], [c, d], [1, 2]).rounding_contrast();
            stable += usize::from(result != "indeterminate");
            deferred += usize::from(result == "indeterminate" && exact != result);
            if result != "indeterminate" || codes.iter().all(|[x, y]| x == y) {
                assert_eq!(result, exact, "{codes:?}");
            }
        }
        // Independent enumeration with the per-sample extrema above.
        // Avoid a vacuous green test if all nonconstant pairs abstain.
        assert_eq!((stable, deferred), (7454, 2336));
    }
}
