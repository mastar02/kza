//! WA587. Compare two isolated detectors on the same BA1 frame clock.
//! RMS matching uses this complete frame. There is no lookahead or EOF flush.
use super::{Case, Context, FRAME, SHA256, Serialize, WakeEngine, Write, hex};

#[derive(Serialize)]
struct Row<'a> {
    id: &'a str,
    sha256: &'a str,
    samples: usize,
    silent: Vec<usize>,
    bypass: Vec<usize>,
    primary40: Vec<usize>,
    primary55: Vec<usize>,
    emphasized40: Vec<usize>,
    emphasized55: Vec<usize>,
    pcm_sha256: String,
    trace_sha256: String,
}

#[derive(Debug, Eq, PartialEq)]
enum Mode {
    Silent,
    Bypass,
    Emphasized,
}

// The integer bounds below assume exactly 80 ms of 16 kHz S16.
const _: () = assert!(FRAME == 1_280);

// d = 2*x - previous, so the factor of two cancels in the RMS ratio.
// Both integer energies fit in 44 bits. |y| <= sqrt(input) < 2^21.
// Approximate the lower neighbor once, then compare the squared midpoint
// exactly (under 2^90). Even crossing an integer through f64 rounding places
// that same integer among the two candidates. Half ties choose the even one.
fn rounded(d: i32, input: i64, filtered: i64, scale: f64) -> Option<i16> {
    let lo = (f64::from(d.abs()) * scale) as i64;
    let lhs = i128::from(4 * i64::from(d).pow(2)) * i128::from(input);
    let rhs = i128::from((2 * lo + 1).pow(2)) * i128::from(filtered);
    let magnitude = lo + i64::from(lhs > rhs || (lhs == rhs && lo % 2 != 0));
    i16::try_from(if d < 0 { -magnitude } else { magnitude }).ok()
}

fn transform(src: &[i16; FRAME], mut prev: i16) -> (Mode, [i16; FRAME]) {
    let mut input = 0_i64;
    let mut filtered = 0_i64;
    let diff = src.map(|x| {
        let d = 2 * i32::from(x) - i32::from(prev);
        prev = x;
        input += i64::from(x).pow(2);
        filtered += i64::from(d).pow(2);
        d
    });
    if input == 0 {
        return (Mode::Silent, *src);
    }
    assert!(filtered > 0);
    let scale = (input as f64 / filtered as f64).sqrt();
    let mut dst = [0; FRAME];
    for (sample, d) in dst.iter_mut().zip(diff) {
        let Some(y) = rounded(d, input, filtered, scale) else {
            return (Mode::Bypass, *src);
        };
        *sample = y;
    }
    (Mode::Emphasized, dst)
}

pub(super) fn write_row(
    case: &Case,
    pcm: &[f32],
    models: &mut [impl WakeEngine; 2],
    out: &mut dyn Write,
) {
    let (frames, tail) = pcm.as_chunks::<FRAME>();
    assert!(!frames.is_empty() && tail.is_empty() && pcm.len() == case.samples);
    let [primary, emphasized] = models;
    primary.reset();
    emphasized.reset();
    let mut prev = 0;
    let mut audio = Context::new(&SHA256);
    let mut trace = Context::new(&SHA256);
    let mut row = Row {
        id: &case.id,
        sha256: &case.sha256,
        samples: case.samples,
        silent: vec![],
        bypass: vec![],
        primary40: vec![],
        primary55: vec![],
        emphasized40: vec![],
        emphasized55: vec![],
        pcm_sha256: String::new(),
        trace_sha256: String::new(),
    };
    for (i, frame) in frames.iter().enumerate() {
        let src = frame.map(|x| {
            let raw = x * 32768.;
            let sample = raw as i16;
            assert_eq!(f32::from(sample), raw);
            sample
        });
        let (mode, dst) = transform(&src, prev);
        // Every frame contributes its last ORIGINAL sample, even on bypass.
        prev = src[FRAME - 1];
        match mode {
            Mode::Silent => row.silent.push(i),
            Mode::Bypass => row.bypass.push(i),
            Mode::Emphasized => (),
        }
        // Per frame: two full S16LE blocks and two f32le scores, original first.
        for block in [&src, &dst] {
            audio.update(block.map(i16::to_le_bytes).as_flattened());
        }
        let p = primary.wake_score(frame).unwrap();
        let e = match mode {
            Mode::Emphasized => emphasized.wake_score(&dst.map(|x| f32::from(x) / 32768.)),
            Mode::Silent | Mode::Bypass => emphasized.wake_score(frame),
        }
        .unwrap();
        for score in [p, e] {
            assert!((0.0..=1.0).contains(&score), "invalid probability");
            trace.update(&score.to_le_bytes());
        }
        if p >= 0.40 {
            row.primary40.push(i);
        }
        if p >= 0.55 {
            row.primary55.push(i);
        }
        if e >= 0.40 {
            row.emphasized40.push(i);
        }
        if e >= 0.55 {
            row.emphasized55.push(i);
        }
    }
    row.pcm_sha256 = hex(audio.finish().as_ref());
    row.trace_sha256 = hex(trace.finish().as_ref());
    serde_json::to_writer(out, &row).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_audiod::traits::AudioError;
    use ring::digest::digest;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    // Integer oracle: derive the second energy by lag-one correlation.
    // floor(2*|y|) and the exact remainder determine the nearest integer
    // without any floating point, even at either asymmetric S16 limit.
    fn oracle(src: &[i16; FRAME], prev: i16) -> (Mode, [i16; FRAME]) {
        let x = src.map(i128::from);
        let before = |i: usize| if i == 0 { i128::from(prev) } else { x[i - 1] };
        let energy = x.iter().map(|v| v * v).sum::<i128>();
        if energy == 0 {
            return (Mode::Silent, *src);
        }
        let corr = (0..FRAME).map(|i| x[i] * before(i)).sum::<i128>();
        let denom = 5 * energy + before(0).pow(2) - x[FRAME - 1].pow(2) - 4 * corr;
        let mut out = [0; FRAME];
        for (i, sample) in out.iter_mut().enumerate() {
            let d = 2 * x[i] - before(i);
            let num = (2 * d).pow(2) * energy;
            let half_units = (num / denom).isqrt();
            let tie = half_units.pow(2) * denom == num;
            let nearest = if tie && half_units % 4 == 1 {
                half_units / 2
            } else {
                (half_units + 1) / 2
            };
            let Ok(v) = i16::try_from(nearest * d.signum()) else {
                return (Mode::Bypass, *src);
            };
            *sample = v;
        }
        (Mode::Emphasized, out)
    }

    fn ties(t: i16) -> [i16; FRAME] {
        let mut src = [0; FRAME];
        src[FRAME - 6..].copy_from_slice(&[-t, -t, -t, t, 0, 4096]);
        src
    }

    #[test]
    fn ties_are_even_and_only_a_rounded_overflow_bypasses_the_whole_frame() {
        for t in [1, -1] {
            let (mode, y) = transform(&ties(t), 0);
            assert_eq!(mode, Mode::Emphasized);
            assert_eq!(y[FRAME - 6..], [-t, 0, 0, 2 * t, 0, 4096]);
        }
        // +/-32767.5 both round away from zero. Only -32768 fits.
        let (mode, y) = transform(&ties(-21845), 0);
        assert_eq!(mode, Mode::Emphasized);
        assert_eq!(y[FRAME - 3], i16::MIN);
        // Just past each rail before rounding, still representable afterwards.
        for (t, peak, limit) in [(21845, 1, i16::MAX), (-21846, 600, i16::MIN)] {
            let mut src = ties(t);
            src[1] = peak;
            let (mode, y) = transform(&src, 0);
            assert_eq!(mode, Mode::Emphasized);
            assert_eq!(y[FRAME - 3], limit);
        }
        for t in [21845, -21846] {
            let src = ties(t);
            assert_eq!(transform(&src, 0), (Mode::Bypass, src));
        }
    }

    #[test]
    fn half_lsb_neighbors_at_both_rails_take_opposite_tie_decisions() {
        let mut positive = ties(21845);
        // WA598: adjacent equal pairs set lag-one correlation, isolated
        // pulses add energy. At zero perturbation the ratio is 65537/131006
        // and d[1] = -65503, so y[1] is exactly -32768.5.
        let mut negative = [0_i16; FRAME];
        negative[..3].copy_from_slice(&[1, -32751, 0]);
        let mut next = 3;
        for level in [32751; 4].into_iter().chain([4737, 37, 4, 1, 1]) {
            negative[next..next + 2].fill(-level);
            next += 3;
        }
        for level in [32751; 6].into_iter().chain([32343, 150, 14, 1, 1, 1]) {
            negative[next] = -level;
            next += 2;
        }

        // Perturb one other S16 sample in each frame. Check which side
        // of the midpoint we actually reached, without floating point.
        for side in [-1_i16, 0, 1] {
            positive[FRAME - 2] = side;
            negative[next - 1] = -side;
            for (src, at, rail) in [(&positive, FRAME - 3, i16::MAX), (&negative, 1, i16::MIN)] {
                let x = src.map(i128::from);
                let energy = x.iter().map(|v| v * v).sum::<i128>();
                let power = (2 * x[0]).pow(2)
                    + x.windows(2).map(|w| (2 * w[1] - w[0]).pow(2)).sum::<i128>();
                let d = 2 * x[at] - x[at - 1];
                let midpoint = 2 * i128::from(rail).abs() + 1;
                let delta = (2 * d).pow(2) * energy - midpoint.pow(2) * power;
                assert_eq!(delta.signum(), i128::from(side));
                let expected = oracle(src, 0);
                if side < 0 || (side == 0 && rail == i16::MIN) {
                    assert_eq!(expected.0, Mode::Emphasized);
                    assert_eq!(expected.1[at], rail);
                } else {
                    assert_eq!(expected, (Mode::Bypass, *src));
                }
                assert_eq!(transform(src, 0), expected, "rail {rail} side {side}");
            }
        }
    }

    #[test]
    fn independent_integer_oracle_checks_every_sample_and_both_extremes() {
        let mut seed = 19_u32;
        let mut prev = i16::MIN;
        let mut changed = 0;
        let mut bypass = 0;
        for j in 0..144 {
            let src = std::array::from_fn(|i| match j {
                0 => 0,
                1 => i16::MIN,
                2 => i16::MAX,
                3 => {
                    if i % 2 == 0 {
                        i16::MIN
                    } else {
                        i16::MAX
                    }
                }
                4..=55 => ((j - 4) * FRAME + i) as i16,
                _ => {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 16) as i16) >> (j % 8)
                }
            });
            let result = transform(&src, prev);
            assert_eq!(result, oracle(&src, prev), "frame {j}");
            changed += usize::from(result.1 != src);
            bypass += usize::from(result.0 == Mode::Bypass);
            prev = src[FRAME - 1];
        }
        assert!(changed > 70 && bypass > 5);
    }

    #[derive(Default)]
    struct Probe {
        scores: Vec<f32>,
        samples: Vec<f32>,
        resets: usize,
    }

    impl WakeEngine for Probe {
        fn reset(&mut self) {
            self.samples.clear();
            self.resets += 1;
        }

        fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
            assert_eq!(samples.len(), FRAME);
            let index = self.samples.len() / FRAME;
            self.samples.extend_from_slice(samples);
            self.scores
                .get(index)
                .copied()
                .ok_or(AudioError::Unavailable)
        }
    }

    fn case(samples: usize) -> Case {
        Case {
            id: "synthetic".into(),
            sha256: "test".into(),
            samples,
        }
    }

    #[test]
    fn both_clocks_bind_scores_pcm_and_raw_history_across_silence_bypass_and_resets() {
        let mut impulse = [0; FRAME];
        impulse[FRAME - 1] = 237;
        let blocks = [ties(21845), impulse, [0; FRAME], impulse, ties(17)];
        let mut input: Vec<_> = blocks
            .as_flattened()
            .iter()
            .map(|&x| f32::from(x) / 32768.)
            .collect();
        input[FRAME * 2 + 4] = -0.;
        let mut bytes = vec![];
        let mut expected = vec![];
        for (i, src) in blocks.iter().enumerate() {
            let previous = if i == 0 { 0 } else { blocks[i - 1][FRAME - 1] };
            let dst = oracle(src, previous).1;
            bytes.extend(src.iter().chain(&dst).flat_map(|v| v.to_le_bytes()));
            expected.extend(dst.map(|y| f32::from(y) / 32768.));
        }
        assert_ne!(expected[FRAME], 0.); // Last raw sample on bypass.
        assert_eq!(expected[3 * FRAME], 0.); // A silent frame clears it.
        let p = [0.40_f32.next_down(), 0.40, 0.55_f32.next_down(), 0.55, 1.];
        let e = [1., 0.55_f32.next_down(), 0.40, 0.40_f32.next_down(), 0.55];
        let votes: Vec<_> = p
            .into_iter()
            .zip(e)
            .flat_map(|(a, b)| a.to_le_bytes().into_iter().chain(b.to_le_bytes()))
            .collect();
        let pcm = hex(digest(&SHA256, &bytes).as_ref());
        let scores = hex(digest(&SHA256, &votes).as_ref());
        let wire = format!(
            concat!(
                r#"{{"id":"synthetic","sha256":"test","samples":{},"silent":[2],"bypass":[0],"#,
                r#""primary40":[1,2,3,4],"primary55":[3,4],"emphasized40":[0,1,2,4],"#,
                r#""emphasized55":[0,4],"pcm_sha256":"{}","trace_sha256":"{}"}}"#
            ),
            input.len(),
            pcm,
            scores
        );
        let mut models = [p, e].map(|scores| Probe {
            scores: scores.to_vec(),
            ..Default::default()
        });
        for run in 1..=2 {
            let mut out = vec![];
            write_row(&case(input.len()), &input, &mut models, &mut out);
            assert_eq!(out, wire.as_bytes());
            assert!(models.iter().all(|m| m.resets == run));
            assert_eq!(models[0].samples, input);
            assert_eq!(models[1].samples, expected);
            for model in &models {
                assert_eq!(model.samples[FRAME * 2 + 4].to_bits(), (-0.0_f32).to_bits());
            }
        }
    }

    #[test]
    fn signed_zero_scores_contribute_their_original_bits_in_both_lanes() {
        let mut models = [[0., -0., 0., -0.], [0., 0., -0., -0.]].map(|scores| Probe {
            scores: scores.to_vec(),
            ..Default::default()
        });
        let mut out = vec![];
        write_row(&case(4 * FRAME), &[0.; 4 * FRAME], &mut models, &mut out);
        let row: serde_json::Value = serde_json::from_slice(&out).unwrap();
        // Each pair occupies 8 bytes. Only the sign bytes of -0 are nonzero.
        let mut bytes = [0u8; 32];
        for i in [11, 23, 27, 31] {
            bytes[i] = 0x80;
        }
        assert_eq!(row["trace_sha256"], hex(digest(&SHA256, &bytes).as_ref()));
        for key in ["primary40", "primary55", "emphasized40", "emphasized55"] {
            assert_eq!(row[key], serde_json::json!([]));
        }
    }

    #[test]
    fn invalid_clock_samples_or_last_scores_cannot_write_a_partial_row() {
        let reject = |samples: usize, pcm: &[f32], scores: [Vec<f32>; 2]| {
            let mut out = vec![];
            let mut models = scores.map(|scores| Probe {
                scores,
                ..Default::default()
            });
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    write_row(&case(samples), pcm, &mut models, &mut out);
                }))
                .is_err()
            );
            assert!(out.is_empty());
        };
        let good = [vec![0.; 2], vec![0.; 2]];
        let mut pcm = [0.; FRAME * 2];
        for n in [0, FRAME * 2 - 1] {
            reject(n, &pcm[..n], good.clone());
        }
        reject(FRAME, &pcm, good.clone());
        for side in 0..2 {
            for value in [
                None,
                Some(0.0_f32.next_down()),
                Some(-0.01),
                Some(1.0_f32.next_up()),
                Some(1.01),
                Some(f32::NAN),
                Some(f32::INFINITY),
            ] {
                let mut scores = good.clone();
                scores[side].truncate(1);
                scores[side].extend(value);
                reject(pcm.len(), &pcm, scores);
            }
        }
        for value in [1., -1.1, 0.5 / 32768., f32::NAN, f32::NEG_INFINITY] {
            pcm[FRAME * 2 - 1] = value;
            reject(pcm.len(), &pcm, good.clone());
        }
    }
}
