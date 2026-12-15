//! Experimental causal echo subtraction. Deliberately isolated from the
//! simulator, labels and scoring. The only state is past speaker output,
//! the estimated acoustic paths, and the output history's remaining life.

use nexa_audiod::dsp::FRAME_SAMPLES as N;

const HISTORY: usize = 8 * N;
const MIN_POWER: f32 = N as f32 * 0.002 * 0.002;

#[derive(Clone, Copy, Debug)]
struct Fit {
    start: usize,
    gain: f32,
    reflection: Option<(usize, f32)>,
}

impl Fit {
    fn estimate(self, history: &[f32], i: usize) -> f32 {
        self.gain * history[self.start + i]
            + self
                .reflection
                .map_or(0., |(start, gain)| gain * history[start + i])
    }

    fn residual(self, history: &[f32], input: &[f32], out: &mut [f32]) -> f32 {
        for (i, (x, y)) in input.iter().zip(out.iter_mut()).enumerate() {
            *y = *x - self.estimate(history, i);
        }
        dot(out, out)
    }
}

pub(super) struct Canceller {
    history: Vec<f32>,
    fit: Option<Fit>,
    blocks: usize,
}

impl Canceller {
    pub fn new() -> Self {
        Self {
            history: vec![0.; HISTORY],
            fit: None,
            blocks: 0,
        }
    }

    // One 80 ms microphone frame and, if present, the two 40 ms writes
    // completed in the PRECEDING block. Neither future output nor current
    // microphone samples influence the filter applied in this block.
    // Returns whether the history was live for timing attribution.
    pub fn process(&mut self, mic: &mut [f32], previous_output: Option<&[f32]>) -> bool {
        assert_eq!(mic.len(), N);
        if previous_output.is_none() && self.blocks == 0 {
            return false;
        }
        self.history.copy_within(N.., 0);
        let tail = &mut self.history[HISTORY - N..];
        if let Some(samples) = previous_output {
            resample(samples, tail);
            self.blocks = HISTORY / N;
        } else {
            self.blocks -= 1;
            tail.fill(0.);
            if self.blocks == 0 {
                self.fit = None;
                return false;
            }
        }

        let prior = self.fit;
        let mut residual = [0.; N];
        let after = prior.map(|model| model.residual(&self.history, mic, &mut residual));
        let before = dot(mic, mic);
        if after.is_some_and(|p| p > 1.5 * before + MIN_POWER) {
            // A path that injects output into silence is no longer reliable.
            self.fit = None;
        } else if before >= MIN_POWER && after.is_none_or(|p| p < 0.15 * before) {
            // Freeze adaptation during double-talk. Learn at the block
            // boundary only. Keep a reliable fit if no new one is found.
            if let Some(update) = identify(mic, &self.history, prior, before) {
                self.fit = Some(update);
            }
        }
        if prior.is_some() {
            for (x, y) in mic.iter_mut().zip(residual) {
                // A silent microphone or muted prefix must never be turned
                // into an inverted copy of the speaker by a stale estimate.
                if *x != 0. {
                    *x = y.clamp(-1., 1.);
                }
            }
        }
        true
    }
}

// Convert already committed 24 kHz speaker samples to 16 kHz.
// Half-sample interpolation uses neighbours in this packet only.
pub(super) fn resample(samples: &[f32], tail: &mut [f32]) {
    assert_eq!(samples.len(), N * 3 / 2);
    for (i, pair) in tail.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let k = 3 * i;
        pair[0] = samples[k];
        pair[1] = (9. * (samples[k + 1] + samples[k + 2])
            - samples[k]
            - samples.get(k + 3).copied().unwrap_or(samples[k + 2]))
            / 16.;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn coarse(signal: &[f32]) -> Vec<f32> {
    let mut previous = 0.;
    signal
        .as_chunks::<4>()
        .0
        .iter()
        .map(|[a, b, c, d]| {
            let mean = (a + b + c + d) * 0.25;
            let high = mean - 0.88 * previous;
            previous = mean;
            high
        })
        .collect()
}

// Find the strongest normalized correlation at 4 kHz and refine at the
// sample rate. Magnitude admits a polarity inversion. Bounds are indices
// into a sliding history, not time stamps supplied by the generator.
fn align(mic: &[f32], history: &[f32]) -> Option<usize> {
    let a = coarse(mic);
    let b = coarse(history);
    let probe = &a[1..];
    let power = dot(probe, probe);
    if power < 1e-8 || history.len() < N {
        return None;
    }
    let mut best = 0.45 * 0.45 * power;
    let mut offset = None;
    let mut energy = 0_f64;
    let square = |x: f32| f64::from(x).powi(2);
    for (i, window) in b[1..].windows(probe.len()).enumerate() {
        if i == 0 {
            energy = window.iter().copied().map(square).sum();
        } else {
            energy += square(window[window.len() - 1]) - square(b[i]);
        }
        if energy > 1e-8 {
            let value = dot(probe, window).powi(2) / energy as f32;
            if value > best {
                best = value;
                offset = Some(i * 4);
            }
        }
    }
    let at = offset?;
    let mut best = 0.70 * 0.70 * dot(mic, mic);
    let mut fine = None;
    for i in at.saturating_sub(5)..=(at + 5).min(history.len() - N) {
        let reference = &history[i..i + N];
        let value = dot(mic, reference).powi(2) / dot(reference, reference).max(1e-8);
        if value > best {
            best = value;
            fine = Some(i);
        }
    }
    fine
}

// Fit a direct path and optionally one later reflection. A second path
// needs independent evidence in the direct path's residual. Fit both
// amplitudes together to avoid attributing their overlap to the first tap.
fn identify(mic: &[f32], history: &[f32], prior: Option<Fit>, power: f32) -> Option<Fit> {
    let start = match prior {
        Some(p) => p.start,
        None => align(mic, history)?,
    };
    let direct = &history[start..start + N];
    let aa = dot(direct, direct);
    if aa < MIN_POWER {
        return None;
    }
    let ax = dot(direct, mic);
    let mut model = Fit {
        start,
        gain: ax / aa,
        reflection: None,
    };
    let mut residual = [0.; N];
    let left = model.residual(history, mic, &mut residual);
    if left > power * 0.15 {
        return None;
    }
    let next = prior
        .and_then(|m| m.reflection.map(|(s, _)| s))
        .or_else(|| {
            if start < 8 || left < 0.001 * power {
                return None;
            }
            let base = start.saturating_sub(N);
            align(&residual, &history[base..start + N - 8]).map(|n| base + n)
        });
    if let Some(offset) = next {
        let bounce = &history[offset..offset + N];
        let ab = dot(direct, bounce);
        let bb = dot(bounce, bounce);
        let bx = dot(bounce, mic);
        let determinant = aa * bb - ab * ab;
        if determinant > 0.1 * aa * bb && bb >= MIN_POWER {
            let primary = (ax * bb - bx * ab) / determinant;
            let other = (bx * aa - ax * ab) / determinant;
            if other.abs() < 0.55 * primary.abs() {
                model.gain = primary;
                model.reflection = Some((offset, other));
            }
        }
    }
    if !(0.025..=1.75).contains(&model.gain.abs()) {
        return None;
    }
    let error = model.residual(history, mic, &mut residual);
    if let Some(old) = prior {
        // Update only on a clean estimate. A first reflection can arrive
        // later than the frame where the direct path was acquired.
        if error > 0.015 * power || (old.reflection.is_some() && model.reflection.is_none()) {
            return None;
        }
        model.gain = 0.8 * old.gain + 0.2 * model.gain;
        if let (Some((_, a)), Some((s, b))) = (old.reflection, model.reflection) {
            model.reflection = Some((s, 0.8 * a + 0.2 * b));
        }
    } else if error > 0.075 * power {
        return None;
    }
    Some(model)
}

// These fixtures deliberately use other delays, levels and a second random
// source. Only the previous 24 kHz packet is supplied to the canceller.
pub(super) fn wave(mut state: u32) -> Vec<f32> {
    let mut fast = 0.;
    let mut slow = 0.;
    (0..24 * N)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            fast = 0.78 * fast + ((state >> 16) as f32 / 65536. - 0.5) * 0.1;
            slow = 0.65 * slow + 0.35 * fast;
            slow
        })
        .collect()
}

pub(super) fn speaker(wave: &[f32], n: usize) -> Vec<f32> {
    let mut data = Vec::with_capacity(3 * N / 2);
    for i in (n - 1) * N / 2..n * N / 2 {
        let a = wave[i * 2];
        let b = wave[i * 2 + 1];
        let c = wave.get(i * 2 + 2).copied().unwrap_or(b);
        data.extend([a, (a + 2. * b) / 3., (2. * b + c) / 3.]);
    }
    data
}

#[test]
fn estimates_other_delays_and_polarities_without_removing_double_talk() {
    let reply = wave(75);
    let voice = wave(17);
    for (lag, bounce, scale) in [(1597, 127, 0.46), (2721, 339, -0.61), (4979, 85, 0.58)] {
        let mut canceller = Canceller::new();
        let mut before = 0.;
        let mut after = 0.;
        for n in 1..24 {
            let packet = speaker(&reply, n);
            let mut mic = [0.; N];
            for (i, x) in mic.iter_mut().enumerate() {
                let t = n * N + i;
                let at = |delay| t.checked_sub(delay).map_or(0., |k| reply[k]);
                *x = scale * (at(lag) - 0.23 * at(lag + bounce));
                if n >= 16 {
                    before += *x * *x;
                    *x += voice[t];
                }
            }
            canceller.process(&mut mic, Some(&packet));
            if n >= 16 {
                for (i, x) in mic.iter().enumerate() {
                    after += (*x - voice[n * N + i]).powi(2);
                }
            }
        }
        assert!(
            before > 0. && after < 0.08 * before,
            "delay {lag}, error {after}/{before}"
        );
    }
}

#[test]
fn later_mic_samples_do_not_change_the_output_prefix_or_the_previous_fit() {
    let reply = wave(502);
    let mut a = Canceller::new();
    let mut b = Canceller::new();
    for n in 1..=6 {
        let packet = speaker(&reply, n);
        let mut x = reply[(n - 1) * N..n * N].to_vec();
        let mut y = x.clone();
        if n == 6 {
            y[N / 2..].fill(-0.9);
        }
        a.process(&mut x, Some(&packet));
        b.process(&mut y, Some(&packet));
        assert_eq!(x[..N / 2], y[..N / 2]);
        if n == 1 {
            assert_eq!(x[..], reply[..N]);
        } else {
            assert_ne!(x[..N / 2], reply[(n - 1) * N..(n - 1) * N + N / 2]);
        }
    }
}

#[test]
fn silence_never_learns_a_path_and_output_history_expires_completely() {
    let reply = wave(41);
    let independent = wave(29);
    let mut filter = Canceller::new();
    let mut zero = [0.; N];
    assert!(!filter.process(&mut zero, None));
    for n in 1..=6 {
        let packet = speaker(&reply, n);
        filter.process(&mut zero, Some(&packet));
        assert_eq!(zero, [0.; N]);
        let mut mic = independent[..N].to_vec();
        filter.process(&mut mic, Some(&packet));
        assert_eq!(mic[..], independent[..N]);
        assert!(filter.fit.is_none());
    }
    let mut training = reply[..N].to_vec();
    filter.process(&mut training, Some(&speaker(&reply, 1)));
    assert!(filter.fit.is_some());
    filter.process(&mut zero, Some(&speaker(&reply, 2)));
    assert_eq!(zero, [0.; N]);
    for _ in 0..HISTORY / N {
        let mut empty = [0.; N];
        filter.process(&mut empty, None);
    }
    assert!(filter.fit.is_none() && filter.history.iter().all(|&x| x == 0.));
    let mut next = independent[..N].to_vec();
    assert!(!filter.process(&mut next, None));
    assert_eq!(next[..], independent[..N]);
}
