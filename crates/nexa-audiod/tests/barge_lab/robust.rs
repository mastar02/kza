//! Experimental causal matching pursuit with residual echo suppression.
//! Keep no microphone history, score no utterance and consult no simulator state.

use super::sparse::{resample, speaker, wave};
use nexa_audiod::dsp::FRAME_SAMPLES as N;

const HISTORY: usize = 8 * N;
const LAST: usize = HISTORY - N;
const POWER_FLOOR: f32 = N as f32 * 0.002 * 0.002;
const MAX_PATHS: usize = 10;

// Fractional delay from two neighbouring samples, with a signed gain.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Path {
    at: usize,
    a: f32,
    b: f32,
}

impl Path {
    fn gain(self) -> f32 {
        self.a + self.b
    }

    fn apply(self, history: &[f32], block: &mut [f32], sign: f32) {
        let samples = &history[self.at..=self.at + N];
        for (i, y) in block.iter_mut().enumerate() {
            *y += sign * (self.a * samples[i] + self.b * samples[i + 1]);
        }
    }
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut sum = 0.;
    let mut i = 0;
    while i < x.len() {
        sum += x[i] * y[i];
        i += 1;
    }
    sum
}

fn energy(x: &[f32]) -> f32 {
    dot(x, x)
}

// A local least-squares fit at 16 kHz. Accept a subsample correction
// only when both coefficients have the same sign. Otherwise keep the
// best integer lag rather than extrapolating from two similar columns.
fn refine(x: &[f32], history: &[f32], center: usize, radius: usize) -> (Path, f32) {
    let mut path = Path {
        at: 0,
        a: 0.,
        b: 0.,
    };
    let mut explained = 0.;
    let mut prev = None;
    for i in center.saturating_sub(radius)..=(center + radius).min(LAST) {
        let y = &history[i..i + N];
        let yy = energy(y);
        let xy = dot(x, y);
        if yy >= POWER_FLOOR {
            let gain = xy / yy;
            if gain * xy > explained {
                explained = gain * xy;
                path = if i == LAST {
                    Path {
                        at: i - 1,
                        a: 0.,
                        b: gain,
                    }
                } else {
                    Path {
                        at: i,
                        a: gain,
                        b: 0.,
                    }
                };
            }
            if let Some((zz, xz)) = prev {
                let yz = dot(y, &history[i - 1..i - 1 + N]);
                let det = yy * zz - yz * yz;
                if det > 0.005 * yy * zz {
                    let a = (xz * yy - xy * yz) / det;
                    let b = (xy * zz - xz * yz) / det;
                    if a * b >= 0. && a * xz + b * xy > explained {
                        explained = a * xz + b * xy;
                        path = Path { at: i - 1, a, b };
                    }
                }
            }
        }
        prev = Some((yy, xy));
    }
    (path, explained)
}

fn whiten(samples: &[f32]) -> Vec<f32> {
    let mut last = 0.;
    samples
        .as_chunks::<4>()
        .0
        .iter()
        .map(|[a, b, c, d]| {
            let mean = (a + b + c + d) * 0.25;
            let high = mean - 0.90 * last;
            last = mean;
            high
        })
        .collect()
}

// Rank delays with a 4 kHz probe. The winning delay must explain
// the full 16 kHz block before it can become a path. Bound the search
// behind the strongest path, and prefer recent output in exact ties.
fn discover(
    x: &[f32],
    history: &[f32],
    reference: &[f32],
    paths: &[Path],
    dense: bool,
) -> Option<Path> {
    let probe = whiten(x);
    let (begin, end) = match paths.first() {
        None => (0, LAST),
        Some(first) => (first.at.saturating_sub(3 * N), first.at.saturating_sub(4)),
    };
    let mut best = 0.;
    let mut lag = 0;
    // The denser probe reduces confusion between repeated pitches.
    let (start, stride) = if dense { (1, 1) } else { (2, 4) };
    for offset in (begin / 4..=end / 4).rev() {
        let y = &reference[offset..offset + N / 4];
        let mut xy = 0.;
        let mut yy = 0.;
        let mut i = start;
        while i < probe.len() {
            xy += probe[i] * y[i];
            yy += y[i] * y[i];
            i += stride;
        }
        if yy > 1e-8 && xy * xy > best * yy {
            best = xy * xy / yy;
            lag = 4 * offset;
        }
    }
    if best == 0. {
        return None;
    }
    let (path, explained) = refine(x, history, lag, 5);
    let gain = path.gain().abs();
    let power = energy(x);
    if let Some(direct) = paths.first() {
        let relative = gain / direct.gain().abs();
        if explained < 0.14 * power
            || !(0.025..0.70).contains(&relative)
            || paths.iter().any(|p| p.at.abs_diff(path.at) <= 4)
        {
            return None;
        }
    } else if explained < 0.55 * power || !(0.025..=1.75).contains(&gain) {
        return None;
    }
    Some(path)
}

// Coordinate descent with a local delay correction for drift.
// Bound gain changes and never flip polarity during tracking.
fn track(
    paths: &mut [Path],
    history: &[f32],
    residual: &mut [f32],
    ratio: std::ops::RangeInclusive<f32>,
) {
    for path in paths {
        path.apply(history, residual, 1.);
        let (update, _) = refine(residual, history, path.at, 2);
        if ratio.contains(&(update.gain() / path.gain())) {
            *path = update;
        }
        path.apply(history, residual, -1.);
    }
}

// A new independent voice raises residual power. Once a path is learned,
// do not let a poor new fit teach the suppressor to erase that voice. A
// relocated direct path has already passed the full reacquisition test.
fn guarded_uncertainty(
    prior: &[Path],
    proposal: &[Path],
    last_error: f32,
    prediction_error: f32,
    fit_error: f32,
) -> Option<f32> {
    let direct = proposal[0];
    let same = prior.first().is_some_and(|p| p.at.abs_diff(direct.at) <= 8);
    if same && last_error < 0.03 && fit_error > (2.5 * last_error).max(0.022) {
        return None;
    }
    // Even a small fitted residual can be misleading immediately after
    // a large correction. Raise the bound in a reverberant or unstable room.
    let correction = if same {
        prediction_error - fit_error
    } else {
        0.
    };
    let reflections =
        proposal[1..].iter().map(|p| p.gain().powi(2)).sum::<f32>() / direct.gain().powi(2);
    Some(
        (3. * fit_error)
            .max(1.25 * correction)
            .max(0.32 * reflections)
            .clamp(0.003, 0.36),
    )
}

// Measure the previous model on a block it has never seen. A good fit on
// one block alone can miss the arrival of later reflections. A prediction
// that injects energy or a jump beyond the tracking radius invalidates it.
#[derive(Clone, Copy)]
struct Alignment {
    verified: bool,
    scale: f32,
}

impl Default for Alignment {
    fn default() -> Self {
        Self {
            verified: false,
            scale: 1.,
        }
    }
}

impl Alignment {
    fn forecast(&mut self, error: f32) {
        if error > 1.5 {
            *self = Self::default();
        } else if error < 0.09 {
            self.verified = true;
        }
    }

    fn accept(&mut self, prior: &[Path], new: Path, prediction: f32, uncertainty: f32) {
        if prior.first().is_none_or(|p| p.at.abs_diff(new.at) > 2) {
            *self = Self::default();
        } else {
            // Ease suppression smoothly only if both the prior prediction
            // and the current estimate are precise.
            self.scale = (prediction / 0.025).max(uncertainty / 0.04).min(1.).powi(3);
        }
    }
}

#[derive(Clone, Copy)]
struct Gate {
    decay: f32,
    tail: f32,
    divergence: f32,
    bound: f32,
}

// Short running powers distinguish near speech from the expected modelling
// error. A slower peak keeps the late tail of a loud echo out of the VAD.
// No lookahead: even a partial frame is conditioned only on its own prefix.
#[derive(Default)]
struct Envelope {
    raw: f32,
    echo: f32,
    peak: f32,
    left: f32,
}

impl Envelope {
    fn suppress(&mut self, raw: f32, residual: f32, gate: Gate) -> f32 {
        let predicted = raw - residual;
        self.raw += 0.012 * (raw * raw - self.raw);
        self.echo += 0.012 * (predicted * predicted - self.echo);
        self.left += 0.012 * (residual * residual - self.left);
        self.peak = self.echo.max(self.peak * gate.decay);
        if raw == 0. || self.left > self.raw * gate.divergence {
            // Never inject an inverted reference into silence. A diverging
            // estimate should leave the original echo available to the veto.
            return raw;
        }
        let expected = gate.bound * (self.echo + gate.tail * self.peak);
        let keep = ((self.left - expected) / expected.max(1e-10)).clamp(0., 1.);
        (residual * keep).clamp(-1., 1.)
    }
}

// Only the post-trial diagnostic replay supplies this observer. The filter
// keeps its own prior fit on rejection. We need only the competing paths,
// valid until the end of exactly one more microphone block.
#[derive(Default)]
pub(super) struct Motion {
    alternative: Vec<Path>,
    block: usize,
    pub rejected: usize,
    pub proposed: usize,
    pub checked: usize,
    pub warnings: usize,
    pub first_check: Option<usize>,
    pub first_warning: Option<usize>,
    pub elapsed: std::time::Duration,
}

impl Motion {
    fn halves(prediction: f32, error: f32) -> bool {
        prediction.is_finite() && prediction > 0. && (0.0..=0.5 * prediction).contains(&error)
    }

    fn reject(&mut self, paths: &[Path], prediction: f32, error: f32) {
        let start = std::time::Instant::now();
        self.rejected += 1;
        if Self::halves(prediction, error) {
            self.alternative.extend_from_slice(paths);
            self.proposed += 1;
        }
        self.elapsed += start.elapsed();
    }

    fn check(&mut self, raw: &[f32; N], history: &[f32], prediction: f32) {
        if self.alternative.is_empty() {
            return;
        }
        let start = std::time::Instant::now();
        if prediction.is_finite() && prediction > 0. {
            let mut residual = *raw;
            for path in &self.alternative {
                path.apply(history, &mut residual, -1.);
            }
            self.checked += 1;
            self.first_check.get_or_insert(self.block);
            if Self::halves(prediction, energy(&residual)) {
                self.warnings += 1;
                self.first_warning.get_or_insert(self.block);
            }
        }
        self.alternative.clear();
        self.elapsed += start.elapsed();
    }
}

pub(super) struct Canceller {
    history: Vec<f32>,
    blocks: usize,
    paths: Vec<Path>,
    envelope: Envelope,
    uncertainty: f32,
    guarded: bool,
    last_error: f32,
    alignment: Option<Alignment>,
}

impl Canceller {
    pub fn new() -> Self {
        Self {
            history: vec![0.; HISTORY],
            blocks: 0,
            paths: Vec::with_capacity(MAX_PATHS),
            envelope: Envelope::default(),
            uncertainty: 0.,
            guarded: false,
            last_error: 1.,
            alignment: None,
        }
    }

    pub fn guarded() -> Self {
        Self {
            guarded: true,
            ..Self::new()
        }
    }

    pub fn is_guarded(&self) -> bool {
        self.guarded
    }

    pub fn predictive() -> Self {
        Self {
            alignment: Some(Alignment::default()),
            ..Self::guarded()
        }
    }

    pub fn is_predictive(&self) -> bool {
        self.alignment.is_some()
    }

    fn gate(&self) -> Gate {
        let mut gate = Gate {
            decay: if self.guarded { 0.9993 } else { 0.9985 },
            tail: if self.guarded { 0.32 } else { 0.12 },
            divergence: 1.25,
            bound: self.uncertainty,
        };
        if let Some(alignment) = self.alignment {
            if alignment.verified {
                gate.bound *= alignment.scale;
                gate.divergence += 1.25 * (1. - alignment.scale);
            } else {
                gate.bound = gate.bound.max(0.22);
                gate.tail = 0.45;
            }
        }
        gate
    }

    pub fn process(&mut self, mic: &mut [f32], previous_output: Option<&[f32]>) -> bool {
        self.process_inner(mic, previous_output, None)
    }

    pub(super) fn observe(
        &mut self,
        mic: &mut [f32],
        previous_output: Option<&[f32]>,
        motion: &mut Motion,
    ) {
        assert!(self.is_predictive());
        motion.block += 1;
        if !self.process_inner(mic, previous_output, Some(motion)) {
            motion.alternative.clear();
        }
    }

    fn process_inner(
        &mut self,
        mic: &mut [f32],
        previous_output: Option<&[f32]>,
        motion: Option<&mut Motion>,
    ) -> bool {
        assert_eq!(mic.len(), N);
        if previous_output.is_none() && self.blocks == 0 {
            return false;
        }
        self.history.copy_within(N.., 0);
        let tail = &mut self.history[LAST..];
        if let Some(samples) = previous_output {
            resample(samples, tail);
            self.blocks = HISTORY / N;
        } else {
            tail.fill(0.);
            self.blocks -= 1;
            if self.blocks == 0 {
                self.paths.clear();
                self.envelope = Envelope::default();
                self.uncertainty = 0.;
                self.last_error = 1.;
                self.alignment = self.alignment.map(|_| Alignment::default());
                return false;
            }
        }
        // Subtract the previous fit, commit every sample, then learn.
        let mut raw = [0.; N];
        raw.copy_from_slice(mic);
        let mut residual = raw;
        if !self.paths.is_empty() {
            for path in &self.paths {
                path.apply(&self.history, &mut residual, -1.);
            }
            let gate = self.gate();
            for (x, r) in mic.iter_mut().zip(&residual) {
                *x = self.envelope.suppress(*x, *r, gate);
            }
        }
        self.learn(&raw, residual, motion);
        true
    }

    fn learn(&mut self, raw: &[f32; N], mut residual: [f32; N], mut motion: Option<&mut Motion>) {
        let power = energy(raw);
        if power < POWER_FLOOR {
            if let Some(observer) = motion {
                observer.alternative.clear();
            }
            return;
        }
        let mut reference = None;
        let prior = self.guarded.then(|| self.paths.clone());
        let prediction = energy(&residual);
        if let Some(observer) = motion.as_deref_mut() {
            observer.check(raw, &self.history, prediction);
        }
        if let Some(alignment) = &mut self.alignment {
            alignment.forecast(prediction / power);
        }
        if self.paths.is_empty() || prediction > 0.45 * power {
            // This can be independent speech or a sudden room change. Freeze
            // unless a new reference alone explains most of the input.
            let coarse = reference.insert(whiten(&self.history));
            let Some(path) = discover(raw, &self.history, coarse, &[], self.guarded) else {
                return;
            };
            self.paths.clear();
            self.paths.push(path);
            residual = *raw;
            path.apply(&self.history, &mut residual, -1.);
        } else {
            track(&mut self.paths, &self.history, &mut residual, 0.72..=1.30);
        }
        // Limit fresh reflections per block. Only search when the current
        // fit leaves measurable energy in the microphone.
        let budget = if self.guarded { 5 } else { 2 };
        for _ in 0..budget {
            if self.paths.len() >= MAX_PATHS || energy(&residual) < 0.002 * power {
                break;
            }
            let coarse = reference.get_or_insert_with(|| whiten(&self.history));
            let Some(path) = discover(&residual, &self.history, coarse, &self.paths, self.guarded)
            else {
                break;
            };
            self.paths.push(path);
            path.apply(&self.history, &mut residual, -1.);
        }
        if let Some(prior) = prior {
            if self.paths.len() > 1 {
                track(&mut self.paths, &self.history, &mut residual, 0.62..=1.50);
            }
            let fit = energy(&residual);
            let error = fit / power;
            if let Some(bound) = guarded_uncertainty(
                &prior,
                &self.paths,
                self.last_error,
                prediction / power,
                error,
            ) {
                self.last_error = error;
                self.uncertainty = bound;
                if let Some(alignment) = &mut self.alignment {
                    alignment.accept(&prior, self.paths[0], prediction / power, bound);
                }
            } else {
                if let Some(observer) = motion {
                    observer.reject(&self.paths, prediction, fit);
                }
                self.paths = prior;
            }
        } else {
            self.uncertainty = (3. * energy(&residual) / power).clamp(0.022, 0.36);
        }
    }
}

#[test]
fn first_fit_does_not_expose_a_late_reflection() {
    let reply = wave(5_332);
    let mut first = Canceller::guarded();
    let mut second = Canceller::predictive();
    for n in 1..=2 {
        let packet = speaker(&reply, n);
        let mut x = reply[(n - 1) * N..n * N].to_vec();
        for (i, sample) in x.iter_mut().enumerate() {
            if let Some(t) = (n * N + i).checked_sub(2 * N + 101) {
                *sample += 0.24 * reply[t];
            }
        }
        let mut y = x.clone();
        first.process(&mut x, Some(&packet));
        second.process(&mut y, Some(&packet));
        if n == 1 {
            assert!(!second.alignment.unwrap().verified);
            assert!(!second.paths.is_empty());
        } else {
            assert!(energy(&x) > POWER_FLOOR && energy(&y) < 0.25 * energy(&x));
        }
    }
}

#[test]
fn verified_prediction_retains_a_weak_independent_onset() {
    // Isolate the gate from resampling error by using the observed reference
    // as the acoustic direct path. The two runs receive identical packets.
    let reply = wave(659);
    let user = wave(987);
    let mut guarded = Canceller::guarded();
    let mut predictive = Canceller::predictive();
    for n in 1..=4 {
        let packet = speaker(&reply, n);
        let mut x = [0.; N];
        resample(&packet, &mut x);
        let dry = &user[n * N..(n + 1) * N];
        if n == 4 {
            for (s, v) in x.iter_mut().zip(dry) {
                *s += 0.06 * v;
            }
        }
        let mut y = x;
        guarded.process(&mut x, Some(&packet));
        predictive.process(&mut y, Some(&packet));
        if n == 4 {
            let projection = |z: &[f32]| dot(z, dry) / (0.06 * energy(dry));
            assert!(projection(&y) > 0.9 && projection(&y) > projection(&x));
        }
    }
}

#[test]
fn independent_validation_expires_on_mismatch_relocation_and_reference_loss() {
    let mut f = Canceller::predictive();
    let reply = wave(9347);
    for n in 1..=8 {
        let lag = if n > 4 { 281 } else { 0 };
        let at = (n - 1) * N - lag;
        let mut x = reply[at..at + N].to_vec();
        f.process(&mut x, Some(&speaker(&reply, n)));
        assert_eq!(f.alignment.unwrap().verified, n != 1 && n != 5);
    }
    assert!(f.gate().bound < f.uncertainty);
    f.alignment.as_mut().unwrap().forecast(1.65);
    assert!(!f.alignment.unwrap().verified);
    assert!(f.gate().bound >= 0.22);
    for _ in 0..HISTORY / N {
        f.process(&mut [0.; N], None);
    }
    assert!(!f.alignment.unwrap().verified);
    assert_eq!(f.alignment.unwrap().scale, 1.);
}

#[test]
fn guarded_estimate_freezes_on_a_quieter_independent_voice() {
    let reply = wave(8221);
    let user = wave(91);
    let mut f = Canceller::guarded();
    for n in 1..=9 {
        let mut x = reply[(n - 1) * N..n * N].to_vec();
        let dry = &user[n * N..(n + 1) * N];
        let prior = f.paths.clone();
        let previous_error = f.last_error;
        if n >= 6 {
            for (sample, &voice) in x.iter_mut().zip(dry) {
                *sample += 0.4 * voice;
            }
        }
        f.process(&mut x, Some(&speaker(&reply, n)));
        if n >= 6 {
            assert!(!prior.is_empty());
            assert_eq!(prior, f.paths);
            assert_eq!(previous_error, f.last_error);
            // Retain the voice itself, not just energy in the same window.
            let projection = dot(&x, dry) / (0.4 * energy(dry));
            assert!(
                (0.80..1.20).contains(&projection),
                "projection {projection}"
            );
        }
    }
}

#[test]
fn guarded_estimate_discounts_unstable_and_reverberant_paths() {
    let direct = Path {
        at: LAST - 10,
        a: 1.,
        b: 0.,
    };
    let late = Path {
        at: LAST - 140,
        a: -0.4,
        b: 0.,
    };
    let stable = guarded_uncertainty(&[direct], &[direct], 0.001, 0.001, 0.001).unwrap();
    let changed = guarded_uncertainty(&[direct], &[direct], 0.001, 0.08, 0.001).unwrap();
    let diffuse = guarded_uncertainty(&[direct], &[direct, late], 0.001, 0.001, 0.001).unwrap();
    assert!(changed > stable && diffuse > stable);
    assert!(guarded_uncertainty(&[direct], &[direct], 0.001, 0.1, 0.08).is_none());
    assert!(guarded_uncertainty(&[direct], &[late], 0.001, 1.2, 0.08).is_some());
}

#[test]
fn learns_new_fractional_delays_and_preserves_independent_speech() {
    let reply = wave(4_159);
    let user = wave(6_337);
    for (delay, gain) in [(1_493, 0.62), (3_081, -0.68)] {
        for mut f in [
            Canceller::new(),
            Canceller::guarded(),
            Canceller::predictive(),
        ] {
            let mut echo = [0.; 2];
            let mut error = [0.; 2];
            for n in 1..24 {
                let packet = speaker(&reply, n);
                let mut mic = [0.; N];
                let talking = usize::from(n >= 18);
                for (i, x) in mic.iter_mut().enumerate() {
                    let t = n * N + i;
                    let at = |lag| t.checked_sub(lag).map_or(0., |k| reply[k]);
                    let point = |lag| 0.2 * at(lag + 1) + 0.8 * at(lag);
                    *x = gain
                        * (point(delay) - 0.39 * point(delay + 214)
                            + 0.24 * point(delay + 587)
                            + 0.16 * point(delay + 1_193)
                            - 0.08 * point(delay + 1_941));
                    if n >= 12 {
                        echo[talking] += *x * *x;
                    }
                    if talking == 1 {
                        *x += user[t];
                    }
                }
                f.process(&mut mic, Some(&packet));
                if n == 15 {
                    assert!(f.paths.len() >= 3, "delay {delay}, paths {}", f.paths.len());
                }
                if n >= 12 {
                    for (i, x) in mic.iter().enumerate() {
                        let dry = if talking == 1 { user[n * N + i] } else { 0. };
                        error[talking] += (x - dry).powi(2);
                    }
                }
            }
            for i in 0..2 {
                assert!(
                    error[i] < 0.10 * echo[i],
                    "delay {delay}, talking {i}, {error:?}/{echo:?}"
                );
            }
        }
    }
}

#[test]
fn changed_delay_reacquires_without_turning_a_mute_into_speech() {
    let reply = wave(84);
    for mut f in [
        Canceller::new(),
        Canceller::guarded(),
        Canceller::predictive(),
    ] {
        for n in 1..20 {
            let offset = if n < 8 { 0 } else { 353 };
            let first = (n - 1) * N - offset;
            let mut x = reply[first..first + N].to_vec();
            let before = energy(&x);
            assert!(f.process(&mut x, Some(&speaker(&reply, n))));
            if n == 6 || n == 15 {
                assert!(energy(&x) < 0.02 * before);
                assert!(f.paths[0].at.abs_diff(LAST - offset) <= 1);
            }
        }
        let mut muted = [0.; N];
        assert!(f.process(&mut muted, Some(&speaker(&reply, 20))));
        assert_eq!(muted, [0.; N]);
        for _ in 0..HISTORY / N {
            f.process(&mut muted, None);
        }
        assert!(f.paths.is_empty());
        assert_eq!(f.envelope.peak, 0.);
        assert!(f.history.iter().all(|&x| x == 0.));
        let mut dry = reply[..N].to_vec();
        assert!(!f.process(&mut dry, None));
        assert_eq!(dry, reply[..N]);
        assert_eq!(f.last_error, 1.);
    }
}

#[test]
fn independent_microphone_is_unchanged_without_a_match() {
    let mic = wave(15_238);
    let reply = wave(844);
    for mut f in [
        Canceller::new(),
        Canceller::guarded(),
        Canceller::predictive(),
    ] {
        for n in 1..24 {
            let packet = speaker(&reply, n);
            let dry = &mic[n * N..(n + 1) * N];
            let mut x = dry.to_vec();
            f.process(&mut x, Some(&packet));
            assert!(f.paths.is_empty());
            assert_eq!(x, dry);
        }
    }
}

#[test]
fn learned_filter_cannot_look_ahead_within_the_current_mic_block() {
    let reply = wave(511);
    for create in [Canceller::new, Canceller::guarded, Canceller::predictive] {
        let mut a = create();
        let mut b = create();
        for n in 1..=4 {
            let packet = speaker(&reply, n);
            let raw = &reply[(n - 1) * N..n * N];
            let mut x = raw.to_vec();
            let mut y = raw.to_vec();
            if n == 4 {
                y[417..].fill(0.98);
            }
            a.process(&mut x, Some(&packet));
            b.process(&mut y, Some(&packet));
            assert_eq!(x[..417], y[..417]);
            if n == 1 {
                assert_eq!(x, raw);
            } else {
                assert_ne!(x[..417], raw[..417]);
            }
        }
    }
}

#[test]
fn movement_needs_two_positive_errors_halved_in_successive_blocks() {
    assert!(!Motion::halves(0., 0.));
    assert!(!Motion::halves(f32::NAN, 0.));
    assert!(!Motion::halves(2., f32::INFINITY));
    assert!(!Motion::halves(2., 1.0_f32.next_up()));
    let path = Path {
        at: LAST - 1,
        a: 0.,
        b: 1.,
    };
    let mut motion = Motion {
        block: 1,
        ..Motion::default()
    };
    motion.reject(&[path], 2., 1.);
    assert_eq!((motion.proposed, motion.warnings), (1, 0));
    let mut history = [0.; HISTORY];
    history[LAST] = 1.;
    let mut raw = [0.; N];
    raw[0] = 1.;
    raw[1] = 1.;
    motion.block = 2;
    motion.check(&raw, &history, 2.);
    assert_eq!((motion.checked, motion.first_warning), (1, Some(2)));
    motion.block = 3;
    motion.check(&raw, &history, 2.);
    assert_eq!(motion.warnings, 1);
    motion.reject(&[path], 2., 1.);
    motion.block = 4;
    motion.check(&raw, &history, 2.0_f32.next_down());
    assert_eq!((motion.checked, motion.warnings), (2, 1));
    assert!(motion.alternative.is_empty());
}

#[test]
fn movement_expires_even_when_the_next_block_is_unusable() {
    let packet = speaker(&wave(82), 1);
    let path = Path {
        at: LAST - 1,
        a: 0.,
        b: 1.,
    };
    for live in [true, false] {
        let mut filter = Canceller::predictive();
        let mut motion = Motion::default();
        motion.reject(&[path], 2., 0.);
        filter.observe(&mut [0.; N], live.then_some(packet.as_slice()), &mut motion);
        assert!(motion.alternative.is_empty());
        let mut later = [0.; N];
        resample(&packet, &mut later);
        filter.observe(&mut later, Some(&packet), &mut motion);
        assert_eq!((motion.checked, motion.first_warning), (0, None));
    }
}

#[test]
fn observed_rejected_fit_can_warn_only_after_a_fresh_block_without_altering_output() {
    let speaker_signal = wave(8131);
    let other = wave(77);
    let mut plain = Canceller::predictive();
    let mut checked = Canceller::predictive();
    let mut motion = Motion::default();
    for n in 1..=5 {
        let packet = speaker(&speaker_signal, n);
        let mut x = [0.; N];
        resample(&packet, &mut x);
        if n == 3 || n == 4 {
            for (v, independent) in x.iter_mut().zip(&other[(n - 1) * N..n * N]) {
                *v = 0.78 * *v + 0.15 * independent;
            }
        }
        let mut y = x;
        plain.process(&mut x, Some(&packet));
        checked.observe(&mut y, Some(&packet), &mut motion);
        assert!(x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(plain.paths, checked.paths);
        if n == 3 {
            assert_eq!((motion.proposed, motion.first_warning), (1, None));
        }
    }
    assert_eq!(
        (motion.first_check, motion.first_warning),
        (Some(4), Some(4))
    );
    assert_eq!(motion.warnings, 1);
}
