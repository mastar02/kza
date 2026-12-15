//! Passive evidence of distinct raw blocks repeating at a short fixed lag.
//! This cannot distinguish a rotated buffer from intentional digital loops.

use super::{FRAME_SAMPLES, RUN_FRAMES};
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

const MAX_PERIOD: usize = 8;

#[derive(Default)]
pub(super) struct Repetition(Option<Window>);

impl Repetition {
    pub(super) fn observe(&mut self, frame: &[f32; FRAME_SAMPLES], excluded: bool) {
        // At the ordinary log level, skip both hashing and signal analysis.
        // A partial run never spans a disabled interval, DC, clipping, or
        // a run of single repeated blocks. Runtime replaces us on loss.
        if excluded
            || !tracing::enabled!(tracing::Level::DEBUG)
            || frame.iter().all(|s| s.to_bits() == frame[0].to_bits())
        {
            self.0 = None;
            return;
        }
        self.0.get_or_insert_with(Window::default).observe(frame);
    }
}

#[derive(Default)]
struct Window {
    key: RandomState,
    recent: [u64; MAX_PERIOD],
    used: usize,
    period: usize,
    matches: usize,
    tonal: bool,
}

impl Window {
    fn observe(&mut self, frame: &[f32; FRAME_SAMPLES]) {
        // Stream all sample bits into a fresh per-window keyed hash without
        // copying PCM. Only eight short-lived tags survive. Equality of
        // hashes is evidence, never proof, and no tag enters a trace.
        let mut tag = self.key.build_hasher();
        for sample in frame {
            tag.write_u32(sample.to_bits());
        }
        let tag = tag.finish();
        let lag = self.recent[..self.used]
            .iter()
            .position(|&previous| previous == tag)
            .map_or(0, |index| index + 1);
        self.recent.copy_within(..MAX_PERIOD - 1, 1);
        self.recent[0] = tag;
        self.used = (self.used + 1).min(MAX_PERIOD);

        if self.period != lag {
            self.period = lag;
            self.matches = 0;
            self.tonal = false;
        }
        if lag < 2 || self.matches >= RUN_FRAMES {
            return;
        }
        self.matches += 1;
        // Only inspect tone likeness in the final cycle of an otherwise
        // matching six seconds. Hold the result until the lag changes.
        if self.matches > RUN_FRAMES - lag && !self.tonal {
            self.tonal = near_periodic(frame);
        }
        if self.matches == RUN_FRAMES && !self.tonal {
            tracing::debug!(period_frames = lag, "short periodic frame repetition");
        }
    }
}

// Conservative veto for steady digital tones. A short shift reproducing
// the waveform within 1% of the combined energy is enough to abstain.
// Bounded subsampling here only vetoes; exact matching above uses every bit.
fn near_periodic(frame: &[f32; FRAME_SAMPLES]) -> bool {
    const LAGS: usize = 96;
    (1..=LAGS).any(|lag| {
        let mut error = 0.;
        let mut energy = 0.;
        for i in (0..FRAME_SAMPLES - LAGS).step_by(13) {
            let (a, b) = (frame[i], frame[i + lag]);
            error += (a - b) * (a - b);
            energy += a * a + b * b;
        }
        error <= 0.01 * energy
    })
}
