//! Passive evidence of distinct raw blocks repeating at a short fixed lag.
//! This cannot distinguish a rotated buffer from intentional digital loops.

use super::{FRAME_SAMPLES, RUN_FRAMES};
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

const MAX_PERIOD: usize = 8;
const _: () = assert!(MAX_PERIOD <= RUN_FRAMES && RUN_FRAMES <= u8::MAX as usize);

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
    // None before the first frame. Some(0) keeps only the tag needed
    // to recognize another adjacent duplicate, never a lag candidate.
    used: Option<u8>,
    runs: [Run; MAX_PERIOD - 1],
}

#[derive(Default)]
struct Run {
    matches: u8,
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
        // The caller normally excludes adjacent repeats. Even without
        // that hint, a tag match may veto a diagnostic, never seed one.
        if self.used.is_some() && self.recent[0] == tag {
            self.used = Some(0);
            self.recent[1..].fill(0);
            self.runs = Default::default();
            return;
        }
        let used = usize::from(self.used.unwrap_or_default());
        // In A B A C, A also matches at lag two. Test every lag against
        // the same history before advancing it. The shortest confirmed
        // period owns the episode, including its tone veto, so multiples
        // (e.g. four and eight) cannot announce it again.
        let mut confirmed = false;
        let mut tone = None;
        for (index, run) in self.runs.iter_mut().enumerate() {
            let lag = index + 2;
            if lag > used || self.recent[lag - 1] != tag {
                *run = Run::default();
                continue;
            }
            if usize::from(run.matches) == RUN_FRAMES {
                confirmed = true;
                continue;
            }
            run.matches += 1;
            let count = usize::from(run.matches);
            // Inspect just the final cycle. Several lags can request the
            // same frame, but its waveform is analyzed at most once.
            if count > RUN_FRAMES - lag && !run.tonal {
                run.tonal = *tone.get_or_insert_with(|| near_periodic(frame));
            }
            if count == RUN_FRAMES {
                if !confirmed && !run.tonal {
                    tracing::debug!(period_frames = lag, "short periodic frame repetition");
                }
                confirmed = true;
            }
        }
        self.recent.copy_within(..MAX_PERIOD - 1, 1);
        self.recent[0] = tag;
        self.used = Some((used + 1).min(MAX_PERIOD) as u8);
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
