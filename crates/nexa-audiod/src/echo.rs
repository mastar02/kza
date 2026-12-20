//! Compare an 80 ms microphone frame with recent output from its own playback.
//! This is a veto for likely echo, not acoustic echo cancellation or speaker ID.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use crate::dsp::FRAME_SAMPLES;

// Average 24 kHz output and 16 kHz input down to a common 4 kHz. The bounded
// history covers output buffering, the device path and a short room reflection.
// Never retain microphone samples here, nor share a reference across playbacks.
const HISTORY: usize = 640 * 4;
const OUTPUT_STEP: usize = 6;
const INPUT_STEP: usize = 4;
const CORRELATION: f32 = 0.54;
const PREEMPHASIS: f32 = 0.94;

type RetiredOutput = Arc<OnceLock<VecDeque<f32>>>;

/// The unique owner of a playback's output and decimation state.
#[derive(Default)]
pub(crate) struct EchoWriter {
    history: VecDeque<f32>,
    retired: RetiredOutput,
    sum: f32,
    count: usize,
    previous: f32,
}

/// Read-only evidence for a capture frame, frozen before inference.
pub(crate) struct EchoReference {
    history: VecDeque<f32>,
    retired: RetiredOutput,
}

impl EchoWriter {
    pub(crate) fn snapshot(&self) -> EchoReference {
        EchoReference {
            history: self.history.clone(),
            retired: Arc::clone(&self.retired),
        }
    }

    pub(crate) fn push(&mut self, output: &[f32]) {
        for &value in output {
            self.sum += value.clamp(-1.0, 1.0);
            self.count += 1;
            if self.count == OUTPUT_STEP {
                let mean = self.sum / OUTPUT_STEP as f32;
                if self.history.len() == HISTORY {
                    self.history.pop_front();
                }
                self.history.push_back(mean - PREEMPHASIS * self.previous);
                self.previous = mean;
                self.sum = 0.0;
                self.count = 0;
            }
        }
    }
}

impl Drop for EchoWriter {
    fn drop(&mut self) {
        // Only the writer can hand off the final output. Dropping a snapshot
        // during inference cannot freeze the history or omit a later packet.
        let result = self.retired.set(std::mem::take(&mut self.history));
        debug_assert!(result.is_ok());
    }
}

impl EchoReference {
    /// Run on the inference worker, after releasing the playback registry.
    fn matches(&self, frame: &[f32; FRAME_SAMPLES]) -> bool {
        Self::matches_history(&self.history, frame)
    }

    fn matches_history(history: &VecDeque<f32>, frame: &[f32; FRAME_SAMPLES]) -> bool {
        let mut reference = [0.0; HISTORY];
        let start = HISTORY - history.len();
        let (a, b) = history.as_slices();
        reference[start..start + a.len()].copy_from_slice(a);
        reference[start + a.len()..].copy_from_slice(b);

        let mut wave = [0.0; FRAME_SAMPLES / INPUT_STEP];
        let mut previous = 0.0;
        for (value, samples) in wave.iter_mut().zip(frame.as_chunks::<INPUT_STEP>().0) {
            let mean = samples.iter().sum::<f32>() / INPUT_STEP as f32;
            *value = mean - PREEMPHASIS * previous;
            previous = mean;
        }
        // Ignore the discontinuity at the start of a microphone frame.
        let probe = &wave[1..];
        let power = dot(probe, probe);
        if power < 1e-10 || !power.is_finite() {
            return false;
        }
        // Squared normalized cross-correlation tolerates gain, phase inversion
        // and unknown delay. Accumulate rolling energy in f64 across quiet gaps.
        let min_power = CORRELATION * CORRELATION * power;
        let square = |x: f32| f64::from(x).powi(2);
        let mut energy: f64 = reference[..probe.len()].iter().copied().map(square).sum();
        for (i, window) in reference.windows(probe.len()).enumerate() {
            if i > 0 {
                energy += square(reference[i + probe.len() - 1]) - square(reference[i - 1]);
            }
            if energy > 1e-10 && dot(probe, window).powi(2) >= min_power * energy as f32 {
                return true;
            }
        }
        false
    }
}

/// ALSA can still have a packet in flight on cancellation. Compare the next
/// two capture frames with the retired output but grant no right to stop a
/// successor, carry its speech history, or open a new turn on matching echo.
#[derive(Default)]
pub(crate) struct EchoTail {
    last: Option<RetiredOutput>,
    remaining: usize,
}

impl EchoTail {
    pub(crate) fn matches(
        &mut self,
        active: Option<&EchoReference>,
        frame: &[f32; FRAME_SAMPLES],
    ) -> bool {
        if let Some(reference) = active {
            self.last = Some(Arc::clone(&reference.retired));
            self.remaining = 2;
            return reference.matches(frame);
        }
        let Some(reference) = self.last.as_ref() else {
            return false;
        };
        let echo = reference
            .get()
            .is_some_and(|history| EchoReference::matches_history(history, frame));
        self.remaining -= 1;
        if self.remaining == 0 {
            self.last = None;
        }
        echo
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Independent lanes keep the delay search vectorizable without unsafe code.
    let (a8, at) = a.as_chunks::<8>();
    let (b8, bt) = b.as_chunks::<8>();
    let mut lanes = [0.0; 8];
    for (x, y) in a8.iter().zip(b8) {
        for j in 0..8 {
            lanes[j] += x[j] * y[j];
        }
    }
    lanes.iter().sum::<f32>() + at.iter().zip(bt).map(|(x, y)| x * y).sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white(seed: u32, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state as f32 / u32::MAX as f32 - 0.5) * 0.2
            })
            .collect()
    }

    #[test]
    fn compares_only_recent_output_across_uneven_chunks_at_different_rates() {
        let mut writer = EchoWriter::default();
        let out = white(13, 4_000);
        let pcm: Vec<_> = out.iter().flat_map(|x| [*x; 6]).collect();
        for chunk in pcm.chunks(241) {
            writer.push(chunk);
        }
        let reference = writer.snapshot();
        assert_eq!(reference.history.len(), HISTORY);
        let frame = |w: &[f32]| std::array::from_fn(|i| -0.09 * w[i / 4]);
        assert!(reference.matches(&frame(&out[2_100..])));
        assert!(!reference.matches(&frame(&out)));
        assert!(!reference.matches(&frame(&white(22, 320))));
        assert!(!reference.matches(&[0.0; FRAME_SAMPLES]));
        assert!(
            !EchoWriter::default()
                .snapshot()
                .matches(&frame(&out[2_100..]))
        );
    }

    #[test]
    fn discarded_snapshots_cannot_seal_or_change_a_live_reference() {
        let mut writer = EchoWriter::default();
        writer.push(&[0.03; OUTPUT_STEP]);
        let first = writer.snapshot();
        drop(writer.snapshot());
        writer.push(&[0.10; OUTPUT_STEP]);
        let last = writer.snapshot();
        assert_eq!((first.history.len(), last.history.len()), (1, 2));
        assert!(first.retired.get().is_none());
        drop(writer);
        assert_eq!(first.retired.get(), Some(&last.history));
        assert_eq!(first.history.len(), 1);
    }

    #[test]
    fn residual_echo_expires_and_cannot_cross_a_replacement() {
        let mut tail = EchoTail::default();
        let mut writer = EchoWriter::default();
        let out = white(73, 320);
        for v in &out {
            writer.push(&[*v; 6]);
        }
        let mic = std::array::from_fn(|i| out[i / 4]);
        let snapshot = writer.snapshot();
        assert!(tail.matches(Some(&snapshot), &mic));
        drop(writer);
        assert!(tail.matches(None, &mic));
        assert!(tail.matches(None, &mic));
        assert!(!tail.matches(None, &mic));
        assert!(tail.matches(Some(&snapshot), &mic));
        let successor = EchoWriter::default();
        assert!(!tail.matches(Some(&successor.snapshot()), &mic));
        drop(successor);
        assert!(!tail.matches(None, &mic));
    }

    #[test]
    fn a_distinct_louder_voice_is_not_an_echo() {
        let mut writer = EchoWriter::default();
        let out = white(45, 320);
        let voice = white(91, 320);
        for v in &out {
            writer.push(&[*v; 6]);
        }
        let reference = writer.snapshot();
        let mix = |factor: f32| std::array::from_fn(|i| 0.1 * (out[i / 4] + factor * voice[i / 4]));
        assert!(reference.matches(&mix(0.20)));
        assert!(!reference.matches(&mix(3.0)));
    }
}
