//! HF118-S. Cost of adding a cold primary OWW pass to each HF20 Silero read.
//! Sealed synthetic windows only. No live detector, new grants outside this
//! fixture, audio output, action path, or estimate of microphone prevalence.
//! The ignored run emits only HF118 aggregate JSON. Timing vectors are
//! wall microseconds [p50,p95,p99,max] over attempts, including failures.
//! The 500 ms clock starts at the last frame, as in the production worker.
//! Windows and subsequent block accounting are accelerated, not paced.
use super::*;
use crate::paired::PeerMeter;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::time::Instant;

#[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
mod native;
mod parallel;
mod stats;
mod tests;
mod worker;

const FRAMES: usize = 25;
const BYTES: usize = 2 * N * FRAMES;
const WINDOWS: usize = 184;
const LIMIT: Duration = Duration::from_millis(500);
type Wake = Arc<Mutex<Box<dyn WakeEngine>>>;
type Scores = [u32; FRAMES];

fn crossed(scores: &Scores) -> bool {
    scores.iter().any(|&bits| f32::from_bits(bits) >= 0.40)
}

// Feed a whole 25-frame crop or return no evidence, even if an early score
// crossed. The primary adapter has no prediction before frame 16. Its zeroes
// there must not be interpreted as fifteen extra negative decisions.
fn scan(engine: &mut dyn WakeEngine, pcm: &[u8], valid: &dyn Fn() -> bool) -> Option<Scores> {
    if pcm.len() != BYTES {
        return None;
    }
    let mut frame = Zeroizing::new([0_f32; N]);
    let mut scores = [0; FRAMES];
    for (bits, block) in scores.iter_mut().zip(pcm.as_chunks::<{ 2 * N }>().0) {
        if !valid() {
            return None;
        }
        for (x, pair) in frame.iter_mut().zip(block.as_chunks::<2>().0) {
            *x = f32::from(i16::from_le_bytes(*pair)) / 32768.;
        }
        let p = engine.wake_score(frame.as_slice()).ok()?;
        if !valid() || !(0.0..=1.0).contains(&p) {
            return None;
        }
        *bits = p.to_bits();
    }
    Some(scores)
}

fn cold(engine: &mut dyn WakeEngine, pcm: &[u8], valid: &dyn Fn() -> bool) -> Option<Scores> {
    if !valid() {
        return None;
    }
    engine.reset();
    let scores = scan(engine, pcm, valid);
    engine.reset();
    scores.filter(|_| valid())
}

// peer_voice.windows has 24 sets of three paired crops at two levels,
// followed by 18 pairs of controls. The final four controls have no twin.
// Never treat two unrelated windows as different levels of the same sound.
fn opposite(i: usize) -> usize {
    match i {
        0..144 if i % 6 < 3 => i + 3,
        0..144 => i - 3,
        144..180 => i ^ 1,
        _ => panic!("no second level"),
    }
}

struct Study {
    vad: Arc<PeerMeter>,
    pcm: Zeroizing<Vec<u8>>,
    peaks: Vec<[f32; FRAMES]>,
    reference: Vec<Scores>,
}

impl Study {
    fn span(&self, levels: bool) -> usize {
        let n = self.peaks.len();
        assert!((1..=WINDOWS).contains(&n), "invalid grid length");
        assert_eq!(self.pcm.len(), n * BYTES);
        assert_eq!(self.reference.len(), n);
        if levels {
            let paired = n.min(180);
            assert!((0..paired).all(|i| opposite(i) < paired), "missing twin");
            paired
        } else {
            n
        }
    }

    fn raw(&self, index: usize) -> &[u8] {
        assert!(
            index < self.peaks.len() && index < WINDOWS,
            "invalid grid index"
        );
        &self.pcm[index * BYTES..(index + 1) * BYTES]
    }

    fn expected_voice(&self, i: usize) -> bool {
        self.peaks[i]
            .windows(3)
            .any(|run| run.iter().all(|&p| p >= 0.5))
    }

    // Untimed, outside synthetic capture. Contrast the same 25 frames after
    // a previous copy versus a cold start. A reset must reproduce all bits.
    // A continuous OWW history can still matter at frame 25 (QD2).
    fn references(&mut self, engine: &mut dyn WakeEngine) -> serde_json::Value {
        assert!(
            (1..=WINDOWS).contains(&self.peaks.len()),
            "invalid grid length"
        );
        assert!(self.reference.is_empty());
        assert_eq!(self.pcm.len(), self.peaks.len() * BYTES);
        let mut changed = [0usize; 3];
        for i in 0..self.peaks.len() {
            let raw = self.raw(i);
            assert_eq!((self.vad)(raw, &|| true), Some(self.expected_voice(i)));
            let reference = cold(engine, raw, &|| true).unwrap();
            assert!(reference[..15].iter().all(|&v| v == 0));
            assert!(scan(engine, raw, &|| true).unwrap() == reference);
            let warm = scan(engine, raw, &|| true).unwrap();
            changed[0] += usize::from(reference != warm);
            changed[1] += usize::from(reference[15..] != warm[15..]);
            changed[2] += usize::from(crossed(&reference) != crossed(&warm));
            assert!(cold(engine, raw, &|| true).unwrap() == reference);
            self.reference.push(reference);
        }
        // The primary may never cross on this grid. Compare peak ordering
        // in the independent cold references even in that case. These are
        // 90 distinct contrasts, not 180 independent pieces of evidence.
        let order = |peak: fn(&Study, usize) -> f32| {
            let mut counts = [0usize; 3];
            for i in 0..self.peaks.len().min(180) {
                let j = opposite(i);
                if i < j && j < self.peaks.len() {
                    let (low, high) = (peak(self, i), peak(self, j));
                    assert!(low.is_finite() && high.is_finite());
                    counts[usize::from(low >= high) + usize::from(low > high)] += 1;
                }
            }
            counts
        };
        serde_json::json!({
            "windows": self.reference.len(),
            "vad_low_peak_lt_eq_gt_high": order(|s,i| s.peaks[i].iter().copied().fold(0.,f32::max)),
            "wake_low_peak_lt_eq_gt_high": order(|s,i| s.reference[i][15..].iter().map(|&v| f32::from_bits(v)).fold(0.,f32::max)),
            "voice_positive": (0..self.peaks.len()).filter(|&i| self.expected_voice(i)).count(),
            "wake_positive": self.reference.iter().filter(|s| crossed(s)).count(),
            "prefix_changed": changed[0], "prefix_changed_16_25": changed[1],
            "prefix_changed_crossing": changed[2],
        })
    }
}
