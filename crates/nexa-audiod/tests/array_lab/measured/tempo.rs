//! PR5-A. A real WakeBank measures three independent model histories.
//! Replay also runs the interpolators and checks the exact sequence
//! consumed by each view, including double calls in a single source frame.
use super::{Arm, Feed, Trace, hex, sha};
use crate::{AudioError, FRAME_SAMPLES, Input, TimedWake, VadEngine, WakeEngine};
use nexa_audiod::wake_bank::WakeBank;
use ring::digest::{Context as Hasher, SHA256};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[path = "tempo/run.rs"]
mod run;
#[path = "tempo/tests.rs"]
mod tests;

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Lane {
    frames_sha256: String,
    scores: Vec<u32>,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Motion {
    pcm_sha256: String,
    vad: Vec<u32>,
    primary: Lane,
    tempo11: Lane,
    tempo12: Lane,
    extra: Vec<u32>,
}

fn probability(value: f32) -> u32 {
    assert!((0.0..=1.0).contains(&value), "invalid score");
    value.to_bits()
}

fn fingerprint(bytes: &[u8]) -> String {
    let mut hash = Hasher::new(&SHA256);
    hash.update(bytes);
    hex(hash)
}

#[derive(Default)]
struct History {
    frames: String,
    scores: Vec<u32>,
}

struct Tap<W> {
    model: W,
    history: Arc<Mutex<History>>,
}

impl<W: WakeEngine> WakeEngine for Tap<W> {
    fn reset(&mut self) {
        assert!(
            self.history.lock().unwrap().scores.is_empty(),
            "mid-wave reset"
        );
        self.model.reset();
    }

    fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        assert_eq!(pcm.len(), FRAME_SAMPLES);
        let score = self.model.wake_score(pcm)?;
        assert!(self.model.additional_score().is_none(), "nested bank");
        let mut h = self.history.lock().unwrap();
        h.frames.push_str(&sha(pcm));
        h.scores.push(probability(score));
        Ok(score)
    }
}

#[derive(Clone, Default)]
struct Audit {
    calls: Arc<AtomicUsize>,
    histories: [Arc<Mutex<History>>; 3],
}

impl Audit {
    fn bank<W: WakeEngine>(&self, models: [W; 3]) -> WakeBank<Tap<W>> {
        let mut iter = models.into_iter();
        let [primary, a, b] = self.histories.each_ref().map(|history| Tap {
            history: history.clone(),
            model: iter.next().unwrap(),
        });
        WakeBank::new(primary, Some([a, b]))
    }

    fn finish(&self) -> [Lane; 3] {
        self.histories.each_ref().map(|history| {
            let h = std::mem::take(&mut *history.lock().unwrap());
            assert!(!h.scores.is_empty());
            Lane {
                frames_sha256: fingerprint(h.frames.as_bytes()),
                scores: h.scores,
            }
        })
    }

    fn verify(&self, motion: &Motion) {
        assert_eq!(self.calls.load(Ordering::Relaxed), motion.vad.len());
        let lanes = self.finish();
        for (actual, original) in
            lanes
                .iter()
                .zip([&motion.primary, &motion.tempo11, &motion.tempo12])
        {
            assert_eq!(
                actual.frames_sha256, original.frames_sha256,
                "changed model input"
            );
            assert_eq!(actual.scores, original.scores, "changed model output");
        }
    }
}

struct Session<V, W> {
    vad: V,
    bank: WakeBank<Tap<W>>,
    audit: Audit,
}

impl<V: VadEngine, W: WakeEngine> Session<V, W> {
    fn new(vad: V, models: [W; 3]) -> Self {
        let audit = Audit::default();
        Self {
            vad,
            bank: audit.bank(models),
            audit,
        }
    }

    fn measure(&mut self, pcm: &[f32]) -> Motion {
        self.vad.reset();
        self.bank.reset();
        let mut vad = Vec::new();
        let mut extra = Vec::new();
        let (frames, rest) = pcm.as_chunks::<FRAME_SAMPLES>();
        assert!(!frames.is_empty() && rest.is_empty());
        for frame in frames {
            vad.push(probability(self.vad.speech_probability(frame).unwrap()));
            self.bank.wake_score(frame).unwrap();
            extra.push(probability(self.bank.additional_score().unwrap()));
        }
        let [primary, tempo11, tempo12] = self.audit.finish();
        let motion = Motion {
            pcm_sha256: sha(pcm),
            vad,
            primary,
            tempo11,
            tempo12,
            extra,
        };
        motion.validate();
        motion
    }
}

impl Motion {
    fn validate(&self) {
        let frames = self.vad.len();
        assert!(frames > 0);
        assert_eq!(self.extra.len(), frames);
        for (lane, rate) in [
            (&self.primary, 10),
            (&self.tempo11, 11),
            (&self.tempo12, 12),
        ] {
            assert_eq!(lane.scores.len(), frames * rate / 10, "missing model call");
            for &bits in &lane.scores {
                probability(f32::from_bits(bits));
            }
        }
        for (n, &v) in self.vad.iter().enumerate() {
            probability(f32::from_bits(v));
            let mut peak = 0.0_f32;
            for (lane, rate) in [(&self.tempo11, 11), (&self.tempo12, 12)] {
                for &score in &lane.scores[n * rate / 10..(n + 1) * rate / 10] {
                    peak = peak.max(f32::from_bits(score));
                }
            }
            assert_eq!(peak.to_bits(), self.extra[n], "tempo clock mismatch");
        }
    }

    // Keep the measured arm, including its independent VAD and primary
    // sequence checks, and remove even the dormant synthetic pulse.
    fn bind(&self, input: &mut Input) {
        assert_eq!(self.pcm_sha256, sha(&input.pcm), "wrong mixture");
        assert_eq!(self.vad.len() * FRAME_SAMPLES, input.pcm.len());
        input.voiced.fill(false);
        input.trigger = self.vad.len();
        input.score = 0.;
        let floats = |values: &[u32]| values.iter().copied().map(f32::from_bits).collect();
        input.feed = Some(Feed {
            arm: Arm::Primary,
            pcm: input.pcm.clone(),
            trace: Arc::new(Trace {
                hash: self.pcm_sha256.clone(),
                vad: floats(&self.vad),
                primary: floats(&self.primary.scores),
                probe: vec![],
            }),
        });
    }

    fn playback(&self, primary: TimedWake, audit: Audit) -> Playback {
        let view = |lane: &Lane| Readout::View(lane.scores.clone().into_iter());
        let bank = audit.bank([
            Readout::Primary(primary),
            view(&self.tempo11),
            view(&self.tempo12),
        ]);
        Playback {
            bank,
            extra: self.extra.clone(),
            calls: audit.calls,
        }
    }
}

enum Readout {
    Primary(TimedWake),
    View(std::vec::IntoIter<u32>),
}

impl WakeEngine for Readout {
    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        match self {
            Self::Primary(timed) => timed.wake_score(frame),
            Self::View(scores) => Ok(f32::from_bits(scores.next().unwrap())),
        }
    }
}

struct Playback {
    bank: WakeBank<Tap<Readout>>,
    extra: Vec<u32>,
    calls: Arc<AtomicUsize>,
}

impl WakeEngine for Playback {
    fn reset(&mut self) {
        assert_eq!(self.calls.load(Ordering::Relaxed), 0);
        self.bank.reset();
    }

    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        self.bank.wake_score(frame)
    }

    fn additional_score(&self) -> Option<f32> {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        let extra = self.bank.additional_score().unwrap();
        assert_eq!(probability(extra), self.extra[n]);
        Some(extra)
    }
}
