//! Additional acoustic views of the same live microphone. Neither the VAD
//! nor transcription ever sees the resampled signal.
use crate::{
    dsp::FRAME_SAMPLES,
    traits::{AudioError, WakeEngine},
};

const SOURCE: usize = 10;
const _: () = assert!(FRAME_SAMPLES.is_multiple_of(SOURCE));

/// One independent model history and a fractional frame of output. The
/// interpolation is causal: sample j ends at (j + 1) * 10 / rate - 1.
struct View<W> {
    model: W,
    rate: usize,
    previous: f32,
    buffer: Box<[f32; FRAME_SAMPLES]>,
    filled: usize,
}

impl<W: WakeEngine> View<W> {
    fn new(model: W, rate: usize) -> Self {
        Self {
            model,
            rate,
            previous: 0.,
            buffer: Box::new([0.; FRAME_SAMPLES]),
            filled: 0,
        }
    }

    fn reset(&mut self) {
        self.model.reset();
        self.filled = 0;
        self.previous = 0.;
        self.buffer.fill(0.);
    }

    fn measure(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        let mut peak = 0_f32;
        for samples in frame.as_chunks::<SOURCE>().0 {
            for step in 1..=self.rate {
                let n = step * SOURCE;
                let pos = n / self.rate;
                let a = if pos == 0 {
                    self.previous
                } else {
                    samples[pos - 1]
                };
                self.buffer[self.filled] = if pos == SOURCE {
                    a
                } else {
                    a + (samples[pos] - a) * (n % self.rate) as f32 / self.rate as f32
                };
                self.filled += 1;
                if self.filled == FRAME_SAMPLES {
                    self.filled = 0;
                    let score = self.model.wake_score(&self.buffer[..])?;
                    if !(0.0..=1.0).contains(&score) {
                        return Err(AudioError::Rejected);
                    }
                    peak = peak.max(score);
                }
            }
            self.previous = samples[SOURCE - 1];
        }
        Ok(peak)
    }
}

/// Only the primary score may open a normal command. The independent
/// secondary signal is considered separately after speech/playback guards.
pub struct WakeBank<W> {
    primary: W,
    views: Option<[View<W>; 2]>,
    additional: Option<f32>,
}

impl<W> std::fmt::Debug for WakeBank<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WakeBank")
            .field("extra", &self.views.is_some())
            .finish_non_exhaustive()
    }
}

impl<W: WakeEngine> WakeBank<W> {
    pub fn new(primary: W, extra: Option<[W; 2]>) -> Self {
        Self {
            primary,
            views: extra.map(|[a, b]| [View::new(a, 11), View::new(b, 12)]),
            additional: None,
        }
    }
}

impl<W: WakeEngine> WakeEngine for WakeBank<W> {
    fn reset(&mut self) {
        self.primary.reset();
        self.additional = None;
        if let Some(views) = &mut self.views {
            for view in views {
                view.reset();
            }
        }
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.additional = None;
        if samples.len() != FRAME_SAMPLES {
            return Err(AudioError::Rejected);
        }
        let original = self.primary.wake_score(samples)?;
        if let Some(views) = &mut self.views {
            if let Ok(peak) = views
                .iter_mut()
                .try_fold(0_f32, |best, v| v.measure(samples).map(|s| best.max(s)))
            {
                self.additional = Some(peak);
            } else {
                // An optional inference error must never reboot the microphone.
                self.views = None;
                tracing::warn!("additional wake detector disabled after inference failure");
            }
        }
        Ok(original)
    }

    fn additional_score(&self) -> Option<f32> {
        self.additional
    }

    fn review_crossing(&mut self, permit: &crate::traits::PrivateProbe) -> Option<bool> {
        self.primary.review_crossing(permit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Probe {
        score: f32,
        seen: Vec<f32>,
    }
    impl WakeEngine for Probe {
        fn reset(&mut self) {
            self.seen.clear();
        }
        fn wake_score(&mut self, f: &[f32]) -> Result<f32, AudioError> {
            assert_eq!(f.len(), FRAME_SAMPLES);
            self.seen.extend_from_slice(f);
            Ok(self.score)
        }
    }

    #[test]
    fn fractional_frames_do_not_drift_and_primary_never_receives_slowed_audio() {
        let mut bank = WakeBank::new(
            Probe {
                score: 0.12,
                ..Probe::default()
            },
            Some([
                Probe {
                    score: 0.81,
                    ..Probe::default()
                },
                Probe::default(),
            ]),
        );
        let signal: Vec<_> = (0..FRAME_SAMPLES * 10)
            .map(|i| (i % 108) as f32 / 108.)
            .collect();
        for f in signal.as_chunks::<FRAME_SAMPLES>().0 {
            assert_eq!(bank.wake_score(f).unwrap(), 0.12);
            assert_eq!(bank.additional_score(), Some(0.81));
        }
        assert_eq!(bank.primary.seen, signal);
        for view in bank.views.as_ref().unwrap() {
            assert_eq!(view.filled, 0);
            assert_eq!(view.model.seen.len(), view.rate * FRAME_SAMPLES);
            for (j, sample) in view.model.seen.iter().enumerate() {
                let at = (j + 1) as f64 * 10. / view.rate as f64 - 1.;
                let left = if at < 0. {
                    0.
                } else {
                    signal[at.floor() as usize]
                };
                let right = signal[at.ceil() as usize];
                assert!((sample - (left + (right - left) * (at - at.floor()) as f32)).abs() < 1e-6);
            }
        }
        bank.wake_score(&[1.; FRAME_SAMPLES]).unwrap();
        bank.reset();
        assert_eq!(bank.additional_score(), None);
        bank.wake_score(&[0.; FRAME_SAMPLES]).unwrap();
        for view in bank.views.as_ref().unwrap() {
            assert_eq!(view.model.seen, vec![0.; FRAME_SAMPLES]);
        }
    }

    #[test]
    fn invalid_additional_score_retires_only_optional_inference() {
        let mut bank = WakeBank::new(
            Probe {
                score: 0.7,
                ..Probe::default()
            },
            Some([
                Probe::default(),
                Probe {
                    score: f32::NAN,
                    ..Probe::default()
                },
            ]),
        );
        assert!(bank.wake_score(&[0.; 3]).is_err());
        for _ in 0..2 {
            assert_eq!(bank.wake_score(&[0.; FRAME_SAMPLES]).unwrap(), 0.7);
            assert!(bank.additional_score().is_none());
            assert!(bank.views.is_none());
        }
    }
}
