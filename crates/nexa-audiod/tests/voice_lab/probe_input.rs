//! Split the laboratory probe after inference, before any decision or trace.
//! Never pass this policy to the deployed detector or change cached scores.
use std::ffi::OsStr;

use super::{AudioError, RawWake};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Input {
    Mixed,
    Subordinate(Option<f32>),
}

impl Input {
    pub(super) fn configure(
        value: Option<&OsStr>,
        threshold: f32,
        bank: bool,
        minimum: Option<f32>,
        delay_ms: u64,
        settle_ms: u64,
        cache: bool,
    ) -> Self {
        let Some(flag) = value else {
            return Self::Mixed;
        };
        assert!(
            flag == "1"
                && bank
                && threshold == 0.40
                && minimum == Some(0.90)
                && delay_ms == 0
                && settle_ms == 0
                && cache,
            "subordinate probe requires flag 1, signed bank, both detectors, .40/.90 and no delay or settling"
        );
        Self::Subordinate(None)
    }

    pub(super) fn subordinate(self) -> bool {
        matches!(self, Self::Subordinate(_))
    }

    pub(super) fn score(self) -> Option<f32> {
        match self {
            Self::Mixed => None,
            Self::Subordinate(raw) => raw,
        }
    }

    pub(super) fn clear(&mut self) {
        if let Self::Subordinate(value) = self {
            *value = None;
        }
    }

    pub(super) fn additional(
        &mut self,
        raw: RawWake,
        minimum: Option<f32>,
    ) -> Result<Option<f32>, AudioError> {
        let Self::Subordinate(value) = self else {
            return raw.additional(minimum);
        };
        *value = None;
        match (raw.bank, raw.probe) {
            (Some(bank), Some(probe))
                if minimum == Some(0.90)
                    && (0.0..=1.0).contains(&bank)
                    && (0.0..=1.0).contains(&probe) =>
            {
                // Including zeros and sub-threshold scores. Only the
                // receiving laboratory policy may interpret a crossing.
                *value = Some(probe);
                Ok(Some(bank))
            }
            _ => Err(AudioError::Rejected),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Measured, WakeEngine, delayed_probe};
    use std::os::unix::ffi::OsStrExt;
    use std::sync::{Arc, Mutex};

    fn separate() -> Input {
        Input::configure(Some(OsStr::new("1")), 0.4, true, Some(0.9), 0, 0, true)
    }

    fn raw(bank: Option<f32>, probe: Option<f32>) -> RawWake {
        RawWake {
            primary: 0.31,
            bank,
            probe,
            native_ms: 3.125,
        }
    }

    #[test]
    fn only_explicit_subordination_with_the_frozen_policy_is_accepted() {
        assert_eq!(separate(), Input::Subordinate(None));
        assert_eq!(
            Input::configure(None, 0.87, false, None, 800, 880, false),
            Input::Mixed
        );
        let yes = OsStr::new("1");
        for (flag, threshold, bank, minimum, delay, settle, cache) in [
            (OsStr::new(""), 0.4, true, Some(0.9), 0, 0, true),
            (OsStr::new("0"), 0.4, true, Some(0.9), 0, 0, true),
            (OsStr::new("true"), 0.4, true, Some(0.9), 0, 0, true),
            (OsStr::from_bytes(&[0xff]), 0.4, true, Some(0.9), 0, 0, true),
            (yes, 0.4, false, Some(0.9), 0, 0, true),
            (yes, 0.4, true, None, 0, 0, true),
            (yes, 0.4, true, Some(0.9), 480, 0, true),
            (yes, 0.4, true, Some(0.9), 0, 720, true),
            (yes, 0.4, true, Some(0.9), 0, 0, false),
            (
                yes,
                f32::from_bits(0.4_f32.to_bits() + 1),
                true,
                Some(0.9),
                0,
                0,
                true,
            ),
            (
                yes,
                0.4,
                true,
                Some(f32::from_bits(0.9_f32.to_bits() - 1)),
                0,
                0,
                true,
            ),
        ] {
            assert!(
                std::panic::catch_unwind(|| {
                    Input::configure(Some(flag), threshold, bank, minimum, delay, settle, cache)
                })
                .is_err()
            );
        }
    }

    #[test]
    fn invalid_flag_fails_before_opening_the_cache_or_writing_a_capture() {
        // No global environment changes or model assets. Run this ignored
        // entry point alone and verify *which* precondition rejected it.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "synthetic_capture", "--nocapture"])
            .env_clear()
            .env("NEXA_LAB_BANK", &root)
            .env("NEXA_LAB_MODELS", &root)
            .env("NEXA_LAB_CAPTURE", root.join("capture.jsonl"))
            .env("NEXA_LAB_CACHE_WRITE", root.join("cache.json"))
            .env("NEXA_LAB_PROBE", root.join("probe.onnx"))
            .env("NEXA_LAB_PROBE_MIN", "0.90")
            .env("NEXA_LAB_PROBE_SUBORDINATE", "yes")
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("subordinate probe requires flag 1"));
        assert_eq!(std::fs::read_dir(root).unwrap().count(), 0);
    }

    #[test]
    fn subthreshold_and_higher_peaks_do_not_change_the_bank_or_rewrite_the_probe() {
        let mut split = separate();
        let mut mixed = Input::Mixed;
        for bank in [0., 0.54, 0.55, 0.91, 1.] {
            for probe in [0., f32::from_bits(0.9_f32.to_bits() - 1), 0.90, 0.97, 1.] {
                let frame = raw(Some(bank), Some(probe));
                assert_eq!(split.additional(frame, Some(0.90)).unwrap(), frame.bank);
                assert_eq!(split.score(), frame.probe);
                assert_eq!(
                    mixed.additional(frame, Some(0.90)).unwrap(),
                    frame.additional(Some(0.90)).unwrap()
                );
                assert_eq!(mixed.score(), None);
            }
        }
        for missing in [
            raw(None, Some(0.95)),
            raw(Some(0.6), None),
            raw(Some(f32::NAN), Some(0.9)),
            raw(Some(0.), Some(1.01)),
            raw(Some(0.), Some(f32::NAN)),
        ] {
            let _ = split
                .additional(raw(Some(0.), Some(0.99)), Some(0.9))
                .unwrap();
            assert!(split.additional(missing, Some(0.9)).is_err());
            assert_eq!(split.score(), None);
        }
    }

    struct Detector(f32, Option<f32>);
    impl WakeEngine for Detector {
        fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
            if samples.is_empty() {
                return Err(AudioError::Rejected);
            }
            Ok(self.0)
        }
        fn additional_score(&self) -> Option<f32> {
            self.1
        }
    }

    #[test]
    fn measured_exposes_only_the_current_sample_and_resets_both_channels() {
        for input in [Input::Mixed, separate()] {
            let mut measured = Measured {
                input,
                delay: delayed_probe::Delay::new(0),
                engine: Arc::new(Mutex::new(Detector(0.31, Some(0.57)))),
                probe: Some((Arc::new(Mutex::new(Detector(0.98, None))), 0.90)),
                additional: None,
                trace: Arc::default(),
                cursor: None,
            };
            let expected = if input.subordinate() { 0.57 } else { 0.98 };
            for _ in 0..2 {
                assert_eq!(measured.lab_probe_score(), None);
                assert_eq!(measured.wake_score(&[0.]).unwrap(), 0.31);
                assert_eq!(measured.additional_score(), Some(expected));
                assert_eq!(
                    measured.lab_probe_score(),
                    input.subordinate().then_some(0.98)
                );
                measured.reset();
                assert_eq!(measured.additional_score(), None);
            }
            let _ = measured.wake_score(&[0.]).unwrap();
            assert!(measured.wake_score(&[]).is_err());
            assert_eq!(measured.lab_probe_score(), None);
            if input.subordinate() {
                assert_eq!(measured.additional_score(), None);
            }
            let trace = measured.trace.lock().unwrap();
            assert_eq!(trace.len(), 3);
            for &[p, b, ms] in trace.iter() {
                assert_eq!([p, b], [0.31, expected]);
                assert!(ms.is_finite() && ms >= 0.);
            }
        }
    }
}
