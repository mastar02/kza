//! Room-local interruption of active playback. This detector never admits a command.

use std::time::Duration;

#[derive(Debug, Default)]
pub struct BargeIn {
    above_threshold: Duration,
    fired: bool,
    voiced: u8,
    strong: bool,
}

/// Inference for the same 80 ms capture frame as the energy measurement.
#[derive(Default, Clone, Copy)]
pub(crate) struct Evidence {
    pub wake: bool,
    pub speech: f32,
    pub floor: f32,
    pub echo: bool,
}

impl Evidence {
    /// The same voiced frame can contribute to the three-of-four stop
    /// decision and to recovery of the onset after that stop.
    pub(crate) fn voiced(self, rms: f32, duration: Duration) -> bool {
        !self.echo
            && (0.85..=1.0).contains(&self.speech)
            && duration == Duration::from_millis(80)
            && self.floor.is_finite()
            && rms >= (2.0 * self.floor).max(0.0024)
    }
}

impl BargeIn {
    /// An accepted acoustic wake can stop output immediately. Otherwise
    /// require sustained energy, 3 of 4 voiced frames or 2 strong ones.
    /// Clearing the evidence on echo avoids counting loud playback as speech.
    pub(crate) fn interrupt(
        &mut self,
        active: bool,
        rms: f32,
        duration: Duration,
        evidence: Evidence,
    ) -> Option<&'static str> {
        if !active {
            *self = Self::default();
            return None;
        }
        if self.fired {
            return None;
        }
        if evidence.echo || !rms.is_finite() {
            self.above_threshold = Duration::ZERO;
            self.voiced = 0;
            self.strong = false;
            return None;
        }
        if evidence.wake {
            self.fired = true;
            return Some("wake");
        }
        if self.observe(active, rms, duration) {
            return Some("energy");
        }
        let voice = evidence.voiced(rms, duration);
        self.voiced = ((self.voiced << 1) | u8::from(voice)) & 0xf;
        let strong = voice && evidence.speech >= 0.95 && rms >= 0.005;
        let consecutive = self.strong && strong;
        self.strong = strong;
        if consecutive || self.voiced.count_ones() >= 3 {
            self.fired = true;
            return Some("voice");
        }
        None
    }

    pub const RMS_THRESHOLD: f32 = 0.03;
    pub const SUSTAINED: Duration = Duration::from_millis(200);

    /// Emit once per playback after consecutive above-threshold audio frames.
    pub fn observe(&mut self, playback_active: bool, rms: f32, duration: Duration) -> bool {
        if !playback_active {
            *self = Self::default();
            return false;
        }
        if self.fired {
            return false;
        }
        if !rms.is_finite() || rms <= Self::RMS_THRESHOLD {
            self.above_threshold = Duration::ZERO;
        } else {
            self.above_threshold = self.above_threshold.saturating_add(duration);
            self.fired = self.above_threshold >= Self::SUSTAINED;
        }
        self.fired
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: Duration = Duration::from_millis(80);
    const USER: Evidence = Evidence {
        wake: false,
        speech: 0.85,
        floor: 0.001,
        echo: false,
    };

    #[test]
    fn speech_can_stop_quietly_but_not_from_noise_or_playback() {
        let mut b = BargeIn::default();
        for e in [
            Evidence {
                echo: true,
                wake: true,
                ..USER
            },
            Evidence {
                floor: 0.01,
                ..USER
            },
            Evidence {
                speech: f32::NAN,
                ..USER
            },
            Evidence {
                speech: 0.74,
                ..USER
            },
        ] {
            for _ in 0..8 {
                assert_eq!(
                    b.interrupt(true, if e.echo { 0.15 } else { 0.006 }, FRAME, e),
                    None
                );
            }
        }
        for rms in [0.005, 0.002, 0.007] {
            assert_eq!(b.interrupt(true, rms, FRAME, USER), None);
        }
        assert_eq!(b.interrupt(true, 0.003, FRAME, USER), Some("voice"));
        assert_eq!(b.interrupt(true, 0.004, FRAME, USER), None);
    }

    #[test]
    fn fast_interruption_needs_two_strong_consecutive_frames_without_echo() {
        let mut b = BargeIn::default();
        let strong = Evidence {
            speech: 0.96,
            ..USER
        };
        let echo = Evidence {
            echo: true,
            ..strong
        };
        for invalid in [
            echo,
            Evidence::default(),
            Evidence {
                floor: 0.02,
                ..strong
            },
        ] {
            assert_eq!(b.interrupt(true, 0.007, FRAME, strong), None);
            assert_eq!(b.interrupt(true, 0.007, FRAME, invalid), None);
            assert_eq!(b.interrupt(false, 0.007, FRAME, strong), None);
        }
        assert_eq!(b.interrupt(true, 0.005, FRAME, strong), None);
        assert_eq!(b.interrupt(true, 0.005, FRAME, strong), Some("voice"));
        assert_eq!(b.interrupt(true, 0.005, FRAME, strong), None);
        let mut quiet = BargeIn::default();
        for _ in 0..2 {
            assert_eq!(quiet.interrupt(true, 0.003, FRAME, strong), None);
        }
        assert_eq!(quiet.interrupt(true, 0.003, FRAME, strong), Some("voice"));
        let mut residual = BargeIn::default();
        let weak = Evidence {
            speech: 0.82,
            ..USER
        };
        for _ in 0..12 {
            assert_eq!(residual.interrupt(true, 0.012, FRAME, weak), None);
        }
    }

    #[test]
    fn never_carry_a_run_across_echo_and_never_wait_for_energy_after_wake() {
        let mut b = BargeIn::default();
        for _ in 0..3 {
            for _ in 0..2 {
                assert_eq!(b.interrupt(true, 0.006, FRAME, USER), None);
            }
            assert_eq!(
                b.interrupt(true, 0.006, FRAME, Evidence { echo: true, ..USER }),
                None
            );
        }
        let wake = Evidence { wake: true, ..USER };
        assert_eq!(b.interrupt(false, 0.01, FRAME, wake), None);
        assert_eq!(b.interrupt(true, 0.00242, FRAME, wake), Some("wake"));
        assert_eq!(b.interrupt(true, 0.00242, FRAME, wake), None);
    }
}
