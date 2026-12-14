//! Room-local interruption of active playback. This detector never admits a command.

use std::time::Duration;

#[derive(Debug, Default)]
pub struct BargeIn {
    above_threshold: Duration,
    fired: bool,
    voiced: u8,
}

/// Inference for the same 80 ms capture frame as the energy measurement.
#[derive(Default, Clone, Copy)]
pub(crate) struct Evidence {
    pub wake: bool,
    pub speech: f32,
    pub floor: f32,
    pub echo: bool,
}

impl BargeIn {
    /// An accepted acoustic wake can stop output immediately. Otherwise
    /// require either sustained energy or 3 of 4 frames of independent voice.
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
            return None;
        }
        if evidence.wake {
            self.fired = true;
            return Some("wake");
        }
        if self.observe(active, rms, duration) {
            return Some("energy");
        }
        let voice = (0.75..=1.0).contains(&evidence.speech)
            && duration == Duration::from_millis(80)
            && evidence.floor.is_finite()
            && rms >= (2.0 * evidence.floor).max(0.0024);
        self.voiced = ((self.voiced << 1) | u8::from(voice)) & 0xf;
        if self.voiced.count_ones() >= 3 {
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
