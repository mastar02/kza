//! QE1 synthetic trial. One attempt in an unshared room. Keep no audio,
//! channel info, claim handles or secondary evidence outside the frame.

use super::{
    AmbientStamp, FrameOrigin, NEAR_WAKE_LOG_MIN, Recording, UtteranceKind, WAKE_LOOKBACK_FRAMES,
    WAKE_PREROLL_FRAMES,
};

#[derive(Default)]
struct Progress {
    last: Option<(u64, AmbientStamp)>,
    history: usize,
    deadline: Option<u64>,
}

pub(super) struct Trial(Option<Progress>);

pub(super) struct Frame {
    pub(super) origin: Option<FrameOrigin>,
    pub(super) speech: f32,
    pub(super) rms: f32,
    pub(super) level: f32,
    pub(super) score: f32,
    pub(super) extra: Option<f32>,
    pub(super) probe: Option<f32>,
    pub(super) wake: bool,
    pub(super) in_progress: bool,
    pub(super) permitted: bool,
}

pub(super) fn ordinary(clip: &Recording) -> bool {
    clip.kind == UtteranceKind::Command
        && !clip.leading_speech_cut
        && clip.follow_up_of.is_none()
        && clip.onset_samples == 0
        && clip.sample_span.is_some()
}

impl Trial {
    pub(super) fn new(enabled: bool) -> Self {
        Self(enabled.then(Progress::default))
    }

    pub(super) fn enabled(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn cancel(&mut self) {
        self.0 = None;
    }

    /// True only on the single deadline. Any early return spends the
    /// attempt, including the first hit if its history did not qualify.
    pub(super) fn observe(&mut self, f: Frame) -> bool {
        let Some(mut state) = self.0.take() else {
            return false;
        };
        let Some(origin) = f.origin else { return false };
        let quiet_score = |s: f32| (0.0..NEAR_WAKE_LOG_MIN).contains(&s);
        if !f.permitted
            || !f.extra.is_none_or(quiet_score)
            || !f.probe.is_none_or(quiet_score)
            || !(0.0..=1.0).contains(&f.score)
            || origin.bound.source_bound_ms == 0
            || f.in_progress != state.deadline.is_some()
            || state.last.is_some_and(|(index, stamp)| {
                index.checked_add(1) != Some(origin.index) || !origin.bound.accepts(stamp)
            })
        {
            return false;
        }
        state.last = Some((origin.index, origin.bound));
        let quiet =
            (0.0..0.10).contains(&f.speech) && f.rms > 0. && f.rms <= 0.002 && f.rms < f.level;
        if let Some(deadline) = state.deadline {
            if f.wake || !quiet || !quiet_score(f.score) {
                return false;
            }
            if origin.index >= deadline {
                return origin.index == deadline;
            }
        } else if f.wake {
            if f.score < 0.40 || !quiet || state.history < WAKE_LOOKBACK_FRAMES {
                return false;
            }
            let Some(deadline) = origin.index.checked_add(WAKE_PREROLL_FRAMES as u64) else {
                return false;
            };
            state.deadline = Some(deadline);
        } else if f.score >= 0.40 {
            // A blocked first peak cannot be an opportunity to try later.
            return false;
        } else if quiet && quiet_score(f.score) {
            state.history = (state.history + 1).min(WAKE_LOOKBACK_FRAMES);
        } else {
            state.history = 0;
        }
        self.0 = Some(state);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{FRAME_SAMPLES, frame_duration};
    use crate::endpoint::{EndpointDecision, PostWakeEndpoint};
    use std::time::Instant;

    const PULSE: u64 = WAKE_LOOKBACK_FRAMES as u64 + 1;
    const DEADLINE: u64 = PULSE + WAKE_PREROLL_FRAMES as u64;

    fn stamp() -> AmbientStamp {
        AmbientStamp {
            at: Instant::now(),
            unix_ms: 1000,
            source_bound_ms: 1000,
        }
    }

    fn tick(index: u64, bound: AmbientStamp) -> Frame {
        Frame {
            origin: Some(FrameOrigin {
                index,
                bound,
                channels: None,
            }),
            speech: 0.0,
            rms: 0.001,
            level: 0.0018,
            score: if index == PULSE { 0.99 } else { 0. },
            extra: None,
            probe: None,
            wake: index == PULSE,
            in_progress: index > PULSE,
            permitted: true,
        }
    }

    #[test]
    fn expiry_needs_an_unbroken_clock_and_authority_and_cannot_rearm() {
        let bound = stamp();
        for failure in 0..=8 {
            let mut trial = Trial::new(true);
            for i in 1..=DEADLINE {
                let mut f = tick(i, bound);
                if i == DEADLINE {
                    let Some(origin) = f.origin.as_mut() else {
                        panic!("missing test frame")
                    };
                    match failure {
                        0 => (),
                        1 => f.origin = None,
                        2 => origin.index += 1,
                        3 => origin.bound.unix_ms += 5,
                        4 => origin.bound.source_bound_ms = 0,
                        5 => f.permitted = false,
                        6 => f.in_progress = false,
                        7 => f.probe = Some(0.15),
                        _ => trial.cancel(),
                    }
                }
                assert_eq!(trial.observe(f), failure == 0 && i == DEADLINE);
            }
            assert!(!trial.enabled());
            for i in 1..=DEADLINE {
                assert!(!trial.observe(tick(i, bound)));
            }
        }
    }

    #[test]
    fn accepted_prefix_requires_a_normal_uncut_unparented_primary() {
        let mut recording = Recording::new(UtteranceKind::Command, 0.99);
        assert!(!ordinary(&recording));
        recording.append_stamped(&[0.001; FRAME_SAMPLES], tick(PULSE, stamp()).origin);
        assert!(ordinary(&recording));
        recording.leading_speech_cut = true;
        assert!(!ordinary(&recording));
        recording.leading_speech_cut = false;
        recording.follow_up_of = Some(uuid::Uuid::nil());
        assert!(!ordinary(&recording));
        recording.follow_up_of = None;
        recording.kind = UtteranceKind::MultiRateWake;
        assert!(!ordinary(&recording));
    }

    #[test]
    fn downward_replay_can_disqualify_a_previously_quiet_frame() {
        let mut ep = PostWakeEndpoint::new(0.002).with_late_onset_allowed(true);
        let first = 0.0019;
        assert!(first < ep.effective_level_threshold());
        for i in 0..WAKE_PREROLL_FRAMES {
            let rms = if i == 0 { first } else { 0.001 };
            assert_eq!(
                ep.observe_primary(rms, Some(0.), frame_duration(FRAME_SAMPLES), true, || false),
                EndpointDecision::Listening
            );
        }
        assert!(ep.effective_level_threshold() < first);
        assert_eq!(ep.telemetry().voice_ms, 80);
        assert_eq!(ep.expire_lab_background(), EndpointDecision::Listening);
    }
}
