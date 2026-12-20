//! Rejected HF30 rule, compiled only in the paired laboratory test.
//! The ordinary endpoint owns all frame accumulation and the hard deadline.
use super::super::{
    EndpointDecision, ObservedFrame, PREROLL_END_SILENCE, PostWakeEndpoint, STRONG_LEVEL_MIN_VAD,
    STRONG_LEVEL_MIN_VOICE, VAD_AGC_MIN_PEAK_RMS, VAD_DROP_RATIO, VAD_END_SILENCE,
};
use std::time::Duration;

pub(super) const SOFT_VOICE_VAD: f32 = 0.8;
pub(super) const SOFT_VOICE_LEVEL: f32 = 0.006;

pub(super) struct Candidate {
    pub(super) base: PostWakeEndpoint,
    pub(super) armed: bool,
}

impl Candidate {
    pub(super) fn new(base: PostWakeEndpoint, enabled: bool, rms: f32, vad: f32) -> Self {
        let armed = enabled
            && base.preroll_voiced
            && (VAD_AGC_MIN_PEAK_RMS..=1.0).contains(&rms)
            && (SOFT_VOICE_VAD..=1.0).contains(&vad);
        Self { base, armed }
    }

    pub(super) fn observe(
        &mut self,
        rms: f32,
        vad: Option<f32>,
        duration: Duration,
        available: bool,
    ) -> EndpointDecision {
        let ep = &mut self.base;
        if ep.decision != EndpointDecision::Listening || duration.is_zero() {
            return ep.decision;
        }
        let duration = duration.min(ep.remaining());
        self.armed &= available && duration == Duration::from_millis(80);
        ep.observe_primary(rms, vad, duration, available, || false);
        // An armed candidate has a voiced pre-roll, no second peak
        // and no lab settle delay. Six voiced frames plus 1.2 s of quiet already meet
        // the ordinary voice and listen minima. Never revise a terminal call.
        if self.armed && ep.decision == EndpointDecision::Listening && Self::soft_primary_quiet(ep)
        {
            ep.decision = EndpointDecision::Complete;
        }
        ep.decision
    }

    // Only a single sustained block supported by both VAD and level can
    // end on an AGC-raised floor below the regular peak requirement. Keep
    // twice the normal VAD silence, and reject gaps or missing evidence.
    fn soft_primary_quiet(ep: &PostWakeEndpoint) -> bool {
        if ep.peak_voice_rms >= VAD_AGC_MIN_PEAK_RMS
            || ep.vad_voice < STRONG_LEVEL_MIN_VOICE
            || ep.elapsed - ep.last_vad_voice < VAD_END_SILENCE * 2
        {
            return false;
        }
        let quiet = |f: &ObservedFrame| {
            (0.0..ep.peak_voice_rms * VAD_DROP_RATIO).contains(&f.rms)
                && f.vad_probability
                    .is_some_and(|p| (0.0..STRONG_LEVEL_MIN_VAD).contains(&p))
        };
        let mut frames = ep.frames.iter().peekable();
        let mut gap = Duration::ZERO;
        while let Some(f) = frames.next_if(|f| quiet(f)) {
            gap += f.duration;
            // Do not join an unrelated utterance to the wake syllable.
            if gap > PREROLL_END_SILENCE {
                return false;
            }
        }
        let mut voiced = Duration::ZERO;
        while let Some(f) = frames.next_if(|f| {
            f.rms.is_finite()
                && f.rms >= ep.level_threshold.max(SOFT_VOICE_LEVEL)
                && f.vad_probability
                    .is_some_and(|p| (SOFT_VOICE_VAD..=1.0).contains(&p))
        }) {
            voiced += f.duration;
        }
        voiced >= STRONG_LEVEL_MIN_VOICE && frames.all(quiet)
    }
}

mod tests {
    use super::*;
    use crate::endpoint::{MAX_CAPTURE, STALL_MARGIN};

    const HF30_STEP: Duration = Duration::from_millis(80);

    fn soft_clip(
        enabled: bool,
        trigger: (f32, f32),
        frames: &[(f32, Option<f32>, bool)],
    ) -> Candidate {
        let mut endpoint = Candidate::new(
            PostWakeEndpoint::with_preroll_speech(0.001, true),
            enabled,
            trigger.0,
            trigger.1,
        );
        for &(level, vad, allowed) in frames {
            endpoint.observe(level, vad, HF30_STEP, allowed);
        }
        endpoint
    }

    #[test]
    fn soft_primary_needs_a_full_quiet_tail_and_sustained_joint_evidence() {
        use EndpointDecision::{Complete, IncompleteAtMax, Listening};
        let quiet = (0.003, Some(0.02), true);
        let speech = (0.007, Some(0.95), true);
        let trigger = (0.03, 0.93);
        let mut sample = vec![quiet; 64];
        sample[4..10].fill(speech);
        let mut ready = soft_clip(true, trigger, &sample[..24]);
        assert_eq!(ready.base.decision, Listening);
        assert_eq!(ready.observe(quiet.0, quiet.1, HF30_STEP, true), Complete);
        assert_eq!(ready.base.elapsed, HF30_STEP * 25);
        // Eight frames fit the pre-roll silence budget. Nine do not.
        for (n, expected) in [(8, Complete), (9, IncompleteAtMax)] {
            let mut delayed = vec![quiet; 64];
            delayed[n..n + 6].fill(speech);
            assert_eq!(soft_clip(true, trigger, &delayed).base.decision, expected);
        }

        // These clips all retain room tone above the initial energy floor.
        // None can use a later strong trigger to repair an earlier gap.
        for (enabled, peak, vad) in [
            (false, 0.03, 0.93),
            (true, 0.007, 0.93),
            (true, 0.03, 0.7),
            (true, f32::NAN, 0.95),
            (true, 0.03, f32::INFINITY),
        ] {
            let e = soft_clip(enabled, (peak, vad), &sample);
            assert_eq!(e.base.decision, IncompleteAtMax);
        }
        for (i, frame) in [
            (4, quiet),
            (6, quiet),
            (6, (0.007, Some(0.45), true)),
            (6, (0.003, Some(0.95), true)),
            (6, (f32::INFINITY, Some(0.95), true)),
            (2, (0.003, None, true)),
            (20, (0.003, Some(0.11), true)),
            (19, (0.003, Some(f32::NAN), true)),
            (2, (0.003, Some(0.02), false)),
            (18, (0.003, Some(0.02), false)),
            (17, (0.0032, Some(0.02), true)),
            (18, speech),
        ] {
            let mut damaged = sample.clone();
            damaged[i] = frame;
            let e = soft_clip(true, trigger, &damaged);
            assert_eq!(e.base.decision, IncompleteAtMax, "{i} {frame:?}");
        }
    }

    #[test]
    fn soft_primary_keeps_the_hard_deadline_and_excludes_partial_frames_and_stalls() {
        let trigger = (0.02, 0.96);
        let speech = (0.007, Some(0.95), true);
        let quiet = (0.003, Some(0.02), true);
        let mut missing = soft_clip(true, trigger, &[speech; 7]);
        assert_eq!(
            missing.base.check_stall(MAX_CAPTURE + STALL_MARGIN),
            EndpointDecision::IncompleteAtMax
        );
        let mut e = soft_clip(true, trigger, &[speech; 7]);
        e.observe(quiet.0, quiet.1, HF30_STEP / 2, true);
        for _ in 0..64 {
            e.observe(quiet.0, quiet.1, HF30_STEP, true);
        }
        assert_eq!(e.base.decision, EndpointDecision::IncompleteAtMax);
        assert_eq!(e.base.remaining(), Duration::ZERO);
        let mut over = [speech; 64];
        over[48..].fill(quiet);
        let e = soft_clip(true, trigger, &over);
        assert_eq!(e.base.decision, EndpointDecision::IncompleteAtMax);
    }
}
