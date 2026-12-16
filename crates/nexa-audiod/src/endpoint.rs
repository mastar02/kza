//! Post-wake endpointing on elapsed capture audio.

use std::time::Duration;

use crate::dsp::{NOISE_FLOOR_DEFAULT, NOISE_FLOOR_MAX, NOISE_FLOOR_MIN};

const MIN_LISTEN: Duration = Duration::from_secs(1);
pub(crate) const MAX_CAPTURE: Duration = Duration::from_secs(5);
const NO_SPEECH_TIMEOUT: Duration = Duration::from_millis(2_500);
const PREROLL_ONLY_SETTLE: Duration = Duration::from_millis(1_200);
const MIN_VOICE: Duration = Duration::from_millis(240);
const PREROLL_MIN_POST_VOICE: Duration = Duration::from_millis(80);
const LEVEL_END_SILENCE: Duration = Duration::from_millis(600);
const PREROLL_END_SILENCE: Duration = Duration::from_millis(650);
const VAD_END_SILENCE: Duration = Duration::from_millis(600);
const STALL_MARGIN: Duration = Duration::from_secs(1);
const NOISE_RATIO: f32 = 1.8;
const VAD_THRESHOLD: f32 = 0.5;
const AGC_RELEASE_RATIO: f32 = 0.30;
const AGC_RELEASE_CAP: f32 = NOISE_FLOOR_DEFAULT * NOISE_RATIO;
const VAD_AGC_MIN_PEAK_RMS: f32 = 0.008;
const VAD_DROP_RATIO: f32 = 0.45;
const VAD_MIN_SPEECH_EVIDENCE: f32 = 0.20;
const STRONG_LEVEL_MIN_VAD: f32 = 0.10;
const STRONG_LEVEL_MIN_RMS: f32 = 0.025;
const STRONG_LEVEL_MIN_VOICE: Duration = Duration::from_millis(480);
const AGC_DOWNWARD_MIN_FRAMES: usize = 3;
const AGC_DOWNWARD_DROP_RATIO: f32 = 0.85;

#[derive(Debug, Clone, Copy)]
struct ObservedFrame {
    rms: f32,
    vad_probability: Option<f32>,
    duration: Duration,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EndpointTelemetry {
    pub level_threshold: f32,
    pub effective_level_threshold: f32,
    pub peak_voice_rms: f32,
    pub peak_vad: f32,
    pub last_rms: f32,
    pub voice_ms: u64,
    pub vad_voice_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointDecision {
    Listening,
    Complete,
    NoSpeech,
    IncompleteAtMax,
}

impl EndpointDecision {
    #[must_use]
    pub fn dispatches(self) -> bool {
        // VC-Q2: capped captures stay incomplete.
        self == Self::Complete
    }
}

// Only a silent primary may wait for the rest of a word that begins
// at the no-speech deadline. Ordinary and secondary endpoints stay off.
#[derive(Debug, PartialEq, Eq)]
enum LateOnset {
    Off,
    Eligible,
    Confirming,
}

// EA2-G only. A plain constructor (including either secondary lane)
// cannot request a delay. Only the primary can supply an onset witness.
#[cfg(feature = "voice-lab")]
#[derive(Debug, PartialEq, Eq)]
enum LabGrace {
    Off,
    Candidate,
    Granted,
}

/// One post-wake capture. Starts from the room's pre-wake noise floor and can adapt
/// downward if hardware AGC ducks the post-wake room floor after the wake word.
#[derive(Debug)]
pub struct PostWakeEndpoint {
    initial_floor: f32,
    current_floor: f32,
    level_threshold: f32,
    preroll_voiced: bool,
    late_onset: LateOnset,
    peak_voice_rms: f32,
    peak_vad: f32,
    saw_vad: bool,
    last_rms: f32,
    elapsed: Duration,
    voice: Duration,
    level_voice: Duration,
    vad_voice: Duration,
    last_voice: Duration,
    last_level_voice: Duration,
    last_vad_voice: Duration,
    last_strong_level_voice: Duration,
    #[cfg(feature = "voice-lab")]
    lab_settle: Duration,
    #[cfg(feature = "voice-lab")]
    lab_grace: LabGrace,
    frames: Vec<ObservedFrame>,
    quiet_below_floor: Vec<f32>,
    decision: EndpointDecision,
}

impl PostWakeEndpoint {
    #[must_use]
    pub fn new(noise_floor: f32) -> Self {
        Self::with_preroll_speech(noise_floor, false)
    }

    /// Create an endpoint aware of whether the pre-wake buffer already captured voiced speech
    /// (common when continuous commands like "Nexa, apagalo" finish as OpenWakeWord fires).
    #[must_use]
    pub fn with_preroll_speech(noise_floor: f32, preroll_voiced: bool) -> Self {
        let floor = if noise_floor.is_finite() {
            noise_floor.clamp(NOISE_FLOOR_MIN, NOISE_FLOOR_MAX)
        } else {
            NOISE_FLOOR_DEFAULT
        };
        Self {
            initial_floor: floor,
            current_floor: floor,
            level_threshold: floor * NOISE_RATIO,
            preroll_voiced,
            late_onset: LateOnset::Off,
            peak_voice_rms: 0.0,
            peak_vad: 0.0,
            saw_vad: false,
            last_rms: 0.0,
            elapsed: Duration::ZERO,
            voice: Duration::ZERO,
            level_voice: Duration::ZERO,
            vad_voice: Duration::ZERO,
            last_voice: Duration::ZERO,
            last_level_voice: Duration::ZERO,
            last_vad_voice: Duration::ZERO,
            last_strong_level_voice: Duration::ZERO,
            #[cfg(feature = "voice-lab")]
            lab_settle: Duration::ZERO,
            #[cfg(feature = "voice-lab")]
            lab_grace: LabGrace::Off,
            frames: Vec::with_capacity(64),
            quiet_below_floor: Vec::with_capacity(64),
            decision: EndpointDecision::Listening,
        }
    }

    #[must_use]
    pub(crate) fn with_late_onset_allowed(mut self, allowed: bool) -> Self {
        if allowed && !self.preroll_voiced {
            self.late_onset = LateOnset::Eligible;
        }
        self
    }

    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub(crate) fn with_lab_settle_ms(mut self, ms: u64) -> Self {
        assert!(matches!(ms, 0 | 720 | 800 | 880));
        self.lab_settle = Duration::from_millis(ms);
        self
    }

    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub(crate) fn with_lab_short_prefix(mut self, eligible: bool) -> Self {
        debug_assert!(self.frames.is_empty());
        if eligible && self.lab_settle.is_zero() {
            self.lab_grace = LabGrace::Candidate;
        }
        self
    }

    #[cfg(feature = "voice-lab")]
    pub(crate) fn exclude_lab_short(&mut self) {
        if self.lab_grace == LabGrace::Candidate {
            self.lab_grace = LabGrace::Off;
        }
    }

    #[must_use]
    pub fn level_threshold(&self) -> f32 {
        self.level_threshold
    }

    #[must_use]
    pub fn effective_level_threshold(&self) -> f32 {
        let agc_floor = (self.peak_voice_rms * AGC_RELEASE_RATIO).min(AGC_RELEASE_CAP);
        self.level_threshold.max(agc_floor)
    }

    #[must_use]
    pub fn telemetry(&self) -> EndpointTelemetry {
        EndpointTelemetry {
            level_threshold: self.level_threshold,
            effective_level_threshold: self.effective_level_threshold(),
            peak_voice_rms: self.peak_voice_rms,
            peak_vad: self.peak_vad,
            last_rms: self.last_rms,
            voice_ms: self.voice.as_millis() as u64,
            vad_voice_ms: self.vad_voice.as_millis() as u64,
        }
    }

    /// Remaining audio before the cap. The caller can trim the final frame to this duration.
    #[must_use]
    pub fn remaining(&self) -> Duration {
        MAX_CAPTURE - self.elapsed
    }

    /// Consume a post-wake frame. Pre-roll belongs to the caller and never counts as speech.
    /// Once closed, the decision stays fixed for the lifetime of this capture.
    pub fn observe(
        &mut self,
        rms: f32,
        vad_probability: Option<f32>,
        duration: Duration,
    ) -> EndpointDecision {
        self.observe_primary(rms, vad_probability, duration, false, || false)
    }

    pub(crate) fn observe_primary(
        &mut self,
        rms: f32,
        vad_probability: Option<f32>,
        duration: Duration,
        available: bool,
        strong_wake: impl FnOnce() -> bool,
    ) -> EndpointDecision {
        if self.decision != EndpointDecision::Listening || duration.is_zero() {
            return self.decision;
        }
        let duration = duration.min(self.remaining());
        // Frames 31 and 32 have fewer than 240 ms left to establish
        // speech. Require a new strong peak on the very first voiced
        // frame, then continuous VAD AND level through all three frames.
        // A playback or gap cancels this one chance, never resets the cap.
        let mut interrupted = false;
        if self.late_onset != LateOnset::Off {
            let voiced = available
                && duration == Duration::from_millis(80)
                && rms.is_finite()
                && rms >= self.effective_level_threshold()
                && vad_probability.is_some_and(|p| (VAD_THRESHOLD..=1.).contains(&p));
            if self.late_onset == LateOnset::Confirming {
                interrupted = !voiced;
            } else if !available
                || !self.voice.is_zero()
                || self.peak_vad >= VAD_MIN_SPEECH_EVIDENCE
            {
                self.late_onset = LateOnset::Off;
            } else if voiced && self.elapsed + 2 * duration >= NO_SPEECH_TIMEOUT && strong_wake() {
                self.late_onset = LateOnset::Confirming;
            }
        }
        let frame = ObservedFrame {
            rms,
            vad_probability,
            duration,
        };
        self.frames.push(frame);
        self.apply_frame(frame);

        let finite_rms = rms.is_finite() && rms >= 0.0;
        let by_vad = vad_probability.is_some_and(|p| (VAD_THRESHOLD..=1.0).contains(&p));
        if finite_rms && !by_vad && rms < self.current_floor {
            self.quiet_below_floor.push(rms);
            if self.quiet_below_floor.len() >= AGC_DOWNWARD_MIN_FRAMES {
                let mut sorted = self.quiet_below_floor.clone();
                sorted.sort_by(f32::total_cmp);
                // Require at least 3 quiet frames (240 ms) below the stale pre-wake floor so a
                // single-frame glitch never lowers the threshold.
                let candidate =
                    sorted[AGC_DOWNWARD_MIN_FRAMES - 1].clamp(NOISE_FLOOR_MIN, self.initial_floor);
                if candidate < self.current_floor * AGC_DOWNWARD_DROP_RATIO {
                    self.current_floor = candidate;
                    self.level_threshold = candidate * NOISE_RATIO;
                    self.replay_frames();
                }
            }
        }

        let min_voice = if self.preroll_voiced {
            PREROLL_MIN_POST_VOICE
        } else {
            MIN_VOICE
        };
        let level_end_silence = if self.preroll_voiced {
            PREROLL_END_SILENCE
        } else {
            LEVEL_END_SILENCE
        };
        let level_quiet = if self.level_voice >= min_voice {
            // Once RMS confirmed the speech, disregard VAD hangover during trailing silence.
            self.elapsed - self.last_level_voice >= level_end_silence
        } else {
            self.elapsed - self.last_voice >= VAD_END_SILENCE
        };
        // On ATTNS-gated channels (e.g. XVF3800 ch0 Conference), AGC ramp-up during speech can
        // keep post-speech room tone above a squelched pre-wake floor even after Silero confirms
        // silence and RMS has dropped significantly below the speaker's peak.
        let vad_agc_quiet = self.vad_voice >= min_voice
            && self.peak_voice_rms >= VAD_AGC_MIN_PEAK_RMS
            && self.elapsed - self.last_vad_voice >= VAD_END_SILENCE
            && self.elapsed - self.last_strong_level_voice >= LEVEL_END_SILENCE;
        let quiet = level_quiet || vad_agc_quiet;
        // Experimental veto only. Preserve the existing evidence, hard cap
        // and fast pre-roll branch. Count elapsed captured audio, not wall time.
        #[cfg(feature = "voice-lab")]
        let quiet = quiet
            && (self.vad_voice < MIN_VOICE
                || self.elapsed - self.last_vad_voice.max(self.last_strong_level_voice)
                    >= self.lab_settle);

        let has_speech_evidence = self.has_speech_evidence();

        if self.voice >= MIN_VOICE {
            self.late_onset = LateOnset::Off;
        }
        if interrupted {
            self.decision = EndpointDecision::NoSpeech;
        } else if self.voice >= min_voice
            && self.elapsed >= MIN_LISTEN
            && quiet
            && has_speech_evidence
        {
            // EA2-G. Test the post-wake level duration after AGC replay
            // and only at the first ordinary close. Once granted the
            // deadline is still F's absolute deadline, even if voice returns.
            #[cfg(feature = "voice-lab")]
            if self.lab_settle.is_zero() {
                if self.lab_grace == LabGrace::Candidate
                    && self.elapsed <= Duration::from_millis(1120)
                    && self.level_voice <= Duration::from_millis(320)
                {
                    self.lab_grace = LabGrace::Granted;
                }
                if self.lab_grace == LabGrace::Granted && self.elapsed < Duration::from_millis(1600)
                {
                    return EndpointDecision::Listening;
                }
            }
            self.decision = EndpointDecision::Complete;
        } else if self.preroll_voiced
            && self.voice < PREROLL_MIN_POST_VOICE
            && self.elapsed >= PREROLL_ONLY_SETTLE
        {
            // Fast continuous command finished inside the pre-roll right as OpenWakeWord fired;
            // wait 1.2s for any follow-on words, then dispatch the pre-roll + post-wake clip.
            self.decision = EndpointDecision::Complete;
        } else if self.elapsed >= MAX_CAPTURE {
            self.close_at_max();
        } else if (!has_speech_evidence || (self.voice < MIN_VOICE && !self.preroll_voiced))
            && self.elapsed >= NO_SPEECH_TIMEOUT
            && self.late_onset != LateOnset::Confirming
        {
            self.decision = EndpointDecision::NoSpeech;
        }
        self.decision
    }

    /// Wall-clock guard for a capture whose source stopped delivering frames.
    pub fn check_stall(&mut self, since_wake: Duration) -> EndpointDecision {
        if self.decision == EndpointDecision::Listening && since_wake >= MAX_CAPTURE + STALL_MARGIN
        {
            self.close_at_max();
        }
        self.decision
    }

    fn apply_frame(&mut self, frame: ObservedFrame) {
        self.elapsed += frame.duration;
        let finite_rms = frame.rms.is_finite() && frame.rms >= 0.0;
        if finite_rms {
            self.last_rms = frame.rms;
        }
        if let Some(p) = frame.vad_probability
            && (0.0..=1.0).contains(&p)
        {
            self.saw_vad = true;
            self.peak_vad = self.peak_vad.max(p);
        }
        let by_level = finite_rms && frame.rms >= self.effective_level_threshold();
        let by_vad = frame
            .vad_probability
            .is_some_and(|p| (VAD_THRESHOLD..=1.0).contains(&p));
        if by_level || by_vad {
            self.voice += frame.duration;
            self.last_voice = self.elapsed;
            if finite_rms {
                self.peak_voice_rms = self.peak_voice_rms.max(frame.rms);
            }
        }
        if by_level {
            self.level_voice += frame.duration;
            self.last_level_voice = self.elapsed;
        }
        if by_vad {
            self.vad_voice += frame.duration;
            self.last_vad_voice = self.elapsed;
        }
        if finite_rms
            && self.peak_voice_rms > 0.0
            && frame.rms >= self.peak_voice_rms * VAD_DROP_RATIO
        {
            self.last_strong_level_voice = self.elapsed;
        }
    }

    fn replay_frames(&mut self) {
        self.peak_voice_rms = 0.0;
        self.peak_vad = 0.0;
        self.saw_vad = false;
        self.last_rms = 0.0;
        self.elapsed = Duration::ZERO;
        self.voice = Duration::ZERO;
        self.level_voice = Duration::ZERO;
        self.vad_voice = Duration::ZERO;
        self.last_voice = Duration::ZERO;
        self.last_level_voice = Duration::ZERO;
        self.last_vad_voice = Duration::ZERO;
        self.last_strong_level_voice = Duration::ZERO;
        for index in 0..self.frames.len() {
            let frame = self.frames[index];
            self.apply_frame(frame);
        }
    }

    fn has_speech_evidence(&self) -> bool {
        self.preroll_voiced
            || !self.saw_vad
            || self.peak_vad >= VAD_MIN_SPEECH_EVIDENCE
            || (self.peak_vad >= STRONG_LEVEL_MIN_VAD
                && self.peak_voice_rms >= STRONG_LEVEL_MIN_RMS
                && self.voice >= STRONG_LEVEL_MIN_VOICE)
    }

    fn close_at_max(&mut self) {
        let has_speech_evidence = self.has_speech_evidence();
        self.decision = if self.voice >= MIN_VOICE && has_speech_evidence {
            EndpointDecision::IncompleteAtMax
        } else {
            EndpointDecision::NoSpeech
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_rms_clatter_without_vad_speech_as_no_speech() {
        // Reproduces live cocina false wakes where non-speech clatter spikes RMS above floor*1.8
        // while Silero VAD remains near zero across the entire capture.
        let mut endpoint = PostWakeEndpoint::new(0.0029);
        let frame = Duration::from_millis(80);
        let mut decision = EndpointDecision::Listening;
        for _ in 0..10 {
            decision = endpoint.observe(0.015, Some(0.001), frame);
            assert_eq!(decision, EndpointDecision::Listening);
        }
        for _ in 0..30 {
            decision = endpoint.observe(0.003, Some(0.001), frame);
            if decision != EndpointDecision::Listening {
                break;
            }
        }
        assert_eq!(decision, EndpointDecision::NoSpeech);
        assert!(endpoint.telemetry().peak_vad < VAD_MIN_SPEECH_EVIDENCE);
    }

    #[test]
    fn adapts_downward_when_hardware_agc_ducks_post_wake_room_floor() {
        // Reproduces live XVF3800 ch1 behavior after idle silence: pre-wake AGC floor is 0.01165
        // (threshold 0.02097), then AGC ducks on wake so speech is 0.012-0.018 and silence is 0.004.
        let mut endpoint = PostWakeEndpoint::new(0.01165);
        let frame = Duration::from_millis(80);
        let mut decision = EndpointDecision::Listening;
        // 12 frames (960 ms) of conversational speech below stale 0.02097 threshold, VAD < 0.5.
        for _ in 0..12 {
            decision = endpoint.observe(0.014, Some(0.25), frame);
            assert_eq!(decision, EndpointDecision::Listening);
        }
        // Trailing post-AGC silence at 0.004 lowers the floor and completes cleanly.
        for _ in 0..8 {
            decision = endpoint.observe(0.004, Some(0.02), frame);
            if decision != EndpointDecision::Listening {
                break;
            }
        }
        assert_eq!(decision, EndpointDecision::Complete);
        assert!(endpoint.telemetry().voice_ms >= 960);
    }

    #[test]
    fn post_wake_silence_after_agc_duck_still_rejects_as_no_speech() {
        let mut endpoint = PostWakeEndpoint::new(0.012);
        let frame = Duration::from_millis(80);
        let mut decision = EndpointDecision::Listening;
        // Pure post-AGC silence at 0.004 with no spoken command must remain NoSpeech.
        for _ in 0..40 {
            decision = endpoint.observe(0.004, Some(0.01), frame);
            if decision != EndpointDecision::Listening {
                break;
            }
        }
        assert_eq!(decision, EndpointDecision::NoSpeech);
    }

    #[test]
    fn preroll_voiced_completes_fast_continuous_commands() {
        let frame = Duration::from_millis(80);
        // Case 1: fast command ("Nexa, apagalo") finished right as wake fired (0 ms post-wake voice).
        let mut finished_in_preroll = PostWakeEndpoint::with_preroll_speech(0.0046, true);
        let mut decision = EndpointDecision::Listening;
        for _ in 0..16 {
            decision = finished_in_preroll.observe(0.0046, Some(0.01), frame);
            if decision != EndpointDecision::Listening {
                break;
            }
        }
        assert_eq!(decision, EndpointDecision::Complete);

        // Case 2: only the final 160 ms syllable arrived after wake fired.
        let mut tail_only = PostWakeEndpoint::with_preroll_speech(0.0046, true);
        assert_eq!(
            tail_only.observe(0.012, Some(0.8), Duration::from_millis(160)),
            EndpointDecision::Listening
        );
        assert_eq!(
            tail_only.observe(0.0046, Some(0.01), Duration::from_millis(840)),
            EndpointDecision::Complete
        );
    }

    #[test]
    fn survives_short_post_wake_pause_before_command() {
        let frame = Duration::from_millis(80);
        let mut endpoint = PostWakeEndpoint::new(0.0006);
        // 240 ms wake tail.
        for _ in 0..3 {
            assert_eq!(
                endpoint.observe(0.04, Some(0.45), frame),
                EndpointDecision::Listening
            );
        }
        // 400 ms pause while speaker finishes saying "Nexa" before stating the command.
        for _ in 0..5 {
            assert_eq!(
                endpoint.observe(0.0005, Some(0.02), frame),
                EndpointDecision::Listening
            );
        }
        // 640 ms command speech.
        for _ in 0..8 {
            assert_eq!(
                endpoint.observe(0.03, Some(0.85), frame),
                EndpointDecision::Listening
            );
        }
        // 600 ms trailing silence closes cleanly after the full command.
        let mut decision = EndpointDecision::Listening;
        for _ in 0..8 {
            decision = endpoint.observe(0.0005, Some(0.01), frame);
            if decision != EndpointDecision::Listening {
                break;
            }
        }
        assert_eq!(decision, EndpointDecision::Complete);
        assert!(endpoint.telemetry().voice_ms >= 880);
    }

    #[test]
    fn accepts_strong_rms_attns_speech_with_moderate_vad() {
        let frame = Duration::from_millis(80);
        // Reproduces live escritorio ch0 ATTNS behavior: strong RMS (0.128) with moderated Silero (0.138).
        let mut speech = PostWakeEndpoint::new(0.0006);
        for _ in 0..9 {
            assert_eq!(
                speech.observe(0.128, Some(0.138), frame),
                EndpointDecision::Listening
            );
        }
        let mut decision = EndpointDecision::Listening;
        for _ in 0..8 {
            decision = speech.observe(0.0005, Some(0.01), frame);
            if decision != EndpointDecision::Listening {
                break;
            }
        }
        assert_eq!(decision, EndpointDecision::Complete);

        // Low-VAD clatter (0.06 < STRONG_LEVEL_MIN_VAD) must still reject as NoSpeech.
        let mut clatter = PostWakeEndpoint::new(0.0006);
        for _ in 0..9 {
            assert_eq!(
                clatter.observe(0.128, Some(0.06), frame),
                EndpointDecision::Listening
            );
        }
        let mut clatter_decision = EndpointDecision::Listening;
        for _ in 0..30 {
            clatter_decision = clatter.observe(0.0005, Some(0.01), frame);
            if clatter_decision != EndpointDecision::Listening {
                break;
            }
        }
        assert_eq!(clatter_decision, EndpointDecision::NoSpeech);
    }
}

#[cfg(test)]
mod late_onset_tests {
    use super::{EndpointDecision::*, *};

    const FRAME: Duration = Duration::from_millis(80);

    fn quiet(n: usize) -> PostWakeEndpoint {
        let mut e = PostWakeEndpoint::new(0.001).with_late_onset_allowed(true);
        for _ in 0..n {
            assert_eq!(
                e.observe_primary(0., Some(0.), FRAME, true, || panic!("unneeded guard check")),
                Listening
            );
        }
        e
    }

    const INTERRUPTIONS: [(bool, f32, Option<f32>); 6] = [
        (false, 0.07, Some(1.)), // Playback started.
        (true, 0.0001, Some(1.)),
        (true, 0.07, Some(0.499)),
        (true, 0.07, None),
        (true, 0.07, Some(f32::NAN)),
        (true, f32::NAN, Some(1.)),
    ];

    #[test]
    fn an_incomplete_first_frame_cannot_use_a_strong_peak_at_expiry() {
        for before in [30, 31] {
            for (available, rms, vad) in INTERRUPTIONS {
                let mut e = quiet(before);
                let mut result = e.observe_primary(rms, vad, FRAME, available, || {
                    panic!("invalid onset queried guard")
                });
                if before == 30 {
                    assert_eq!(result, Listening);
                    result = e.observe_primary(0.07, Some(1.), FRAME, true, || {
                        panic!("cannot rearm after partial voice")
                    });
                }
                assert_eq!(result, NoSpeech);
                assert_eq!(e.remaining(), Duration::from_millis(2_440));
            }
        }
    }

    #[test]
    fn playback_or_a_break_in_joint_evidence_aborts_on_either_confirmation_frame() {
        for before in [30, 31] {
            for extra in [0, 1] {
                for (available, rms, vad) in INTERRUPTIONS {
                    let mut e = quiet(before);
                    assert_eq!(
                        e.observe_primary(0.07, Some(1.), FRAME, true, || true),
                        Listening
                    );
                    for _ in 0..extra {
                        assert_eq!(
                            e.observe_primary(0.07, Some(1.), FRAME, true, || panic!()),
                            Listening
                        );
                    }
                    assert_eq!(
                        e.observe_primary(rms, vad, FRAME, available, || panic!()),
                        NoSpeech
                    );
                    assert_eq!(
                        e.observe_primary(0.07, Some(1.), FRAME, true, || true),
                        NoSpeech
                    );
                }
            }
        }
    }

    #[test]
    fn a_nonprimary_or_preceding_partial_voice_never_borrows_the_later_peak() {
        let mut ordinary = PostWakeEndpoint::new(0.001);
        for _ in 0..31 {
            assert_eq!(ordinary.observe(0., Some(0.), FRAME), Listening);
        }
        assert_eq!(ordinary.observe(0.05, Some(1.), FRAME), NoSpeech);

        for (available, rms, vad) in [(false, 0., 0.), (true, 0., 0.2), (true, 0.05, 0.)] {
            let mut e = quiet(30);
            assert_eq!(
                e.observe_primary(rms, Some(vad), FRAME, available, || panic!()),
                Listening
            );
            assert_eq!(
                e.observe_primary(0.05, Some(1.), FRAME, true, || panic!()),
                NoSpeech
            );
        }
    }

    #[test]
    fn a_late_strong_peak_does_not_buy_a_new_capture_or_reset_its_clock() {
        let mut e = quiet(31);
        let mut checks = 0;
        for _ in 0..31 {
            assert_eq!(
                e.observe_primary(0.05, Some(0.5), FRAME, true, || {
                    checks += 1;
                    true
                }),
                Listening
            );
        }
        assert_eq!(checks, 1);
        assert_eq!(e.remaining(), Duration::from_millis(40));
        assert_eq!(
            e.observe_primary(0.05, Some(0.5), FRAME, true, || panic!()),
            IncompleteAtMax
        );
        assert!(e.remaining().is_zero());
    }
}

#[cfg(all(test, feature = "voice-lab"))]
mod settling_tests {
    use super::EndpointDecision::{Complete, IncompleteAtMax, Listening, NoSpeech};
    use super::*;

    const FRAME: Duration = Duration::from_millis(80);

    fn blocks(endpoint: &mut PostWakeEndpoint, n: u64, rms: f32, vad: f32) -> EndpointDecision {
        assert!(n > 0);
        for i in 1..n {
            assert_eq!(
                endpoint.observe(rms, Some(vad), FRAME),
                Listening,
                "premature close at block {i} of {n}"
            );
        }
        endpoint.observe(rms, Some(vad), FRAME)
    }

    #[test]
    fn correction_after_a_720_ms_pause_distinguishes_the_four_trials() {
        for wait in [0, 720, 800, 880] {
            let mut e = PostWakeEndpoint::new(0.001).with_lab_settle_ms(wait);
            assert_eq!(blocks(&mut e, 8, 0.03, 0.9), Listening);
            if wait <= 720 {
                assert_eq!(
                    blocks(&mut e, if wait == 0 { 8 } else { 9 }, 0.001, 0.02),
                    Complete
                );
                // A closed capture cannot include a correction that follows it.
                assert_eq!(e.observe(0.012, Some(0.9), FRAME), Complete);
                assert_eq!(e.telemetry().vad_voice_ms, 640);
            } else {
                assert_eq!(blocks(&mut e, 9, 0.001, 0.02), Listening);
                // The quieter second phrase has VAD evidence but no strong peak.
                assert_eq!(blocks(&mut e, 4, 0.012, 0.9), Listening);
                assert_eq!(blocks(&mut e, wait / 80, 0.001, 0.02), Complete);
                assert_eq!(e.telemetry().vad_voice_ms, 960);
            }
        }
    }

    #[test]
    fn ordinary_pause_keeps_the_word_after_the_gap_for_every_trial() {
        for wait in [0, 720, 800, 880] {
            let mut e = PostWakeEndpoint::new(0.001).with_lab_settle_ms(wait);
            assert_eq!(blocks(&mut e, 4, 0.03, 0.9), Listening);
            assert_eq!(blocks(&mut e, 7, 0.001, 0.02), Listening);
            assert_eq!(blocks(&mut e, 6, 0.03, 0.9), Listening);
            assert_eq!(blocks(&mut e, (wait / 80).max(8), 0.001, 0.02), Complete);
            assert_eq!(e.telemetry().vad_voice_ms, 800);
        }
    }

    #[test]
    fn short_wake_tail_needs_preroll_and_does_not_arm_settling() {
        for wait in [0, 720, 800, 880] {
            let mut preroll =
                PostWakeEndpoint::with_preroll_speech(0.001, true).with_lab_settle_ms(wait);
            assert_eq!(blocks(&mut preroll, 2, 0.03, 0.95), Listening);
            assert_eq!(blocks(&mut preroll, 2, 0.03, 0.25), Listening);
            assert_eq!(blocks(&mut preroll, 9, 0.001, 0.02), Complete);
            assert_eq!(preroll.telemetry().vad_voice_ms, 160);
            let mut fast =
                PostWakeEndpoint::with_preroll_speech(0.001, true).with_lab_settle_ms(wait);
            assert_eq!(blocks(&mut fast, 15, 0.001, 0.02), Complete);
            let mut short = PostWakeEndpoint::new(0.001).with_lab_settle_ms(wait);
            assert_eq!(blocks(&mut short, 2, 0.03, 0.95), Listening);
            assert_eq!(blocks(&mut short, 30, 0.001, 0.02), NoSpeech);
        }
    }

    #[test]
    fn agc_ramp_can_close_after_the_last_strong_block_despite_loud_room_tone() {
        let mut e = PostWakeEndpoint::new(0.001).with_lab_settle_ms(800);
        assert_eq!(blocks(&mut e, 8, 0.04, 0.9), Listening);
        // Room tone keeps the RMS-only endpoint open. A strong block without
        // VAD resets the extra hold but the following tone cannot extend it.
        assert!(e.effective_level_threshold() < 0.008);
        assert_eq!(blocks(&mut e, 7, 0.008, 0.01), Listening);
        assert_eq!(blocks(&mut e, 1, 0.02, 0.01), Listening);
        assert_eq!(blocks(&mut e, 10, 0.008, 0.01), Complete);
        assert_eq!(e.telemetry().vad_voice_ms, 640);
    }

    #[test]
    fn agc_downward_replay_rebuilds_the_hold_without_counting_vad_twice() {
        let mut e = PostWakeEndpoint::new(0.01165).with_lab_settle_ms(800);
        assert_eq!(blocks(&mut e, 3, 0.014, 0.9), Listening);
        assert_eq!(blocks(&mut e, 4, 0.014, 0.25), Listening);
        assert_eq!(blocks(&mut e, 10, 0.004, 0.02), Complete);
        assert!(e.level_threshold() < 0.008);
        assert_eq!(e.telemetry().vad_voice_ms, 240);
        assert_eq!(e.telemetry().voice_ms, 560);
    }

    #[test]
    fn intermittent_vad_extends_the_hold_from_the_newest_valid_block() {
        let mut e = PostWakeEndpoint::new(0.001).with_lab_settle_ms(880);
        for p in [0.9, 0.1, 0.9, 0.1, 0.9] {
            assert_eq!(e.observe(0.03, Some(p), FRAME), Listening);
        }
        assert_eq!(e.telemetry().vad_voice_ms, 240);
        assert_eq!(blocks(&mut e, 7, 0.001, 0.02), Listening);
        // Exactly at the old RMS cutoff the vowel is still audible to VAD.
        assert_eq!(e.observe(0.001, Some(0.5), FRAME), Listening);
        for invalid in [None, Some(f32::NAN), Some(2.)] {
            assert_eq!(e.observe(0.001, invalid, FRAME), Listening);
        }
        assert_eq!(blocks(&mut e, 8, 0.001, 0.02), Complete);
        assert_eq!(e.telemetry().vad_voice_ms, 320);
    }

    #[test]
    fn cap_trims_the_last_block_and_never_dispatches_an_unsettled_capture() {
        let mut before_cap = PostWakeEndpoint::new(0.001).with_lab_settle_ms(800);
        assert_eq!(blocks(&mut before_cap, 52, 0.03, 0.95), Listening);
        assert_eq!(blocks(&mut before_cap, 10, 0.001, 0.02), Complete);
        assert_eq!(before_cap.remaining(), Duration::from_millis(40));

        for wait in [800, 880] {
            let mut e = PostWakeEndpoint::new(0.001).with_lab_settle_ms(wait);
            assert_eq!(blocks(&mut e, 53, 0.03, 0.95), Listening);
            assert_eq!(blocks(&mut e, 9, 0.001, 0.02), Listening);
            assert_eq!(e.remaining(), Duration::from_millis(40));
            let decision = e.observe(0.001, Some(0.02), FRAME);
            assert_eq!(decision, IncompleteAtMax);
            assert!(!decision.dispatches());
            assert!(e.remaining().is_zero());
            assert_eq!(e.observe(0.001, Some(0.02), FRAME), decision);
        }
    }

    #[test]
    fn stalled_microphone_cannot_supply_silence_to_the_lab_veto() {
        let mut e = PostWakeEndpoint::new(0.001).with_lab_settle_ms(800);
        assert_eq!(blocks(&mut e, 8, 0.03, 0.9), Listening);
        assert_eq!(blocks(&mut e, 9, 0.001, 0.02), Listening);
        assert_eq!(e.check_stall(MAX_CAPTURE), Listening);
        assert_eq!(e.check_stall(MAX_CAPTURE + STALL_MARGIN), IncompleteAtMax);
    }
}

#[cfg(all(test, feature = "voice-lab"))]
mod grace_tests {
    use super::EndpointDecision::{Complete, IncompleteAtMax, Listening, NoSpeech};
    use super::*;

    const FRAME: Duration = Duration::from_millis(80);

    fn frames(e: &mut PostWakeEndpoint, n: usize, voiced: bool) -> EndpointDecision {
        let (rms, vad) = if voiced { (0.04, 0.9) } else { (0.001, 0.01) };
        let mut result = Listening;
        for _ in 0..n {
            assert_eq!(result, Listening, "closed before the last frame");
            result = e.observe(rms, Some(vad), FRAME);
        }
        result
    }

    fn short_word() -> PostWakeEndpoint {
        let mut e = PostWakeEndpoint::new(0.001).with_lab_short_prefix(true);
        assert_eq!(frames(&mut e, 3, true), Listening);
        e
    }

    #[test]
    fn only_a_proven_primary_can_delay_the_close() {
        for mut e in [
            PostWakeEndpoint::new(0.001),
            PostWakeEndpoint::new(0.001).with_lab_short_prefix(false),
            PostWakeEndpoint::with_preroll_speech(0.001, true),
        ] {
            assert_eq!(frames(&mut e, 3, true), Listening);
            assert_eq!(frames(&mut e, 10, false), Complete);
        }
        let mut lost = short_word();
        assert_eq!(frames(&mut lost, 9, false), Listening);
        lost.exclude_lab_short();
        assert_eq!(frames(&mut lost, 1, false), Complete);
    }

    #[test]
    fn four_level_frames_qualify_five_do_not_and_vad_alone_is_not_level() {
        for loud in [4, 5] {
            let mut e = PostWakeEndpoint::new(0.001).with_lab_short_prefix(true);
            assert_eq!(frames(&mut e, loud, true), Listening);
            if loud == 4 {
                assert_eq!(e.observe(0.001, Some(0.9), FRAME), Listening);
            }
            assert_eq!(e.telemetry().vad_voice_ms, 400);
            assert_eq!(e.level_voice, FRAME * loud as u32);
            if loud == 4 {
                assert_eq!(frames(&mut e, 8, false), Listening);
                assert_eq!(frames(&mut e, 7, false), Complete);
            } else {
                assert_eq!(frames(&mut e, 8, false), Complete);
            }
        }
    }

    #[test]
    fn inclusive_first_close_has_a_single_absolute_deadline() {
        for at in [1000, 1040, 1120] {
            let mut e = short_word();
            let quiet = |e: &mut PostWakeEndpoint, ms| {
                e.observe(0.001, Some(0.01), Duration::from_millis(ms))
            };
            assert_eq!(quiet(&mut e, at - 240), Listening);
            // A second eligible close must not push the deadline forward.
            assert_eq!(quiet(&mut e, 1120 - at), Listening);
            assert_eq!(quiet(&mut e, 479), Listening);
            assert_eq!(quiet(&mut e, 1), Complete);
            assert_eq!(e.remaining(), Duration::from_millis(3400));
            assert_eq!(frames(&mut e, 1, true), Complete);
            assert_eq!(e.telemetry().voice_ms, 240);
        }
    }

    #[test]
    fn first_later_close_and_other_settling_trials_are_unchanged() {
        for at in [1121, 1200, 1599] {
            let mut e = short_word();
            // Even a quiet observation 1 ms before MIN_LISTEN cannot arm F.
            assert_eq!(
                e.observe(0.001, Some(0.01), Duration::from_millis(759)),
                Listening
            );
            assert_eq!(
                e.observe(0.001, Some(0.01), Duration::from_millis(at - 999)),
                Complete
            );
        }
        for (ms, blocks) in [(800, 10), (880, 11)] {
            let mut e = PostWakeEndpoint::new(0.001)
                .with_lab_settle_ms(ms)
                .with_lab_short_prefix(true);
            assert_eq!(frames(&mut e, 3, true), Listening);
            assert_eq!(frames(&mut e, blocks, false), Complete);
        }
    }

    #[test]
    fn return_after_960_ms_or_on_the_deadline_still_needs_a_quiet_end() {
        for (first, gap) in [(3, 12), (6, 12), (3, 16)] {
            let mut e = PostWakeEndpoint::new(0.001).with_lab_short_prefix(true);
            // Preserve F's six VAD frames at the upper timing boundary,
            // but only four with level evidence for the G candidate.
            for _ in 4..first {
                assert_eq!(e.observe(0.001, Some(0.9), FRAME), Listening);
            }
            assert_eq!(frames(&mut e, first.min(4), true), Listening);
            assert_eq!(frames(&mut e, gap, false), Listening);
            assert_eq!(frames(&mut e, 4, true), Listening);
            assert_eq!(frames(&mut e, 8, false), Complete);
            assert_eq!(e.telemetry().vad_voice_ms, (first + 4) as u64 * 80);
            assert_eq!(e.elapsed, FRAME * (first + gap + 4 + 8) as u32);
        }
    }

    #[test]
    fn ordinary_minimum_is_required_and_prefix_alone_uses_its_original_clock() {
        let mut fast =
            PostWakeEndpoint::with_preroll_speech(0.001, true).with_lab_short_prefix(true);
        assert_eq!(frames(&mut fast, 15, false), Complete);
        let mut tail =
            PostWakeEndpoint::with_preroll_speech(0.001, true).with_lab_short_prefix(true);
        assert_eq!(frames(&mut tail, 1, true), Listening);
        assert_eq!(frames(&mut tail, 19, false), Complete);
        let mut short = PostWakeEndpoint::new(0.001).with_lab_short_prefix(true);
        assert_eq!(frames(&mut short, 2, true), Listening);
        assert_eq!(frames(&mut short, 30, false), NoSpeech);
    }

    #[test]
    fn level_without_speech_evidence_cannot_arm_a_hold() {
        let mut e = PostWakeEndpoint::new(0.001).with_lab_short_prefix(true);
        assert_eq!(e.observe(0.04, Some(0.01), MIN_VOICE), Listening);
        assert_eq!(frames(&mut e, 11, false), Listening);
        // First admissible evidence at 1200 ms, below the voiced threshold.
        assert_eq!(e.observe(0.001, Some(0.25), FRAME), Complete);
    }

    #[test]
    fn agc_replay_during_grace_cannot_reset_the_clock_or_count_vad_twice() {
        let mut e = PostWakeEndpoint::new(0.005).with_lab_short_prefix(true);
        assert_eq!(frames(&mut e, 3, true), Listening);
        for _ in 0..10 {
            assert_eq!(e.observe(0.005, Some(0.01), FRAME), Listening);
        }
        let before = e.level_threshold();
        assert_eq!(frames(&mut e, 7, false), Complete);
        assert!(e.level_threshold() < before);
        assert_eq!(e.telemetry().vad_voice_ms, 240);
        assert_eq!(e.elapsed, Duration::from_millis(1600));
    }

    #[test]
    fn a_gap_cannot_supply_the_missing_silence_or_transfer_the_hold() {
        let mut e = short_word();
        assert_eq!(frames(&mut e, 10, false), Listening);
        assert_eq!(e.check_stall(Duration::from_millis(5999)), Listening);
        assert_eq!(e.elapsed, Duration::from_millis(1040));
        assert_eq!(e.check_stall(Duration::from_secs(6)), IncompleteAtMax);
        assert_eq!(frames(&mut e, 1, false), IncompleteAtMax);
        let mut fresh = PostWakeEndpoint::new(0.001).with_lab_short_prefix(true);
        assert_eq!(frames(&mut fresh, 7, true), Listening);
        assert_eq!(frames(&mut fresh, 8, false), Complete);
    }

    #[test]
    fn interruption_keeps_priority_over_positive_evidence() {
        let mut e = PostWakeEndpoint::new(0.001).with_late_onset_allowed(true);
        for _ in 0..30 {
            assert_eq!(
                e.observe_primary(0.001, Some(0.01), FRAME, true, || panic!()),
                Listening
            );
        }
        assert_eq!(
            e.observe_primary(0.04, Some(0.9), FRAME, true, || true),
            Listening
        );
        assert_eq!(
            e.observe_primary(0.04, Some(0.9), FRAME, true, || panic!()),
            Listening
        );
        assert_eq!(
            e.observe_primary(0.04, Some(0.9), FRAME, false, || panic!()),
            NoSpeech
        );
        assert_eq!(e.telemetry().voice_ms, 240);
    }

    #[test]
    fn returning_voice_at_the_cap_stays_incomplete_and_consumes_only_40_ms() {
        let mut e = short_word();
        assert_eq!(frames(&mut e, 10, false), Listening);
        assert_eq!(frames(&mut e, 49, true), Listening);
        assert_eq!(e.remaining(), Duration::from_millis(40));
        assert_eq!(frames(&mut e, 1, true), IncompleteAtMax);
        assert_eq!(e.elapsed, MAX_CAPTURE);
        assert_eq!(e.telemetry().voice_ms, 240 + 49 * 80 + 40);
    }
}
