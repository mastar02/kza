//! Eligibility only for review of a rejected primary. The last 40 ms are
//! real samples but not a complete comparison frame, so use sample_span,
//! which covers the unmodified fragment as well as the original pre-roll.

use super::{
    AmbientStamp, EndpointDecision, FRAME_SAMPLES, PostWakeEndpoint, Recording, SAMPLE_RATE,
    UtteranceKind, WAKE_LOOKBACK_FRAMES,
};
use crate::{endpoint::MAX_CAPTURE, paired::Rejected};

#[cfg(test)]
mod tests;

#[derive(Default)]
pub(super) struct Boundary(u64);

impl Boundary {
    // Include playback even without a reference, echo blanks and
    // interruptions. A changed audience must also exclude the old pre-roll.
    pub(super) fn exclude_through(&mut self, frame: u64) {
        self.0 = self.0.max(frame);
    }

    pub(super) fn rejected<'a>(
        &self,
        recording: &'a Recording,
        endpoint: &PostWakeEndpoint,
        decision: EndpointDecision,
        frame: u64,
        epoch: u64,
        now: AmbientStamp,
    ) -> Option<Rejected<'a>> {
        let (first, last) = recording.sample_span?;
        let samples = recording.samples.len();
        let post = MAX_CAPTURE.as_millis() as usize * SAMPLE_RATE as usize / 1000;
        let prefix = samples.checked_sub(post)?;
        let vad_voice_ms = u32::try_from(endpoint.telemetry().vad_voice_ms).ok()?;
        if decision != EndpointDecision::IncompleteAtMax
            || !endpoint.remaining().is_zero()
            || vad_voice_ms < 240
            || recording.kind != UtteranceKind::Command
            || recording.follow_up_of.is_some()
            || recording.continues_segment
            || recording.leading_speech_cut
            || !prefix.is_multiple_of(FRAME_SAMPLES)
            || !(1..=WAKE_LOOKBACK_FRAMES + 1).contains(&(prefix / FRAME_SAMPLES))
            || last.index != frame
            || !now.accepts(last.bound)
            || frame.checked_sub(self.0)? < samples.div_ceil(FRAME_SAMPLES) as u64
        {
            return None;
        }
        let start = recording.audio_start_bound(now);
        (start > 0).then_some(Rejected {
            epoch,
            id: recording.id,
            first: first.at,
            start,
            captured: recording.time,
            vad_voice_ms,
            pcm: &recording.samples,
        })
    }
}
