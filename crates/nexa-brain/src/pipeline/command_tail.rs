//! Acoustic veto after the recorded endpoint. ASR and routing already
//! overlapped the observation. Only the remainder of the window is waited on.
use std::time::Duration;

use crate::Brain;
use nexa_proto::v1::{AudioUtterance, CommandTailState, WaitForCommandTailRequest};

use super::followup::Previous;

// The daemon bounds a pending window at 2500 ms from the endpoint.
// Bound a stalled transport too. The original admission deadline also applies.
const MAX_WAIT: Duration = Duration::from_millis(2600);

impl Brain {
    pub(super) async fn tail_veto(
        &self,
        u: &AudioUtterance,
        generation: u64,
        previous: &Previous,
        light_followup: bool,
    ) -> Option<&'static str> {
        let request = WaitForCommandTailRequest {
            utterance_id: u.utterance_id.clone(),
            room_id: u.room_id.clone(),
            capture_epoch: u.capture_epoch,
        };
        let rpc = tokio::time::timeout(MAX_WAIT, self.audio.wait_for_command_tail(request)).await;
        match rpc.map(|r| r.map(|v| v.state())) {
            Ok(Ok(CommandTailState::Quiet)) => (),
            Ok(Ok(CommandTailState::Continued)) => return Some("speech_continued"),
            _ => return Some("speech_tail_unavailable"),
        }
        // A positive response never extends an earlier permission. The
        // subscription, wall clock or acoustic parent may have changed.
        let now = self.now();
        let monotonic = self.clock.monotonic();
        if self.active.followups.generation() != generation {
            return Some("stale_voice_stream");
        }
        if u.captured_at_unix_ms == 0
            || now
                .checked_sub(u.captured_at_unix_ms)
                .is_none_or(|age| age >= super::dispatch::RECOVERY_MAX_AGE_MS)
        {
            return Some("speech_tail_expired");
        }
        if (light_followup && !previous.permits_light(monotonic, now))
            || matches!(previous, Previous::General {expires} if monotonic >= *expires)
        {
            return Some("speech_tail_expired");
        }
        None
    }
}
