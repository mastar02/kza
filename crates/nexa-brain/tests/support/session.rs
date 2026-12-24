//! Hooks for a serial lab session. Never synthesize a follow-up link.

use super::*;

impl Harness {
    /// Hold the ML reply after the mock reports its mode. Use text
    /// fixtures only. Scripted capture would acquire this same lock.
    pub(crate) async fn hold_transcription(&self) -> impl Drop + use<> {
        self.script.clone().lock_owned().await
    }

    pub fn session_now(&self) -> Result<u64> {
        Ok(u64::try_from(self.clock.now())?)
    }

    /// Only called after the previous message has reached a terminal observation.
    /// Replace the whole script, including any unused read. An over-read still
    /// fails closed instead of borrowing the next utterance's transcript.
    pub async fn session_send(
        &self,
        packet: AudioUtterance,
        when: u64,
        read: TranscribeResponse,
        tail: CommandTailState,
    ) -> Result {
        if when < self.session_now()?
            || !packet.follow_up_of.is_empty()
            || !matches!(
                packet.kind(),
                UtteranceKind::Command | UtteranceKind::MultiRateWake
            )
        {
            return Err("invalid session delivery".into());
        }
        self.clock.0.store(i64::try_from(when)?, Ordering::SeqCst);
        *self.script.lock().await = Some(VecDeque::from([read]));
        // A rejected turn might have left a pending answer. Even a duplicate
        // will get exactly the original evidence if it reaches the tail RPC.
        self.tail.replies.lock().await.remove(&packet.utterance_id);
        self.tail.answer(&packet.utterance_id, tail).await;
        self.capture.send(Ok(packet)).await?;
        Ok(())
    }
}
