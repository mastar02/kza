//! Publish completed guard observations with existing snapshot updates.
//! The capture heartbeat must never wait for inference on the same frame.

use super::{MicCaptureState, MicrophonesSnapshot, Mutex, Status, WakeCounters, lock};
use crate::ambient_guard::GuardState;
use nexa_proto::v1::{MicrophoneRoomStatus, WakePeak};

struct Observation {
    state: GuardState,
    voice: bool,
}

fn increment(n: &mut u64) {
    *n = n.saturating_add(1);
}

impl Observation {
    fn record(self, w: &mut WakeCounters, blocked: bool) {
        let (frames, voiced, denied) = match self.state {
            GuardState::Normal => (
                &mut w.guard_normal_frames,
                &mut w.guard_normal_voice_frames,
                None,
            ),
            GuardState::Strict => (
                &mut w.guard_strict_frames,
                &mut w.guard_strict_voice_frames,
                Some((
                    &mut w.guard_strict_blocked_frames,
                    &mut w.guard_strict_blocked_voice_frames,
                )),
            ),
            GuardState::Cooldown => (
                &mut w.guard_cooldown_frames,
                &mut w.guard_cooldown_voice_frames,
                Some((
                    &mut w.guard_cooldown_blocked_frames,
                    &mut w.guard_cooldown_blocked_voice_frames,
                )),
            ),
        };
        increment(frames);
        if self.voice {
            increment(voiced);
        }
        if blocked && let Some((all, voice)) = denied {
            increment(&mut w.guard_blocked_frames);
            increment(all);
            if self.voice {
                increment(voice);
            }
        }
    }
}

/// One owner per running room. No lock guard crosses a model call or await.
pub(crate) struct MicrophoneFrames<'a> {
    snapshot: &'a Mutex<MicrophonesSnapshot>,
    room_id: &'a str,
    pending: Option<Observation>,
}

impl<'a> MicrophoneFrames<'a> {
    pub(super) fn new(snapshot: &'a Mutex<MicrophonesSnapshot>, room_id: &'a str) -> Self {
        Self {
            snapshot,
            room_id,
            pending: None,
        }
    }

    #[allow(clippy::result_large_err)] // Same error as the tonic snapshot lock.
    pub(crate) fn capture(
        &mut self,
        room: &MicrophoneRoomStatus,
        peak: Option<WakePeak>,
    ) -> Result<(), Status> {
        debug_assert_eq!(self.room_id, room.room_id);
        let pending = self.pending.take();
        let mut snapshot = lock(self.snapshot)?;
        snapshot.observed_at_unix_ms = room.last_frame_unix_ms;
        snapshot.stale = false;
        if let Some(current) = snapshot
            .microphones
            .iter_mut()
            .find(|status| status.room_id == self.room_id)
        {
            current.state = MicCaptureState::Receiving as i32;
            current.last_rms = room.last_rms;
            // Publish denominator and overlapping fault counts atomically.
            current.frames_captured = room.frames_captured;
            current.signal_faults = room.signal_faults;
            current.last_frame_unix_ms = room.last_frame_unix_ms;
            current.wake_peak = peak;
            if let Some(frame) = pending {
                frame.record(current.wake.get_or_insert_default(), false);
            }
        }
        Ok(())
    }

    pub(crate) fn observe(&mut self, state: GuardState, speech: f32) {
        debug_assert!(self.pending.is_none());
        self.pending = Some(Observation {
            state,
            voice: (0.50..=1.0).contains(&speech),
        });
    }

    /// Publish the legacy total, its partition and the denominator together
    /// under the existing primary-veto lock, even if the stream stalls now.
    pub(crate) fn guard_blocked(&mut self) {
        self.flush(true);
    }

    fn flush(&mut self, blocked: bool) {
        if let Some(frame) = self.pending.take()
            && let Ok(mut snapshot) = lock(self.snapshot)
            && let Some(mic) = snapshot
                .microphones
                .iter_mut()
                .find(|m| m.room_id == self.room_id)
        {
            frame.record(mic.wake.get_or_insert_default(), blocked);
        }
    }
}

impl Drop for MicrophoneFrames<'_> {
    fn drop(&mut self) {
        // On a seal, reconnect, cancellation or normal shutdown there may
        // never be another frame to carry the final completed observation.
        self.flush(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_observations_are_per_room_and_only_include_valid_same_frame_voice() {
        let snapshot = Mutex::new(MicrophonesSnapshot {
            microphones: ["one", "two"]
                .map(|id| MicrophoneRoomStatus {
                    room_id: id.into(),
                    ..Default::default()
                })
                .into(),
            ..Default::default()
        });
        {
            let mut one = MicrophoneFrames::new(&snapshot, "one");
            let mut two = MicrophoneFrames::new(&snapshot, "two");
            for vad in [
                0.5_f32.next_down(),
                0.5,
                1.0,
                1.01,
                -1.,
                f32::NAN,
                f32::INFINITY,
            ] {
                one.observe(GuardState::Strict, vad);
                one.guard_blocked();
                one.guard_blocked(); // Already counted, no new observation.
            }
            two.observe(GuardState::Cooldown, 0.9);
            two.guard_blocked();
            two.observe(GuardState::Normal, 0.5);
        }
        let rows = snapshot
            .into_inner()
            .unwrap_or_else(|_| panic!("poisoned"))
            .microphones;
        let one = rows[0].wake.unwrap_or_default();
        assert_eq!(one.guard_strict_frames, 7);
        assert_eq!(one.guard_blocked_frames, 7);
        assert_eq!(one.guard_strict_blocked_frames, 7);
        assert_eq!(one.guard_strict_blocked_voice_frames, 2);
        assert_eq!(one.guard_strict_voice_frames, 2);
        assert_eq!(one.guard_cooldown_frames, 0);
        let two = rows[1].wake.unwrap_or_default();
        assert_eq!(two.guard_normal_frames, 1);
        assert_eq!(two.guard_normal_voice_frames, 1);
        assert_eq!(two.guard_cooldown_frames, 1);
        assert_eq!(two.guard_cooldown_voice_frames, 1);
        assert_eq!(two.guard_cooldown_blocked_voice_frames, 1);
        assert_eq!(two.guard_blocked_frames, 1);
        assert_eq!(two.guard_strict_frames, 0);
    }

    #[test]
    fn guard_observations_saturate_without_wrapping_or_resetting_other_totals() {
        let mut w = WakeCounters {
            detected: 101,
            guard_blocked_frames: u64::MAX - 1,
            guard_strict_frames: u64::MAX - 1,
            guard_strict_voice_frames: u64::MAX - 1,
            guard_strict_blocked_frames: u64::MAX - 1,
            guard_strict_blocked_voice_frames: u64::MAX - 1,
            ..Default::default()
        };
        for state in [GuardState::Strict, GuardState::Strict, GuardState::Cooldown] {
            Observation { state, voice: true }.record(&mut w, true);
        }
        assert_eq!(w.guard_strict_frames, u64::MAX);
        assert_eq!(w.guard_strict_voice_frames, u64::MAX);
        assert_eq!(w.guard_strict_blocked_frames, u64::MAX);
        assert_eq!(w.guard_strict_blocked_voice_frames, u64::MAX);
        assert_eq!(w.guard_blocked_frames, u64::MAX);
        assert_eq!(w.guard_cooldown_blocked_frames, 1);
        assert_eq!(w.guard_cooldown_blocked_voice_frames, 1);
        assert_eq!(w.detected, 101);
    }
}
