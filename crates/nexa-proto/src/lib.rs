//! Shared Protobuf/gRPC wire contracts and core domain invariants for Nexa v2.
//!
//! This crate is the dependency-free leaf of the workspace DAG. All inter-daemon
//! communication over local Unix Domain Sockets (`$XDG_RUNTIME_DIR/nexa/*.sock`)
//! compiles against these generated schemas.

#![allow(clippy::all)]

pub mod v1 {
    tonic::include_proto!("nexa.v1");
}

#[cfg(feature = "private-pair")]
pub mod pair;
mod review_wire;
pub use review_wire::valid_spanish_pair;

/// Canonical socket file names under `$XDG_RUNTIME_DIR/nexa/`.
pub mod sockets {
    pub const AUDIO: &str = "audio.sock";
    pub const ML: &str = "ml.sock";
    pub const MEMORY: &str = "memory.sock";
    pub const BRAIN: &str = "brain.sock";
}

/// Bounds shared by the ambient segmenter, the idle sweep and the privacy
/// checks. The capture timestamp refers to the trigger, after the pre-roll.
pub const AMBIENT_PREROLL_MS: u64 = 480;
pub const AMBIENT_MAX_SEGMENT_MS: u64 = 12_000;

/// A segment queued during a pause must not outlive that pause. At the
/// millisecond boundary we cannot establish which event happened first.
#[must_use]
pub fn ambient_observation_allowed(status: &v1::AmbientControlStatus, captured_at_ms: u64) -> bool {
    !status.paused
        && captured_at_ms != 0
        && match status.updated_at_unix_ms {
            0 => status.revision == 0,
            resume => captured_at_ms.saturating_sub(AMBIENT_PREROLL_MS) > resume,
        }
}

/// Pure helper enforcing KZA's honest mute confirmation invariant:
/// silence never counts as a stop ACK.
#[must_use]
pub fn is_total_mute_confirmed(status: &v1::CaptureControlStatus) -> bool {
    status.phase == v1::CapturePhase::Muted as i32
        && status.persisted_muted
        && status.ingress_sealed
        && status.supported
        && status.pending_operations == 0
        && status.live_capture_owners == 0
        && status.carried_capture_owners == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    #[test]
    fn guard_observations_extend_the_original_wake_counters_on_the_wire()
    -> Result<(), prost::DecodeError> {
        let legacy: Vec<_> = (1_u8..=10).flat_map(|n| [8 * n, n]).collect();
        let mut counters = v1::WakeCounters::decode(legacy.as_slice())?;
        assert_eq!(counters.guard_blocked_frames, 9);
        assert_eq!(counters.playback_blocked_frames, 10);
        assert_eq!(counters.guard_normal_frames, 0);
        assert_eq!(counters.guard_strict_frames, 0);
        assert_eq!(counters.guard_cooldown_frames, 0);
        assert_eq!(counters.encode_to_vec(), legacy);
        counters.guard_normal_frames = 11;
        counters.guard_strict_frames = 12;
        counters.guard_cooldown_frames = 13;
        counters.guard_strict_blocked_frames = 14;
        counters.guard_cooldown_blocked_frames = 15;
        counters.guard_strict_blocked_voice_frames = 16;
        counters.guard_cooldown_blocked_voice_frames = 17;
        counters.guard_normal_voice_frames = 18;
        counters.guard_strict_voice_frames = 19;
        counters.guard_cooldown_voice_frames = 20;
        let mut wire = legacy;
        wire.extend((11_u8..=15).flat_map(|n| [8 * n, n]));
        wire.extend((16_u8..=20).flat_map(|n| [8 * n, 1, n]));
        assert_eq!(counters.encode_to_vec(), wire);
        assert_eq!(v1::WakeCounters::decode(wire.as_slice())?, counters);
        Ok(())
    }

    #[test]
    fn ambient_segments_must_be_wholly_after_the_most_recent_resume() {
        let mut status = v1::AmbientControlStatus::default();
        assert!(!ambient_observation_allowed(&status, 0));
        assert!(ambient_observation_allowed(&status, 1));
        status.paused = true;
        assert!(!ambient_observation_allowed(&status, 6000));
        status.paused = false;
        status.revision = 2;
        assert!(!ambient_observation_allowed(&status, 6000));
        status.updated_at_unix_ms = 5000;
        for start in [0, 1, 480, 4999, 5000, 5479, 5480] {
            assert!(!ambient_observation_allowed(&status, start), "{start}");
        }
        assert!(ambient_observation_allowed(&status, 5481));
        status.updated_at_unix_ms = u64::MAX;
        assert!(!ambient_observation_allowed(&status, u64::MAX));
    }

    #[test]
    fn total_mute_confirmed_requires_all_barriers_and_zero_owners() {
        let mut status = v1::CaptureControlStatus {
            phase: v1::CapturePhase::Muted as i32,
            revision: 3,
            persisted_muted: true,
            ingress_sealed: true,
            supported: true,
            pending_operations: 0,
            live_capture_owners: 0,
            carried_capture_owners: 0,
            total_mute_confirmed: true,
        };
        assert!(is_total_mute_confirmed(&status));

        status.carried_capture_owners = 1;
        assert!(!is_total_mute_confirmed(&status));

        status.carried_capture_owners = 0;
        status.live_capture_owners = 1;
        assert!(!is_total_mute_confirmed(&status));

        status.live_capture_owners = 0;
        status.ingress_sealed = false;
        assert!(!is_total_mute_confirmed(&status));

        status.ingress_sealed = true;
        status.phase = v1::CapturePhase::Muting as i32;
        assert!(!is_total_mute_confirmed(&status));
    }

    #[test]
    fn actor_context_round_trips_over_protobuf() {
        let actor = v1::ActorContext {
            subject: "home-user-1".to_string(),
            role: v1::Role::Home as i32,
            permissions: vec![
                v1::Permission::HomeRead as i32,
                v1::Permission::HomeControl as i32,
            ],
            user_id: "person-1".to_string(),
            lease_id: "lease-abc".to_string(),
            lease_epoch: 42,
        };
        let encoded = actor.encode_to_vec();
        let decoded = v1::ActorContext::decode(encoded.as_slice()).expect("decode ActorContext");
        assert_eq!(decoded, actor);
    }
}
