//! Closed, room-level reasons for the wake.dropped counter. No clip IDs,
//! recording data or error strings cross this diagnostic boundary.
use nexa_proto::v1::UtteranceKind;

#[derive(Clone, Copy)]
pub(crate) enum ShadowFailure {
    Disabled,
    Empty,
    Model,
    MissingProof,
    PermitClosed,
    PermitTimeout,
    WorkerTimeout,
    WorkerJoin,
    ModelLock,
}

impl ShadowFailure {
    pub(crate) fn cause(self) -> &'static str {
        match self {
            Self::Disabled => "verifier_disabled",
            Self::Empty => "empty_text",
            Self::Model => "model_error",
            Self::MissingProof => "missing_quiet_proof",
            Self::PermitClosed => "permit_closed",
            Self::PermitTimeout => "permit_timeout",
            Self::WorkerTimeout => "worker_timeout",
            Self::WorkerJoin => "worker_join_error",
            Self::ModelLock => "model_lock_error",
        }
    }

    fn reason(self) -> &'static str {
        // Keep the original broad classification for existing log readers.
        match self {
            Self::Disabled | Self::Empty | Self::Model | Self::MissingProof => "no_verified_text",
            _ => "unavailable_or_timeout",
        }
    }
}

pub(crate) enum QueueFailure {
    Full,
    Closed,
}

impl QueueFailure {
    fn cause(self) -> &'static str {
        match self {
            Self::Full => "queue_full",
            Self::Closed => "queue_closed",
        }
    }
}

pub(crate) enum ProvisionalVeto {
    Primary,
    Reserve,
    Playback,
    Echo,
    PlaybackState,
    SecondaryScore,
    InvalidSecondaryScore,
    Interruption,
    MissingStamp,
    FollowUp,
    PrimaryScore,
    InvalidPrimaryScore,
    MissingProof,
    InvalidProof,
}

impl ProvisionalVeto {
    fn cause(self) -> &'static str {
        match self {
            Self::Primary => "primary_active",
            Self::Reserve => "reserve_active",
            Self::Playback => "playback_active",
            Self::Echo => "echo_tail",
            Self::PlaybackState => "playback_state_error",
            Self::SecondaryScore => "secondary_score_unavailable",
            Self::InvalidSecondaryScore => "secondary_score_invalid",
            Self::Interruption => "interruption_active",
            Self::MissingStamp => "missing_frame_stamp",
            Self::FollowUp => "follow_up_active",
            Self::PrimaryScore => "primary_threshold_met",
            Self::InvalidPrimaryScore => "primary_score_invalid",
            Self::MissingProof => "missing_quiet_proof",
            Self::InvalidProof => "quiet_proof_invalid",
        }
    }
}

pub(crate) enum WakeDrop {
    CaptureGap {
        discarded_samples: usize,
    },
    Provisional(ProvisionalVeto),
    SecondaryQueue(QueueFailure),
    RecoveryQueue(QueueFailure),
    StandbyExpired,
    ArbitrationExpired {
        age_ms: u64,
    },
    NextTurn,
    VerificationQueueClosed,
    Verification(ShadowFailure),
    #[cfg(feature = "voice-lab")]
    LabPermitExpired,
    #[cfg(feature = "voice-lab")]
    LabSecondaryYield,
    #[cfg(feature = "voice-lab")]
    LabLiteralVeto,
    InvalidProof,
    PlaybackActive,
    PlaybackState,
    EpochClosed(UtteranceKind),
    NoSubscribers(UtteranceKind),
}

impl WakeDrop {
    /// Mark the existing diagnostic itself, not a second event. The marker
    /// distinguishes counted losses from e.g. an ordinary capture shutdown.
    pub(crate) fn report(self, room_id: &str) {
        macro_rules! report {
            ($level:ident, $stage:literal, $cause:expr, $($context:tt)+) => {
                tracing::$level!(wake_dropped = true, room_id, stage = $stage, cause = $cause, $($context)+)
            };
        }
        match self {
            Self::CaptureGap { discarded_samples } => report!(
                warn,
                "capture",
                "discontinuity",
                discarded_samples,
                command = true,
                "capture samples lost; clearing partial speech"
            ),
            Self::Provisional(veto) => report!(
                info,
                "provisional",
                veto.cause(),
                "provisional wake superseded"
            ),
            Self::SecondaryQueue(error) => report!(
                warn,
                "secondary_enqueue",
                error.cause(),
                "additional wake enqueue failed"
            ),
            Self::RecoveryQueue(error) => report!(
                warn,
                "recovery_enqueue",
                error.cause(),
                "recovered wake enqueue failed"
            ),
            Self::StandbyExpired => {
                report!(warn, "standby", "reserve_expired", "wake reserve expired")
            }
            Self::ArbitrationExpired { age_ms } => report!(
                warn,
                "arbitration",
                "claim_expired",
                age_ms,
                "wake arbitration expired before completion"
            ),
            Self::NextTurn | Self::VerificationQueueClosed => {
                let cause = if matches!(self, Self::NextTurn) {
                    "next_turn"
                } else {
                    "queue_closed"
                };
                report!(
                    info,
                    "secondary_verification",
                    cause,
                    "additional wake verification cancelled"
                )
            }
            Self::Verification(error) => report!(
                warn,
                "secondary_verification",
                error.cause(),
                reason = error.reason(),
                "additional wake verification failed"
            ),
            #[cfg(feature = "voice-lab")]
            Self::LabSecondaryYield => report!(
                info,
                "secondary_publication",
                "lab_secondary_yield",
                "lab wake withheld at the shared secondary election"
            ),
            #[cfg(feature = "voice-lab")]
            Self::LabLiteralVeto => report!(
                info,
                "secondary_publication",
                "lab_literal_veto",
                "lab probe withheld by literal screen"
            ),
            #[cfg(feature = "voice-lab")]
            Self::LabPermitExpired => report!(
                info,
                "secondary_publication",
                "lab_permit_expired",
                "lab wake expired"
            ),
            Self::InvalidProof | Self::PlaybackActive | Self::PlaybackState => {
                let cause = match self {
                    Self::InvalidProof => "quiet_proof_invalid",
                    Self::PlaybackActive => "playback_active",
                    _ => "playback_state_error",
                };
                report!(
                    info,
                    "secondary_publication",
                    cause,
                    "verified clip superseded before publication"
                )
            }
            Self::EpochClosed(kind) | Self::NoSubscribers(kind) => {
                let cause = if matches!(self, Self::EpochClosed(_)) {
                    "capture_epoch_closed"
                } else {
                    "no_subscribers"
                };
                report!(
                    warn,
                    "publication",
                    cause,
                    kind = kind.as_str_name(),
                    reason = cause,
                    "utterance publication skipped"
                )
            }
        }
    }
}
