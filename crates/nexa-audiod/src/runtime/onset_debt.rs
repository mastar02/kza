//! LP3. Activity bits only. An actual primary trigger has to win on its
//! own before an adjacent rejected syllable can veto the delivered crop.
use super::{EndpointDecision, PostWakeEndpoint, Recording, UtteranceKind, WAKE_PREROLL_FRAMES};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Level {
    Quiet,
    Speech,
    Other,
}

impl Level {
    fn classify(speech: f32, rms: f32) -> Self {
        if (0.0..0.2).contains(&speech) && rms > 0.0 && rms <= 0.004 {
            Self::Quiet
        } else if (0.50..=1.).contains(&speech) && (0.006..=1.).contains(&rms) {
            Self::Speech
        } else {
            Self::Other
        }
    }
}

#[derive(Default)]
enum Stage {
    #[default]
    Idle,
    // After a quiet primary. Counter zero excludes the trigger itself.
    Listening {
        frames: u8,
        heard: u8,
    },
    // 1–2 withheld speech frames. Only the initial contiguous run counts.
    Missing {
        lost: u8,
        fresh: u8,
        pause: u8,
    },
    // The next primary already opened normally, before this bit was set.
    Cut,
}

#[derive(Default)]
pub(super) struct Tracker {
    stage: Stage,
    last: u64,
}

impl Tracker {
    /// LP6 synthetic treatment only. Expires an entirely quiet primary
    /// after 20 contiguous, valid frames. Never extends or opens a claim.
    #[cfg(feature = "voice-lab")]
    pub(super) fn early_quiet(&self, level: Level, decision: EndpointDecision) -> EndpointDecision {
        if matches!(
            self.stage,
            Stage::Listening {
                frames: 19,
                heard: 0
            }
        ) && decision == EndpointDecision::Listening
            && level == Level::Quiet
        {
            return EndpointDecision::NoSpeech;
        }
        decision
    }

    pub(super) fn active(&self) -> bool {
        !matches!(self.stage, Stage::Idle)
    }

    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Missing or interrupted capture is never evidence across a boundary.
    pub(super) fn frame(&mut self, index: Option<u64>, speech: f32, rms: f32) -> Level {
        let Some(index) = index else {
            self.clear();
            return Level::Other;
        };
        if self.last.checked_add(1) != Some(index) {
            self.clear();
        }
        self.last = index;
        Level::classify(speech, rms)
    }

    /// The capture pipeline already made its decision. Never extend a
    /// timeout or return a veto for a rejected or still-listening attempt.
    pub(super) fn captured(
        &mut self,
        level: Level,
        decision: EndpointDecision,
        endpoint: &PostWakeEndpoint,
    ) -> bool {
        match std::mem::take(&mut self.stage) {
            Stage::Cut => {
                if decision == EndpointDecision::Listening {
                    self.stage = Stage::Cut;
                }
                return decision.dispatches();
            }
            Stage::Listening { frames, heard } => {
                let frames = frames + 1;
                let heard = match level {
                    Level::Quiet if heard == 0 => 0,
                    Level::Speech if frames >= 31 => heard + 1,
                    _ => return false,
                };
                if frames < 32 && decision == EndpointDecision::Listening {
                    self.stage = Stage::Listening { frames, heard };
                } else if frames == 32 && heard > 0 && decision == EndpointDecision::NoSpeech {
                    let stats = endpoint.telemetry();
                    // Earlier level alone, VAD hangover or an interrupted
                    // confirmation cannot count as just the final syllable.
                    if stats.voice_ms == u64::from(heard) * 80
                        && stats.vad_voice_ms == stats.voice_ms
                    {
                        self.stage = Stage::Missing {
                            lost: heard,
                            fresh: 0,
                            pause: 0,
                        };
                    }
                }
            }
            _ => (),
        }
        false
    }

    pub(super) fn idle(&mut self, level: Level) {
        let Stage::Missing { lost, fresh, pause } = std::mem::take(&mut self.stage) else {
            return;
        };
        if usize::from(lost + fresh + pause) >= WAKE_PREROLL_FRAMES {
            return;
        }
        // A late score can arrive during a short terminal pause. Speech
        // resuming after that pause could already be a different turn.
        let (fresh, pause) = match level {
            Level::Speech if pause == 0 => (fresh + 1, 0),
            Level::Quiet if fresh > 0 && pause < 2 => (fresh, pause + 1),
            _ => return,
        };
        self.stage = Stage::Missing { lost, fresh, pause };
    }

    /// Called exactly once after an ordinary claim has taken its own prefix.
    pub(super) fn opened(&mut self, level: Level, kept: usize, voiced: usize, eligible: bool) {
        if !eligible {
            self.clear();
            return;
        }
        self.idle(level);
        self.stage = match self.stage {
            Stage::Missing { lost, fresh, pause }
                if lost + fresh >= 3 && usize::from(fresh + pause) == kept + 1 =>
            {
                Stage::Cut
            }
            _ if level == Level::Quiet && kept >= WAKE_PREROLL_FRAMES && voiced == 0 => {
                Stage::Listening {
                    frames: 0,
                    heard: 0,
                }
            }
            _ => Stage::Idle,
        };
    }
}

/// This runs only inside the direct win branch, after the continuation
/// decision. Never turn a secondary, disputed or recovered turn into a primary.
pub(super) fn mark(recording: &mut Recording, cut: bool) {
    if cut
        && recording.kind == UtteranceKind::Command
        && recording.follow_up_of.is_none()
        && recording.uncontested_wake
        && !recording.ambiguous_source
        && !recording.clipped_prefix()
    {
        recording.leading_speech_cut = true;
    }
}
