//! Per-room wake hysteresis and cooldown for repeated rejected captures.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

const REJECT_WINDOW: Duration = Duration::from_secs(180);
const STRICT_REJECTS: usize = 3;
const COOLDOWN_REJECTS: usize = 6;
const COOLDOWN: Duration = Duration::from_secs(30);
const QUIET_TO_NORMAL: Duration = Duration::from_secs(120);
const FOLLOW_UP_GRACE: Duration = Duration::from_secs(12);
const STRICT_SCORE: f32 = 0.45;
pub(crate) const COOLDOWN_OVERRIDE: f32 = 0.85;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GuardState {
    #[default]
    Normal,
    Strict,
    Cooldown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureOutcome {
    Accepted,
    Rejected,
    OtherFailure,
}

/// Keep a separate instance per room. The caller supplies the monotonic clock.
#[derive(Debug, Default, Clone)]
pub struct AmbientGuard {
    state: GuardState,
    last_reject: Option<Instant>,
    last_accept: Option<Instant>,
    cooldown_start: Option<Instant>,
    rejects: VecDeque<Instant>,
}

impl AmbientGuard {
    /// Read the effective state without advancing either live clock. State
    /// expiry can clear the rejection history but never reads its entries.
    /// Copy only the timers and state so the frame path does not allocate.
    pub(crate) fn observed_state(&self, now: Instant) -> GuardState {
        Self {
            rejects: VecDeque::new(),
            ..*self
        }
        .state(now)
    }

    pub fn state(&mut self, now: Instant) -> GuardState {
        if self
            .cooldown_start
            .is_some_and(|start| now.saturating_duration_since(start) >= COOLDOWN)
        {
            self.state = GuardState::Strict;
            self.cooldown_start = None;
            self.rejects.clear();
        }
        if self.state == GuardState::Strict
            && self
                .last_reject
                .is_some_and(|last| now.saturating_duration_since(last) >= QUIET_TO_NORMAL)
        {
            self.state = GuardState::Normal;
            self.rejects.clear();
        }
        self.state
    }

    /// Consult the same cooldown without changing a primary detector's
    /// timers, even when a future sensitivity setting changes the floors.
    pub(crate) fn permits_secondary(&self, now: Instant, score: f32) -> bool {
        self.clone().allow_wake(now, score)
    }

    /// Apply guard policy to a candidate already detected by the wake engine.
    pub fn allow_wake(&mut self, now: Instant, score: f32) -> bool {
        let state = self.state(now);
        if !(0.0..=1.0).contains(&score) {
            return false;
        }
        match state {
            GuardState::Normal => true,
            GuardState::Strict if score < STRICT_SCORE => {
                self.last_reject = Some(now);
                false
            }
            GuardState::Strict => true,
            GuardState::Cooldown => score >= COOLDOWN_OVERRIDE,
        }
    }

    pub fn record(&mut self, now: Instant, outcome: CaptureOutcome) {
        let state = self.state(now);
        match outcome {
            CaptureOutcome::Accepted => self.last_accept = Some(now),
            CaptureOutcome::OtherFailure => (),
            CaptureOutcome::Rejected => {
                self.last_reject = Some(now);
                let limit = match state {
                    GuardState::Normal => STRICT_REJECTS,
                    GuardState::Strict => COOLDOWN_REJECTS,
                    GuardState::Cooldown => return,
                };
                self.rejects
                    .retain(|time| now.saturating_duration_since(*time) <= REJECT_WINDOW);
                self.rejects.push_back(now);
                if self.rejects.len() >= limit {
                    self.rejects.clear();
                    self.state = if state == GuardState::Normal {
                        GuardState::Strict
                    } else {
                        self.cooldown_start = Some(now);
                        GuardState::Cooldown
                    };
                }
            }
        }
    }

    /// In strict mode, allow follow-up only within the grace period of an accepted capture.
    pub fn allow_follow_up(&mut self, now: Instant) -> bool {
        match self.state(now) {
            GuardState::Normal => true,
            GuardState::Strict => self
                .last_accept
                .is_some_and(|last| now.saturating_duration_since(last) < FOLLOW_UP_GRACE),
            GuardState::Cooldown => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_observation_matches_expiry_without_advancing_the_detector() {
        let mut guard = AmbientGuard::default();
        let t = Instant::now();
        let tick = Duration::from_nanos(1);
        for n in 0..=STRICT_REJECTS + COOLDOWN_REJECTS {
            if n != 0 {
                guard.record(t, CaptureOutcome::Rejected);
            }
            let before = guard.clone();
            for delta in [
                Duration::ZERO,
                COOLDOWN - tick,
                COOLDOWN,
                QUIET_TO_NORMAL - tick,
                QUIET_TO_NORMAL,
            ] {
                assert_eq!(
                    guard.observed_state(t + delta),
                    before.clone().state(t + delta)
                );
                assert_eq!(guard.state, before.state);
                assert_eq!(guard.last_reject, before.last_reject);
                assert_eq!(guard.cooldown_start, before.cooldown_start);
                assert_eq!(guard.rejects, before.rejects);
            }
        }
        assert_eq!(guard.observed_state(t), GuardState::Cooldown);
        assert_eq!(guard.observed_state(t + COOLDOWN), GuardState::Strict);
        assert_eq!(
            guard.observed_state(t + QUIET_TO_NORMAL),
            GuardState::Normal
        );
        assert!(!guard.allow_wake(t + COOLDOWN - tick, 0.84));
    }

    #[test]
    fn multi_rate_wake_never_moves_the_primary_rejection_or_cooldown_clock() {
        let mut guard = AmbientGuard::default();
        let t = Instant::now();
        for _ in 0..STRICT_REJECTS {
            guard.record(t, CaptureOutcome::Rejected);
        }
        assert_eq!(guard.state(t), GuardState::Strict);
        let almost = t + QUIET_TO_NORMAL - Duration::from_millis(1);
        assert!(!guard.permits_secondary(almost, STRICT_SCORE - 0.01));
        assert!(guard.permits_secondary(almost, 0.56));
        assert_eq!(guard.last_reject, Some(t));
        assert_eq!(guard.state(t + QUIET_TO_NORMAL), GuardState::Normal);

        let t = t + QUIET_TO_NORMAL;
        for _ in 0..STRICT_REJECTS + COOLDOWN_REJECTS {
            guard.record(t, CaptureOutcome::Rejected);
        }
        assert_eq!(guard.state(t), GuardState::Cooldown);
        assert!(!guard.permits_secondary(t, 0.56));
        assert!(guard.permits_secondary(t + COOLDOWN, 0.56));
        assert_eq!(guard.cooldown_start, Some(t));
        assert_eq!(guard.state, GuardState::Cooldown);
        assert_eq!(guard.state(t + COOLDOWN), GuardState::Strict);
    }
}
