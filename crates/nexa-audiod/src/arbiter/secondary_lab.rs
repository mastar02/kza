//! PR3. Opt-in, synthetic-only secondary arbitration. No claim, audio,
//! command or transcript enters this table. A verification can only lose
//! eligibility. A primary always supersedes every pending secondary.

use super::{CaptureWindow, Group, OVERLAP_WINDOW, QuietProof, RETENTION_WINDOW, WakeArbiter};
use std::time::Instant;

const LIMIT: usize = 32;

#[derive(Debug, Default)]
pub(super) struct Election {
    sequence: u64,
    incomplete_until: Option<Instant>,
    candidates: Vec<Candidate>,
}

#[derive(Debug)]
struct Candidate {
    id: u64,
    room: String,
    started: Instant,
    span: CaptureWindow,
    level: f32,
    used: bool,
}

impl Candidate {
    fn overlaps(&self, other: &Self) -> bool {
        self.span.overlaps(other.span)
            || self
                .started
                .max(other.started)
                .duration_since(self.started.min(other.started))
                <= OVERLAP_WINDOW
    }
}

impl Election {
    fn register(&mut self, room: &str, now: Instant, arrived: Instant, level: f32) -> Option<u64> {
        self.candidates
            .retain(|v| now.saturating_duration_since(v.started) < RETENTION_WINDOW);
        if self.candidates.len() >= LIMIT
            || arrived > now
            || now.duration_since(arrived) >= RETENTION_WINDOW
        {
            // An untracked peer must not leave a previous candidate looking
            // uncontested or stronger merely because its entry was lost.
            self.incomplete_until = Some(now + RETENTION_WINDOW);
            return None;
        }
        self.sequence = self.sequence.checked_add(1)?;
        self.candidates.push(Candidate {
            id: self.sequence,
            room: room.to_owned(),
            started: now,
            span: CaptureWindow {
                trigger: arrived,
                last: arrived,
                prefix: None,
            },
            level,
            used: false,
        });
        Some(self.sequence)
    }

    fn extend(&mut self, id: u64, last: Instant) {
        if let Some(entry) = self.candidates.iter_mut().find(|v| v.id == id) {
            entry.span.last = entry.span.last.max(last);
        }
    }

    /// None vetoes. Some(false) means a clearly stronger, contested
    /// publication. It cannot claim privileges reserved for a solo wake.
    fn reserve(&mut self, id: u64, now: Instant) -> Option<bool> {
        let index = self.candidates.iter().position(|v| v.id == id)?;
        let entry = &self.candidates[index];
        if self.incomplete_until.is_some_and(|until| now < until)
            || entry.used
            || !(OVERLAP_WINDOW..RETENTION_WINDOW)
                .contains(&now.checked_duration_since(entry.started)?)
        {
            return None;
        }
        let mut alone = true;
        for other in &self.candidates {
            if other.id == id || !entry.overlaps(other) {
                continue;
            }
            alone = false;
            // Even failed verification by a strong peer is evidence against
            // assuming a weaker room. Missing speech evidence is not silence.
            if other.used || !Group::clear_lead(entry.level, other.level) {
                return None;
            }
        }
        // One critical section covers both the last primary check and
        // this reservation. A failed downstream send is never retried.
        self.candidates[index].used = true;
        Some(alone)
    }
}

fn strength(levels: impl Iterator<Item = f32>, threshold: f32) -> f32 {
    if !threshold.is_finite() || threshold <= 0. {
        return 0.;
    }
    let (mut a, mut b, mut best) = (0_f32, 0_f32, 0_f32);
    for level in levels {
        let mut relative = level / threshold;
        if !relative.is_finite() || relative < 1. {
            relative = 0.;
        }
        best = best.max(a.min(b).min(relative));
        (a, b) = (b, relative);
    }
    best
}

impl WakeArbiter {
    /// Explicit opt-in by the four-room simulator. Normal and other
    /// laboratory callers retain the ordinary, single-room semantics.
    #[must_use]
    pub fn synthetic_secondary() -> Self {
        let state = super::State {
            secondary: Some(Election::default()),
            ..Default::default()
        };
        Self {
            state: std::sync::Arc::new(std::sync::Mutex::new(state)),
            ..Self::default()
        }
    }
}

impl QuietProof {
    pub(crate) fn enter_secondary(
        &mut self,
        room: &str,
        arrived: Instant,
        threshold: f32,
        levels: impl Iterator<Item = f32>,
    ) {
        if !self
            .arbiter
            .state
            .lock()
            .is_ok_and(|s| s.secondary.is_some())
        {
            return;
        }
        let level = strength(levels, threshold);
        if let Ok(mut state) = self.arbiter.state.lock()
            && state.next_id == self.generation
            && let Some(election) = state.secondary.as_mut()
        {
            self.entry = election.register(room, self.started, arrived, level);
        }
    }

    pub(crate) fn extend_secondary(&self, last: Instant) {
        if let Some(id) = self.entry
            && let Ok(mut state) = self.arbiter.state.lock()
            && let Some(election) = state.secondary.as_mut()
        {
            election.extend(id, last);
        }
    }

    #[cfg(test)]
    fn secondary_publication(&self, now: Instant) -> Option<bool> {
        self.secondary_publication_for("", now)
    }

    pub(crate) fn secondary_publication_for(&self, room: &str, now: Instant) -> Option<bool> {
        let mut state = self.arbiter.state.lock().ok()?;
        if state.next_id != self.generation {
            return None;
        }
        if let Some(scene) = &state.scene {
            let id = self.entry?;
            let candidate = state
                .secondary
                .as_ref()?
                .candidates
                .iter()
                .find(|v| v.id == id)?;
            if room != candidate.room || !scene.clear(room, candidate.span.trigger) {
                return None;
            }
        }
        match state.secondary.as_mut() {
            Some(election) => election.reserve(self.entry?, now),
            None => Some(true),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn ticket(a: &WakeArbiter, t: Instant, level: f32) -> QuietProof {
        let mut p = a.quiet_proof(t, Duration::ZERO).expect("no primary");
        p.enter_secondary("", t, 1., [level; 3].into_iter());
        p
    }

    #[test]
    fn synthetic_secondary_uses_three_frames_and_never_promotes_an_impact() {
        assert_eq!(strength([10., 10., 0., 2., 3., 4.].into_iter(), 1.), 2.);
        assert_eq!(strength([10., 10., f32::NAN].into_iter(), 1.), 0.);
        assert_eq!(strength([2., 3., 4.].into_iter(), f32::NAN), 0.);
        assert_eq!(strength([1., 2., 3.].into_iter(), 2.), 0.);
    }

    #[test]
    fn synthetic_secondary_does_not_confuse_strength_with_verification_order() {
        for winner in 0..4 {
            for first in 0..4 {
                let t = Instant::now();
                let a = WakeArbiter::synthetic_secondary();
                let p: [_; 4] =
                    std::array::from_fn(|i| ticket(&a, t, if i == winner { 5. } else { 2. }));
                let end = t + OVERLAP_WINDOW;
                assert_eq!(p[winner].secondary_publication(t), None);
                for ix in (0..4).map(|k| (k + first) % 4) {
                    assert_eq!(
                        p[ix].secondary_publication(end),
                        (ix == winner).then_some(false)
                    );
                }
                assert_eq!(p[winner].secondary_publication(end), None);
            }
        }
    }

    #[test]
    fn synthetic_secondary_ties_missing_evidence_and_failed_leaders_never_release_a_peer() {
        let t = Instant::now();
        let end = t + OVERLAP_WINDOW;
        for other in [2., 1.5, 0., f32::NAN] {
            let a = WakeArbiter::synthetic_secondary();
            let x = ticket(&a, t, 2.);
            let y = ticket(&a, t, other);
            assert_eq!(x.secondary_publication(end), None);
            assert_eq!(y.secondary_publication(end), None);
        }
        let a = WakeArbiter::synthetic_secondary();
        drop(ticket(&a, t, 5.));
        let weak = ticket(&a, t, 2.);
        assert_eq!(weak.secondary_publication(end), None);
    }

    #[test]
    fn synthetic_secondary_primary_cancellation_and_late_copies_are_vetoes() {
        let a = WakeArbiter::synthetic_secondary();
        let t = Instant::now();
        let x = ticket(&a, t, 2.);
        drop(a.begin("desk", t, 0.55, 0.2));
        assert_eq!(x.secondary_publication(t + OVERLAP_WINDOW), None);
        let b = WakeArbiter::synthetic_secondary();
        let y = ticket(&b, t, 2.);
        let last = t + Duration::from_secs(3);
        y.extend_secondary(last);
        assert_eq!(y.secondary_publication(last), Some(true));
        let delayed = ticket(&b, last, 8.);
        assert_eq!(delayed.secondary_publication(last + OVERLAP_WINDOW), None);
        let independent = ticket(&b, last + Duration::from_secs(2), 1.);
        assert_eq!(
            independent.secondary_publication(last + Duration::from_secs(4)),
            Some(true)
        );
    }

    #[test]
    fn synthetic_secondary_capacity_and_expired_proofs_fail_closed() {
        let t = Instant::now();
        let a = WakeArbiter::synthetic_secondary();
        let x = ticket(&a, t, 5.);
        for _ in 1..LIMIT {
            drop(ticket(&a, t, 1.));
        }
        let full = ticket(&a, t, 10.);
        assert_eq!(full.secondary_publication(t + OVERLAP_WINDOW), None);
        assert_eq!(x.secondary_publication(t + OVERLAP_WINDOW), None);
        assert_eq!(x.secondary_publication(t + RETENTION_WINDOW), None);
        let fresh = ticket(&a, t + RETENTION_WINDOW, 2.);
        assert_eq!(
            fresh.secondary_publication(t + RETENTION_WINDOW + OVERLAP_WINDOW),
            Some(true)
        );
        assert_eq!(
            x.secondary_publication(t + RETENTION_WINDOW + OVERLAP_WINDOW),
            None
        );
    }
}
