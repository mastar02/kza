//! Per-capture diagnostics. Only scores and monotonic instants, never PCM.

use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use nexa_proto::v1::WakePeak;

pub(crate) const WINDOW_MS: u64 = 15_000;
const WINDOW: Duration = Duration::from_millis(WINDOW_MS);
// At most 188 scheduled 80 ms frames. Bound replay and catch-up bursts too.
const CAPACITY: usize = 188;

pub(crate) struct RecentScores(VecDeque<(Instant, f32)>);

impl RecentScores {
    pub(crate) fn new() -> Self {
        Self(VecDeque::with_capacity(CAPACITY))
    }

    pub(crate) fn observe(&mut self, now: Instant, score: f32) {
        if !(0.0..=1.0).contains(&score) {
            return;
        }
        if self.0.len() == CAPACITY {
            self.0.pop_front();
        }
        self.0.push_back((now, score));
    }

    pub(crate) fn peak(&mut self, now: Instant, threshold: f32) -> Option<WakePeak> {
        while self
            .0
            .front()
            .is_some_and(|(at, _)| now.saturating_duration_since(*at) >= WINDOW)
        {
            self.0.pop_front();
        }
        if !(threshold > 0.0 && threshold <= 1.0) {
            return None;
        }
        // Ties go to the most recent observation.
        let (at, score) = self.0.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
        let age_ms = now
            .checked_duration_since(*at)?
            .as_millis()
            .try_into()
            .ok()?;
        Some(WakePeak {
            score: *score,
            threshold,
            age_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_peak_expires_without_losing_the_next_lower_score() {
        let mut samples = RecentScores::new();
        let at = Instant::now();
        assert!(samples.peak(at, 0.4).is_none());
        samples.observe(at, 0.257);
        for bad in [f32::NAN, f32::INFINITY, -0.1, 1.01] {
            samples.observe(at, bad);
        }
        samples.observe(at + Duration::from_secs(2), 0.15);
        samples.observe(at + Duration::from_secs(3), 0.15);
        assert_eq!(
            samples.peak(at + Duration::from_millis(14_999), 0.4),
            Some(WakePeak {
                score: 0.257,
                threshold: 0.4,
                age_ms: 14_999
            })
        );
        assert_eq!(
            samples.peak(at + WINDOW, 0.4),
            Some(WakePeak {
                score: 0.15,
                threshold: 0.4,
                age_ms: 12_000
            })
        );
        assert!(
            samples
                .peak(at + WINDOW + Duration::from_secs(3), 0.4)
                .is_none()
        );
        assert!(samples.0.is_empty());
    }

    #[test]
    fn recent_peak_bounds_backlog_and_rejects_unknown_cutoffs() {
        let mut samples = RecentScores::new();
        let at = Instant::now();
        samples.observe(at, 1.0);
        for _ in 0..2 * CAPACITY {
            samples.observe(at, 0.0);
        }
        assert_eq!(samples.0.len(), CAPACITY);
        assert_eq!(
            samples.peak(at, 0.4),
            Some(WakePeak {
                score: 0.0,
                threshold: 0.4,
                age_ms: 0
            })
        );
        for bad in [f32::NAN, f32::INFINITY, -0.1, 0.0, 1.01] {
            assert!(samples.peak(at, bad).is_none());
        }
    }
}
