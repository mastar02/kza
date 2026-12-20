//! FT57-S. Causal geometry on synthetic 80 ms Silero frame peaks.
//!
//! Keep one state per room and policy. No PCM, probability history, wake
//! decision or permission to act is carried by this observer. A batch
//! comparison must discard the entire affected wave on an error, including
//! any intervals already returned before the failure.

/// `(lead, quiet_frames, keep)` in the order used by `causal_sweep.PRESETS`.
pub const PRESETS: [(usize, usize, usize); 8] = [
    (3, 6, 2),
    (6, 6, 2),
    (6, 10, 2),
    (6, 14, 2),
    (6, 18, 2),
    (6, 14, 4),
    (9, 14, 4),
    (6, 18, 4),
];

const LIMIT: usize = 80;

/// Half-open retained range in zero-based frame indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interval {
    pub start: usize,
    pub stop: usize,
    /// True only after a full run of negative votes.
    pub closed: bool,
    /// Exclusive end of the input needed for this decision, including
    /// any negative frames beyond the retained portion.
    pub observed: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid interval policy")]
    InvalidPolicy,
    #[error("invalid frame score")]
    InvalidScore,
    #[error("frame position overflow")]
    PositionOverflow,
}

#[derive(Clone, Copy, Debug, Default)]
enum Phase {
    #[default]
    Idle,
    First(usize),
    Open {
        start: usize,
        quiet: usize,
    },
}

#[derive(Debug, Default)]
struct Stream {
    observed: usize,
    floor: usize,
    phase: Phase,
}

/// One observer retains only its policy, phase and frame counters.
#[derive(Debug)]
pub struct Intervals {
    lead: usize,
    quiet_frames: usize,
    keep: usize,
    stream: Stream,
}

impl Default for Intervals {
    fn default() -> Self {
        let (lead, quiet_frames, keep) = PRESETS[0];
        Self {
            lead,
            quiet_frames,
            keep,
            stream: Stream::default(),
        }
    }
}

impl Intervals {
    /// `lead` is in `0..=12`, `quiet_frames` in `4..=20` and `keep` in `0..=quiet_frames`.
    pub fn new(lead: usize, quiet_frames: usize, keep: usize) -> Result<Self, Error> {
        if lead > 12 || !(4..=20).contains(&quiet_frames) || keep > quiet_frames {
            return Err(Error::InvalidPolicy);
        }
        Ok(Self {
            lead,
            quiet_frames,
            keep,
            stream: Stream::default(),
        })
    }

    /// Consume one complete frame. Two hits within three frames open an
    /// interval. A full quiet run wins a tie with the 80-frame cap, which
    /// includes the prefix. Errors discard all stream state.
    pub fn push(&mut self, score: f32) -> Result<Option<Interval>, Error> {
        if !(0.0..=1.0).contains(&score) {
            self.reset();
            return Err(Error::InvalidScore);
        }
        let s = &mut self.stream;
        let index = s.observed;
        let Some(end) = index.checked_add(1) else {
            self.reset();
            return Err(Error::PositionOverflow);
        };
        s.observed = end;
        let hit = score >= 0.5;
        s.phase = match s.phase {
            Phase::Open { start, quiet } => {
                let quiet = if hit { 0 } else { quiet + 1 };
                let closed = quiet == self.quiet_frames;
                if closed || end - start == LIMIT {
                    let stop = if closed {
                        end - (quiet - self.keep)
                    } else {
                        end
                    };
                    s.floor = stop;
                    s.phase = Phase::Idle;
                    return Ok(Some(Interval {
                        start,
                        stop,
                        closed,
                        observed: end,
                    }));
                }
                Phase::Open { start, quiet }
            }
            Phase::First(first) if hit && index - first <= 2 => Phase::Open {
                start: first.saturating_sub(self.lead).max(s.floor),
                quiet: 0,
            },
            _ if hit => Phase::First(index),
            other => other,
        };
        Ok(None)
    }

    /// Explicit clean EOF. Return any open interval as uncertain with all
    /// observed frames retained, then reset the origin for the next wave.
    #[must_use]
    pub fn finish(&mut self) -> Option<Interval> {
        let old = std::mem::take(&mut self.stream);
        let Phase::Open { start, .. } = old.phase else {
            return None;
        };
        Some(Interval {
            start,
            stop: old.observed,
            closed: false,
            observed: old.observed,
        })
    }

    /// Drop all votes and positions on cuts, loss or external inference
    /// errors. The next successful push starts at frame zero.
    pub fn reset(&mut self) {
        self.stream = Stream::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::iter::repeat_n;

    type Policy = (usize, usize, usize);
    const LOW: f32 = 0.5_f32.next_down();

    // Offline witness search. Find the earliest pair in the remaining
    // suffix, then the first complete negative window before the cap.
    fn search(scores: &[f32], (lead, quiet, keep): Policy) -> Vec<Interval> {
        let mut result = Vec::new();
        let (mut cursor, mut floor) = (0, 0);
        while let Some(first) = (cursor..scores.len())
            .find(|&i| scores[i] >= 0.5 && scores[i + 1..].iter().take(2).any(|&x| x >= 0.5))
        {
            let start = first.saturating_sub(lead).max(floor);
            let limit = scores.len().min(start + 80);
            let gap = scores[first..limit]
                .windows(quiet)
                .position(|w| w.iter().all(|&x| x < 0.5));
            let (stop, observed) = match gap {
                Some(n) => (first + n + keep, first + n + quiet),
                None => (limit, limit),
            };
            result.push(Interval {
                start,
                stop,
                closed: gap.is_some(),
                observed,
            });
            cursor = observed;
            floor = stop;
        }
        result
    }

    fn check(scores: &[f32], policy: Policy) -> Result<(), Error> {
        let (lead, quiet, keep) = policy;
        let mut stream = Intervals::new(lead, quiet, keep)?;
        let mut expected = search(scores, policy).into_iter();
        for (i, &score) in scores.iter().enumerate() {
            if let Some(clip) = stream.push(score)? {
                assert_eq!(clip.observed, i + 1);
                assert!(clip.closed || clip.stop - clip.start == 80);
                assert_eq!(expected.next(), Some(clip), "policy={policy:?} frame={i}");
            }
        }
        let tail = stream.finish();
        if let Some(t) = tail {
            assert!(!t.closed && t.stop == scores.len() && t.stop - t.start < 80);
        }
        assert_eq!(expected.next(), tail, "policy={policy:?}");
        assert!(expected.next().is_none() && stream.finish().is_none());
        Ok(())
    }

    #[test]
    fn all_policies_cover_both_sides_of_cap_ties_and_fresh_openings() -> Result<(), Error> {
        let mut tested = 0;
        for lead in 0..=12 {
            for quiet in 4..=20 {
                for keep in 0..=quiet {
                    let policy = (lead, quiet, keep);
                    tested += 1;
                    let tie = 80 - lead - quiet;
                    for hits in [tie - 1, tie, tie + 1] {
                        let mut stream = vec![LOW; lead + 2];
                        stream.extend(repeat_n(0.5, hits));
                        stream.extend(repeat_n(LOW, quiet));
                        check(&stream, policy)?;
                        // Two fresh votes over three frames, just short of
                        // closure, a return, then an immediate new opening.
                        stream.extend([0.5, LOW, 0.5]);
                        stream.extend(repeat_n(LOW, quiet - 1));
                        stream.push(1.);
                        stream.extend(repeat_n(LOW, quiet));
                        stream.extend([1., 1.]);
                        check(&stream, policy)?;
                    }
                }
            }
        }
        assert_eq!(tested, 2873);
        Ok(())
    }

    #[test]
    fn short_threshold_patterns_and_deterministic_long_runs_match_search() -> Result<(), Error> {
        for mask in 0..(1 << 11) {
            let scores: [f32; 11] =
                std::array::from_fn(|i| if mask & (1 << i) == 0 { LOW } else { 0.5 });
            for preset in PRESETS {
                check(&scores, preset)?;
            }
        }

        let mut seed = 57_u64;
        let mut draw = |n| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize % n
        };
        for _ in 0..512 {
            let mut scores = Vec::new();
            for _ in 0..18 {
                let value = [0., LOW, 0.5, 0.5_f32.next_up(), 1.][draw(5)];
                scores.extend(repeat_n(value, draw(24) + 1));
            }
            for preset in PRESETS {
                check(&scores, preset)?;
            }
            let quiet = draw(17) + 4;
            check(&scores, (draw(13), quiet, draw(quiet + 1)))?;
        }
        Ok(())
    }

    #[test]
    fn every_prefix_is_final_except_for_a_short_open_tail() -> Result<(), Error> {
        let mut scores = vec![1., LOW, LOW, 0.5, LOW, 1.];
        scores.extend([LOW; 20]);
        scores.extend([1.; 81]);
        scores.extend([LOW; 20]);
        scores.extend([1., 0., 1., -0.]);
        for preset in PRESETS {
            let complete = search(&scores, preset);
            let mut stream = Intervals::new(preset.0, preset.1, preset.2)?;
            let mut seen = Vec::new();
            for n in 0..=scores.len() {
                if n != 0
                    && let Some(clip) = stream.push(scores[n - 1])?
                {
                    seen.push(clip);
                }
                let known = complete
                    .iter()
                    .take_while(|c| c.observed <= n && (c.closed || c.stop - c.start == 80))
                    .count();
                assert_eq!(seen, complete[..known]);
                check(&scores[..n], preset)?;
            }
        }
        Ok(())
    }

    #[test]
    fn clean_eof_is_explicit_and_two_rooms_never_share_votes() -> Result<(), Error> {
        let mut a = Intervals::default();
        let mut b = Intervals::default();
        for score in [0., 0., 1., 0., 0., 0., 0.5, 0., 0.5] {
            assert_eq!(a.push(score)?, None);
        }
        assert_eq!(b.push(1.)?, None);
        for _ in 0..5 {
            assert_eq!(a.push(LOW)?, None);
        }
        assert_eq!(b.finish(), None);
        assert_eq!(
            a.push(LOW)?,
            Some(Interval {
                start: 3,
                stop: 11,
                closed: true,
                observed: 15
            })
        );
        assert_eq!(a.finish(), None);
        for score in [0.5, 0.5, 0.] {
            assert_eq!(b.push(score)?, None);
        }
        assert_eq!(
            b.finish(),
            Some(Interval {
                start: 0,
                stop: 3,
                closed: false,
                observed: 3
            })
        );
        assert_eq!(b.finish(), None);
        Ok(())
    }

    fn fresh(s: &mut Intervals) -> Result<(), Error> {
        // No inherited origin, pending vote, silence, cap or retained floor.
        for x in [0., 1., 1., 0., 0., 0.] {
            assert_eq!(s.push(x)?, None);
        }
        assert_eq!(
            s.push(0.)?,
            Some(Interval {
                start: 1,
                stop: 7,
                closed: true,
                observed: 7
            })
        );
        assert_eq!(s.finish(), None);
        Ok(())
    }

    #[test]
    fn cuts_invalid_scores_and_position_failure_discard_every_counter() -> Result<(), Error> {
        for (lead, quiet, keep) in [
            (13, 4, 0),
            (0, 3, 0),
            (12, 21, 0),
            (3, 6, 7),
            (0, 4, usize::MAX),
        ] {
            assert!(matches!(
                Intervals::new(lead, quiet, keep),
                Err(Error::InvalidPolicy)
            ));
        }
        let mut s = Intervals::new(0, 4, 4)?;
        let prefix = [1., 1., 0., 0., 0., 0., 1., 1., 0.];
        for n in 0..=prefix.len() {
            for bad in [
                None,
                Some(f32::NAN),
                Some(f32::NEG_INFINITY),
                Some(f32::INFINITY),
                Some(0_f32.next_down()),
                Some(1_f32.next_up()),
            ] {
                for &x in &prefix[..n] {
                    let _ = s.push(x)?;
                }
                match bad {
                    Some(x) => assert_eq!(s.push(x), Err(Error::InvalidScore)),
                    None => s.reset(),
                }
                fresh(&mut s)?;
            }
        }
        s.stream.observed = usize::MAX - 1;
        assert_eq!(s.push(1.)?, None);
        assert_eq!(s.push(1.), Err(Error::PositionOverflow));
        fresh(&mut s)
    }
}
