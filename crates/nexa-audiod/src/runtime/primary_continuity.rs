//! A change of ambient subscriber can cover part of the frame being read,
//! and frames already queued behind it. Their physical start was known
//! before renewal. Keep *only* continuity evidence for the ordinary wake
//! prefix and its 240 ms live voice window. A gap in review timing must
//! still invalidate the entire review.

use super::{
    AmbientStamp, CAPTURE_RING_FRAMES, FrameOrigin, PrerollFrame, VecDeque, WAKE_LOOKBACK_FRAMES,
    consecutive,
};

const QUEUED: usize = CAPTURE_RING_FRAMES + 1; // plus one partial frame
const LIMIT: usize = QUEUED + WAKE_LOOKBACK_FRAMES;

// No audio, channel evidence, demand generation, or review timestamps can
// be obtained from this type. Its only output is a predicate on the original
// history. In particular it must never construct or return a FrameOrigin.
#[derive(Default)]
pub(super) struct PrimaryContinuity {
    marks: VecDeque<(u64, AmbientStamp)>,
}

impl PrimaryContinuity {
    pub(super) fn remember(
        &mut self,
        frame: u64,
        through: u64,
        now: AmbientStamp,
        before: &VecDeque<(u64, AmbientStamp)>,
    ) {
        if !before.back().is_some_and(|(_, last)| now.accepts(*last))
            || through.checked_sub(frame).is_none_or(|n| n > QUEUED as u64)
        {
            self.marks.clear();
            return;
        }
        // Do not restamp a pending frame on a second renewal. An older
        // snapshot may be the only one which precedes its first sample.
        let last = self.marks.back().map_or(frame, |(i, _)| frame.max(*i));
        for index in (last..through).map(|i| i + 1) {
            let Some((_, bound)) = before.iter().rev().find(|(end, _)| *end < index) else {
                continue;
            };
            if now.accepts(*bound) {
                // After finish(frame) the oldest mark may still cover a
                // trigger at frame itself. Renewal runs between deliveries.
                // For the next trigger that mark is outside the lookback.
                if self.marks.len() == LIMIT {
                    self.marks.pop_front();
                }
                self.marks.push_back((
                    index,
                    AmbientStamp {
                        source_bound_ms: 0,
                        ..*bound
                    },
                ));
            }
        }
    }

    pub(super) fn finish(&mut self, frame: u64, now: AmbientStamp) {
        // The frame under inference is not in its own pre-roll.
        while self
            .marks
            .front()
            .is_some_and(|(i, _)| frame.saturating_sub(*i) > WAKE_LOOKBACK_FRAMES as u64)
        {
            self.marks.pop_front();
        }
        if self
            .marks
            .iter()
            .rev()
            .take_while(|(i, _)| *i >= frame)
            .any(|(i, s)| *i == frame && !now.accepts(*s))
        {
            self.marks.clear();
        }
    }

    pub(super) fn confirms(
        &self,
        history: &VecDeque<PrerollFrame>,
        start: usize,
        trigger: u64,
    ) -> bool {
        if self.marks.is_empty() || start >= history.len() {
            return false;
        }
        let Some(first) = trigger.checked_sub((history.len() - start) as u64) else {
            return false;
        };
        history.range(start..).any(|f| f.2.is_none())
            && self.continuous((first..trigger).zip(history.range(start..).map(|f| f.2)))
    }

    /// Require the stressed syllable to include the trigger itself. It too
    /// may have been in the queue when the review subscriber changed.
    pub(super) fn through_trigger(
        &self,
        history: &VecDeque<PrerollFrame>,
        start: usize,
        trigger: u64,
        at: Option<FrameOrigin>,
    ) -> bool {
        if start >= history.len() {
            return false;
        }
        let Some(first) = trigger.checked_sub((history.len() - start) as u64) else {
            return false;
        };
        let stamps = history.range(start..).map(|f| f.2).chain([at]);
        self.continuous((first..=trigger).zip(stamps))
    }

    // The suffix must line up with this exact trigger even if a secondary
    // delivery consumed earlier frames. A bad stamp is never repairable.
    fn continuous(&self, frames: impl Iterator<Item = (u64, Option<FrameOrigin>)>) -> bool {
        let mut proof = self.marks.iter().peekable();
        consecutive(frames.map(|(index, origin)| {
            if let Some(stamp) = origin {
                return (stamp.index == index).then_some((index, stamp.bound));
            }
            while proof.peek().is_some_and(|(i, _)| *i < index) {
                proof.next();
            }
            let &(i, bound) = proof.next()?;
            (i == index).then_some((i, bound))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{
        FRAME_SAMPLES, FRAME_TIMEOUT, continuous_prefix, late_voice_level, primary_preroll_start,
    };
    use std::time::Duration;

    mod fallback;

    fn after(t: AmbientStamp, n: u64) -> AmbientStamp {
        let ms = n * 80;
        AmbientStamp {
            at: t.at + Duration::from_millis(ms),
            unix_ms: t.unix_ms + ms,
            source_bound_ms: t.source_bound_ms + ms,
        }
    }

    fn history(t: AmbientStamp) -> VecDeque<PrerollFrame> {
        (1..=24)
            .map(|index| {
                (
                    [if index < 8 { 0. } else { 0.02 }; FRAME_SAMPLES],
                    index >= 10,
                    Some(FrameOrigin {
                        index,
                        bound: after(t, index - 1),
                        channels: None,
                    }),
                )
            })
            .collect()
    }

    #[test]
    fn only_the_exact_pending_interval_restores_the_original_onset() {
        let t = AmbientStamp::now();
        let mut h = history(t);
        assert_eq!(primary_preroll_start(&h, false, 0.002, |_| false), 3);
        for start in 4..=24 {
            for end in start..=24 {
                let mut pending = PrimaryContinuity::default();
                let old = VecDeque::from([(start - 1, after(t, start - 1))]);
                pending.remember(start - 1, end, after(t, start - 1), &old);
                for frame in start..=end {
                    h[frame as usize - 1].2 = None;
                    pending.finish(frame, after(t, frame));
                }
                assert!(!continuous_prefix(&h, 3));
                assert_eq!(late_voice_level(&h, 3, true), 0.);
                assert!(pending.marks.iter().all(|(_, b)| b.source_bound_ms == 0));
                assert_eq!(
                    primary_preroll_start(&h, false, 0.002, |k| pending.confirms(&h, k, 25)),
                    3
                );
                assert_eq!(
                    primary_preroll_start(&h, true, 0.002, |k| pending.confirms(&h, k, 25)),
                    9
                );
                assert!(!pending.confirms(&h, 3, 24));
                assert!(!pending.confirms(&h, 3, 26));
                assert!(!pending.confirms(&h, 3, 0));
                assert!(!continuous_prefix(&h, 3));
                h = history(t);
            }
        }
    }

    #[test]
    fn a_second_renewal_can_neither_fill_a_hole_nor_refresh_the_source_clock() {
        let t = AmbientStamp::now();
        let mut h = history(t);
        let mut pending = PrimaryContinuity::default();
        pending.remember(7, 9, after(t, 7), &VecDeque::from([(7, after(t, 7))]));
        pending.remember(7, 11, after(t, 8), &VecDeque::from([(9, after(t, 8))]));
        assert_eq!(pending.marks.len(), 4);
        assert_eq!(pending.marks[0].1.unix_ms, after(t, 7).unix_ms);
        for (_, _, stamp) in h.range_mut(7..=10) {
            *stamp = None;
        }
        assert!(pending.confirms(&h, 3, 25));
        let mut unrelated = h.clone();
        unrelated[6].2 = None;
        assert!(!pending.confirms(&unrelated, 3, 25));
        let Some(mut bad) = h[11].2 else {
            panic!("fixture")
        };
        bad.index += 1;
        h[11].2 = Some(bad);
        assert!(!pending.confirms(&h, 3, 25));
        bad.index -= 1;
        bad.bound.unix_ms += 3;
        h[11].2 = Some(bad);
        assert!(!pending.confirms(&h, 3, 25));
        pending.finish(8, after(t, 7 + FRAME_TIMEOUT.as_millis() as u64 / 80 + 1));
        assert!(pending.marks.is_empty());
    }

    #[test]
    fn queue_tail_and_expiry_are_inclusive_without_crossing_a_discontinuity() {
        let t = AmbientStamp::now();
        let mut pending = PrimaryContinuity::default();
        for (frame, through, bounds) in [
            (10, 12, VecDeque::new()),
            (10, 9, VecDeque::from([(0, t)])),
            (10, 10 + QUEUED as u64 + 1, VecDeque::from([(10, t)])),
            (10, 12, VecDeque::from([(12, t)])),
            (10, 12, VecDeque::from([(10, after(t, 1))])),
        ] {
            pending.remember(frame, through, t, &bounds);
            assert!(pending.marks.is_empty());
        }
        let last = QUEUED as u64;
        pending.remember(0, last, t, &VecDeque::from([(0, t)]));
        assert_eq!(pending.marks.len(), QUEUED);
        for i in 1..=last {
            pending.finish(i, after(t, i));
        }
        assert_eq!(pending.marks.len(), QUEUED);
        pending.remember(
            last,
            2 * last,
            after(t, last),
            &VecDeque::from([(last, after(t, last))]),
        );
        assert_eq!(pending.marks.len(), LIMIT);
        assert_eq!(pending.marks.front().map(|v| v.0), Some(2));
        assert_eq!(pending.marks.back().map(|v| v.0), Some(2 * last));
        // Only marks through this trigger can support a prefix.
        for i in last + 1..=2 * last {
            pending.finish(i, after(t, i));
        }
        pending.finish(2 * last + WAKE_LOOKBACK_FRAMES as u64, after(t, 3 * last));
        assert_eq!(pending.marks.len(), 1);
        pending.finish(
            2 * last + WAKE_LOOKBACK_FRAMES as u64 + 1,
            after(t, 3 * last),
        );
        assert!(pending.marks.is_empty());
    }
}
