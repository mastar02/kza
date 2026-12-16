//! QD9, synthetic capture only. No activation, second vote or endpoint extension.
use super::{EndpointDecision, FRAME_SAMPLES, FrameOrigin, Recording, WAKE_PREROLL_FRAMES};
use zeroize::Zeroizing;

const KEEP: usize = 2;
const EXPIRES: usize = 32;

#[derive(Default)]
enum Stage {
    #[default]
    Idle,
    Listening(usize),
    Waiting(usize),
}

#[derive(Default)]
pub(super) struct Context {
    phase: Stage,
    last: Option<FrameOrigin>,
    quiet_penultimate: bool,
    saved: Vec<(Zeroizing<Box<[f32]>>, FrameOrigin)>,
}
impl Context {
    pub(super) fn active(&self) -> bool {
        !matches!(self.phase, Stage::Idle)
    }

    fn forget(&mut self) {
        self.saved.clear();
        self.quiet_penultimate = false;
        self.last = None;
        self.phase = Stage::Idle;
    }

    /// Either receive one stamp per clean frame, or lose the evidence.
    pub(super) fn frame(&mut self, origin: Option<FrameOrigin>) {
        let Some(next) = origin else {
            self.forget();
            return;
        };
        if let Some(last) = self.last
            && (last.index.checked_add(1) != Some(next.index) || !next.bound.accepts(last.bound))
        {
            self.forget();
        }
        self.last = Some(next);
        if let Stage::Waiting(n) = &mut self.phase {
            *n += 1;
            // The frame carrying the new score is not in its pre-roll.
            if *n > WAKE_PREROLL_FRAMES {
                self.forget();
            }
        }
    }

    pub(super) fn captured(
        &mut self,
        decision: EndpointDecision,
        frame: &[f32; FRAME_SAMPLES],
        speech: f32,
        rms: f32,
    ) {
        let (Stage::Listening(n), Some(stamp)) = (&self.phase, self.last) else {
            self.forget();
            return;
        };
        let n = *n + 1;
        let expected = if n == EXPIRES {
            EndpointDecision::NoSpeech
        } else {
            EndpointDecision::Listening
        };
        if decision != expected
            || !(0.0..=1.0).contains(&speech)
            || !(0.0..=1.0).contains(&rms)
            || rms == 0.0
            || (n <= EXPIRES - KEEP && (speech >= 0.5 || rms > 0.004))
            || (n == EXPIRES && rms < 0.006)
        {
            self.forget();
            return;
        }
        if n > EXPIRES - KEEP {
            if n == EXPIRES - 1 {
                self.quiet_penultimate = speech < 0.5 && rms <= 0.004;
            }
            self.saved
                .push((Zeroizing::new(Box::from(frame.as_slice())), stamp));
        }
        self.phase = if n == EXPIRES {
            Stage::Waiting(0)
        } else {
            Stage::Listening(n)
        };
    }

    /// At most one attempt, made only inside an already accepted fresh wake.
    /// The ordinary history still owns all evidence used for the election.
    pub(super) fn claim(
        &mut self,
        rec: &mut Recording,
        kept: usize,
        voiced: usize,
        clean: bool,
        low: bool,
    ) -> usize {
        if !clean
            || self.last.is_none()
            || rec.clipped_prefix()
            || rec.follow_up_of.is_some()
            || !rec.samples.is_empty()
        {
            self.forget();
            return 0;
        }
        let extra = WAKE_PREROLL_FRAMES.saturating_sub(kept).min(KEEP);
        let added = match self.phase {
            Stage::Waiting(n)
                if kept + 1 == n
                    && (extra == KEEP || (extra == 1 && self.quiet_penultimate))
                    && voiced >= 3
                    && self.saved.len() == KEEP =>
            {
                for (pcm, origin) in &self.saved[KEEP - extra..] {
                    rec.append_stamped(pcm, Some(*origin));
                }
                extra
            }
            _ => 0,
        };
        self.saved.clear();
        self.quiet_penultimate = false;
        self.phase = if low && kept == WAKE_PREROLL_FRAMES && voiced == 0 {
            Stage::Listening(0)
        } else {
            Stage::Idle
        };
        added
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{AmbientStamp, UtteranceKind};

    fn stamp(index: u64) -> FrameOrigin {
        FrameOrigin {
            index,
            bound: AmbientStamp::now(),
            channels: None,
        }
    }

    fn prepared(edge: usize, reject: bool, interrupt: usize) -> Context {
        let mut h = Context::default();
        h.frame(Some(stamp(10)));
        let mut a = Recording::new(UtteranceKind::Command, 0.45);
        assert_eq!(h.claim(&mut a, 15, 0, true, true), 0);
        for i in 1..=32 {
            h.frame((i != interrupt).then(|| stamp(10 + i as u64)));
            let d = if i == 32 && reject {
                EndpointDecision::NoSpeech
            } else {
                EndpointDecision::Listening
            };
            let r = if i >= edge { 0.08 } else { 0.001 };
            h.captured(
                d,
                &[i as f32 / 64.; FRAME_SAMPLES],
                if i >= edge { 0.91 } else { 0.1 },
                r,
            )
        }
        h
    }

    fn claim(h: &mut Context, count: usize, kept: usize, eligible: bool, voiced: usize) -> usize {
        for i in 1..=count + 1 {
            h.frame(Some(stamp(42 + i as u64)));
        }
        let mut b = Recording::new(UtteranceKind::Command, 0.9);
        let added = h.claim(&mut b, kept, voiced, eligible, false);
        if added > 0 {
            assert_eq!(b.samples.len(), added * FRAME_SAMPLES);
            if added == KEEP {
                assert_eq!(b.samples[0], 31. / 64.);
            }
            assert_eq!(b.samples[(added - 1) * FRAME_SAMPLES], 0.50);
            assert_eq!(b.sample_span.unwrap().1.index, 42);
        }
        assert!(h.saved.is_empty());
        assert!(!h.active());
        added
    }

    #[test]
    fn retains_exact_frames_in_order_at_most_once() {
        for edge in [31, 32] {
            let mut h = prepared(edge, true, 0);
            assert_eq!(claim(&mut h, 13, 13, true, 10), 2);
            assert_eq!(claim(&mut h, 13, 13, true, 10), 0);
        }
    }

    #[test]
    fn cannot_join_a_conversation_a_gap_or_a_completed_turn() {
        for i in 1..=32 {
            assert_eq!(claim(&mut prepared(31, true, i), 9, 9, true, 6), 0);
        }
        for edge in [1, 30, 33] {
            assert_eq!(claim(&mut prepared(edge, true, 0), 9, 9, true, 6), 0);
        }
        assert_eq!(claim(&mut prepared(31, false, 0), 9, 9, true, 6), 0);
    }

    #[test]
    fn never_extends_age_or_restores_a_trimmed_or_unvoiced_prefix() {
        for (count, kept, clean, voiced) in [
            (15, 15, true, 9),
            (6, 5, true, 5),
            (9, 9, false, 7),
            (10, 10, true, 2),
        ] {
            assert_eq!(
                claim(&mut prepared(32, true, 0), count, kept, clean, voiced),
                0
            );
        }
        let mut h = prepared(31, true, 0);
        h.frame(None);
        assert_eq!(claim(&mut h, 8, 8, true, 5), 0);
    }

    #[test]
    fn keeps_only_the_last_frame_if_only_one_fits_and_the_previous_was_quiet() {
        assert_eq!(claim(&mut prepared(31, true, 0), 14, 14, true, 9), 0);
        assert_eq!(claim(&mut prepared(32, true, 0), 14, 14, true, 9), 1);
    }
}
