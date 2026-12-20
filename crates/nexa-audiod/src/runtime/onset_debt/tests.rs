//! Synthetic activity and the actual endpoint clock. No devices or model.
use super::*;
use std::time::Duration;

type Frame = (f32, f32); // VAD and RMS
const BACKGROUND: Frame = (0., 0.001);
const VOICE: Frame = (0.9, 0.025);
const TICK: Duration = Duration::from_millis(80);

#[derive(Default)]
struct Trial {
    tracker: Tracker,
    index: u64,
}

impl Trial {
    fn frame(&mut self, (speech, rms): Frame) -> Level {
        self.index += 1;
        self.tracker.frame(Some(self.index), speech, rms)
    }

    fn start(&mut self, tail: &[Frame]) {
        let pulse = self.frame(BACKGROUND);
        self.tracker.opened(pulse, 15, 0, true);
        let mut endpoint = PostWakeEndpoint::new(0.001);
        for (vad, rms) in
            std::iter::repeat_n(BACKGROUND, 32 - tail.len()).chain(tail.iter().copied())
        {
            let level = self.frame((vad, rms));
            let decision = endpoint.observe(rms, Some(vad), TICK);
            assert!(!self.tracker.captured(level, decision, &endpoint));
        }
    }

    fn trigger(&mut self, frames: &[Frame], trim: usize, eligible: bool) {
        let Some((&last, history)) = frames.split_last() else {
            panic!("missing trigger");
        };
        for &sample in history {
            let level = self.frame(sample);
            self.tracker.idle(level);
        }
        let level = self.frame(last);
        let kept = history.len() - trim;
        let voiced = history[trim..].iter().filter(|f| f.0 >= 0.35).count();
        self.tracker.opened(level, kept, voiced, eligible);
    }

    fn complete(&mut self) -> bool {
        let mut endpoint = PostWakeEndpoint::new(0.001);
        for (vad, rms) in [VOICE; 5].into_iter().chain([BACKGROUND; 8]) {
            let level = self.frame((vad, rms));
            let decision = endpoint.observe(rms, Some(vad), TICK);
            let mark = self.tracker.captured(level, decision, &endpoint);
            if decision == EndpointDecision::Complete {
                assert!(!self.tracker.active());
                return mark;
            }
            assert_eq!(decision, EndpointDecision::Listening);
            assert!(!mark);
        }
        panic!("missing ordinary endpoint")
    }
}

fn cut(old: &[Frame], new: &[Frame]) -> bool {
    let mut t = Trial::default();
    t.start(old);
    t.trigger(new, 0, true);
    t.complete()
}

#[test]
fn both_lost_durations_require_three_contiguous_frames_and_expire_at_fifteen() {
    for lost in 1..=2 {
        let old = &[VOICE; 2][..lost];
        for fresh in 1..=16 {
            assert_eq!(
                cut(old, &[VOICE; 16][..fresh]),
                (3..=15).contains(&(lost + fresh)),
                "lost={lost}, fresh={fresh}"
            );
        }
        for pause in 0..=3 {
            let tail: Vec<_> = [VOICE; 4]
                .into_iter()
                .chain(std::iter::repeat_n(BACKGROUND, pause))
                .collect();
            assert_eq!(cut(old, &tail), pause <= 2);
        }
    }
}

#[test]
fn require_both_vad_and_level_on_each_side_without_a_restart() {
    let minimum = (0.5, 0.006);
    assert!(cut(&[minimum], &[minimum; 2]));
    for sample in [
        (0.499, 0.006),
        (0.5, 0.0059),
        (0.95, 0.),
        (0., 0.01),
        (f32::NAN, 0.025),
        (0.9, f32::INFINITY),
        (1.01, 0.025),
        (0.9, 1.01),
        (0.2, 0.001),
        (0., 0.),
        BACKGROUND,
    ] {
        assert!(!cut(&[sample], &[VOICE; 4]), "old {sample:?}");
        assert!(!cut(&[VOICE], &[sample, VOICE, VOICE]), "fresh {sample:?}");
    }
    assert!(!cut(&[VOICE], &[VOICE, VOICE, BACKGROUND, VOICE]));
    assert!(!cut(&[VOICE, BACKGROUND], &[VOICE; 5]));
    assert!(!cut(&[VOICE; 3], &[VOICE; 5]));
    assert!(!cut(&[], &[VOICE; 5]));
    // Nominally quiet, but the endpoint's lower floor counts an earlier
    // level-only frame. Its voice and VAD counters must agree.
    assert!(!cut(&[(0., 0.003), BACKGROUND, VOICE], &[VOICE; 5]));
}

#[test]
fn incomplete_history_or_interruption_does_not_carry_to_a_new_claim() {
    for (sample, kept, voiced, eligible) in [
        (VOICE, 15, 0, true),
        ((0., 0.), 15, 0, true),
        ((0., 0.0041), 15, 0, true),
        ((0.20, 0.001), 15, 0, true),
        (BACKGROUND, 14, 0, true),
        (BACKGROUND, 15, 1, true),
        (BACKGROUND, 15, 0, false),
    ] {
        let mut t = Trial::default();
        let level = t.frame(sample);
        t.tracker.opened(level, kept, voiced, eligible);
        assert!(!t.tracker.active());
    }
    for disruption in 0..7 {
        let mut t = Trial::default();
        t.start(&[VOICE]);
        assert!(t.tracker.active());
        match disruption {
            0 => t.tracker.clear(),
            1 => t.index += 1,
            2 => t.index -= 1,
            3 => assert_eq!(t.tracker.frame(None, 1., 0.02), Level::Other),
            _ => (),
        }
        t.trigger(&[VOICE; 5], usize::from(disruption == 4), disruption != 5);
        if disruption == 6 {
            // Losing the stream after the new trigger also cancels the bit.
            t.tracker.clear();
        }
        assert!(!t.complete());
    }
}

#[test]
fn one_chance_only_and_no_release_on_rejection_or_incomplete_endpoint() {
    for outcome in [
        EndpointDecision::NoSpeech,
        EndpointDecision::IncompleteAtMax,
    ] {
        let mut t = Trial::default();
        t.start(&[VOICE; 2]);
        t.trigger(&[VOICE; 3], 0, true);
        let endpoint = PostWakeEndpoint::new(0.001);
        assert!(!t.tracker.captured(Level::Speech, outcome, &endpoint));
        t.trigger(&[VOICE; 3], 0, true);
        assert!(!t.complete());
    }
    let mut t = Trial::default();
    t.start(&[VOICE]);
    t.trigger(&[VOICE; 3], 0, true);
    assert!(t.complete());
    t.trigger(&[VOICE; 3], 0, true);
    assert!(!t.complete());
}

#[test]
fn lost_onset_veto_on_direct_winners_is_independent_of_room_attribution() {
    use UtteranceKind::{Ambient, Command, FollowUp, MultiRateWake, RecoveredCommand};
    for kind in [Ambient, Command, FollowUp, MultiRateWake, RecoveredCommand] {
        for bits in 0_u8..64 {
            let mut r = Recording::new(kind, 0.90);
            r.uncontested_wake = bits & 1 != 0;
            r.ambiguous_source = bits & 2 != 0;
            r.follow_up_of = (bits & 4 != 0).then_some(r.id);
            r.leading_speech_cut = bits & 8 != 0;
            r.disputed_tail_cut = bits & 16 != 0;
            let old = r.clipped_prefix();
            let prior = (
                r.id,
                r.time,
                r.score,
                r.follow_up_of,
                r.uncontested_wake,
                r.ambiguous_source,
            );
            mark(&mut r, bits & 32 != 0);
            let add = kind == Command && prior.3.is_none() && bits & 32 != 0 && !old;
            assert_eq!(r.clipped_prefix(), old || add);
            assert_eq!(r.leading_speech_cut, bits & 8 != 0 || add);
            assert_eq!(r.disputed_tail_cut, bits & 16 != 0);
            assert_eq!(
                (
                    r.id,
                    r.time,
                    r.score,
                    r.follow_up_of,
                    r.uncontested_wake,
                    r.ambiguous_source
                ),
                prior
            );
        }
    }
}
