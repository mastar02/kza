//! EA2-G. Only the ordinary primary already taking its own full prefix
//! may ask for an endpoint delay. Keep classifications, never extra PCM.
use super::{
    AmbientStamp, FRAME_SAMPLES, FRAME_TIMEOUT, Recording, UtteranceKind, WAKE_PREROLL_FRAMES,
};
use std::time::Duration;

const ONSET_LOOKBACK: usize = 8;
const QUIET_BEFORE: usize = 3;
const _: () = assert!(WAKE_PREROLL_FRAMES >= ONSET_LOOKBACK + QUIET_BEFORE);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Level {
    #[default]
    Invalid,
    Quiet,
    Voice,
    Other,
}

fn fresh(now: AmbientStamp, bound: AmbientStamp) -> bool {
    bound.source_bound_ms != 0
        && bound.source_bound_ms <= bound.unix_ms
        && now.accepts(bound)
        && now
            .unix_ms
            .checked_sub(bound.source_bound_ms)
            .is_some_and(|age| Duration::from_millis(age) <= FRAME_TIMEOUT)
}

impl Level {
    pub(super) fn measure(
        clean: bool,
        pcm: &[f32; FRAME_SAMPLES],
        vad: f32,
        rms: f32,
        score: f32,
    ) -> Self {
        if !clean
            || !(0.0..=1.0).contains(&vad)
            || !(0.0..=1.0).contains(&score)
            || !(rms > 0.0 && rms <= 1.0)
            || !pcm.iter().all(|s| (-1.0..=1.0).contains(s))
        {
            Self::Invalid
        } else if vad >= 0.35 && rms >= 0.002 {
            Self::Voice
        } else if vad < 0.20 && rms <= 0.004 {
            Self::Quiet
        } else {
            Self::Other
        }
    }

    // append_stamped has already checked consecutive frame numbers,
    // monotonicity and wall-clock agreement across the whole recording.
    pub(super) fn valid(self, rec: &Recording, now: AmbientStamp) -> bool {
        self != Self::Invalid
            && rec.kind == UtteranceKind::Command
            && !rec.clipped_prefix()
            && rec.follow_up_of.is_none()
            && rec.onset_samples == 0
            && rec
                .sample_span
                .is_some_and(|(first, last)| now.same_clock(first) && fresh(now, last.bound))
    }
}

#[derive(Default)]
pub(super) struct History([Level; WAKE_PREROLL_FRAMES]);

impl History {
    pub(super) fn push(&mut self, level: Level) {
        self.0.rotate_left(1);
        self.0[WAKE_PREROLL_FRAMES - 1] = level;
    }

    fn short(&self) -> bool {
        let Some(i) = self.0.iter().position(|level| *level == Level::Voice) else {
            return false;
        };
        !self.0.contains(&Level::Invalid)
            && i >= WAKE_PREROLL_FRAMES - ONSET_LOOKBACK
            && self.0.get(i + 1) == Some(&Level::Voice)
            && self.0[i - QUIET_BEFORE..i]
                .iter()
                .all(|l| *l == Level::Quiet)
    }

    pub(super) fn eligible(self, rec: &Recording, trigger: Level, now: AmbientStamp) -> bool {
        self.short()
            && rec.samples.len() == (WAKE_PREROLL_FRAMES + 1) * FRAME_SAMPLES
            && trigger.valid(rec, now)
            && rec.sample_span.is_some_and(|(first, _)| fresh(now, first))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::frame_rms;
    use crate::runtime::{
        AmbientClock, AmbientDemand, CAPTURE_RING_FRAMES, FrameOrigin, capture_ring_with_frames,
    };
    use tokio::sync::watch;

    fn measure(vad: f32, rms: f32) -> Level {
        Level::measure(true, &[rms; FRAME_SAMPLES], vad, rms, 0.0)
    }

    #[test]
    fn both_voice_thresholds_and_strict_quiet_vad_are_required() {
        assert_eq!(measure(0.35, 0.002), Level::Voice);
        assert_eq!(measure(0.35_f32.next_down(), 0.002), Level::Other);
        assert_eq!(measure(0.35, 0.002_f32.next_down()), Level::Other);
        assert_eq!(measure(0.20_f32.next_down(), 0.004), Level::Quiet);
        assert_eq!(measure(0.20, 0.004), Level::Other);
        assert_eq!(measure(0.0, 0.004_f32.next_up()), Level::Other);
        assert_eq!(measure(0.0, 0.0), Level::Invalid);
        for invalid in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            assert_eq!(measure(invalid, 0.01), Level::Invalid);
            assert_eq!(measure(0.7, invalid), Level::Invalid);
            assert_eq!(
                Level::measure(true, &[0.01; FRAME_SAMPLES], 0.7, 0.01, invalid),
                Level::Invalid
            );
            let mut pcm = [0.01; FRAME_SAMPLES];
            pcm[0] = if invalid == -0.1 { -1.1 } else { invalid };
            assert_eq!(Level::measure(true, &pcm, 0.7, 0.01, 0.0), Level::Invalid);
        }
    }

    fn onset(age: usize) -> History {
        let mut history = History([Level::Quiet; WAKE_PREROLL_FRAMES]);
        let first = WAKE_PREROLL_FRAMES - age;
        history.0[first..first + 2].fill(Level::Voice);
        history
    }

    #[test]
    fn first_pair_and_three_immediately_preceding_quiet_frames() {
        for age in 2..=15 {
            assert_eq!(onset(age).short(), age <= 8);
        }
        let mut history = onset(8);
        history.0[8] = Level::Other;
        assert!(!history.short());
        history.0[9..11].fill(Level::Voice);
        assert!(!history.short(), "must not skip to a later pair");
        let mut history = onset(8);
        history.0[3] = Level::Other;
        assert!(history.short());
        for i in 4..7 {
            let mut blocked = onset(8);
            blocked.0[i] = Level::Other;
            assert!(!blocked.short());
        }
        let mut short = History::default();
        for _ in 0..12 {
            short.push(Level::Quiet);
        }
        short.push(Level::Voice);
        short.push(Level::Voice);
        assert!(!short.short());
        short.push(Level::Other);
        assert!(short.short());
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Fault {
        None,
        Index,
        Clock,
        Missing,
        DigitalZero,
        Occupied,
    }

    // Push the entire prefix and trigger before consuming any audio, like
    // accelerated EA2. Several frames can share the same source bound.
    fn burst(fault: Fault) -> (History, Recording, Level, AmbientStamp) {
        let (_, demand) = watch::channel(AmbientDemand::default());
        let mut clock = AmbientClock::new(demand);
        let start = clock.bounds[0].1;
        let (mut tx, mut rx) = capture_ring_with_frames(CAPTURE_RING_FRAMES);
        for i in 0..16 {
            let x = if i == 2 && fault == Fault::DigitalZero {
                0.0
            } else if i < 10 {
                0.001
            } else {
                0.04
            };
            assert!(tx.try_push(&[x; FRAME_SAMPLES]).is_ok());
        }
        let mut history = History::default();
        let mut rec = Recording::new(UtteranceKind::Command, 0.95);
        let mut pcm = [0.0; FRAME_SAMPLES];
        for i in 1..=16 {
            assert_eq!(rx.try_read(&mut pcm), FRAME_SAMPLES);
            let mut now = AmbientStamp {
                at: start.at + Duration::from_millis(i * 80),
                unix_ms: start.unix_ms + i * 80,
                source_bound_ms: start.unix_ms + i * 80,
            };
            if i == 16 && fault == Fault::Clock {
                now.unix_ms += 10;
            }
            let origin = clock
                .finish_frame(&rx, now)
                .filter(|_| i != 4 || fault != Fault::Missing)
                .map(|bound| FrameOrigin {
                    bound,
                    index: clock.frame + u64::from(i == 8 && fault == Fault::Index),
                    channels: None,
                });
            rec.append_stamped(&pcm, origin);
            let level = Level::measure(
                origin.is_some() && (i != 2 || fault != Fault::Occupied),
                &pcm,
                if i > 10 { 0.9 } else { 0.01 },
                frame_rms(&pcm),
                if i == 16 { 0.95 } else { 0.0 },
            );
            if i == 16 {
                return (history, rec, level, now);
            }
            history.push(level);
        }
        unreachable!()
    }

    #[test]
    fn laboratory_clock_accepts_a_burst_but_not_gaps_bad_clocks_or_mute() {
        let (history, rec, trigger, now) = burst(Fault::None);
        let Some((first, last)) = rec.sample_span else {
            panic!("no contiguous origin")
        };
        assert_eq!(first.at, last.bound.at);
        assert_eq!(last.index, 16);
        assert!(history.eligible(&rec, trigger, now));
        for fault in [
            Fault::Index,
            Fault::Clock,
            Fault::Missing,
            Fault::DigitalZero,
            Fault::Occupied,
        ] {
            let (history, rec, trigger, now) = burst(fault);
            assert!(!history.eligible(&rec, trigger, now));
        }
    }

    #[test]
    fn old_unknown_or_future_source_and_non_primary_context_cannot_arm() {
        let (_, mut rec, trigger, now) = burst(Fault::None);
        let accepts = |rec: &Recording| onset(5).eligible(rec, trigger, now);
        let Some(span) = rec.sample_span else {
            panic!("no contiguous origin")
        };
        for (ms, eligible) in [
            (now.unix_ms - 2000, true),
            (now.unix_ms - 2001, false),
            (0, false),
            (now.unix_ms + 1, false),
        ] {
            rec.sample_span = Some((
                AmbientStamp {
                    source_bound_ms: ms,
                    ..span.0
                },
                span.1,
            ));
            assert_eq!(accepts(&rec), eligible);
        }
        rec.sample_span = Some(span);
        assert!(accepts(&rec));
        assert!(!onset(5).eligible(&rec, Level::Invalid, now));
        rec.kind = UtteranceKind::MultiRateWake;
        assert!(!accepts(&rec));
        rec.kind = UtteranceKind::Command;
        rec.follow_up_of = Some(rec.id);
        assert!(!accepts(&rec));
        rec.follow_up_of = None;
        rec.leading_speech_cut = true;
        assert!(!accepts(&rec));
        rec.leading_speech_cut = false;
        rec.disputed_tail_cut = true;
        assert!(!accepts(&rec));
        rec.disputed_tail_cut = false;
        rec.onset_samples = FRAME_SAMPLES;
        assert!(!accepts(&rec));
        rec.onset_samples = 0;
        rec.samples.pop();
        assert!(!accepts(&rec));
    }
}
