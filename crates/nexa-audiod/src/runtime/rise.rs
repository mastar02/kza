//! Retain one frame before the first VAD mark for transcription only.

use super::{
    BRIDGE_SPEECH_FRAMES, FrameOrigin, MAX_QUIET_PREFIX, PrefixGuard, PrerollFrame, VecDeque,
    WAKE_LOOKBACK_FRAMES, WAKE_PREROLL_FRAMES, continuous_prefix, frame_rms,
};

pub(super) fn start(
    history: &VecDeque<PrerollFrame>,
    retained: usize,
    floor: f32,
    guard: PrefixGuard,
    at: Option<FrameOrigin>,
) -> usize {
    // Only the unextended 1.2 s window. Never merge with an earlier clause,
    // move a speech-cut veto out of view or repair a missing source clock.
    if history.len() != WAKE_LOOKBACK_FRAMES
        || retained != WAKE_LOOKBACK_FRAMES - WAKE_PREROLL_FRAMES
        || !floor.is_finite()
        || floor <= 0.
        || guard.clipped_speech(WAKE_PREROLL_FRAMES)
        || guard.clipped_speech(WAKE_PREROLL_FRAMES + 1)
    {
        return retained;
    }
    let edge = retained - 1;
    if history[edge].1
        || !history
            .range(retained..retained + BRIDGE_SPEECH_FRAMES)
            .all(|(_, voiced, _)| *voiced)
    {
        return retained;
    }
    let onset = frame_rms(&history[edge].0);
    let quiet = (1.8 * floor).max(0.002);
    if !(onset.is_finite() && onset > (floor * 2.).max(0.003) && onset <= 1.)
        || !history
            .range(edge - MAX_QUIET_PREFIX..edge)
            .all(|(pcm, voiced, _)| {
                let rms = frame_rms(pcm);
                !voiced && 0. < rms && rms < quiet
            })
        || !continuous_prefix(history, 0)
    {
        return retained;
    }
    match (history[0].2, history[history.len() - 1].2, at) {
        (Some(first), Some(last), Some(current))
            if last.index.checked_add(1) == Some(current.index)
                && current.bound.accepts(last.bound)
                && current.bound.same_clock(first.bound) =>
        {
            edge
        }
        _ => retained,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{FRAME_SAMPLES, frame_rms};
    use crate::runtime::{AmbientStamp, Recording, UtteranceKind, WAKE_LOOKBACK_FRAMES};
    use std::time::Duration;

    const EDGE: usize = 9;

    fn source(base: AmbientStamp, i: usize) -> FrameOrigin {
        let ms = 80 * i as u64;
        FrameOrigin {
            bound: AmbientStamp {
                at: base.at + Duration::from_millis(ms),
                unix_ms: base.unix_ms + ms,
                source_bound_ms: base.source_bound_ms + ms,
            },
            index: i as u64,
            channels: None,
        }
    }

    fn onset() -> (VecDeque<PrerollFrame>, FrameOrigin) {
        let base = AmbientStamp::now();
        let n = WAKE_LOOKBACK_FRAMES;
        let history = (0..n)
            .map(|i| {
                let rms = if i < EDGE - 1 {
                    0.0017
                } else if i == EDGE - 1 {
                    0.005
                } else {
                    0.015
                };
                ([rms; FRAME_SAMPLES], i >= EDGE, Some(source(base, i)))
            })
            .collect();
        (history, source(base, n))
    }

    fn assess(h: &VecDeque<PrerollFrame>, at: Option<FrameOrigin>) -> usize {
        let mut guard = PrefixGuard::default();
        for (pcm, voiced, _) in h {
            guard.push(*voiced, frame_rms(pcm));
        }
        start(h, EDGE, 0.002, guard, at)
    }

    #[test]
    fn one_frame_retains_the_consonant_without_changing_rms_or_forging_consent() {
        let (h, at) = onset();
        let ordinary = super::super::wake_preroll_start(&h, false, 0.002);
        assert_eq!(ordinary, EDGE);
        let from = assess(&h, Some(at));
        assert_eq!(from, EDGE - 1);
        let mut r = Recording::new(UtteranceKind::Command, 0.72);
        r.time = at.bound.unix_ms;
        r.onset_samples = (ordinary - from) * FRAME_SAMPLES;
        for (pcm, _, t) in h.range(from..) {
            r.append_stamped(pcm, *t);
        }
        r.append_stamped(&[0.015; FRAME_SAMPLES], Some(at));
        assert_eq!(r.samples.len(), 17 * FRAME_SAMPLES);
        assert_eq!(r.decision_rms(), 0.015);
        assert_eq!(
            r.audio_start_bound(at.bound),
            h[from].2.unwrap().bound.source_bound_ms
        );
        assert!(r.audio_start_bound(at.bound) < h[EDGE].2.unwrap().bound.source_bound_ms);
    }

    #[test]
    fn never_adds_to_an_extension_or_to_omitted_speech() {
        let (h, at) = onset();
        for retained in 0..EDGE {
            assert_eq!(
                start(&h, retained, 0.002, PrefixGuard::default(), Some(at)),
                retained
            );
        }
        // Make the guard match the retained voice, with an independent older clause.
        let mut clause = PrefixGuard::default();
        for _ in 0..4 {
            clause.push(true, 0.04);
        }
        for (pcm, v, _) in &h {
            clause.push(*v, frame_rms(pcm));
        }
        assert!(clause.clipped_speech(15));
        assert_eq!(start(&h, EDGE, 0.002, clause, Some(at)), EDGE);
    }

    #[test]
    fn requires_quiet_before_the_edge_and_a_run_of_voice_after() {
        let (mut h, at) = onset();
        for i in EDGE..EDGE + 4 {
            h[i].1 = false;
            assert_eq!(assess(&h, Some(at)), EDGE);
            h[i].1 = true;
        }
        for i in EDGE - 5..EDGE - 1 {
            for rms in [0., 0.004, f32::NAN] {
                h[i].0.fill(rms);
                assert_eq!(assess(&h, Some(at)), EDGE);
            }
            h[i].0.fill(0.0017);
            h[i].1 = true;
            assert_eq!(assess(&h, Some(at)), EDGE);
            h[i].1 = false;
        }
        h[EDGE - 1].1 = true;
        assert_eq!(assess(&h, Some(at)), EDGE);
        h[EDGE - 1].1 = false;
        for amplitude in [0., 0.001, 0.004, f32::NAN, f32::INFINITY] {
            h[EDGE - 1].0.fill(amplitude);
            assert_eq!(assess(&h, Some(at)), EDGE);
        }
        h[EDGE - 1].0.fill(0.005);
        assert_eq!(assess(&h, Some(at)), EDGE - 1);
    }

    #[test]
    fn rejects_incomplete_history_skips_and_an_unverifiable_trigger() {
        let (mut h, mut at) = onset();
        for i in 0..h.len() {
            let removed = h[i].2.take();
            assert_eq!(assess(&h, Some(at)), EDGE);
            h[i].2 = removed;
        }
        assert_eq!(assess(&h, None), EDGE);
        at.index += 1;
        assert_eq!(assess(&h, Some(at)), EDGE);
        at.index -= 1;
        at.bound.unix_ms += 500;
        assert_eq!(assess(&h, Some(at)), EDGE);
        at.bound.unix_ms -= 500;
        h.pop_front();
        assert_eq!(assess(&h, Some(at)), EDGE);
    }
}
