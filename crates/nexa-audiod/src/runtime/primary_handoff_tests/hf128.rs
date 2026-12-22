//! HF128-S. Counterfactual geometry only. Neither window owns a Recording.
//! Keep the real crop, votes, endpoint and cut bits independent of the proposal.
use super::*;
use crate::endpoint::EndpointDecision::{Complete, Listening, NoSpeech};

const WIDE: usize = 18;
const FLOOR: f32 = crate::dsp::NOISE_FLOOR_DEFAULT;

fn scene(voices: &[usize]) -> (VecDeque<PrerollFrame>, PrefixGuard) {
    let start = AmbientStamp {
        at: Instant::now(),
        unix_ms: 10_000,
        source_bound_ms: 9_900,
    };
    let mut guard = PrefixGuard::default();
    let mut frames = VecDeque::new();
    for before in (1..=WAKE_LOOKBACK_FRAMES).rev() {
        let index = (WAKE_LOOKBACK_FRAMES - before + 1) as u64;
        let (level, vad) = if voices.contains(&before) {
            (BODY, 0.8)
        } else {
            (QUIET, 0.01)
        };
        let pcm = [level; FRAME_SAMPLES];
        let voiced = (PREROLL_VAD_THRESHOLD..=1.).contains(&vad);
        guard.push(voiced, frame_rms(&pcm));
        frames.push_back((
            pcm,
            voiced,
            Some(FrameOrigin {
                index,
                bound: at(start, index),
                channels: None,
            }),
        ));
    }
    (frames, guard)
}

fn kept(frames: &VecDeque<PrerollFrame>) -> usize {
    frames.len() - primary_preroll_start(frames, false, FLOOR, |_| false)
}

// Evaluate only the two edges. A positive here says nothing about a grant,
// the trigger, the rest of the capture or the availability of the peer.
fn edge_margin(frames: &VecDeque<PrerollFrame>, guard: PrefixGuard, tail: PrefixGuard) -> usize {
    let base = kept(frames);
    if base >= WIDE
        || frames.len() < WIDE
        || !continuous_prefix(frames, frames.len() - WIDE)
        || frames.range(frames.len() - WIDE..).any(|(_, _, origin)| {
            origin.is_none_or(|f| !(1..=f.bound.unix_ms).contains(&f.bound.source_bound_ms))
        })
        || [base, WIDE]
            .into_iter()
            .any(|n| guard.clipped_speech(n) || tail.clipped_tail(n))
    {
        return 0;
    }
    WIDE - base
}

#[test]
fn moving_the_edge_can_erase_a_veto_or_expose_an_earlier_connection() {
    for (voices, old, wide, extra) in [
        (&[18, 17, 16, 14, 13, 12][..], true, false, 0),
        (&[21, 20, 19, 16, 14, 13, 12], false, true, 0),
        (&[14, 13, 12], false, false, 3),
    ] {
        let (frames, guard) = scene(voices);
        assert_eq!(kept(&frames), 15);
        assert_eq!(guard.clipped_speech(kept(&frames)), old);
        assert_eq!(guard.clipped_speech(WIDE), wide);
        assert_eq!(edge_margin(&frames, guard, PrefixGuard::default()), extra);
    }
    let (frames, guard) = scene(&[18, 17, 16, 15, 14, 13, 12]);
    assert_eq!(kept(&frames), 22);
    assert_eq!(edge_margin(&frames, guard, PrefixGuard::default()), 0);
}

#[test]
fn retirement_does_not_hide_a_disputed_tail_from_the_new_edge() {
    let (mut frames, mut guard) = scene(&[21, 20, 19, 16, 14, 13, 12]);
    let delivered = SecondaryDelivery::default();
    delivered.0.store(6, Ordering::Release);
    let (tail, independent) = delivered.consume_before(
        25,
        &mut frames,
        &mut guard,
        &mut SecondaryHorizon::default(),
    );
    assert!(!independent);
    assert_eq!((frames.len(), kept(&frames)), (18, 15));
    assert!(!tail.clipped_tail(15));
    assert!(tail.clipped_tail(18));
    assert_eq!(edge_margin(&frames, guard, PrefixGuard::default()), 3);
    assert_eq!(edge_margin(&frames, guard, tail), 0);
}

#[test]
fn continuity_and_source_bounds_are_distinct_at_every_extra_frame() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Fault {
        Index,
        Clock,
        Missing,
        Zero,
        Future,
    }
    use Fault::*;
    for before in 16..=WIDE {
        for (fault, continuous) in [
            (Index, false),
            (Clock, false),
            (Missing, false),
            (Zero, true),
            (Future, true),
        ] {
            let (mut frames, guard) = scene(&[14, 13, 12]);
            assert_eq!(edge_margin(&frames, guard, PrefixGuard::default()), 3);
            let at = frames.len() - before;
            let Some(mut origin) = frames[at].2 else {
                panic!("missing fixture stamp")
            };
            match fault {
                Index => origin.index += 1,
                Clock => origin.bound.unix_ms += 3,
                Zero => origin.bound.source_bound_ms = 0,
                Future => origin.bound.source_bound_ms = origin.bound.unix_ms + 1,
                Missing => (),
            }
            frames[at].2 = (fault != Missing).then_some(origin);
            assert!(continuous_prefix(&frames, frames.len() - kept(&frames)));
            // Ordinary continuity does not certify the ALSA lower bound.
            assert_eq!(
                continuous_prefix(&frames, frames.len() - WIDE),
                continuous,
                "{before} {fault:?}"
            );
            assert_eq!(edge_margin(&frames, guard, PrefixGuard::default()), 0);
            #[cfg(feature = "voice-lab")]
            if continuous {
                // Check the opt-in LP5 observer separately from the extra
                // condition imposed by this experiment's edge_margin.
                let mut history = late_prefix::History::default();
                assert!(!history.observe(0, Some(origin.bound.at), Some(origin), 0.01, QUIET));
            }
        }
    }
}

// W0 is quiet. Only the explicit negative control below changes which votes
// seed a second, independent endpoint. Return the captured post-W0 samples.
fn close(frames: &VecDeque<PrerollFrame>, width: usize, voice: usize) -> (EndpointDecision, usize) {
    let votes = frames.range(frames.len() - width..).filter(|f| f.1).count();
    let mut endpoint =
        PostWakeEndpoint::with_preroll_speech(FLOOR, votes >= PREROLL_MIN_VOICED_FRAMES)
            .with_late_onset_allowed(votes == 0);
    let mut samples = 0;
    let cap = crate::endpoint::MAX_CAPTURE.as_millis() as usize * SAMPLE_RATE as usize / 1000;
    for i in 0..cap.div_ceil(FRAME_SAMPLES) {
        let (level, vad) = if i < voice {
            (BODY, 0.8)
        } else {
            (QUIET, 0.01)
        };
        let n = FRAME_SAMPLES
            .min(endpoint.remaining().as_millis() as usize * SAMPLE_RATE as usize / 1000);
        assert!(n > 0);
        samples += n;
        let decision =
            endpoint.observe_primary(level, Some(vad), frame_duration(n), true, || false);
        if decision != Listening {
            return (decision, samples);
        }
    }
    panic!("endpoint exceeded capture cap")
}

#[test]
fn counting_an_extra_vote_would_turn_no_speech_into_complete() {
    let (frames, guard) = scene(&[17, 14, 13]);
    let width = kept(&frames);
    assert_eq!(width, 15);
    assert_eq!(edge_margin(&frames, guard, PrefixGuard::default()), 3);
    let actual = close(&frames, width, 0);
    assert_eq!(actual, (NoSpeech, 32 * FRAME_SAMPLES));
    assert!(!actual.0.dispatches());
    assert_eq!(close(&frames, WIDE, 0), (Complete, 15 * FRAME_SAMPLES));
}

#[test]
fn three_of_five_completed_windows_cross_the_private_rnnt_length_limit() {
    // Frozen length scenario from ml.proto (ES_RNNT_160_V1), matching
    // comparison/spanish.rs and ReplayRequest._spanish_requested at 8196f0f3.
    // Audiod has no shared eligibility API. This models length only,
    // not future recipe drift or the offline decoder's physical limit.
    let range = 5120..=64_000;
    assert_eq!(range, 4 * FRAME_SAMPLES..=4 * SAMPLE_RATE as usize);
    for (samples, within) in [(5119, false), (5120, true), (64000, true), (64001, false)] {
        assert_eq!(range.contains(&samples), within);
    }
    let (frames, guard) = scene(&[14, 13, 12]);
    let width = kept(&frames);
    let extra = edge_margin(&frames, guard, PrefixGuard::default()) * FRAME_SAMPLES;
    assert_eq!(extra, 3840);
    for (voice, original, pair) in [
        (22, 47, (true, true)),
        (23, 48, (true, false)),
        (24, 49, (true, false)),
        (25, 50, (true, false)),
        (26, 51, (false, false)),
    ] {
        let (decision, post) = close(&frames, width, voice);
        assert_eq!(decision, Complete);
        let samples = (width + 1) * FRAME_SAMPLES + post;
        assert_eq!(samples, original * FRAME_SAMPLES);
        assert_eq!(
            (range.contains(&samples), range.contains(&(samples + extra))),
            pair
        );
    }
    let (cap, post) = close(&frames, width, 63);
    assert_eq!(cap, EndpointDecision::IncompleteAtMax);
    assert_eq!((post, post % FRAME_SAMPLES), (80_000, 640));
    assert_eq!((WIDE + 1) * FRAME_SAMPLES + post, 104_320);
    assert_eq!((WAKE_LOOKBACK_FRAMES + 1) * FRAME_SAMPLES + post, 112_000);
}
