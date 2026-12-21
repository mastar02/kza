//! LP165-C. Counterfactual crop geometry on fabricated PCM only. W−k is
//! the kth frame before W0. A quiet-looking frame is not a speech label.
use super::*;
use crate::dsp::{frame_duration, frame_rms};
use crate::endpoint::{EndpointDecision, PostWakeEndpoint};
use crate::prefix_guard::PrefixGuard;
use crate::runtime::{PREROLL_VAD_THRESHOLD, Recording, UtteranceKind, WAKE_PREROLL_FRAMES};

const FLOOR: f32 = 0.0017;
const BED: f32 = 56. / 32768.;
const HIGH: f32 = 960. / 32768.;
const VAD: f32 = PREROLL_VAD_THRESHOLD;

fn clock() -> AmbientStamp {
    AmbientStamp {
        at: std::time::Instant::now(),
        unix_ms: 10_000,
        source_bound_ms: 9_900,
    }
}

// W−17..−14 voiced. W−18 has a 20 ms rise at its end. The two earlier
// phase marks identify W−21 and W−22 without changing their RMS or VAD.
fn scene(t: AmbientStamp) -> VecDeque<PrerollFrame> {
    let mut frames = history(t);
    for (i, (samples, voiced, _)) in frames.iter_mut().rev().enumerate() {
        let before = i + 1;
        *voiced = (14..=17).contains(&before);
        samples.fill(if *voiced { HIGH } else { BED });
        match before {
            18 => samples[3 * FRAME_SAMPLES / 4..].fill(188. / 32768.),
            21 | 22 => samples[..(before - 20) * FRAME_SAMPLES / 4].fill(-BED),
            _ => {}
        }
    }
    frames
}

fn kept(frames: &VecDeque<PrerollFrame>, floor: f32) -> usize {
    frames.len() - primary_preroll_start(frames, false, floor, |_| false)
}

#[test]
fn the_fallback_retains_the_weak_frame_before_the_four_votes() {
    let t = clock();
    let mut counts = [0_u32; 4];
    for len in 19..=24 {
        let mut h = scene(t);
        h.drain(..24 - len);
        let weak = len - 18;
        let pulse = h[weak].0;
        assert!((0.00322..0.00324).contains(&frame_rms(&pulse)));
        for floor in [0.0006, FLOOR, 0.002, 0.004] {
            let limit = (floor * 1.8).max(0.002);
            for vad in [0.01, 0.20_f32.next_down(), 0.20, VAD.next_down(), VAD, 0.5] {
                h[weak].1 = (VAD..=1.).contains(&vad);
                for level in [
                    None,
                    Some(limit.next_down()),
                    Some(limit),
                    Some(limit.next_up()),
                ] {
                    h[weak].0 = level.map_or(pulse, |v| [v; FRAME_SAMPLES]);
                    let rms = frame_rms(&h[weak].0);
                    if let Some(v) = level {
                        assert_eq!(rms, v);
                    }
                    let expected = match len {
                        19 => 15,
                        24 if vad >= VAD => 22,
                        24 if rms < limit => 21,
                        _ => 20,
                    };
                    assert_eq!(kept(&h, floor), expected, "{len} {floor} {vad} {rms}");
                    assert_eq!(len - primary_preroll_start(&h, true, floor, |_| false), 15);
                    counts[match expected {
                        15 => 0,
                        20 => 1,
                        21 => 2,
                        _ => 3,
                    }] += 1;
                }
            }
        }
    }
    assert_eq!(counts, [96, 424, 24, 32]);
}

fn origin(t: AmbientStamp, index: u64) -> FrameOrigin {
    FrameOrigin {
        index,
        bound: after(t, index - 1),
        channels: None,
    }
}

// W0 precedes the endpoint. End on the eighth quiet frame, including a
// half frame at the five-second cap. Neither comparison trims the tail.
fn capture(t: AmbientStamp, h: &VecDeque<PrerollFrame>, width: usize, post: usize) -> Recording {
    let mut clip = Recording::new(UtteranceKind::Command, 0.8);
    clip.time = after(t, 24).unix_ms;
    clip.onset_samples = (width - WAKE_PREROLL_FRAMES) * FRAME_SAMPLES;
    for (pcm, _, at) in h.range(h.len() - width..) {
        clip.append_stamped(pcm, *at);
    }
    let mut endpoint = PostWakeEndpoint::new(FLOOR);
    for n in 0..=post.div_ceil(FRAME_SAMPLES) {
        let left = post + FRAME_SAMPLES - n * FRAME_SAMPLES;
        let size = left.min(FRAME_SAMPLES);
        let (level, vad) = if left <= 8 * FRAME_SAMPLES {
            (BED, 0.01)
        } else {
            (HIGH, 0.95)
        };
        clip.append_stamped(
            &[level; FRAME_SAMPLES][..size],
            Some(origin(t, 25 + n as u64)),
        );
        if n != 0 {
            let decision = endpoint.observe(level, Some(vad), frame_duration(size));
            let expected = if size == left {
                EndpointDecision::Complete
            } else {
                EndpointDecision::Listening
            };
            assert_eq!(decision, expected);
        }
    }
    clip
}

#[test]
fn a_wider_crop_only_adds_the_earlier_markers_and_can_cross_the_spanish_limit() {
    let t = clock();
    let h = scene(t);
    assert_eq!(kept(&h, FLOOR), 20);
    let allowed = [
        (27 * FRAME_SAMPLES, [true, true]),
        (28 * FRAME_SAMPLES, [true, false]),
        (29 * FRAME_SAMPLES, [false, false]),
        (30 * FRAME_SAMPLES, [true, true]),
        (80_000, [true, true]),
    ];
    for (post, expected) in allowed {
        let base = capture(t, &h, 20, post);
        assert_eq!(base.samples.len(), 21 * FRAME_SAMPLES + post);
        assert_eq!(&base.samples[2 * FRAME_SAMPLES..3 * FRAME_SAMPLES], &h[6].0);
        assert_eq!(
            base.audio_start_bound(after(t, 88)),
            after(t, 4).source_bound_ms
        );
        // Preserve the optional Spanish pair if originally eligible. A
        // longer base is outside that recipe already. Geometry only.
        let limit = if base.samples.len() <= 64_000 {
            64_000
        } else {
            112_000
        };
        let fits = [21, 22].map(|width| {
            let wider = capture(t, &h, width, post);
            let extra = (width - 20) * FRAME_SAMPLES;
            assert_eq!(&wider.samples[..FRAME_SAMPLES], &h[24 - width].0);
            assert_eq!(&wider.samples[extra..], base.samples.as_slice());
            assert_eq!(
                wider.decision_rms().to_bits(),
                base.decision_rms().to_bits()
            );
            assert_eq!(
                wider.audio_start_bound(after(t, 88)),
                after(t, (24 - width) as u64).source_bound_ms
            );
            wider.samples.len() <= limit
        });
        assert_eq!(fits, expected);
    }
}

#[test]
fn continuity_cannot_override_the_level_test_or_supply_review_metadata() {
    let t = clock();
    for width in [21, 22] {
        let mut h = scene(t);
        h[6].1 = width == 22;
        let start = 24 - width;
        let index = (start + 1) as u64;
        assert_eq!(kept(&h, 0.002), width);
        h[start].2 = None;
        assert_eq!(kept(&h, 0.002), 20);
        let mut pending = PrimaryContinuity::default();
        let before = after(t, index - 1);
        pending.remember(
            index - 1,
            index,
            before,
            &VecDeque::from([(index - 1, before)]),
        );
        pending.finish(index, after(t, index));
        let restored = |floor| {
            h.len() - primary_preroll_start(&h, false, floor, |at| pending.confirms(&h, at, 25))
        };
        assert_eq!(restored(0.002), width);
        assert_eq!(restored(FLOOR), if width == 21 { 20 } else { 22 });
        assert!(pending.through_trigger(&h, start, 25, Some(origin(t, 25))));
        assert!(!pending.through_trigger(&h, start, 25, Some(origin(t, 26))));
        assert_eq!(
            capture(t, &h, width, 27 * FRAME_SAMPLES).audio_start_bound(after(t, 55)),
            0
        );
        assert_ne!(
            capture(t, &h, 20, 27 * FRAME_SAMPLES).audio_start_bound(after(t, 55)),
            0
        );
        // An unrelated missing stamp disqualifies even the live extension.
        h[start + 1].2 = None;
        assert!(!pending.confirms(&h, start, 25));
    }
}

#[test]
fn checking_only_one_edge_can_hide_a_clause_or_absorb_separate_speech() {
    // All 512 masks of W−29..−21. The oldest five votes are outside
    // the PCM history but still visible to PrefixGuard. All votes audible.
    let mut h = scene(clock());
    let mut table = [[0_u32; 4]; 2];
    let mut unmarked_voice = [0; 2];
    for mask in 0..512_u16 {
        let mut guard = PrefixGuard::default();
        for n in (21..=29).rev() {
            let voiced = mask & (1 << (n - 21)) != 0;
            let level = if voiced { HIGH } else { BED };
            if n <= 24 {
                h[24 - n].0.fill(level);
                h[24 - n].1 = voiced;
            }
            guard.push(voiced, level);
        }
        for (pcm, voiced, _) in h.range(4..) {
            guard.push(*voiced, frame_rms(pcm));
        }
        assert_eq!(kept(&h, FLOOR), 20);
        let old = guard.clipped_speech(20);
        for (i, width) in [21, 22].into_iter().enumerate() {
            let wide = guard.clipped_speech(width);
            table[i][2 * usize::from(old) + usize::from(wide)] += 1;
            if !old && !wide && h.range(24 - width..4).any(|f| f.1) {
                unmarked_voice[i] += 1;
            }
        }
    }
    // Neither, wide only, old only, both. Even both checks returning
    // false do not establish that the newly included frames are quiet.
    assert_eq!(table, [[327, 16, 29, 140], [311, 32, 59, 110]]);
    assert_eq!(unmarked_voice, [148, 217]);
}
