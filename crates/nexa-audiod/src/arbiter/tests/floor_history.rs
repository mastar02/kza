//! AR21: condition on primary triggers and scripted VAD. The synthetic speaker
//! has the highest signal/background ratio *at the time of the command*.
//! Neither the simulated gain histories nor the detector outputs are claims
//! about a particular microphone. We exercise selection only, before dispatch.
use super::*;
use crate::dsp::{NoiseFloorTracker, frame_rms};
use crate::endpoint::{EndpointDecision, PostWakeEndpoint};

const ROOMS: [&str; 4] = ["living", "hall", "escritorio", "cocina"];
const FRAME: Duration = Duration::from_millis(80);
const NOW: i32 = 192; // RMS in S16 units, about -44.6 dBFS before fixed gain.
const WIDE: [i32; 4] = [15, 4, 3, 2];
const CLOSER: [i32; 4] = [15, 8, 3, 2];

#[derive(Clone, Copy, Debug)]
enum History {
    Stable,
    Burst,
    Step(usize),
    Ramp,
}

impl History {
    fn noise(self, frame: usize) -> i32 {
        match self {
            Self::Burst if (80..88).contains(&frame) => NOW * 4,
            Self::Step(n) if frame < n => NOW / 8,
            Self::Ramp if frame < 26 => NOW / 3,
            Self::Ramp if frame < 33 => NOW / 3 + 16 * i32::try_from(frame - 25).unwrap(),
            _ => NOW,
        }
    }
}

// Vary the sign of each noise pair independently of the square-wave probe.
// Opposite signs make the cross term vanish exactly within each pair.
fn block(frame: usize, gain: i32, noise: i32, signal: i32) -> [f32; FRAME_SAMPLES] {
    let mut state = u32::try_from(frame + 1).unwrap();
    let mut pcm = [0.; FRAME_SAMPLES];
    for (i, pair) in pcm.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let n = if state >> 31 == 0 { noise } else { -noise };
        let v = if i % 20 < 10 { signal } else { -signal };
        for (slot, sample) in pair.iter_mut().zip([v + n, v - n]) {
            *slot = f32::from(i16::try_from(sample * gain).unwrap()) / 32768.;
        }
    }
    pcm
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Track {
    floor: f32,
    source_scale: f32,
    voice: f32,
    quiet: f32,
    final_rms: f32,
}

fn track(gain: i32, ratio: i32, history: History) -> Track {
    // 125 idle observations. Six intervening voiced frames do not enter
    // noise.observe. Two quiet frames before W0 leave no contiguous lead.
    let mut noise = NoiseFloorTracker::default();
    let mut clip = Vec::with_capacity(32 * FRAME_SAMPLES);
    let mut levels = [0.; 2];
    const W0: usize = 125 + 6;
    for i in 0..=W0 + 16 {
        let voiced = (W0 - 8..W0 - 2).contains(&i) || (W0..=W0 + 8).contains(&i);
        let signal = if voiced { NOW * ratio } else { 0 };
        let pcm = block(i, gain, history.noise(i), signal);
        let rms = frame_rms(&pcm);
        if i < W0 && !voiced {
            noise.observe(rms);
        }
        if i >= W0 - 15 {
            clip.extend_from_slice(&pcm);
            let level = &mut levels[usize::from(voiced)];
            if *level != 0. {
                assert_eq!(*level, rms);
            }
            *level = rms;
        }
    }
    let (floor, source_scale) = noise.floor_and_source_scale();
    Track {
        floor,
        source_scale,
        voice: levels[1],
        quiet: levels[0],
        final_rms: frame_rms(&clip),
    }
}

#[test]
fn one_idle_frame_moves_the_percentile_without_changing_the_capture() {
    for gain in 1..=4 {
        let current = track(gain, 4, History::Stable);
        let prior = track(gain, 4, History::Step(26));
        let next = track(gain, 4, History::Step(25));
        let ramp = track(gain, 4, History::Ramp);
        assert_eq!(ramp.floor * 3., current.quiet);
        assert_eq!(prior.floor * 8., current.quiet);
        // Rank 24.8 in a full history. 25 old levels interpolate, 24 expire.
        assert!((next.floor / current.quiet - 0.825).abs() < 1e-5);
        assert_eq!(track(gain, 4, History::Step(24)), current);
        assert_eq!(track(gain, 4, History::Burst), current);
        for sample in [prior, next, ramp] {
            assert_eq!(
                Track {
                    floor: current.floor,
                    source_scale: current.source_scale,
                    ..sample
                },
                current
            );
        }
    }
}

fn election(tracks: &[Track], start: &[usize], end: &[usize]) -> (usize, bool) {
    let arb = WakeArbiter::default();
    let at = Instant::now() + FRAME * 5;
    let mut open: [Option<(WakeClaim, PostWakeEndpoint)>; 4] = Default::default();
    let mut held = Vec::new();
    let mut winner = None;
    // Same sample clock. Independent 0..3 ms processing skew on W0 and
    // closure varies both orders without moving a single acoustic sample.
    for tick in 0..=16 {
        let arrival = at + FRAME * tick;
        for (lag, &room) in (if tick == 16 { end } else { start }).iter().enumerate() {
            let time = FrameTime::new(arrival + Duration::from_millis(lag as u64), arrival);
            let t = &tracks[room];
            if tick == 0 {
                let ep = PostWakeEndpoint::with_preroll_speech(t.floor, true);
                let prefix = Some((at - FRAME * 5, at - FRAME * 3));
                let claim = arb.begin_with_floor(
                    ROOMS[room],
                    time.with_preroll(prefix),
                    0.8,
                    t.voice,
                    [0.; 2],
                    t.source_scale,
                );
                claim.observe_frame_at(t.voice, 0.9, ep.level_threshold(), Some(time));
                open[room] = Some((claim, ep));
                continue;
            }
            let (claim, ep) = open[room].as_mut().unwrap();
            let (rms, vad) = if tick <= 8 {
                (t.voice, 0.9)
            } else {
                (t.quiet, 0.02)
            };
            // Runtime ranks W0 and every subsequent frame before possible
            // downwards adaptation. Only W1 onwards consume endpoint time.
            claim.observe_frame_at(rms, vad, ep.level_threshold(), Some(time));
            let state = ep.observe_primary(rms, Some(vad), FRAME, true, || false);
            if tick < 16 {
                assert_eq!(state, EndpointDecision::Listening);
                continue;
            }
            assert_eq!(state, EndpointDecision::Complete);
            let (claim, _) = open[room].take().unwrap();
            let (outcome, pending, source) = claim.finish_capture(t.final_rms, time, true);
            assert_ne!(outcome, ArbitrationOutcome::Expired);
            if outcome == ArbitrationOutcome::Won {
                assert_eq!(source.alone, start.len() == 1);
                assert!(winner.replace((room, source.ambiguous)).is_none());
            }
            held.extend(pending);
        }
    }
    for pending in held {
        assert!(matches!(
            pending.poll(at + FRAME * 17, false),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
    }
    winner.expect("one winner for a complete overlapping command")
}

#[derive(Debug, Default)]
struct Counts {
    correct: usize,
    wrong: usize,
    ambiguous: usize,
    other_louder: usize,
}

// Per acoustic profile: two fixed gain vectors, each speaker placement,
// independent permutations at trigger and closure (16 + 216 + 4608 trials).
const TRIALS: usize = 4840;

fn sweep(history: History, ratios: [i32; 4]) -> Counts {
    let mut counts = Counts::default();
    for n in 2..=4 {
        let orders: Vec<_> = completion_orders()
            .into_iter()
            .filter(|o| o[n..].iter().copied().eq(n..4))
            .collect();
        assert_eq!(orders.len(), [2, 6, 24][n - 2]);
        for gains in [[1; 4], [1, 4, 2, 3]] {
            for speaker in 0..n {
                let tracks: Vec<_> = (0..n)
                    .map(|room| {
                        let role = (room + n - speaker) % n;
                        let history = if role == 1 { history } else { History::Stable };
                        track(gains[room], ratios[role], history)
                    })
                    .collect();
                let rival = (speaker + 1) % n;
                for a in &orders {
                    for b in &orders {
                        let (winner, ambiguous) = election(&tracks, &a[..n], &b[..n]);
                        counts.other_louder +=
                            usize::from(tracks[rival].voice > tracks[speaker].voice);
                        if ambiguous {
                            counts.ambiguous += 1;
                        } else if winner == speaker {
                            counts.correct += 1;
                        } else {
                            assert_eq!(winner, rival);
                            counts.wrong += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("AR21 history={history:?} ratios={ratios:?} {counts:?}");
    assert_eq!(counts.correct + counts.wrong + counts.ambiguous, TRIALS);
    counts
}

#[test]
fn stationary_gain_burst_and_expiring_step_preserve_the_source() {
    for (history, ratios) in [
        (History::Stable, WIDE),
        (History::Stable, CLOSER),
        (History::Burst, WIDE),
        (History::Step(25), WIDE),
    ] {
        let counts = sweep(history, ratios);
        assert_eq!(counts.correct, TRIALS);
        assert!(counts.other_louder > 0);
    }
}

#[test]
fn peer_at_one_times_background_prevents_a_clear_origin() {
    // The historical range matrix supplies the floor itself to arbitration.
    // A real endpoint uses 1.8 * floor, so even the mixture (sqrt(2) times
    // background) cannot contribute a third or fourth measured voice.
    for ratios in [&[15, 4, 1][..], &[15, 4, 2, 1][..]] {
        let n = ratios.len();
        let tracks: Vec<_> = ratios
            .iter()
            .enumerate()
            .map(|(i, &ratio)| {
                let h = if i == 1 {
                    History::Step(26)
                } else {
                    History::Stable
                };
                track(1, ratio, h)
            })
            .collect();
        for order in completion_orders()
            .into_iter()
            .filter(|o| o[n..].iter().copied().eq(n..4))
        {
            let (_, ambiguous) = election(&tracks, &order[..n], &order[..n]);
            assert!(ambiguous);
        }
    }
}

// A historical gain change in just the rival microphone predates even
// the retained prefix. Keep the winner unconstrained, but a higher ratio
// caused solely by the old denominator should not imply a clear origin.
#[test]
fn an_eightfold_step_before_the_command_must_not_relabel_its_origin() {
    let counts = sweep(History::Step(26), WIDE);
    assert_eq!(counts.wrong, 0);
    assert_eq!(counts.ambiguous, TRIALS);
}

#[test]
fn a_threefold_ramp_before_the_command_must_not_relabel_its_origin() {
    let counts = sweep(History::Ramp, CLOSER);
    assert_eq!(counts.wrong, 0);
    assert_eq!(counts.ambiguous, TRIALS);
}

#[test]
fn scale_needs_a_full_increase_and_one_quiet_frame_releases_it() {
    let mut noise = NoiseFloorTracker::default();
    for _ in 0..125 {
        noise.observe(0.);
        let (floor, scale) = noise.floor_and_source_scale();
        assert!(floor >= crate::dsp::NOISE_FLOOR_MIN);
        assert_eq!(scale, 1.);
    }
    let base = 0.003;
    for _ in 0..125 {
        noise.observe(base);
    }
    let step = base * std::f32::consts::SQRT_2;
    noise.observe(step.next_down());
    // The thirty-one latest observations cannot certify the step.
    for _ in 0..31 {
        noise.observe(step);
    }
    assert_eq!(noise.floor_and_source_scale(), (base, 1.));
    noise.observe(f32::NAN);
    noise.observe(-base);
    assert_eq!(noise.floor_and_source_scale(), (base, 1.));
    noise.observe(step);
    assert_eq!(noise.floor_and_source_scale(), (base, base / step));
    noise.observe(0.);
    assert_eq!(noise.floor_and_source_scale(), (base, 1.));
}

#[test]
fn recent_floor_can_only_remove_a_clear_origin_and_cannot_hide_a_tie() {
    let arb = WakeArbiter::default();
    let now = Instant::now();
    let _a = arb.begin("living", now, 0.7, 0.03);
    let _b = arb.begin("hall", now, 0.8, 0.03);
    let mut state = arb.state.lock().unwrap();
    let [a, b] = state.claims.as_mut_slice() else {
        panic!("two claims")
    };
    for scale in [0.125, 0.5, 0.9, 1.] {
        a.source_scale = scale;
        for i in 0..=32 {
            a.sustained_voice = i as f32;
            for j in 0..=32 {
                b.sustained_voice = j as f32;
                let baseline = a.source(std::iter::once(&*b)).0;
                let (current, trace) = a.publication_source(std::iter::once(&*b));
                assert!(!current.alone);
                assert!(!baseline.ambiguous || current.ambiguous);
                assert_eq!(
                    current.ambiguous,
                    !Group::clear_lead(i as f32 * scale, j as f32)
                );
                assert_eq!(
                    trace.unstable_floor,
                    !baseline.ambiguous && current.ambiguous
                );
                assert_eq!(trace.tied, i == j);
                assert!(!trace.tied || !trace.unstable_floor);
            }
        }
    }
}

#[test]
fn recent_floor_limits_certainty_but_never_moves_the_recording_or_creates_a_lead() {
    let speaker = track(1, 15, History::Step(26));
    assert_eq!(speaker.source_scale, 0.125);
    assert_eq!(election(&[speaker], &[0], &[0]), (0, false));
    let far = track(1, 4, History::Stable);
    let equal = track(1, 15, History::Stable);
    for order in [[0, 1], [1, 0]] {
        assert_eq!(election(&[speaker, far], &order, &order), (0, false));
        assert_eq!(election(&[speaker, equal], &order, &order), (0, true));
        // A stable winner must not benefit from a discount on its peer.
        let ordinary = Track {
            source_scale: 1.,
            ..equal
        };
        let uncertain = Track {
            source_scale: 0.125,
            ..equal
        };
        assert!(election(&[ordinary, uncertain], &order, &order).1);
    }
}
