//! AM341-T. Synthetic ambient boundaries only. No devices, transcripts or actions.
//! From the repository root, use an empty scratch directory D outside this tree.
//!   lab=tests-v2/voice_lab/ambient_bridge_lab.rs
//!   rustc --edition 2024 --crate-type rlib --crate-name am1 "$lab" -o "$D/libam1.rlib"
//!   rustc --edition 2024 --test "$lab" --extern am1="$D/libam1.rlib" -o "$D/bridge"
//!   "$D/bridge" --nocapture --test-threads=1
//! The first pass imports the actual tracker without its Cargo-only unit tests.
//! Stand-ins below have only its data fields, checked against Rust and proto.
//! The second pass supplies the *same* finite gate stream to two simulations.
//! Assume healthy capture, successful sends, one frame every 80 ms (except the
//! explicit scheduler contrast) and a warmed private meter. No padding at EOF.
//! Inspect only provisional synthetic counters. This does not estimate rates
//! in the field or exercise RPC validation or detector inference.

#![forbid(unsafe_code)]

#[cfg(not(test))]
extern crate self as nexa_proto;

#[cfg(not(test))]
#[path = "../../crates/nexa-audiod/src/paired/incomplete/coverage/ambient.rs"]
mod ambient;

#[cfg(not(test))]
pub mod runtime {
    macro_rules! routes {
        ($($body:tt)*) => {
            #[derive(Clone, Copy)]
            pub enum AmbientStep { $($body)* }
            pub const ROUTES: &str = stringify!($($body)*);
        };
    }
    routes! {
        Excluded, Cooldown { voiced: bool }, VadRejected, LevelRejected,
        Opened, Ongoing, TooShort { votes: usize }, Published, Unsent,
    }
}

#[cfg(not(test))]
pub mod v1 {
    macro_rules! counts {
        ($($name:ident),*) => {
            #[derive(Default)]
            pub struct PrivateAmbientCoverage { $(pub $name: u64,)* }
            pub const FIELDS: &[&str] = &[$(stringify!($name)),*];
        };
    }
    counts! {
        unknown, excluded, cooldown, cooldown_voice, vad_rejected,
        level_rejected, opened, ongoing, too_short, near_minimum,
        published, unsent, interrupted, censored, bridgeable_pairs
    }
}

// Each increment identifies the preceding short closure unambiguously in
// the synthetic trace. These offsets never enter the real tracker or wire.
#[cfg(not(test))]
pub fn observe(input: &[Option<runtime::AmbientStep>]) -> (v1::PrivateAmbientCoverage, Vec<usize>) {
    observe_with_gap(input, None)
}

#[cfg(not(test))]
pub fn observe_with_gap(
    input: &[Option<runtime::AmbientStep>],
    missing: Option<usize>,
) -> (v1::PrivateAmbientCoverage, Vec<usize>) {
    let mut tracker = ambient::Tracker::default();
    let mut pairs = Vec::new();
    let mut pending = None;
    let mut warm = 0;
    for (i, &route) in input.iter().enumerate() {
        if route.is_none() || missing == Some(i) {
            if route.is_none() {
                tracker = ambient::Tracker::default();
                pairs.clear();
            } else {
                tracker.gap();
            }
            pending = None;
            warm = 32;
            continue;
        }
        if warm > 0 {
            warm -= 1;
            continue;
        }
        let before = tracker.totals.bridgeable_pairs;
        tracker.observe(std::mem::replace(&mut pending, route));
        if tracker.totals.bridgeable_pairs > before {
            pairs.push(i);
        }
    }
    (tracker.totals, pairs)
}

#[cfg(test)]
#[path = "../../crates/nexa-audiod/src/dsp.rs"]
pub mod dsp;

#[cfg(test)]
mod tests {
    use super::dsp;
    use Gate::*;
    use am1::runtime::AmbientStep::{self, *};

    #[test]
    fn replay_assumptions_match_the_pinned_sources() {
        let runtime = include_str!("../../crates/nexa-audiod/src/runtime.rs");
        let wire = include_str!("../../crates/nexa-proto/proto/nexa/v1/audio.proto");
        let meter = include_str!("../../crates/nexa-audiod/src/paired/incomplete/coverage.rs");
        let compact = |s: &str| s.split_whitespace().collect::<String>();
        let routes = runtime.split_once("enum AmbientStep {").unwrap().1;
        assert_eq!(
            compact(routes.split_once("\n}").unwrap().0),
            compact(am1::runtime::ROUTES)
        );
        let message = wire
            .split_once("message PrivateAmbientCoverage {")
            .unwrap()
            .1;
        let fields = message
            .split_once("\n}")
            .unwrap()
            .0
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.starts_with("//"))
            .map(|s| s.split_once(';').unwrap().0)
            .collect::<Vec<_>>();
        let expected = am1::v1::FIELDS
            .iter()
            .enumerate()
            .map(|(i, name)| format!("uint64 {name} = {}", i + 1))
            .collect::<Vec<_>>();
        assert_eq!(fields, expected);
        assert!(meter.contains("const WARM: u8 = 32;"));
        assert_eq!((dsp::FRAME_SAMPLES, dsp::SAMPLE_RATE), (1280, 16000));
        for guard in [
            "AMBIENT_MIN_VOICE_FRAMES: usize = 10;",
            "AMBIENT_MAX_FRAMES: usize = 150;",
            "NON_WAKE_END_SILENCE_FRAMES: usize = 8;",
            "AMBIENT_PREROLL_FRAMES: usize = 6;",
            "AMBIENT_SILENCE_COOLDOWN: Duration = Duration::from_millis(500);",
            "now >= self.until",
            "frame.saturating_sub(self.closed) >= AMBIENT_COOLDOWN_FRAMES",
            "self.quiet >= NON_WAKE_END_SILENCE_FRAMES",
            "self.recording.samples.len() >= cap * FRAME_SAMPLES",
            "self.voiced < minimum",
            "let vad = (0.5..=1.0).contains(&speech);",
            "let voiced = vad && rms >= noise.floor() * 1.8;",
            "let previous_ambient = ambient_step.take();",
            "let votes = segment.voiced;",
        ] {
            assert!(runtime.contains(guard), "{guard}");
        }
    }

    // Scripted gate outcomes. X retires the route, Off replaces the demand
    // and private grant. No grants or clocks are fabricated by the tracker.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Gate {
        V,
        Q,
        Weak,
        X,
        Off,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Clip {
        start: usize,    // PCM including up to six prefix frames
        first: usize,    // first admitted vote
        end: usize,      // exclusive, after trimming quiet
        decision: usize, // exclusive, before trimming
        votes: usize,
    }

    impl Clip {
        fn shares_vote(&self, other: &Self) -> bool {
            // With common gates the later first vote lies in both bodies.
            self.first < other.end && other.first < self.end
        }
    }

    #[derive(Default)]
    struct Run {
        routes: Vec<Option<AmbientStep>>,
        sent: Vec<Clip>,
        short: Vec<Clip>,
    }

    // Independent endpoint simulation. Only the quiet threshold while below
    // ten votes varies. Prefix and cooldown frames never count towards ten.
    fn replay(input: &[Gate], short_limit: usize) -> Run {
        replay_delayed(input, short_limit, None)
    }

    fn replay_delayed(input: &[Gate], short_limit: usize, delay_ms: Option<(usize, usize)>) -> Run {
        let mut run = Run::default();
        let mut wall = 0;
        let mut until = 0;
        let mut available = 0;
        let mut resume = 0;
        let mut opening = None;
        let (mut votes, mut quiet) = (0, 0);
        for (i, &gate) in input.iter().enumerate() {
            wall += 80;
            if let Some((at, delay)) = delay_ms
                && at == i
            {
                wall += delay;
            }
            if matches!(gate, X | Off) {
                opening = None;
                available = i + 1;
                run.routes.push((gate == X).then_some(Excluded));
                continue;
            }
            let voiced = gate == V;
            if i < resume && wall < until {
                run.routes.push(Some(Cooldown { voiced }));
                continue;
            }
            if opening.is_none() {
                if !voiced {
                    run.routes.push(Some(if gate == Weak {
                        LevelRejected
                    } else {
                        VadRejected
                    }));
                    continue;
                }
                opening = Some(i);
                votes = 0;
                quiet = 0;
            }
            let first = opening.unwrap();
            let start = first.saturating_sub(6).max(available);
            votes += usize::from(voiced);
            quiet = if voiced { 0 } else { quiet + 1 };
            let decision = i + 1;
            let silent = quiet >= if votes < 10 { short_limit } else { 8 };
            let route = if !silent && decision - start < 150 {
                if first == i { Opened } else { Ongoing }
            } else {
                opening = None;
                let clip = Clip {
                    start,
                    first,
                    end: decision - quiet,
                    decision,
                    votes,
                };
                if votes < 10 {
                    run.short.push(clip);
                    TooShort { votes }
                } else {
                    run.sent.push(clip);
                    if silent {
                        // At 80 ms cadence frame seven is the first after 500 ms.
                        resume = decision + 6;
                        until = wall + 500;
                    }
                    Published
                }
            };
            run.routes.push(Some(route));
        }
        run
    }

    fn scene(parts: &[(Gate, usize)]) -> Vec<Gate> {
        std::iter::repeat_n(Q, 6)
            .chain(
                parts
                    .iter()
                    .flat_map(|&(gate, n)| std::iter::repeat_n(gate, n)),
            )
            .collect()
    }

    // Durations alternate admitted votes and negatives, starting with votes.
    fn pulses(lengths: &[usize]) -> Vec<Gate> {
        let mut input = scene(&[]);
        for (&n, gate) in lengths.iter().zip([V, Q].into_iter().cycle()) {
            input.extend(std::iter::repeat_n(gate, n));
        }
        input
    }

    // Count per trace, never compensate a loss in one trace with an
    // unrelated gain. A shifted existing delivery is not an extra one.
    #[derive(Debug, Default, PartialEq)]
    struct Panel {
        scenes: usize,
        pairs: usize,
        base: usize,
        trial: usize,
        additional: usize,
        matched: usize,  // both short bodies inside one new voted interval
        retained: usize, // both inside one new PCM interval, including prefix
        changed: usize,
        lost: usize,
    }

    impl Panel {
        fn check(&self, group: &str, expected: [usize; 9]) {
            println!(
                "{group}={self:?} excess={} unpredicted={}",
                self.pairs - self.retained,
                self.additional - self.retained
            );
            assert_eq!(
                [
                    self.scenes,
                    self.pairs,
                    self.base,
                    self.trial,
                    self.additional,
                    self.matched,
                    self.retained,
                    self.changed,
                    self.lost
                ],
                expected,
                "{group}"
            );
        }

        fn measure(&mut self, input: &[Gate]) {
            let base = replay(input, 8);
            let trial = replay(input, 13);
            let (am1, pairs) = am1::observe(&base.routes);
            assert_eq!(am1.bridgeable_pairs as usize, pairs.len());
            self.scenes += 1;
            self.pairs += pairs.len();
            self.base += base.sent.len();
            self.trial += trial.sent.len();
            for old in &base.sent {
                if !trial.sent.iter().any(|new| old.shares_vote(new)) {
                    self.lost += 1;
                } else if !trial
                    .sent
                    .iter()
                    .any(|new| (old.start, old.end) == (new.start, new.end))
                {
                    self.changed += 1;
                }
            }
            let mut additional = trial
                .sent
                .iter()
                .filter(|new| !base.sent.iter().any(|old| old.shares_vote(new)))
                .collect::<Vec<_>>();
            self.additional += additional.len();
            let mut with_prefix = additional.clone();
            for close in pairs {
                let pair = base
                    .short
                    .windows(2)
                    .find(|p| p[1].decision == close)
                    .unwrap();
                if let Some(i) = additional
                    .iter()
                    .position(|new| new.first <= pair[0].first && pair[1].end <= new.end)
                {
                    additional.remove(i);
                    self.matched += 1;
                }
                if let Some(i) = with_prefix
                    .iter()
                    .position(|new| new.start <= pair[0].first && pair[1].end <= new.end)
                {
                    with_prefix.remove(i);
                    self.retained += 1;
                }
            }
        }
    }

    #[test]
    fn finite_tail_and_latency_follow_the_actual_closing_frame() {
        let single = pulses(&[5, 13]);
        assert_eq!(
            replay(&single, 13).short[0].decision - replay(&single, 8).short[0].decision,
            5
        );
        assert!(replay(&single[..single.len() - 1], 13).short.is_empty());
        for gap in 8..=12 {
            let mut x = pulses(&[5, gap, 5, 8]);
            let base = replay(&x, 8);
            assert_eq!(base.short.len(), 2);
            // No synthetic flush. The last closure is not measured yet.
            assert_eq!(am1::observe(&base.routes).0.bridgeable_pairs, 0);
            assert!(replay(&x[..x.len() - 1], 13).sent.is_empty());
            let trial = replay(&x, 13);
            assert_eq!(
                trial.sent,
                [Clip {
                    start: 0,
                    first: 6,
                    end: 16 + gap,
                    decision: 24 + gap,
                    votes: 10,
                }]
            );
            assert_eq!(trial.sent[0].decision - base.short[0].decision, gap + 5);
            x.push(Q);
            assert_eq!(am1::observe(&replay(&x, 8).routes).0.bridgeable_pairs, 1);
        }
    }

    #[test]
    fn three_bursts_escape_pairs_and_four_can_overpredict_due_to_cooldown() {
        let mut hidden = Panel::default();
        hidden.measure(&pulses(&[3, 8, 3, 8, 4, 14]));
        assert_eq!((hidden.pairs, hidden.additional, hidden.matched), (0, 1, 0));
        let x = pulses(&[5, 8, 5, 8, 5, 8, 5, 14]);
        let mut excess = Panel::default();
        excess.measure(&x);
        assert_eq!((excess.pairs, excess.additional, excess.matched), (2, 1, 1));
        let wide = replay(&x, 13);
        assert_eq!(am1::observe(&wide.routes).0.cooldown_voice, 5);
        assert_eq!(wide.short[0].votes, 5);
    }

    #[test]
    fn a_later_normal_publication_can_shift_or_disappear_even_with_a_match() {
        let mut shifted = Panel::default();
        shifted.measure(&pulses(&[5, 8, 10, 14]));
        assert_eq!(
            (shifted.pairs, shifted.additional, shifted.changed),
            (0, 0, 1)
        );
        let mut replaced = Panel::default();
        replaced.measure(&pulses(&[5, 8, 5, 8, 10, 14]));
        assert_eq!(
            (
                replaced.base,
                replaced.trial,
                replaced.matched,
                replaced.lost
            ),
            (1, 1, 1, 1)
        );

        // Reproduce the existing RoomPipeline boundary (ambient_floor/short.rs).
        for limit in [8, 13] {
            for n in [15, 16] {
                let x = pulses(&[10, 8, n, 14]);
                let run = replay(&x, limit);
                assert_eq!(run.sent.len(), 1 + usize::from(n == 16));
                assert_eq!(am1::observe(&run.routes).0.cooldown_voice, 6);
                if n == 16 {
                    assert_eq!(
                        run.sent[1],
                        Clip {
                            start: 24,
                            first: 30,
                            end: 40,
                            decision: 48,
                            votes: 10
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn prefix_preserves_samples_but_cannot_supply_the_missing_votes() {
        let mut p = Panel::default();
        p.measure(&pulses(&[5, 8, 5, 8, 9, 8, 9, 14]));
        // Six of the first nine votes in the second pair are prefix only.
        assert_eq!((p.pairs, p.matched, p.retained), (2, 1, 2));
        let x = pulses(&[5, 8, 5, 8, 10, 14]);
        let at = 6 + 5 + 8 + 5 + 8;
        // One millisecond of extra waiting at this boundary restores the
        // next opening via elapsed time, independent of the six-frame gate.
        for (extra, count) in [(419, 1), (420, 2)] {
            assert_eq!(replay_delayed(&x, 8, Some((at, extra))).sent.len(), 1);
            let trial = replay_delayed(&x, 13, Some((at, extra)));
            assert_eq!(trial.sent.len(), count);
        }
    }

    #[test]
    fn level_and_vad_rejections_can_hide_in_the_retained_interval() {
        // A fixed amplitude is only a stimulus. VAD scores are scripted.
        let mut floor = dsp::NoiseFloorTracker::default();
        let mut gate = |level: i16, vad: f32| {
            let rms = dsp::frame_rms(&[f32::from(level) / 32768.; dsp::FRAME_SAMPLES]);
            if vad < 0.2 {
                floor.observe(rms);
            }
            if !(0.5..=1.).contains(&vad) {
                Q
            } else if rms < floor.floor() * 1.8 {
                Weak
            } else {
                V
            }
        };
        for _ in 0..32 {
            assert_eq!(gate(0, 0.), Q);
        }
        let mut x = scene(&[]);
        x.extend((0..5).map(|_| gate(1024, 0.5)));
        x.extend((0..12).map(|i| {
            if i % 2 == 0 {
                gate(2048, 0.)
            } else {
                gate(1, 1.)
            }
        }));
        x.extend((0..5).map(|_| gate(1024, 0.5)));
        x.extend([Q; 14]);
        assert_eq!(floor.floor_and_source_scale().0, dsp::NOISE_FLOOR_MIN);
        let observed = am1::observe(&replay(&x, 8).routes).0;
        assert_eq!((observed.bridgeable_pairs, observed.level_rejected), (1, 2));
        let wide = replay(&x, 13);
        assert_eq!(
            (wide.sent[0].votes, wide.sent[0].end - wide.sent[0].first),
            (10, 22)
        );
        // Neither raw level nor a high VAD score on its own is a vote.
        for rejected in [Q, Weak] {
            // Remove only the middle vote, leaving both gap edges intact.
            x[6 + 5 + 12 + 2] = rejected;
            assert!(replay(&x, 13).sent.is_empty());
            assert_eq!(am1::observe(&replay(&x, 8).routes).0.bridgeable_pairs, 0);
        }
    }

    #[test]
    fn withdrawal_and_route_exclusion_never_join_bursts_or_flush_a_pending_clip() {
        for stop in [X, Off] {
            let x = scene(&[(V, 5), (Q, 8), (stop, 1), (V, 5), (Q, 14)]);
            assert_eq!(am1::observe(&replay(&x, 8).routes).0.bridgeable_pairs, 0);
            assert!(replay(&x, 13).sent.is_empty());
            let pending = scene(&[(V, 5), (Q, 8), (V, 5), (Q, 7), (stop, 1), (Q, 40)]);
            assert!(replay(&pending, 13).sent.is_empty());
        }
        let x = scene(&[
            (V, 5),
            (Q, 8),
            (V, 5),
            (Q, 14),
            (Off, 1),
            (Q, 40),
            (V, 9),
            (Q, 14),
        ]);
        let fresh = am1::observe(&replay(&x, 8).routes).0;
        assert_eq!((fresh.too_short, fresh.bridgeable_pairs), (1, 0));
    }

    #[test]
    fn losing_one_observation_hides_a_pair_without_changing_the_recordings() {
        let x = pulses(&[5, 8, 5, 14, 5, 8, 5, 48]);
        let baseline = replay(&x, 8);
        assert_eq!(am1::observe(&baseline.routes).0.bridgeable_pairs, 2);
        let missing = baseline.short[3].first + 2;
        let (a, _) = am1::observe_with_gap(&baseline.routes, Some(missing));
        assert_eq!((a.unknown, a.censored, a.bridgeable_pairs), (2, 1, 1));
        assert_eq!(replay(&x, 13).sent.len(), 2);
    }

    #[test]
    fn the_cap_includes_prefix_and_can_split_an_existing_body() {
        let x = pulses(&[5, 8, 150, 14]);
        assert_eq!(
            replay(&x, 8).sent,
            [Clip {
                start: 13,
                first: 19,
                end: 163,
                decision: 163,
                votes: 144
            }]
        );
        let trial = replay(&x, 13);
        assert_eq!(
            trial.sent,
            [
                Clip {
                    start: 0,
                    first: 6,
                    end: 150,
                    decision: 150,
                    votes: 136
                },
                Clip {
                    start: 144,
                    first: 150,
                    end: 169,
                    decision: 177,
                    votes: 19
                },
            ]
        );
        let mut panel = Panel::default();
        panel.measure(&x);
        assert_eq!(
            (panel.base, panel.trial, panel.changed, panel.additional),
            (1, 2, 1, 0)
        );
    }

    #[test]
    fn finite_matrices_report_opportunities_and_costs_separately() {
        let mut two = Panel::default();
        let mut three = Panel::default();
        let mut four = Panel::default();
        let mut normal = Panel::default();
        for a in 1..=9 {
            for b in 1..=9 {
                for gap in 7..=13 {
                    two.measure(&pulses(&[a, gap, b, 14]));
                }
                for c in 1..=9 {
                    for i in [8, 10, 12, 13] {
                        for j in [8, 10, 12, 13] {
                            three.measure(&pulses(&[a, i, b, j, c, 14]));
                        }
                    }
                    for d in 1..=9 {
                        four.measure(&pulses(&[a, 8, b, 8, c, 8, d, 14]));
                    }
                }
                for n in 10..=16 {
                    for gap in [8, 12] {
                        normal.measure(&pulses(&[a, 8, b, gap, n, 14]));
                    }
                }
            }
        }
        // Scenes, AM1 pairs, base and candidate sends, additional sends,
        // matches by votes and by retained samples, changed and lost base sends.
        two.check("two", [567, 225, 45, 270, 225, 225, 225, 0, 0]);
        three.check("three", [11664, 7155, 0, 8235, 8235, 7155, 7155, 0, 0]);
        four.check("four", [6561, 7500, 0, 6705, 6705, 4935, 5205, 0, 0]);
        normal.check("normal", [1134, 630, 1134, 1404, 630, 630, 630, 774, 360]);
    }

    #[cfg(am343)]
    mod reserve {
        include!("ambient_reserve_lab.rs");
    }
}
