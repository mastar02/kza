// AM343-T. Add --cfg am343 only to the second (rustc --test) AM341 command.
// As for AM341, use edition 2024 with let-chains (Rust >=1.88). For strict
// cfg checking, declare --check-cfg 'cfg(am343)' --check-cfg 'cfg(test)'.
// A passive opportunity is a count, never a new publication. No samples, clock
// reads, model, action, or connection to the recorder. All offsets are in
// synthetic frames and only the offline assertions retain per-scene evidence.
use super::*;

const MS: usize = 80;
const PREFIX: usize = 6;
const TAIL: usize = 8;
// AM348. CAP bounds the *window* through 13 negatives. The observer reads
// the 13th on the next frame. That 14th frame must also be idle, but it is
// only a veto: it is never part of the window or its retained span.
const WAIT: usize = 13 - TAIL;
const WARM: usize = 32;
const CAP: usize = 150;
// The second short has at most nine votes separated by seven negatives:
// 1 + 8 * 8 + 8 = 73 frames. Allow four intervening idle frames and five
// post-close rejections. The timer starts at the first *observation*, one
// frame after the actual closure. At 80 ms cadence the two maxima are
// 6560 ms from that observation and 6640 ms from the closure. Simulated only.
const TTL_MS: usize = (4 + 73 + WAIT) * MS;

#[derive(Clone, Copy)]
struct Short {
    first: usize,
    closed: usize,
    observed_ms: usize,
}

// AM1 spends a greedy pair even if its observer expired. Keep only AM1's
// two counters when the reservation expires, never its timing or geometry.
struct Anchor {
    votes: u8,
    idle: u8,
    live: Option<Short>,
}

#[derive(Default)]
struct Reserve {
    since: usize, // first available frame with continuous observed history
    opened: Option<usize>,
    anchor: Option<Anchor>,
    settling: Option<(Short, usize)>,
}

#[derive(Debug, PartialEq, Eq)]
struct Opportunity {
    start: usize,
    end: usize,
    first_close: usize,
    second_close: usize,
    held_ms: usize,
}

#[derive(Default, Debug)]
struct Audit {
    pairs: Vec<usize>,
    ready: Vec<Opportunity>,
    third: usize,
    on_confirmation: usize, // subset of third, never added to ready
    expired: usize,
    capped: usize,
    prefix: usize,
    interrupted: usize,
    censored: usize,
    base: usize,
    gap_frames: Vec<usize>,
    collisions: usize,
    reused: usize,
}

fn idle(step: AmbientStep) -> bool {
    matches!(step, VadRejected | LevelRejected)
}

impl Reserve {
    // At frame i only the previous decision is witnessed. The current
    // route may veto a release after routing, never establish a pair.
    fn witness(&mut self, i: usize, previous: AmbientStep, now: usize, audit: &mut Audit) {
        // If the second body runs long, expire the reservation even before
        // its terminal. Only the count and idle spacing needed to reproduce
        // AM1's greedy matching survive until that decision.
        if let Some(a) = &mut self.anchor
            && a.live.is_some_and(|s| now - s.observed_ms > TTL_MS)
        {
            a.live = None;
        }
        match previous {
            Opened => self.opened = Some(i - 1),
            Ongoing => (),
            TooShort { votes } => {
                let Some(first) = self.opened.take() else {
                    return; // opening outside the observed horizon
                };
                assert!((1..10).contains(&votes));
                if let Some(anchor) = self
                    .anchor
                    .take()
                    .filter(|a| usize::from(a.votes) + votes >= 10)
                {
                    audit.pairs.push(i);
                    let Some(a) = anchor.live else {
                        audit.expired += 1;
                        return;
                    };
                    if a.first < self.since + PREFIX {
                        audit.prefix += 1;
                    } else if i + WAIT - (a.first - PREFIX) > CAP {
                        audit.capped += 1;
                    } else {
                        self.settling = Some((a, i));
                    }
                } else {
                    self.anchor = Some(Anchor {
                        votes: votes as u8,
                        idle: 0,
                        live: Some(Short {
                            first,
                            closed: i,
                            observed_ms: now,
                        }),
                    });
                }
            }
            VadRejected | LevelRejected => {
                if let Some(a) = &mut self.anchor {
                    a.idle += 1;
                    if a.idle > 4 {
                        self.anchor = None;
                    }
                }
            }
            Excluded | Cooldown { .. } | Published | Unsent => {
                *self = Self {
                    since: i,
                    ..Self::default()
                };
            }
        }
    }

    fn settle(&mut self, i: usize, current: AmbientStep, now: usize, audit: &mut Audit) {
        let Some((a, close)) = self.settling else {
            return;
        };
        let held_ms = now - a.observed_ms;
        // Demand loss and missing observations are handled before either
        // phase. For witnessed frames expiry wins over a simultaneous veto,
        // whether the second terminal or the confirmation is being observed.
        if held_ms > TTL_MS {
            audit.expired += 1;
        } else if !idle(current) {
            if matches!(current, Opened) {
                audit.third += 1;
                audit.on_confirmation += usize::from(i == close + WAIT);
            } else {
                audit.interrupted += 1;
            }
        } else if i < close + WAIT {
            return;
        } else {
            // The five additional negatives have been observed. Trim all
            // 13 negatives. The confirmation frame itself is outside the span.
            audit.ready.push(Opportunity {
                start: a.first - PREFIX,
                end: close - TAIL,
                first_close: a.closed,
                second_close: close,
                held_ms,
            });
        }
        self.settling = None;
    }
}

// The only observer input is a read-only stream of route codes. As in AM341,
// a missing observation interrupts continuity, a grant withdrawal also purges
// the counters. Both require a new 32-frame warm-up. No inferred EOF silence.
fn observe(
    routes: &[Option<AmbientStep>],
    missing: Option<usize>,
    delay: Option<(usize, usize)>,
) -> Audit {
    inspect_resets(routes, missing, delay, |_, _, _| {})
}

// Offline assertion hook runs before purge. No pre-revocation records enter
// the next generation, even as diagnostic aggregates.
fn inspect_resets(
    routes: &[Option<AmbientStep>],
    missing: Option<usize>,
    delay: Option<(usize, usize)>,
    mut before_purge: impl FnMut(usize, &Reserve, &Audit),
) -> Audit {
    let mut reserve = Reserve::default();
    let mut audit = Audit::default();
    let mut now = 0;
    for (i, &step) in routes.iter().enumerate() {
        now += MS;
        if let Some((at, ms)) = delay
            && at == i
        {
            now += ms;
        }
        if step.is_none() || missing == Some(i) {
            if step.is_none() {
                before_purge(i, &reserve, &audit);
                audit = Audit::default();
            } else if reserve.settling.is_some() {
                audit.interrupted += 1;
            }
            reserve = Reserve {
                since: i + WARM + 1,
                ..Reserve::default()
            };
            continue;
        }
        if i > reserve.since {
            reserve.witness(i, routes[i - 1].unwrap(), now, &mut audit);
            reserve.settle(i, step.unwrap(), now, &mut audit);
        }
    }
    audit.censored = usize::from(reserve.settling.is_some());
    let (counts, pairs) = am1::observe_with_gap(routes, missing);
    assert_eq!(counts.bridgeable_pairs as usize, pairs.len());
    assert_eq!(audit.pairs, pairs);
    assert_eq!(
        audit.pairs.len(),
        audit.ready.len()
            + audit.third
            + audit.expired
            + audit.capped
            + audit.prefix
            + audit.interrupted
            + audit.censored
    );
    audit.reused = audit
        .ready
        .windows(2)
        .filter(|p| p[0].end > p[1].start || p[0].second_close >= p[1].first_close)
        .count();
    assert_eq!(audit.reused, 0);
    audit
}

// Independent offline oracle for the nominal-cadence matrices. Find the
// first run of eight consecutive negatives by scanning windows, count votes
// inside its body and skip six cooldown frames only after a silent send.
// No AM1 states, replay outputs or reserve decisions enter this calculation.
fn baseline(input: &[Gate]) -> Vec<Clip> {
    let revoked = |g: &Gate| matches!(g, X | Off);
    let mut sent = Vec::new();
    let mut cursor = 0;
    while let Some(first) = (cursor..input.len()).find(|&i| input[i] == V) {
        // Cooldown and a previous cap preserve the prefix. Only X/Off
        // breaks history in this model. An interrupted opening is discarded.
        let left = first.saturating_sub(PREFIX);
        let start = input[left..first]
            .iter()
            .rposition(revoked)
            .map_or(left, |n| left + n + 1);
        let cap = start + CAP;
        let bound = cap.min(input.len());
        let stop = input[first..bound]
            .iter()
            .position(revoked)
            .map_or(bound, |n| first + n);
        let silent = input[first..stop]
            .windows(TAIL)
            .position(|w| !w.contains(&V));
        if silent.is_none() && stop < cap {
            cursor = stop + 1;
            continue;
        }
        let decision = silent.map_or(cap, |n| first + n + TAIL);
        let body = &input[first..decision];
        let votes = body.iter().filter(|&&g| g == V).count();
        cursor = decision;
        if votes >= 10 {
            let end = first + body.iter().rposition(|&g| g == V).unwrap() + 1;
            sent.push(Clip {
                start,
                first,
                end,
                decision,
                votes,
            });
            if silent.is_some() {
                cursor += 6;
            }
        }
    }
    sent
}

fn passive(input: &[Gate]) -> Audit {
    let run = replay(input, TAIL);
    let mut audit = observe(&run.routes, None, None);
    audit.base = run.sent.len();
    assert_eq!(baseline(input), run.sent);
    for c in &audit.ready {
        let pair = run
            .short
            .windows(2)
            .find(|p| (p[0].decision, p[1].decision) == (c.first_close, c.second_close))
            .unwrap();
        assert_eq!((c.start, c.end), (pair[0].start, pair[1].end));
        assert!(pair[0].votes + pair[1].votes >= 10);
        let gap = pair[1].start - pair[0].end;
        assert!((2..=6).contains(&gap));
        audit.gap_frames.push(gap);
        audit.collisions += run
            .sent
            .iter()
            .filter(|p| c.end > p.start && p.end > c.start)
            .count();
    }
    assert_eq!(audit.collisions, 0);
    audit
}

#[derive(Default, Debug)]
struct Totals {
    scenes: usize,
    base: usize,
    pairs: usize,
    ready: usize,
    third: usize,
    on_confirmation: usize, // subset of third, never added to ready
    collisions: usize,
    reused: usize,
    // Retained span including prefix and gap, and time since observing
    // the first short. No frame buffer is allocated.
    span: Option<(usize, usize)>,
    held_ms: Option<(usize, usize)>,
    // Hypothetical only: bytes missing if only the two individually
    // trimmed clips survived, and bytes of the entire joint f32 span.
    gap_bytes: Option<(usize, usize)>,
    span_bytes: Option<(usize, usize)>,
}

impl Totals {
    fn add(&mut self, lengths: &[usize]) {
        let x = pulses(lengths);
        let a = passive(&x);
        self.scenes += 1;
        self.base += a.base;
        self.collisions += a.collisions;
        self.reused += a.reused;
        self.pairs += a.pairs.len();
        self.ready += a.ready.len();
        self.third += a.third;
        self.on_confirmation += a.on_confirmation;
        assert_eq!(a.ready.len() + a.third, a.pairs.len());
        const F32_BYTES: usize = dsp::FRAME_SAMPLES * size_of::<f32>();
        assert_eq!(a.ready.len(), a.gap_frames.len());
        for (r, gap) in a.ready.into_iter().zip(a.gap_frames) {
            for (range, v) in [
                (&mut self.span, r.end - r.start),
                (&mut self.held_ms, r.held_ms),
                (&mut self.span_bytes, (r.end - r.start) * F32_BYTES),
                (&mut self.gap_bytes, gap * F32_BYTES),
            ] {
                let (min, max) = range.get_or_insert((v, v));
                *min = (*min).min(v);
                *max = (*max).max(v);
            }
        }
    }

    fn check(&self, name: &str, expected: [usize; 5]) {
        println!("{name}={self:?}");
        assert_eq!(
            [self.scenes, self.base, self.pairs, self.ready, self.third],
            expected
        );
    }
}

#[test]
fn compare_the_four_am341_matrices_without_sending_the_reserve() {
    let [mut two, mut three, mut four, mut normal] = std::array::from_fn(|_| Totals::default());
    for a in 1..=9 {
        for b in 1..=9 {
            for gap in 7..=13 {
                two.add(&[a, gap, b, 14]);
            }
            for c in 1..=9 {
                for i in [8, 10, 12, 13] {
                    for j in [8, 10, 12, 13] {
                        three.add(&[a, i, b, j, c, 14]);
                    }
                }
                for d in 1..=9 {
                    four.add(&[a, 8, b, 8, c, 8, d, 14]);
                }
            }
            for n in 10..=16 {
                for gap in [8, 12] {
                    normal.add(&[a, 8, b, gap, n, 14]);
                }
            }
        }
    }
    println!(
        "reserve_bytes={} pcm_bytes=0 ttl_ms={TTL_MS} after_second_close_ms={}",
        size_of::<Reserve>(),
        (WAIT + 1) * MS
    );
    two.check("two", [567, 45, 225, 225, 0]);
    three.check("three", [11664, 0, 7155, 2295, 4860]);
    four.check("four", [6561, 0, 7500, 2775, 4725]);
    normal.check("normal", [1134, 1134, 630, 0, 630]);
    // Direct contrast, without accepting the 13-only cases or combining
    // them with opportunities. Only matrix three has a third opening after 13.
    assert_eq!(
        [
            two.on_confirmation,
            three.on_confirmation,
            four.on_confirmation,
            normal.on_confirmation
        ],
        [0, 1215, 0, 0]
    );
    for p in [two, three] {
        assert_eq!(p.gap_bytes, Some((10240, 30720)));
        assert_eq!(p.span_bytes, Some((122880, 184320)));
        assert_eq!((p.span, p.held_ms), (Some((24, 36)), Some((1120, 2080))));
    }
    assert_eq!(
        (four.span, four.held_ms),
        (Some((24, 32)), Some((1120, 1760)))
    );
    assert_eq!(four.gap_bytes, Some((10240, 10240)));
    assert_eq!(four.span_bytes, Some((122880, 163840)));
    assert_eq!((normal.span, normal.held_ms), (None, None));
}

#[test]
fn independent_baseline_detects_a_changed_or_lost_publication() {
    for x in [
        pulses(&[5, 8, 10, 14]),
        pulses(&[5, 8, 5, 8, 10, 14]),
        pulses(&[5, 8, 150, 14]),
    ] {
        let expected = baseline(&x);
        assert_eq!(expected, replay(&x, 8).sent);
        assert_ne!(expected, replay(&x, 13).sent);
        assert!(passive(&x).ready.is_empty());
    }
}

#[test]
fn confirmation_consumes_no_future_and_cannot_be_flushed() {
    let x = pulses(&[5, 12, 5, 14]);
    let close = x.len() - 6;
    for n in 0..6 {
        let a = passive(&x[..close + n]);
        assert!(a.ready.is_empty());
        assert_eq!(a.censored, usize::from(n != 0));
    }
    let a = passive(&x);
    assert_eq!(
        a.ready,
        [Opportunity {
            start: 0,
            end: 28,
            first_close: 19,
            second_close: 36,
            held_ms: 1760
        }]
    );
    // Current route vetoes a release even on the confirming frame.
    for gap in 8..=14 {
        let a = passive(&pulses(&[5, 12, 5, gap, 10, 14]));
        assert_eq!(a.base, 1);
        assert_eq!(a.third, usize::from(gap < 14));
        assert_eq!(a.ready.len(), usize::from(gap == 14));
    }
    // A canceled pair is spent. A fresh disjoint pair is still allowed.
    let four = passive(&pulses(&[5, 8, 5, 8, 5, 8, 5, 14]));
    assert_eq!((four.third, four.ready.len()), (1, 1));
    assert_eq!(four.ready[0].first_close, 45);
    let two = passive(&pulses(&[5, 8, 5, 14, 5, 8, 5, 14]));
    assert_eq!(two.ready.len(), 2);
}

#[test]
fn prefix_cannot_borrow_a_single_cooldown_frame_or_a_missing_frame() {
    let x = pulses(&[5, 8, 5, 14]);
    for n in 0..=6 {
        let p = passive(&x[n..]);
        assert_eq!(p.pairs.len(), 1);
        assert_eq!(p.prefix, usize::from(n != 0));
        assert_eq!(p.ready.len(), usize::from(n == 0));
    }
    for n in 0..=6 {
        let p = passive(&pulses(&[10, 8 + 6 + n, 5, 8, 5, 14]));
        assert_eq!((p.base, p.pairs.len()), (1, 1));
        assert_eq!(p.prefix, usize::from(n < 6));
        assert_eq!(p.ready.len(), usize::from(n == 6));
    }
    // A capped ambient delivery has no cooldown, but it owns its
    // full prefix. The next short must not borrow even its last frame.
    for n in [5, 6] {
        let p = passive(&pulses(&[144, n, 5, 8, 5, 14]));
        assert_eq!(
            (p.base, p.prefix, p.ready.len()),
            (1, usize::from(n == 5), usize::from(n == 6))
        );
    }
    // Six suppressed votes are still just prefix at the next opening.
    let p = passive(&pulses(&[10, 8, 11, 8, 5, 14]));
    assert_eq!((p.base, p.prefix, p.ready.len()), (1, 1, 0));
}

#[test]
fn demand_exclusion_and_missing_observations_invalidate_every_boundary() {
    let x = pulses(&[5, 8, 5, 14]);
    let routes = replay(&x, 8).routes;
    for i in 0..x.len() {
        assert!(observe(&routes, Some(i), None).ready.is_empty());
        for stop in [X, Off] {
            let mut altered = x.clone();
            altered[i] = stop;
            assert!(
                observe(&replay(&altered, 8).routes, None, None)
                    .ready
                    .is_empty()
            );
        }
    }
    // A complete pair before revocation cannot carry over. After warming
    // up, the next opportunity still needs all six new prefix observations.
    for n in [5, 6] {
        let mut y = x.clone();
        y.push(Off);
        y.extend(std::iter::repeat_n(Q, 32 + n));
        y.extend_from_slice(&x[6..]);
        let a = observe(&replay(&y, 8).routes, None, None);
        assert_eq!((a.pairs.len(), a.ready.len()), (1, usize::from(n == 6)));
    }
}

#[test]
fn weak_and_vad_rejections_extend_the_gap_but_never_vote() {
    for reject in [Weak, Q] {
        for gap in 7..=13 {
            let x = scene(&[(V, 5), (reject, gap), (V, 5), (reject, 14)]);
            let a = passive(&x);
            assert_eq!(a.base, usize::from(gap == 7));
            assert_eq!(a.ready.len(), usize::from((8..=12).contains(&gap)));
            let mut y = x;
            y[8] = reject; // four admitted votes instead of five
            assert!(passive(&y).ready.is_empty());
        }
    }
}

#[test]
fn max_length_includes_prefix_and_wait_and_expiry_is_independent() {
    // Two bodies with nine votes each. The latter spans 65 frames, the
    // maximum for a short. The former spans 54 (+0 or 1) frames.
    for extra in [0, 1] {
        let mut x = pulses(&[2, 3 + extra]);
        for n in [7, 9] {
            x.push(V);
            for _ in 1..n {
                x.extend([Q; 7]);
                x.push(V);
            }
            x.extend(std::iter::repeat_n(Q, if n == 7 { 12 } else { 14 }));
        }
        assert_eq!(x.len(), CAP + 1 + extra);
        let a = passive(&x);
        assert_eq!((a.capped, a.ready.len()), (extra, 1 - extra));
        if extra == 0 {
            let r = &a.ready[0];
            assert_eq!((r.start, r.end, r.held_ms), (0, 137, TTL_MS));
            assert_eq!(x.len() - 1, r.second_close + WAIT);
            assert_eq!((x.len() - r.first_close) * MS, 6640);
            let bytes = dsp::FRAME_SAMPLES * size_of::<f32>();
            assert_eq!(((r.end - r.start) * bytes, CAP * bytes), (701_440, 768_000));
            // Same frames, 1 ms beyond the hold budget. Even before
            // settling, a late observation invalidates the first anchor.
            let routes = replay(&x, 8).routes;
            for (i, delta) in [(x.len() - 1, 1), (r.second_close - 1, 481)] {
                let mistimed = observe(&routes, None, Some((i, delta)));
                assert_eq!((mistimed.expired, mistimed.ready.len()), (1, 0));
            }
        }
    }
}

mod boundaries {
    include!("ambient_reserve_boundaries.rs");
}
