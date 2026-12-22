//! Only synthetic frame classifications. A close for an opening missed
//! during warm-up or a gap is deliberately absent from terminal counts.
#![allow(clippy::unwrap_used)]

use super::super::{BLOCK, Meter, Position, PrimaryStep, WARM};
use super::AmbientStep::*;
use super::{AmbientStep, PrivateAmbientCoverage, Tracker};
use crate::paired::incomplete::AmbientStamp;

fn partition(a: &PrivateAmbientCoverage, measured: u64) {
    assert_eq!(
        a.unknown
            + a.excluded
            + a.cooldown
            + a.vad_rejected
            + a.level_rejected
            + a.opened
            + a.ongoing,
        measured
    );
    let closed = a.too_short + a.published + a.unsent;
    let ended = closed + a.interrupted + a.censored;
    assert!(a.unknown > a.censored);
    assert!(a.cooldown_voice <= a.cooldown);
    assert!(a.near_minimum <= a.too_short);
    assert!(a.bridgeable_pairs <= a.too_short / 2);
    assert!(closed <= a.ongoing);
    assert!((ended..=ended + 1).contains(&a.opened));
}

#[test]
fn only_a_witnessed_opening_contributes_one_terminal() {
    let mut m = Tracker::default();
    let trace = [
        Opened, // no measured predecessor
        Published,
        VadRejected,
        LevelRejected,
        Cooldown { voiced: true },
        Cooldown { voiced: false },
        Opened,
        Ongoing,
        TooShort { votes: 7 },
        TooShort { votes: 7 }, // cannot close it twice
        Opened,
        TooShort { votes: 6 },
        Opened,
        Published,
        Opened,
        Unsent,
        Unsent,
        Opened,
        Excluded,
        Excluded,
        Opened,
        Opened,
    ];
    for (i, outcome) in trace.into_iter().enumerate() {
        m.observe(Some(outcome));
        partition(&m.totals, i as u64 + 1);
    }
    assert_eq!(
        m.totals,
        PrivateAmbientCoverage {
            unknown: 1,
            excluded: 2,
            cooldown: 2,
            cooldown_voice: 1,
            vad_rejected: 1,
            level_rejected: 1,
            opened: 7,
            ongoing: 8,
            too_short: 2,
            near_minimum: 1,
            published: 1,
            unsent: 1,
            interrupted: 2,
            censored: 0,
            bridgeable_pairs: 0,
        }
    );
    assert!(m.open);
}

#[test]
fn lost_grant_or_step_censors_at_most_one_opening() {
    let mut m = Tracker::default();
    m.observe(None);
    m.observe(Some(Opened));
    m.gap();
    m.gap();
    assert_eq!(m.totals.censored, 0);
    m.observe(Some(Published));
    m.observe(Some(TooShort { votes: 7 }));
    m.observe(Some(Opened));
    m.observe(None);
    m.observe(None);
    m.observe(Some(Unsent));
    partition(&m.totals, 8);
    assert_eq!(
        m.totals,
        PrivateAmbientCoverage {
            unknown: 4,
            opened: 2,
            ongoing: 2,
            censored: 2,
            ..Default::default()
        }
    );
}

fn feed(m: &mut Meter, n: u64, generation: u64, pair: bool, step: AmbientStep) {
    let p = Position {
        number: n,
        span: 1,
        bound: AmbientStamp::now(),
    };
    let _ = m.measure_route(
        generation,
        p,
        pair.then_some((false, false)),
        (PrimaryStep::Idle, false, Some(step)),
        None,
    );
}

#[test]
fn the_block_hides_partial_work_and_can_close_a_prior_opening() {
    let mut m = Meter::default();
    let last = u64::from(WARM) + BLOCK;
    for n in 1..last {
        feed(&mut m, n, 4, true, VadRejected);
        assert!(m.closed.is_none());
    }
    feed(&mut m, last, 4, true, Opened);
    let first = m.closed.unwrap().ambient.unwrap();
    assert_eq!(first.unknown, 1);
    assert_eq!(first.vad_rejected, BLOCK - 2);
    assert_eq!(first.opened, 1);
    partition(&first, BLOCK);
    for d in 1..=BLOCK {
        assert_eq!(m.closed.unwrap().ambient, Some(first));
        feed(
            &mut m,
            last + d,
            4,
            true,
            if d == 1 { Published } else { Excluded },
        );
    }
    let second = m.closed.unwrap().ambient.unwrap();
    assert_eq!(second.published, 1);
    assert_eq!(second.excluded, BLOCK - 1);
    assert_eq!(second.ongoing, 1);
    partition(&second, BLOCK * 2);

    feed(&mut m, last + BLOCK + 1, 5, true, Published);
    assert!(m.closed.is_none());
    assert_eq!(m.ambient.totals, PrivateAmbientCoverage::default());
}

#[test]
fn missed_pair_or_missing_frame_requires_warmup_again() {
    let w = u64::from(WARM);
    for missing_pair in [false, true] {
        let mut m = Meter::default();
        for n in 1..=w + 2 {
            feed(&mut m, n, 1, true, Opened);
        }
        assert_eq!(m.ambient.totals.opened, 1);
        if missing_pair {
            feed(&mut m, w + 3, 1, false, Published);
        }
        for n in w + 4..=w * 2 + 3 {
            feed(&mut m, n, 1, true, Published);
        }
        assert_eq!(m.totals.measured_frames, 2);
        feed(&mut m, w * 2 + 4, 1, true, Published);
        let a = m.ambient.totals;
        partition(&a, 3);
        assert_eq!((a.censored, a.unknown, a.published), (1, 2, 0));
    }
}

#[test]
fn unobserved_endpoints_never_turn_into_failures_or_completed_publications() {
    // Every sequence of five dispositions, including missing observations.
    let choices = [
        None,
        Some(Opened),
        Some(Ongoing),
        Some(Unsent),
        Some(Published),
        Some(TooShort { votes: 7 }),
        Some(Excluded),
    ];
    for mut encoded in 0..choices.len().pow(5) {
        let mut m = Tracker::default();
        m.observe(None);
        for n in 2..=6 {
            let next = choices[encoded % choices.len()];
            encoded /= choices.len();
            m.observe(next);
            partition(&m.totals, n);
        }
    }
}

// One opening, the remaining accepted votes and eight closing negatives.
// The last negative is both an ongoing frame and the short terminal.
fn short(votes: usize) -> impl Iterator<Item = AmbientStep> {
    std::iter::once(Opened)
        .chain(std::iter::repeat_n(Ongoing, votes - 1 + 7))
        .chain([TooShort { votes }])
}

#[test]
fn two_short_closures_require_ten_votes_and_eight_to_twelve_negatives() {
    for left in 1..=9 {
        for right in 1..=9 {
            for quiet in 8..=13 {
                for idle in [
                    [VadRejected; 2],
                    [LevelRejected; 2],
                    [VadRejected, LevelRejected],
                ] {
                    let mut m = Tracker::default();
                    m.observe(None);
                    let gap = idle.into_iter().cycle().take(quiet - 8);
                    for step in short(left).chain(gap).chain(short(right)) {
                        m.observe(Some(step));
                    }
                    let a = m.totals;
                    partition(&a, (1 + left + quiet + right + 8) as u64);
                    assert_eq!((a.opened, a.too_short), (2, 2));
                    assert_eq!(a.near_minimum, u64::from(left >= 7) + u64::from(right >= 7));
                    assert_eq!(a.ongoing, (left + right + 14) as u64);
                    assert_eq!(
                        a.bridgeable_pairs,
                        u64::from(left + right >= 10 && quiet <= 12),
                        "{left} votes, {quiet} negatives, {right} votes"
                    );
                }
            }
        }
    }
}

#[test]
fn greedy_pairs_spend_both_closures_but_a_miss_keeps_the_later_one() {
    for (votes, expected) in [
        ([5, 5, 5, 5], [0, 1, 1, 2]),
        ([2, 7, 3, 7], [0, 0, 1, 1]),
        ([9, 1, 1, 9], [0, 1, 1, 2]),
    ] {
        let mut m = Tracker::default();
        m.observe(None);
        for (n, pairs) in votes.into_iter().zip(expected) {
            for step in short(n).chain([LevelRejected; 4]) {
                m.observe(Some(step));
            }
            assert_eq!(m.totals.bridgeable_pairs, pairs);
        }
    }
}

#[test]
fn no_pair_skips_an_exclusion_or_an_unwitnessed_or_interrupted_segment() {
    for barrier in [
        &[Excluded][..],
        &[Cooldown { voiced: true }],
        &[Cooldown { voiced: false }],
        &[Ongoing],
        &[TooShort { votes: 8 }],
        &[Opened, Excluded],
        &[Opened, VadRejected],
        &[Opened, LevelRejected],
        &[Opened, Published],
        &[Opened, Unsent],
        &[Opened], // A replacement opening also invalidates the first candidate.
    ] {
        let mut m = Tracker::default();
        m.observe(None);
        for step in short(9).chain(barrier.iter().copied()).chain(short(5)) {
            m.observe(Some(step));
        }
        assert_eq!((m.totals.too_short, m.totals.bridgeable_pairs), (2, 0));
        // The most recent intact closure may start a new pair.
        for step in short(5) {
            m.observe(Some(step));
        }
        assert_eq!(m.totals.bridgeable_pairs, 1);
    }
}

#[test]
fn a_gap_clears_the_anchor_before_or_during_the_second_short() {
    for in_segment in [false, true] {
        for lost_step in [false, true] {
            let mut m = Tracker::default();
            m.observe(None);
            for step in short(9) {
                m.observe(Some(step));
            }
            if in_segment {
                m.observe(Some(Opened));
            }
            assert!(m.short.is_some());
            if lost_step {
                m.observe(None);
            } else {
                m.gap();
                assert!(m.short.is_none());
                m.observe(Some(VadRejected));
            }
            assert!(m.short.is_none());
            if in_segment {
                m.observe(Some(TooShort { votes: 5 }));
            }
            for step in short(5) {
                m.observe(Some(step));
            }
            assert_eq!(m.totals.censored, u64::from(in_segment));
            assert_eq!((m.totals.too_short, m.totals.bridgeable_pairs), (2, 0));
        }
    }
}

#[test]
fn a_closed_block_preserves_a_candidate_but_a_new_generation_erases_it() {
    let end = u64::from(WARM) + BLOCK;
    for replaced in [false, true] {
        let mut m = Meter::default();
        let mut n = 0;
        // The first closure is exactly the last measured step of block one.
        for step in std::iter::repeat_n(VadRejected, end as usize - 13).chain(short(5)) {
            n += 1;
            feed(&mut m, n, 4, true, step);
        }
        let first = m.closed.unwrap();
        let a = first.ambient.unwrap();
        assert_eq!((a.too_short, a.bridgeable_pairs), (1, 0));
        assert!(m.ambient.short.is_some());
        let generation = if replaced { 5 } else { 4 };
        if replaced {
            for _ in 0..=WARM {
                n += 1;
                feed(&mut m, n, generation, true, VadRejected);
            }
            assert!(m.closed.is_none());
            assert!(m.ambient.short.is_none());
        }
        let target = if replaced { end * 2 } else { end + BLOCK };
        let mut tail = short(5).chain(std::iter::repeat(VadRejected));
        while n < target {
            assert_eq!(m.closed, (!replaced).then_some(first));
            n += 1;
            feed(&mut m, n, generation, true, tail.next().unwrap());
        }
        let block = m.closed.unwrap();
        let a = block.ambient.unwrap();
        assert_eq!(
            block.measured_frames,
            if replaced { BLOCK } else { 2 * BLOCK }
        );
        assert_eq!(a.too_short, if replaced { 1 } else { 2 });
        assert_eq!(a.bridgeable_pairs, u64::from(!replaced));
        partition(&a, block.measured_frames);
    }
}
