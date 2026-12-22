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
        TooShort { near: true },
        TooShort { near: true }, // cannot close it twice
        Opened,
        TooShort { near: false },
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
    m.observe(Some(TooShort { near: true }));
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
        Some(TooShort { near: true }),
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
