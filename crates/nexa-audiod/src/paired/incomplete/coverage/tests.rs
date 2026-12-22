//! Generated frame classes only. Compare the grouping with a separate
//! interval oracle. Neither the room service nor a model is involved.
#![allow(clippy::unwrap_used)]
use super::*;

mod access;
mod soft_pairs;

fn point(number: u64) -> Position {
    let bound = AmbientStamp::now();
    Position {
        span: 1,
        number,
        bound,
    }
}

fn feed(m: &mut Meter, n: u64, bits: u8) {
    m.advance(5, point(n), Some((bits & 1 != 0, bits & 2 != 0)));
}

#[test]
fn floor_requires_complete_fresh_pairs_and_a_new_run_after_any_hole() {
    use Floor::{QuietPeer, StrongPeer};
    let mut m = Meter::default();
    let w = u64::from(WARM);
    let read = |m: &mut Meter, generation, index, level: Option<Floor>| {
        m.measure(
            generation,
            point(index),
            Some((false, false)),
            PrimaryStep::Idle,
            true,
            level.map(|x| (x, None)),
        );
    };
    for i in 1..=w + 74 {
        read(&mut m, 5, i, Some(QuietPeer));
    }
    assert_eq!(m.floor.totals.paired_frames, 74);
    assert_eq!(m.floor.totals.sustained, 0);
    // Lost observation. Neither side of the gap can mature the other side.
    let after = w + 76;
    for i in after..after + w + 74 {
        read(&mut m, 5, i, Some(StrongPeer));
    }
    assert_eq!(m.floor.totals.paired_frames, 148);
    assert_eq!(m.floor.totals.sustained, 0);
    let lost = after + w + 74;
    // Only the stereo comparison is missing; the wake pair still counts.
    read(&mut m, 5, lost, None);
    for i in 1..=BLOCK - 149 {
        assert!(m.closed.is_none());
        read(&mut m, 5, lost + i, Some(StrongPeer));
    }
    let block = m.closed.unwrap();
    assert_eq!(block.measured_frames, BLOCK);
    let counts = block.channel_floor.unwrap();
    assert_eq!(counts.paired_frames, BLOCK - 1);
    assert_eq!(counts.low_frames, BLOCK - 1);
    assert_eq!(counts.runs, 1);
    assert_eq!(counts.sustained, BLOCK - 149 - 74);
    assert_eq!(counts.peer_raised, counts.sustained);
    assert_eq!(counts.peer_strong, counts.sustained);
    assert_eq!(counts.peer_quiet, 0);
    // Same source position does not carry a single frame across grants.
    for i in 1..=w + 74 {
        read(&mut m, 6, lost + BLOCK - 149 + i, Some(QuietPeer));
    }
    assert_eq!(m.floor.totals.paired_frames, 74);
    assert_eq!(m.floor.totals.sustained, 0);
    assert!(m.closed.is_none());
}

#[test]
fn partial_blocks_are_hidden_and_groups_may_straddle_the_boundary() {
    let mut m = Meter::default();
    let w = u64::from(WARM);
    for i in 1..=w {
        assert!(!m.ready(5, point(i)));
        feed(&mut m, i, 3);
    }
    assert!(m.ready(5, point(w + 1)));
    for i in 1..BLOCK {
        let bits = match i {
            1 | 748 => 3,
            20 | 32 | 58 => 1,
            45 => 2,
            _ => 0,
        };
        feed(&mut m, w + i, bits);
        assert_eq!(m.closed, None);
    }
    feed(&mut m, w + BLOCK, 0);
    let one = m.closed.unwrap();
    assert_eq!(
        one,
        PrivateWakeCoverage {
            measured_frames: BLOCK,
            primary_frames: 5,
            probe_frames: 3,
            both_frames: 2,
            primary_alone: 2,
            probe_alone: 1,
            together: 0,
            censored_primary: 0,
            censored_probe: 0,
            censored_both: 1,
            starts: Some(Default::default()),
            channel_floor: Some(Default::default()),
            ambient: Some(nexa_proto::v1::PrivateAmbientCoverage {
                unknown: BLOCK,
                ..Default::default()
            }),
        }
    );
    for i in BLOCK + 1..2 * BLOCK {
        feed(&mut m, w + i, if i == 751 { 2 } else { 0 });
        assert_eq!(m.closed, Some(one));
    }
    feed(&mut m, w + 2 * BLOCK, 0);
    assert_eq!(m.closed.unwrap().together, 1);
    assert_eq!(m.closed.unwrap().probe_frames, 4);
}

#[test]
fn groups_require_twelve_clear_frames_on_each_side_in_both_orders() {
    for first in 0..=14 {
        for gap in 0..=14 {
            for end in [11, 12, 13] {
                for (a, b) in [(1, 2), (2, 1), (3, 1), (2, 2)] {
                    let mut m = Meter::default();
                    let i = u64::from(WARM) + first + 1;
                    let j = i + gap + 1;
                    for t in 1..=j + end {
                        feed(
                            &mut m,
                            t,
                            if t == i {
                                a
                            } else if t == j {
                                b
                            } else {
                                0
                            },
                        );
                    }
                    // Independent oracle on the start, internal interval
                    // and right bound, with no endpoint state to replay.
                    let expected = if gap >= 12 {
                        [
                            if first >= 12 { a } else { 0 },
                            if end >= 12 { b } else { 0 },
                        ]
                    } else {
                        [if first >= 12 && end >= 12 { a | b } else { 0 }, 0]
                    };
                    let t = m.totals;
                    let count = |bit| expected.iter().filter(|&&x| x == bit).count() as u64;
                    assert_eq!(
                        (t.primary_alone, t.probe_alone, t.together),
                        (count(1), count(2), count(3)),
                        "{first} {gap} {end} {a}/{b}"
                    );
                    // Cut the capture at the indicated right boundary.
                    // The complete and censored sets must partition all
                    // groups, even when both edges truncate the same one.
                    m.advance(5, point(j + end + 2), Some((false, false)));
                    let t = m.totals;
                    let all = if gap >= 12 { [a, b] } else { [a | b, 0] };
                    let missing =
                        |bit| all.iter().filter(|&&x| x == bit).count() as u64 - count(bit);
                    assert_eq!(
                        (t.censored_primary, t.censored_probe, t.censored_both),
                        (missing(1), missing(2), missing(3)),
                        "edges {first} {gap} {end} {a}/{b}"
                    );
                }
            }
        }
    }
}

#[test]
fn discontinuity_censors_pending_groups_and_requires_all_new_context() {
    for case in 0..5 {
        let mut m = Meter::default();
        for j in 1..=800 {
            feed(&mut m, j, u8::from(j == 800));
        }
        assert!(m.closed.is_some());
        let mut p = point(801);
        match case {
            0 => p.span = 2,
            1 => p.number = 802,
            2 => p.bound.unix_ms += 10,
            3 => p.bound.at += Duration::from_secs(3),
            _ => m.advance(5, p, None),
        }
        assert!(!m.ready(5, p));
        if case != 4 {
            m.advance(5, p, Some((true, true)))
        }
        for _ in 1..32 {
            p.number += 1;
            m.advance(5, p, Some((false, true)));
        }
        assert_eq!(m.group, 0);
        assert_eq!(m.totals.measured_frames, 768);
        assert_eq!(m.totals.primary_alone, 0);
        assert_eq!(m.totals.censored_primary, 1);
    }
}

#[test]
fn horizon_and_listener_generation_expire_even_with_a_ready_report() {
    for scenario in 0..3 {
        let mut m = Meter::default();
        for i in 1..=800 {
            feed(&mut m, i, 3);
        }
        let mut next = point(801);
        let generation = if scenario == 0 { 6 } else { 5 };
        if scenario == 1 {
            next.bound.at += HORIZON
        }
        if scenario == 2 {
            next.bound.unix_ms += HORIZON.as_millis() as u64
        }
        assert!(!m.current(generation, next.bound));
        assert!(!m.ready(generation, next));
        m.advance(generation, next, Some((true, true)));
        assert_eq!(m.closed, None);
        assert_eq!(m.totals, PrivateWakeCoverage::default());
        assert_eq!(m.warm, 1);
    }
}

#[test]
fn overflow_never_wraps_or_releases_a_partial_block() {
    let mut m = Meter::default();
    for i in 1..=800 {
        feed(&mut m, i, 0);
    }
    let old = m.closed;
    m.totals = PrivateWakeCoverage {
        measured_frames: u64::MAX,
        primary_frames: u64::MAX,
        probe_frames: u64::MAX,
        both_frames: u64::MAX,
        together: u64::MAX,
        ..Default::default()
    };
    let expected = m.totals;
    feed(&mut m, 801, 3);
    for i in 802..=813 {
        feed(&mut m, i, 0);
    }
    assert_eq!(m.totals, expected);
    assert_eq!(m.closed, old);
}

#[test]
fn an_observed_start_may_close_later_but_never_across_missing_frames() {
    use crate::endpoint::EndpointDecision;
    use nexa_proto::v1::PrivateWakeStarts;

    for mode in 0..4u8 {
        let mut m = Meter::default();
        let first = u64::from(WARM) + BLOCK;
        for i in 1..first {
            m.observe(5, point(i), Some((false, false)), PrimaryStep::Idle, true);
        }
        m.observe(
            5,
            point(first),
            Some((true, false)),
            PrimaryStep::Started,
            true,
        );
        let one = m.closed.unwrap();
        let mut expected = PrivateWakeStarts {
            observed: 1,
            quiet_observed: 1,
            ..Default::default()
        };
        assert_eq!(one.starts, Some(expected));
        let mut next = first + 1;
        if mode == 1 {
            next += 1;
        } else if mode == 2 {
            m.observe(5, point(next), None, PrimaryStep::Idle, false);
            next += 1;
        }
        let generation = if mode == 3 { 6 } else { 5 };
        for i in next..next + 50 {
            m.observe(
                generation,
                point(i),
                Some((false, false)),
                PrimaryStep::Capture(EndpointDecision::Listening),
                false,
            );
        }
        m.observe(
            generation,
            point(next + 50),
            Some((false, false)),
            PrimaryStep::Capture(EndpointDecision::Complete),
            false,
        );
        if mode == 3 {
            assert!(m.closed.is_none());
            expected = PrivateWakeStarts::default();
        } else {
            assert_eq!(m.closed.unwrap(), one);
            if mode == 0 {
                expected.completed = 1;
                expected.quiet_completed = 1;
            }
        }
        for i in next + 51..next + 51 + BLOCK {
            m.observe(
                generation,
                point(i),
                Some((false, false)),
                PrimaryStep::Idle,
                true,
            );
        }
        assert_eq!(m.closed.unwrap().starts, Some(expected));
    }
}

impl Registration {
    // A diagnostic reader on a different thread holds only the actual
    // coverage mutex. Never retain a lock guard across an async yield.
    pub(in crate::paired) fn hold_test_coverage(
        &self,
        entered: tokio::sync::oneshot::Sender<nexa_proto::v1::PrivateChannelFloor>,
        release: std::sync::mpsc::Receiver<()>,
    ) -> tokio::task::JoinHandle<()> {
        let permit = self.incomplete.1.read().unwrap().upgrade().unwrap();
        tokio::task::spawn_blocking(move || {
            let meter = permit.coverage.try_lock().unwrap();
            entered.send(meter.floor.totals).unwrap();
            release.recv_timeout(Duration::from_secs(3)).unwrap();
            drop(meter);
        })
    }
}
