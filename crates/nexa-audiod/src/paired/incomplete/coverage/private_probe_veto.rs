//! PC5-V. Synthetic observations only. This test module has no recording,
//! permit constructor, wake engine or output path. See PRIVATE_PROBE_VETO.md.
use super::super::fresh;
use super::{AmbientStamp, BLOCK, Duration, HORIZON, Meter, Position, QUIET, WARM};

#[derive(Clone, Copy)]
struct Reading {
    primary: f32,
    bank: Option<f32>,
    p12: Option<bool>,
    // Any current, standby, provisional, pending bank or interruption.
    occupied: bool,
    // Includes dequeued work and pending command tails. None means unproven.
    queue: Option<bool>,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Counts {
    groups: u16,
    edges: [u16; 3], // left, right, both
    when: [u16; 3],  // before, same frame, after first P12
    cause: [u16; 4], // primary, bank, occupation, queue
    unknown: u16,
    isolated: u16,
    first: u16, // subset of isolated, never replenished by a block boundary
}

struct Group {
    left_missing: bool,
    quiet: u8,
    veto: Option<(usize, usize)>,
    unknown: bool,
    first: bool,
}

impl Counts {
    fn close(&mut self, g: Group) {
        self.groups += 1;
        let edges = usize::from(g.left_missing) + 2 * usize::from(g.quiet < QUIET);
        if edges != 0 {
            self.edges[edges - 1] += 1;
        } else if let Some((when, cause)) = g.veto {
            self.when[when] += 1;
            self.cause[cause] += 1;
        } else if g.unknown {
            self.unknown += 1;
        } else {
            self.isolated += 1;
            self.first += u16::from(g.first);
        }
    }
}

#[derive(Default)]
struct Block {
    frames: u64,
    // Remaining lookback per cause, plus unknown queue. No frame history.
    recent: [u8; 5],
    group: Option<Group>,
    counts: Counts,
}

impl Block {
    fn add(&mut self, probe: bool, flags: [bool; 5], initial: &mut bool) -> Option<Counts> {
        let start = probe && self.group.is_none();
        if start {
            self.group = Some(Group {
                left_missing: self.frames < u64::from(QUIET),
                quiet: 0,
                veto: self.recent[..4].iter().position(|&v| v > 0).map(|c| (0, c)),
                unknown: self.recent[4] > 0,
                first: *initial,
            });
        }
        if let Some(g) = &mut self.group {
            if g.veto.is_none() {
                g.veto = flags[..4]
                    .iter()
                    .position(|&v| v)
                    .map(|c| (if start { 1 } else { 2 }, c));
            }
            g.unknown |= flags[4];
            g.quiet = if probe { 0 } else { g.quiet + 1 };
        }
        for (age, flag) in self.recent.iter_mut().zip(flags) {
            *age = if flag { QUIET } else { age.saturating_sub(1) };
        }
        self.frames += 1;
        *initial &= !probe && !flags.contains(&true) && self.frames != BLOCK;
        if self
            .group
            .as_ref()
            .is_some_and(|g| g.quiet == QUIET || self.frames == BLOCK)
            && let Some(g) = self.group.take()
        {
            self.counts.close(g);
        }
        (self.frames == BLOCK).then(|| std::mem::take(self).counts)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity {
    source: u64,
    epoch: u64,
    generation: u64,
}

#[derive(Clone, Copy)]
struct Renewal {
    id: Identity,
    issued: u64,
    received: AmbientStamp,
}

/// A synthetic live witness is required again at the end of every frame.
/// An invalidated session stays inert even if the caller retries an old tick.
struct Counter {
    lease: Option<Renewal>,
    opened: AmbientStamp,
    last: Option<Position>,
    warm: u8,
    initial: bool,
    block: Block,
}

// Fixed state, including the last continuity and renewal witnesses.
const _: () = assert!(size_of::<Counter>() <= 256 && !std::mem::needs_drop::<Counter>());

impl Counter {
    fn interrupt(&mut self) {
        self.last = None;
        self.warm = 0;
        self.initial = false;
        self.block = Block::default();
    }

    fn observe(
        &mut self,
        live: Option<Renewal>,
        p: Position,
        now: AmbientStamp,
        r: Reading,
    ) -> Option<Counts> {
        let previous = self.lease?;
        // A later fresh grant cannot bridge an expiry between two ticks.
        let Some(grant) = live.filter(|g| {
            previous.id == g.id
                && g.issued >= previous.issued
                && fresh(previous.issued, previous.received, g.received)
                && fresh(g.issued, g.received, now)
                && now.same_clock(self.opened)
                && now.at.duration_since(self.opened.at) < HORIZON
                && u128::from(now.unix_ms - self.opened.unix_ms) < HORIZON.as_millis()
        }) else {
            self.interrupt();
            self.lease = None;
            return None;
        };
        self.lease = Some(grant);
        if !now.accepts(p.bound)
            || p.bound.at <= self.opened.at
            || p.bound.source_bound_ms <= self.opened.unix_ms
            || p.bound.source_bound_ms > p.bound.unix_ms
        {
            self.interrupt();
            return None;
        }
        if self.last.is_some_and(|last| {
            p.span != last.span
                || last.number.checked_add(1) != Some(p.number)
                || !p.bound.accepts(last.bound)
        }) {
            self.interrupt();
        }
        self.last = Some(p);
        if self.warm < WARM {
            self.warm += 1;
            return None;
        }
        let (Some(probe), Some(bank)) = (r.p12, r.bank) else {
            self.interrupt();
            return None;
        };
        if ![r.primary, bank]
            .into_iter()
            .all(|v| (0.0..=1.0).contains(&v))
        {
            self.interrupt();
            return None;
        }
        self.block.add(
            probe,
            [
                r.primary >= 0.40,
                bank >= 0.55,
                r.occupied,
                r.queue == Some(true),
                r.queue.is_none(),
            ],
            &mut self.initial,
        )
    }
}

const ID: Identity = Identity {
    source: 1,
    epoch: 2,
    generation: 3,
};
const CLEAR: Reading = Reading {
    primary: 0.40_f32.next_down(),
    bank: Some(0.55_f32.next_down()),
    p12: Some(false),
    occupied: false,
    queue: Some(false),
};
const HIT: Reading = Reading {
    p12: Some(true),
    ..CLEAR
};
const FIRST: u64 = WARM as u64 + 1;
const LAST: u64 = WARM as u64 + BLOCK;

fn point(mut stamp: AmbientStamp, number: u64) -> Position {
    stamp.at += Duration::from_millis(number * 80);
    stamp.unix_ms += number * 80;
    stamp.source_bound_ms = stamp.unix_ms;
    Position {
        span: 1,
        number,
        bound: stamp,
    }
}

fn renewed(opened: AmbientStamp, n: u64) -> Renewal {
    let received = point(opened, n - n % 20).bound;
    Renewal {
        id: ID,
        received,
        issued: received.unix_ms,
    }
}

fn push(c: &mut Counter, n: u64, r: Reading) -> Option<Counts> {
    let p = point(c.opened, n);
    c.observe(Some(renewed(c.opened, n)), p, p.bound, r)
}

fn warm() -> Counter {
    let opened = AmbientStamp {
        at: std::time::Instant::now(),
        unix_ms: 100_000,
        source_bound_ms: 100_000,
    };
    let mut c = Counter {
        lease: Some(renewed(opened, 0)),
        opened,
        last: None,
        warm: 0,
        initial: true,
        block: Block::default(),
    };
    for n in 1..FIRST {
        assert_eq!(push(&mut c, n, Reading { p12: None, ..CLEAR }), None);
    }
    c
}

fn block(c: &mut Counter, first: u64, mut input: impl FnMut(u64) -> Reading) -> Counts {
    for i in 1..BLOCK {
        assert_eq!(push(c, first + i - 1, input(i)), None);
    }
    let Some(out) = push(c, first + BLOCK - 1, input(BLOCK)) else {
        panic!("missing complete block");
    };
    assert_eq!(out.when.iter().sum::<u16>(), out.cause.iter().sum::<u16>());
    assert_eq!(
        out.groups,
        out.edges.iter().sum::<u16>() + out.when.iter().sum::<u16>() + out.unknown + out.isolated
    );
    assert!(out.first <= out.isolated && out.first <= 1);
    out
}

#[test]
fn six_pc2_exclusives_include_three_vetoes_and_one_unknown() {
    let mut c = warm();
    let mut pc2 = Meter::default();
    let start = c.opened;
    for n in 1..FIRST {
        pc2.advance(ID.generation, point(start, n), None);
    }
    let out = block(&mut c, FIRST, |i| {
        let r = Reading {
            p12: Some(matches!(i, 20 | 50 | 80 | 110 | 140 | 170)),
            bank: Some(if i == 49 { 0.55 } else { 0.0 }),
            occupied: i == 80,
            queue: (i != 140).then_some(i == 122),
            ..CLEAR
        };
        pc2.advance(
            ID.generation,
            point(start, FIRST + i - 1),
            r.p12.map(|b| (r.primary >= 0.40, b)),
        );
        r
    });
    assert_eq!(pc2.closed.map(|v| v.probe_alone), Some(6));
    assert_eq!(
        out,
        Counts {
            groups: 6,
            when: [1, 1, 1],
            cause: [0, 1, 1, 1],
            unknown: 1,
            isolated: 2,
            first: 1,
            ..Counts::default()
        }
    );
}

#[test]
fn exact_veto_windows_for_each_source_and_unknown_queue() {
    for cause in 0..5 {
        for t in 37..=63 {
            let out = block(&mut warm(), FIRST, |i| {
                let mut r = if i == 50 { HIT } else { CLEAR };
                if i == t {
                    match cause {
                        0 => r.primary = 0.40,
                        1 => r.bank = Some(0.55),
                        2 => r.occupied = true,
                        3 => r.queue = Some(true),
                        _ => r.queue = None,
                    }
                }
                r
            });
            assert_eq!(out.groups, 1);
            if t.abs_diff(50) > 12 {
                assert_eq!(out.isolated, 1);
                assert_eq!(out.first, u16::from(t > 50));
            } else if cause == 4 {
                assert_eq!(out.unknown, 1);
            } else {
                assert_eq!(out.cause[cause], 1);
                assert_eq!(out.when[usize::from(t >= 50) + usize::from(t > 50)], 1);
            }
        }
    }
}

#[test]
fn tie_breaks_and_previous_veto_win_even_if_queue_is_unknown() {
    let out = block(&mut warm(), FIRST, |i| Reading {
        p12: Some(matches!(i, 30 | 60 | 90 | 120)),
        primary: if matches!(i, 30 | 60 | 92 | 112) {
            0.40
        } else {
            0.
        },
        bank: Some(if matches!(i, 30 | 59 | 91 | 110) {
            0.55
        } else {
            0.
        }),
        occupied: matches!(i, 30 | 60 | 92 | 120),
        queue: None,
    });
    assert_eq!(out.when, [2, 1, 1]);
    assert_eq!(out.cause, [2, 2, 0, 0]);
    assert_eq!(out.isolated, 0);
    assert_eq!(out.unknown, 0);
    let all_unknown = block(&mut warm(), FIRST, |i| Reading {
        p12: Some(i == 30),
        queue: None,
        ..CLEAR
    });
    assert_eq!(all_unknown.unknown, 1);
    assert_eq!(all_unknown.isolated, 0);
}

#[test]
fn sustain_is_one_group_and_last_closing_frame_can_still_veto() {
    for last_veto in [false, true] {
        let out = block(&mut warm(), FIRST, |i| Reading {
            // Exactly 12 clear on the left. Eleven between 40 and 52.
            // Twelve between 52 and 65. Exactly 12 on the right.
            p12: Some(matches!(i, 13..=40 | 52 | 65..=738)),
            occupied: last_veto && i == BLOCK,
            ..CLEAR
        });
        assert_eq!(out.groups, 2);
        assert_eq!(out.first, 1);
        assert_eq!(out.isolated, 2 - u16::from(last_veto));
        assert_eq!(out.when[2], u16::from(last_veto));
    }
}

#[test]
fn no_context_or_credit_crosses_sixty_second_boundaries() {
    let mut c = warm();
    let a = block(&mut c, FIRST, |i| if i >= 739 { HIT } else { CLEAR });
    assert_eq!(a.edges, [0, 1, 0]);
    let b = block(&mut c, LAST + 1, |i| if i <= 12 { HIT } else { CLEAR });
    assert_eq!(b.edges, [1, 0, 0]);
    assert_eq!(a.isolated + b.isolated, 0);
    let both = block(&mut c, LAST + BLOCK + 1, |_| HIT);
    assert_eq!(both.edges, [0, 0, 1]);
    let d = block(&mut c, LAST + 2 * BLOCK + 1, |i| {
        if i == 13 { HIT } else { CLEAR }
    });
    assert_eq!(
        d,
        Counts {
            groups: 1,
            isolated: 1,
            ..Counts::default()
        }
    );
    let mut empty = warm();
    assert_eq!(block(&mut empty, FIRST, |_| CLEAR), Counts::default());
    let next = block(&mut empty, LAST + 1, |i| if i == 13 { HIT } else { CLEAR });
    assert_eq!(next, d);
}

fn before_close() -> Counter {
    let mut c = warm();
    for n in FIRST..LAST {
        // One closed group and one waiting for the very last quiet tick.
        let r = if n == 70 || n == LAST - 12 {
            HIT
        } else {
            CLEAR
        };
        let p = point(c.opened, n);
        let mut g = renewed(c.opened, n);
        if n >= LAST - 24 {
            g.received = point(c.opened, LAST - 24).bound;
            g.issued = point(c.opened, LAST).bound.unix_ms - 1999;
        }
        assert_eq!(c.observe(Some(g), p, p.bound, r), None);
    }
    c
}

#[test]
fn a_lost_or_invalid_last_tick_discards_even_earlier_isolates() {
    for failure in 0..13 {
        let mut c = before_close();
        let mut p = point(c.opened, LAST);
        let now = p.bound;
        let mut r = CLEAR;
        match failure {
            0 => r.p12 = None,
            1 => r.bank = None,
            2 => r.primary = f32::NAN,
            3 => r.bank = Some(f32::INFINITY),
            4 => r.primary = 1.0_f32.next_up(),
            5 => r.bank = Some(-0.01),
            6 => p.bound.unix_ms -= 10,
            7 => p.bound.source_bound_ms = c.opened.unix_ms,
            8 => p.bound.source_bound_ms = now.unix_ms + 1,
            9 => p.number += 1,
            10 => p.number -= 1,
            11 => p.span += 1,
            _ => {
                if let Some(prev) = &mut c.last {
                    prev.number = u64::MAX;
                }
            }
        }
        assert_eq!(c.observe(Some(renewed(c.opened, LAST)), p, now, r), None);
        assert_eq!(c.block.frames, 0);
        assert!(c.block.group.is_none());
        for n in LAST + 1..=LAST + u64::from(WARM) {
            // A continuity break can consume the new frame as warm-up.
            // Check the exact recovery point without guessing the span.
            if c.warm == WARM {
                break;
            }
            assert_eq!(push(&mut c, n, CLEAR), None);
        }
        assert_eq!(c.warm, WARM);
        let next = c.last.map_or(0, |v| v.number + 1);
        let out = block(&mut c, next, |i| if i == 20 { HIT } else { CLEAR });
        assert_eq!(
            out,
            Counts {
                groups: 1,
                isolated: 1,
                ..Counts::default()
            }
        );
    }
}

#[test]
fn revoked_or_expired_sessions_cannot_publish_or_resume() {
    for scenario in 0..7 {
        let mut c = before_close();
        let mut p = point(c.opened, LAST);
        let mut grant = renewed(c.opened, LAST);
        match scenario {
            0 => grant.id.source += 1,
            1 => grant.id.epoch += 1,
            2 => grant.id.generation += 1,
            3 => {
                grant.issued = p.bound.unix_ms - 2000;
                c.lease = Some(grant);
            }
            4 | 5 => {
                // Exactly six hours on one clock, 1 ms short on the other.
                p.bound = point(c.opened, 270_000).bound;
                if scenario == 4 {
                    p.bound.unix_ms -= 1;
                    p.bound.source_bound_ms -= 1;
                } else {
                    p.bound.at -= Duration::from_millis(1);
                }
                grant.received = p.bound;
                grant.issued = p.bound.unix_ms;
                // Keep renewal valid to isolate the independent horizon.
                c.lease = Some(grant);
            }
            _ => (), // pause
        }
        assert_eq!(
            c.observe((scenario != 6).then_some(grant), p, p.bound, CLEAR),
            None
        );
        assert!(c.lease.is_none());
        assert_eq!(push(&mut c, LAST, CLEAR), None);
        assert!(c.lease.is_none() && c.last.is_none());
        assert_eq!(c.block.frames, 0);
    }
    // Fresh synthetic session, no state from the interrupted one.
    let out = block(&mut warm(), FIRST, |i| if i == 20 { HIT } else { CLEAR });
    assert_eq!(
        out,
        Counts {
            groups: 1,
            isolated: 1,
            first: 1,
            ..Counts::default()
        }
    );
}

#[test]
fn grant_age_includes_delivery_and_a_late_callback_cannot_close() {
    for lag in [0, 1] {
        let mut c = before_close();
        let p = point(c.opened, LAST);
        let g = c.lease;
        let mut now = p.bound;
        now.at += Duration::from_millis(lag);
        // No change in wall clock at the sub-tick boundary. The monotonic
        // clock still expires the lease at exactly the final millisecond.
        let out = c.observe(g, p, now, CLEAR);
        if lag == 0 {
            assert_eq!(out.map(|o| o.isolated), Some(2));
        } else {
            assert!(out.is_none() && c.lease.is_none());
        }
    }
}

#[test]
fn a_fresh_grant_after_an_invisible_expiry_cannot_bridge_the_gap() {
    for lag in [0, 1] {
        let mut c = before_close();
        let p = point(c.opened, LAST);
        let mut received = p.bound;
        received.at += Duration::from_millis(lag);
        received.unix_ms += lag;
        let g = Renewal {
            id: ID,
            issued: received.unix_ms,
            received,
        };
        assert!(fresh(g.issued, g.received, received));
        let out = c.observe(Some(g), p, received, CLEAR);
        assert_eq!(out.is_some(), lag == 0);
        assert_eq!(c.lease.is_some(), lag == 0);
    }
}
