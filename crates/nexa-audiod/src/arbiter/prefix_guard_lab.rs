//! VT4-B1. Evidence for deferring a synthetic secondary, never a claim.
//! Advance once per resolved frame, after any primary has registered. The
//! caller serializes this ledger with the final generation check. A token
//! belongs to one ledger and does not replace the ordinary quiet proof.

use std::time::Instant;

// The same 15 ordinary pre-roll frames as runtime.rs. Keep all marks: a
// fourth voice after the cutoff must not hide the first of a longer burst.
const FRAMES: usize = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Clear,
    Pending,
    Invalid,
}

#[derive(Debug, Default)]
struct Session {
    ticket: Option<u64>,
    epoch: u64,
    latest: Option<Instant>,
    ready: bool,
    voices: [Option<Instant>; FRAMES],
    next: usize,
}

#[derive(Debug)]
pub(super) struct Ledger {
    rooms: Box<[(Box<str>, Session)]>,
    // Opening, closing and losing continuity share a single non-wrapping
    // sequence. Exhaustion permanently disables this particular ledger.
    revision: Option<u64>,
}

impl Ledger {
    /// A bad roster disables the experiment. Never silently drop a peer.
    pub(super) fn new(rooms: &[&str]) -> Self {
        let valid = (2..=4).contains(&rooms.len())
            && rooms.iter().enumerate().all(|(i, &name)| {
                !name.is_empty()
                    && name.trim() == name
                    && !name.chars().any(char::is_control)
                    && !rooms[..i].contains(&name)
            });
        Self {
            rooms: if valid { rooms } else { &[] }
                .iter()
                .map(|&name| (name.into(), Session::default()))
                .collect(),
            revision: valid.then_some(0),
        }
    }

    pub(super) fn open(&mut self, room: &str, epoch: u64) -> Option<u64> {
        let (_, slot) = self
            .rooms
            .iter_mut()
            .find(|(name, _)| name.as_ref() == room)?;
        self.revision = self.revision?.checked_add(1);
        let ticket = self.revision?;
        *slot = Session {
            ticket: Some(ticket),
            epoch,
            ..Session::default()
        };
        Some(ticket)
    }

    fn session(&mut self, ticket: u64) -> Option<&mut Session> {
        self.rooms
            .iter_mut()
            .map(|(_, slot)| slot)
            .find(|s| s.ticket == Some(ticket))
    }

    pub(super) fn close(&mut self, ticket: u64) {
        if let Some(s) = self.session(ticket) {
            *s = Session::default();
            self.revision = self.revision.and_then(|n| n.checked_add(1));
        }
    }

    pub(super) fn invalidate(&mut self, ticket: u64) {
        if let Some(s) = self.session(ticket) {
            // Forget the broken prefix but retain the high water mark. A
            // second backwards stamp cannot restore readiness after a gap.
            s.ready = false;
            s.voices.fill(None);
            self.revision = self.revision.and_then(|n| n.checked_add(1));
        }
    }

    pub(super) fn advance(&mut self, ticket: u64, arrived: Instant, voiced: bool) {
        let Some(s) = self.session(ticket) else {
            return;
        };
        // One ring write may complete several frames at the same instant.
        if s.latest.is_some_and(|last| arrived < last) {
            self.invalidate(ticket);
            return;
        }
        s.latest = Some(arrived);
        s.ready = true;
        s.voices[s.next] = voiced.then_some(arrived);
        s.next = (s.next + 1) % FRAMES;
    }

    pub(super) fn token(&self) -> Option<u64> {
        let epoch = self.rooms.first()?.1.epoch;
        self.revision
            .filter(|_| self.rooms.iter().all(|(_, s)| s.ready && s.epoch == epoch))
    }

    /// 'through' is the last measured frame arrival of the secondary,
    /// not its overlap deadline. Only the peers have to advance past it.
    pub(super) fn check(&self, token: u64, owner: &str, epoch: u64, through: Instant) -> State {
        if self.token() != Some(token)
            || !self
                .rooms
                .iter()
                .any(|(name, s)| name.as_ref() == owner && s.epoch == epoch)
        {
            return State::Invalid;
        }
        if self.rooms.iter().any(|(name, s)| {
            name.as_ref() != owner
                && (s.latest.is_none_or(|last| last <= through)
                    || s.voices.iter().flatten().any(|&at| at <= through))
        }) {
            State::Pending
        } else {
            State::Clear
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Ledger, State::*};
    use std::time::{Duration, Instant};

    const NAMES: [&str; 4] = ["desk", "living", "hall", "kitchen"];

    fn start(n: usize, t: Instant) -> (Ledger, Vec<u64>, u64) {
        let mut ledger = Ledger::new(&NAMES[..n]);
        let tickets = NAMES[..n]
            .iter()
            .map(|name| {
                let ticket = ledger.open(name, 0).unwrap();
                ledger.advance(ticket, t, false);
                ticket
            })
            .collect();
        let token = ledger.token().unwrap();
        (ledger, tickets, token)
    }

    #[test]
    fn incomplete_or_duplicate_rosters_cannot_downgrade_the_experiment() {
        for names in [
            &[][..],
            &["a"],
            &["a", "b", "c", "d", "e"],
            &["a", "b", "a"],
            &["a", ""],
            &["a", "  "],
            &["a", " b"],
            &["a", "b\0c"],
        ] {
            let mut ledger = Ledger::new(names);
            assert_eq!(ledger.open("a", 0), None);
            assert_eq!(ledger.token(), None);
            assert_eq!(ledger.check(0, "a", 0, Instant::now()), Invalid);
        }
    }

    #[test]
    fn late_registration_and_first_frame_need_one_common_epoch() {
        let t = Instant::now();
        let mut ledger = Ledger::new(&NAMES[..3]);
        let a = ledger.open("desk", 3).unwrap();
        let b = ledger.open("living", 3).unwrap();
        ledger.advance(a, t, true);
        ledger.advance(b, t, false);
        assert_eq!(ledger.token(), None);
        let old = ledger.open("hall", 2).unwrap();
        ledger.advance(old, t, false);
        assert_eq!(ledger.token(), None);
        let c = ledger.open("hall", 3).unwrap();
        assert_eq!(ledger.token(), None);
        ledger.advance(c, t, false);
        let token = ledger.token().unwrap();
        assert_eq!(ledger.open("other", 3), None);
        assert_eq!(ledger.token(), Some(token));
        assert_eq!(ledger.check(token, "other", 3, t), Invalid);
        assert_eq!(ledger.check(token, "desk", 2, t), Invalid);
        assert_eq!(ledger.check(0, "desk", 3, t), Invalid);
        assert_eq!(ledger.check(token, "desk", 3, t), Pending);
    }

    #[test]
    fn every_fifteen_bit_history_at_every_cutoff_matches_the_first_voiced_position() {
        let t = Instant::now();
        let (mut ledger, tickets, token) = start(2, t);
        let at = |n| t + Duration::from_millis(n);
        for mask in 0_u32..(1 << 15) {
            // No reset between masks. Each one must evict the previous 15.
            let base = u64::from(mask) * 16;
            for i in 0..15 {
                ledger.advance(tickets[1], at(base + i + 1), mask & (1 << i) != 0);
            }
            for cut in 0..=16 {
                let blocked = cut >= 15 || u64::from(mask.trailing_zeros()) < cut;
                assert_eq!(
                    ledger.check(token, "desk", 0, at(base + cut)),
                    if blocked { Pending } else { Clear },
                    "mask={mask:015b}, cut={cut}"
                );
            }
        }
    }

    #[test]
    fn one_partial_mark_and_a_long_burst_both_protect_the_last_contact() {
        let t = Instant::now();
        let at = |i: u64| t + Duration::from_millis(80 * i);
        for first in [35, 37, 39] {
            let (mut ledger, tickets, token) = start(2, t);
            for i in 35..=52 {
                // A long burst replaces all three latest voiced marks.
                ledger.advance(tickets[1], at(i), i >= first && (i <= 37 || i >= 39));
                let pending = i <= 37 || (first <= 37 && i < 52);
                assert_eq!(
                    ledger.check(token, "desk", 0, at(37)),
                    if pending { Pending } else { Clear },
                    "first={first}, frame={i}"
                );
            }
        }
    }

    #[test]
    fn all_peers_must_pass_the_barrier_but_the_owner_need_not_advance() {
        let t = Instant::now();
        let after = t + Duration::from_nanos(1);
        for owner in 0..4 {
            let (mut ledger, tickets, token) = start(4, t);
            ledger.advance(tickets[owner], t, true);
            for i in 1..4 {
                assert_eq!(ledger.check(token, NAMES[owner], 0, t), Pending);
                ledger.advance(tickets[(owner + i) % 4], after, true);
            }
            assert_eq!(ledger.check(token, NAMES[owner], 0, t), Clear);
            assert_eq!(ledger.check(token, NAMES[owner], 0, after), Pending);
        }
    }

    #[test]
    fn ties_are_real_frames_but_even_a_long_pause_does_not_age_a_mark() {
        let t = Instant::now();
        let later = t + Duration::from_secs(30);
        let (mut ledger, tickets, token) = start(2, t);
        ledger.advance(tickets[1], t, true);
        for _ in 0..14 {
            ledger.advance(tickets[1], later, false);
            assert_eq!(ledger.check(token, "desk", 0, t), Pending);
        }
        ledger.advance(tickets[1], later, false);
        assert_eq!(ledger.check(token, "desk", 0, t), Clear);
    }

    #[test]
    fn retire_or_replace_either_side_and_ignore_all_stale_callbacks() {
        let t = Instant::now();
        let after = t + Duration::from_millis(80);
        for (index, room) in NAMES[..2].iter().enumerate() {
            for close_first in [false, true] {
                let (mut ledger, tickets, token) = start(2, t);
                let old = tickets[index];
                ledger.advance(tickets[1], after, false);
                assert_eq!(ledger.check(token, "desk", 0, t), Clear);
                if close_first {
                    ledger.close(old);
                    assert_eq!(ledger.token(), None);
                    assert_eq!(ledger.check(token, "desk", 0, t), Invalid);
                }
                let ticket = ledger.open(room, 0).unwrap();
                assert!(!tickets.contains(&ticket));
                ledger.advance(old, t, true);
                assert_eq!(ledger.token(), None);
                ledger.advance(ticket, after, false);
                let new = ledger.token().unwrap();
                ledger.close(old);
                ledger.invalidate(old);
                ledger.advance(old, t, true);
                assert_eq!(ledger.check(new, "desk", 0, t), Clear);
                assert_eq!(ledger.check(token, "desk", 0, t), Invalid);
            }
        }
    }

    #[test]
    fn a_gap_or_retrograde_stamp_never_revives_an_earlier_token() {
        let t = Instant::now();
        let after = t + Duration::from_millis(80);
        for index in 0..2 {
            let (mut ledger, tickets, token) = start(2, t);
            let ticket = tickets[index];
            ledger.advance(ticket, t, true);
            ledger.invalidate(ticket);
            assert_eq!(ledger.token(), None);
            assert_eq!(ledger.check(token, "desk", 0, t), Invalid);
            for &current in &tickets {
                ledger.advance(current, after, false);
            }
            let new = ledger.token().unwrap();
            assert_eq!(ledger.check(new, "desk", 0, t), Clear);
            for _ in 0..2 {
                ledger.advance(ticket, t, false);
                assert_eq!(ledger.token(), None);
            }
            ledger.advance(ticket, after, false);
            assert_eq!(ledger.check(token, "desk", 0, t), Invalid);
            assert_eq!(ledger.check(new, "desk", 0, t), Invalid);
            assert_eq!(ledger.check(ledger.token().unwrap(), "desk", 0, t), Clear);
        }
    }

    #[test]
    fn one_missing_peer_overrides_pending_and_a_full_restart_needs_a_new_proof() {
        let t = Instant::now();
        let (mut ledger, tickets, token) = start(4, t);
        assert_eq!(ledger.check(token, "desk", 0, t), Pending);
        ledger.close(tickets[3]);
        assert_eq!(ledger.check(token, "desk", 0, t), Invalid);
        for i in (0..4).rev() {
            let next = ledger.open(NAMES[i], 1).unwrap();
            ledger.advance(next, t + Duration::from_millis(80), false);
            ledger.close(tickets[i]);
            assert_eq!(ledger.token().is_some(), i == 0);
        }
        let current = ledger.token().unwrap();
        assert_eq!(ledger.check(token, "desk", 1, t), Invalid);
        assert_eq!(ledger.check(current, "desk", 0, t), Invalid);
        assert_eq!(ledger.check(current, "desk", 1, t), Clear);
    }

    #[test]
    fn exhausted_sequence_cannot_wrap_to_an_old_ticket_or_token() {
        let t = Instant::now();
        let (mut ledger, tickets, token) = start(2, t);
        ledger.revision = Some(u64::MAX - 1);
        let last = ledger.open("desk", 0).unwrap();
        ledger.advance(last, t, false);
        assert_eq!(ledger.token(), Some(u64::MAX));
        ledger.invalidate(tickets[1]);
        ledger.advance(tickets[1], t, false);
        assert_eq!(ledger.open("desk", 0), None);
        assert_eq!(ledger.token(), None);
        assert_eq!(ledger.check(token, "desk", 0, t), Invalid);
        assert_eq!(ledger.check(u64::MAX, "desk", 0, t), Invalid);
    }
}
