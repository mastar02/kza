//! Counterfactual reservations only. Active rows and all their work stay
//! in A. An extra visible row consists here of just two expiration times.
use super::*;
use std::collections::VecDeque;

const MAX_ROWS: usize = 8192;
// Match Archive's guard minute, then stop at the private page's 5 s
// margin. The synthetic audio starts before admission by the clip length.
const VISIBLE_MS: u64 = vault::MAX_HOURS as u64 * 3_600_000 - 65_000;

#[derive(Clone, Copy)]
pub(super) struct Clock {
    wall: u64,
    tick: Instant,
}

impl Clock {
    pub(super) fn now(brain: &Brain) -> Self {
        Self {
            wall: brain.now(),
            tick: Instant::now(),
        }
    }

    fn plus(self, ms: u64) -> Self {
        Self {
            wall: self.wall.checked_add(ms).unwrap(),
            tick: self.tick + Duration::from_millis(ms),
        }
    }

    fn expired(self, now: Self) -> bool {
        self.wall <= now.wall || self.tick <= now.tick
    }
}

#[derive(Default)]
struct Visible {
    deadlines: VecDeque<Clock>,
    eligible: usize,
    expired: usize,
    displaced: usize,
    peak_rows: usize,
    peak_bytes: usize,
}

impl Visible {
    fn trim(&mut self, now: Clock, slots: usize) {
        while self.deadlines.front().is_some_and(|d| d.expired(now)) {
            self.deadlines.pop_front();
            self.expired += 1;
        }
        while self.deadlines.len() > slots {
            self.deadlines.pop_front();
            self.displaced += 1;
        }
    }

    fn offer(&mut self, now: Clock, slots: usize, deadline: Clock) {
        self.eligible += 1;
        if deadline.expired(now) {
            self.expired += 1;
        } else if slots == 0 {
            self.displaced += 1;
        } else {
            self.trim(now, slots - 1);
            // Only FIFO direct commands of one duration on matching clocks.
            assert!(
                self.deadlines.back().is_none_or(|prev| {
                    prev.wall <= deadline.wall && prev.tick <= deadline.tick
                })
            );
            self.deadlines.push_back(deadline);
        }
    }
}

pub(super) struct Ledger {
    charges: Charges,
    limit: usize,
    start: Option<Clock>,
    active: Usage,
    saved: usize,
    evicted_commands: usize,
    visible: Visible,
}

impl Ledger {
    pub(super) fn new(limit: usize, charges: Charges) -> Self {
        assert!((1..=archive::LIMIT_MIB as usize * 1024 * 1024).contains(&limit));
        Self {
            charges,
            limit,
            start: None,
            active: (0, 0),
            saved: 0,
            evicted_commands: 0,
            visible: Visible::default(),
        }
    }

    // Only primary-body savings can fund the FIFO. Do not appropriate
    // A's unused capacity. A pending insertion consumes a row and its
    // full compact charge *before* crediting any eviction or refund.
    fn fit(&mut self, now: Clock, incoming: Option<usize>) -> usize {
        let (rows, raw) = self.active;
        let active = raw.checked_sub(self.saved).unwrap();
        let rows = rows + usize::from(incoming.is_some());
        let bytes = active + incoming.unwrap_or_default();
        assert!(bytes <= self.limit && rows <= MAX_ROWS);
        let unit = self.charges.command.compact;
        let slots = (MAX_ROWS - rows).min((self.limit - bytes).min(self.saved) / unit);
        let v = &mut self.visible;
        v.trim(now, slots);
        let n = v.deadlines.len();
        assert_eq!(v.eligible, n + v.expired + v.displaced);
        let total = bytes + n * unit;
        assert!(total <= self.limit && n * unit <= self.saved && rows + n <= MAX_ROWS);
        v.peak_rows = v.peak_rows.max(rows + n);
        v.peak_bytes = v.peak_bytes.max(total);
        slots
    }

    // Between synchronous insertions the only byte change in this RW27
    // fixture is a refund for a finished opposite-channel read.
    fn refresh(&mut self, current: Usage) {
        assert_eq!(current.0, self.active.0);
        assert!(current.1 <= self.active.1);
        self.active = current;
    }

    pub(super) fn arrival(
        &mut self,
        now: Clock,
        before: Usage,
        after: Usage,
        inputs: &[Input],
        lost: &[(Instant, score::Checks)],
    ) {
        let origin = *self.start.get_or_insert(now);
        let input = inputs.last().unwrap();
        let expected = origin.plus(input.clip.due * 1000);
        assert!(now.tick == expected.tick && now.wall == expected.wall);
        let incoming = self.charges.for_clip(input.clip);
        self.refresh(before);
        self.fit(now, Some(incoming.compact));
        let bound = before.1 - self.saved + incoming.compact;
        assert_eq!(before.0 + 1, after.0 + lost.len());
        if lost.is_empty() && (input.peer || input.clip.kind == TALK) {
            assert_eq!(after.1, before.1 + incoming.compact + incoming.saved);
        }

        let head = inputs.len() - 1 - before.0;
        let outgoing = &inputs[head..head + lost.len()];
        for row in outgoing {
            self.saved = self
                .saved
                .checked_sub(self.charges.for_clip(row.clip).saved)
                .unwrap();
        }
        self.saved += incoming.saved;
        self.active = after;
        assert!(after.1 <= self.limit && after.1.checked_sub(self.saved).unwrap() <= bound);
        let slots = self.fit(now, None);
        for (row, (at, checks)) in outgoing.iter().zip(lost) {
            assert_eq!(*at, now.tick);
            self.evicted_commands += usize::from(row.clip.kind == DIRECT);
            if checks.finished_command(row) {
                let deadline = origin.plus(row.clip.due * 1000 + VISIBLE_MS - row.clip.ms);
                self.visible.offer(now, slots, deadline);
            }
        }
        self.fit(now, None);
    }

    pub(super) fn matches(&self, archive: &archive::Archive) -> bool {
        archive.rw29_matches(self.visible.deadlines.iter().map(|d| (d.wall, d.tick)))
    }

    pub(super) fn report(&mut self, now: Clock, current: Usage) -> Value {
        self.refresh(current);
        self.fit(now, None);
        let (rows, raw) = self.active;
        let compact = raw - self.saved;
        let v = &self.visible;
        let extra = v.deadlines.len();
        let reserved = extra * self.charges.command.compact;
        json!({
            "active_rows":rows,"active_raw_bytes":raw,"primary_savings_bytes":self.saved,
            "active_compact_bytes":compact,"free_before_extra_bytes":self.limit - compact,
            "evicted_commands":self.evicted_commands,"eligible_complete":v.eligible,
            "extra_visible":extra,"expired":v.expired,"capacity":v.displaced,
            "extra_reserved_bytes":reserved,"total_rows":rows + extra,
            "free_after_extra_bytes":self.limit - compact - reserved,
            "peak_reserved_bytes":v.peak_bytes,"peak_rows":v.peak_rows,
        })
    }
}

#[test]
fn rw28_visibility_ends_at_the_first_clock_including_the_page_margin() {
    let start = Clock {
        wall: 7,
        tick: Instant::now(),
    };
    let until = start.plus(VISIBLE_MS - COMMAND.ms);
    let before = start.plus(24 * 3_600_000 - 65_000 - 800 - 1);
    for civil in [true, false] {
        let mut q = Visible::default();
        q.offer(start, 1, until);
        q.trim(before, 1);
        assert_eq!(q.deadlines.len(), 1);
        let at = if civil {
            Clock {
                wall: until.wall,
                ..start
            }
        } else {
            Clock {
                tick: until.tick,
                ..start
            }
        };
        q.trim(at, 1);
        q.trim(start, 1);
        assert!(q.deadlines.is_empty());
        assert_eq!((q.expired, q.displaced), (1, 0));
        q.offer(at, 1, until);
        assert_eq!((q.deadlines.len(), q.expired), (0, 2));
    }
}

#[test]
fn rw28_stages_the_new_row_before_credit_and_never_resurrects_an_old_one() {
    // Small integer charges isolate the byte and slot inequalities.
    let charge = Charge {
        compact: 10,
        saved: 7,
    };
    let mut ledger = Ledger::new(
        100,
        Charges {
            command: charge,
            talk: charge,
        },
    );
    let now = Clock {
        wall: 0,
        tick: Instant::now(),
    };
    ledger.active = (5, 100);
    ledger.saved = 30;
    let n = ledger.fit(now, None);
    assert_eq!(n, 3);
    for t in 1..=3 {
        ledger.visible.offer(now, n, now.plus(t));
    }
    assert_eq!(ledger.fit(now, Some(10)), 2);
    assert_eq!(ledger.fit(now, Some(11)), 1);
    assert_eq!(ledger.fit(now, None), 3);
    assert_eq!(ledger.visible.deadlines.len(), 1);
    assert_eq!(ledger.visible.deadlines.front().unwrap().wall, 3);
    assert_eq!(
        (ledger.visible.peak_bytes, ledger.visible.displaced),
        (100, 2)
    );
    // The original free bytes may not fund extra rows.
    ledger.active = (3, 60);
    ledger.saved = 9;
    assert_eq!(ledger.fit(now, None), 0);
    ledger.visible.offer(now, 0, now.plus(5));
    assert_eq!(ledger.fit(now, None), 0);
    assert_eq!(ledger.visible.displaced, 4);
    // At 8191 rows an ordinary insertion reclaims the final slot.
    ledger.active = (8191, 90);
    ledger.saved = 30;
    assert_eq!(ledger.fit(now, None), 1);
    ledger.visible.offer(now, 1, now.plus(6));
    assert_eq!(ledger.fit(now, Some(10)), 0);
    assert_eq!(ledger.visible.peak_rows, 8192);
    assert_eq!(ledger.visible.displaced, 5);
}

// A guard change in the real archive must invalidate the projection,
// including when just one of the two clocks advances.
#[tokio::test(start_paused = true)]
async fn rw28_visibility_matches_a_at_the_last_millisecond() -> Result<(), BrainError> {
    for civil in [true, false] {
        let dir = tempfile::tempdir()?;
        let brain = open(dir.path(), lane(COST)).await?;
        let clear = AmbientControlStatus::default();
        let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
        advance(Duration::from_secs(10)).await;
        let now = brain.now();
        let grant = session.renew(&clear, now).unwrap();
        admit(&brain, &mut session, &grant, 0, COMMAND);
        let name = ROOMS[COMMAND.room];
        let room = brain.review.scope.iter().position(|r| r == name).unwrap();
        let count = |at| {
            let mut state = brain.review.lock();
            let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
            a.page(room, name, 0, at).unwrap()["rows"]
                .as_array()
                .unwrap()
                .len()
        };
        let left = VISIBLE_MS - COMMAND.ms;
        if !civil {
            advance(Duration::from_millis(left - 1)).await;
        }
        assert_eq!(count(if civil { now + left - 1 } else { now }), 1);
        if !civil {
            advance(Duration::from_millis(1)).await;
        }
        assert_eq!(count(if civil { now + left } else { now }), 0);
        brain.shutdown();
    }
    Ok(())
}
