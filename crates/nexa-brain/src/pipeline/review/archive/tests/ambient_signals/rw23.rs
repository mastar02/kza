//! RW23. Isolate the real signal selector with synthetic ambient arrivals
//! and a fixed number of available slots. No inference or speech access.
use super::*;
use crate::pipeline::review::{COMPARISON_RPC, archive::signal_trials::acoustic_coverage};
use tokio::time::advance;

const FIRST: usize = 1_300;
const TOTAL: usize = 48 * 60;
const MIN: u64 = 60_000;
const RETRY: usize = 25; // A sparse room's second window, one-based.

#[derive(Clone, Copy, Debug)]
enum Plan {
    Even,
    Late,
    Grouped,
    Interrupt,
    Storm,
    Wider,
    Spare,
}

impl Plan {
    // All plans have the same totals at 1,300 arrivals. Late gives one
    // room a head start, then interleaves the others every sixteen rows.
    fn room(self, tick: usize) -> usize {
        let phase = match self {
            Self::Late if tick < 260 => return 0,
            Self::Late if tick < FIRST => (tick - 260) % 16,
            _ => tick % 20,
        };
        match phase {
            4 => 1,
            9 => 2,
            14 => 3,
            _ => 0,
        }
    }

    fn grants(self, tick: usize) -> u64 {
        match self {
            Self::Grouped => 5 * u64::from(tick % 5 == 4),
            Self::Wider => 2,
            Self::Spare => 3,
            _ => 1,
        }
    }
}

#[derive(Default)]
struct Row {
    room: usize,
    arrived: u64,
    done: [Option<u64>; 3],
    preempted: [bool; 3],
}

fn stage(a: &mut Archive, id: usize, room: usize, now: u64, kind: K) {
    let ambient = kind == K::Ambient;
    let mut u = if ambient {
        segment(id as u64, 10)
    } else {
        trial::paired(id as u64, kind)
    };
    u.room_id = format!("synthetic-{room}");
    u.audio_start_bound_unix_ms = now - u.pcm_f32le.len() as u64 / 64;
    u.captured_at_unix_ms = u.audio_start_bound_unix_ms + 80;
    assert!(a.insert(room, 1_000, &u, now, ambient.then(|| speech(&[]))));
    // Two terminal passes per arrival, independent of the signal budget.
    // Quality rejection makes no claim about the original speech.
    let (short, _) = a.next("es").unwrap();
    assert_eq!(short, id as u64);
    a.finish(short, Err(Failure::Quality));
    let (cpu, _) = a
        .comparison(now + COMPARISON_RPC.as_millis() as u64)
        .unwrap();
    assert_eq!(cpu, short);
    a.finish_comparison(cpu, Err(Failure::Quality));
    let row = a.rows.back().unwrap();
    assert_eq!(row.session.is_some(), ambient);
    assert!(row.signals.is_some());
}

fn report(plan: Plan, rows: &[Row], a: &Archive, now: u64) {
    let first_live = a.rows.front().unwrap().index as usize - 1;
    let stats = [0, 1, 2, 3].map(|room| {
        let in_room = |r: &&Row| r.room == room;
        let totals = [0, 1, 2].map(|slot| {
            let mut waits: Vec<_> = rows
                .iter()
                .filter(in_room)
                .filter_map(|r| r.done[slot].map(|at| (at - r.arrived) / 1000))
                .collect();
            waits.sort_unstable();
            let rank = |p: usize| waits.get((p * waits.len()).div_ceil(100).saturating_sub(1));
            let live = rows[first_live..].iter().filter(in_room);
            let served = live.clone().filter(|r| r.done[slot].is_some()).count();
            let mut pending: Vec<_> = live
                .filter(|r| r.done[slot].is_none())
                .map(|r| (now - r.arrived) / 1000)
                .collect();
            pending.sort_unstable();
            let attempts = rows
                .iter()
                .filter(in_room)
                .filter(|r| r.preempted[slot])
                .count();
            let recovered = rows
                .iter()
                .filter(in_room)
                .filter(|r| r.preempted[slot] && r.done[slot].is_some())
                .count();
            let recent = rows
                .iter()
                .filter(in_room)
                .filter(|r| r.done[slot].is_some_and(|t| now - t < 720 * MIN))
                .count();
            json!({"done":waits.len(),"p50_s":rank(50),"p95_s":rank(95),"live_done":served,
                "oldest_pending_s":pending.last(),"pending_median_s":pending.get(pending.len()/2),
                "preempted":attempts,"recovered":recovered,"done_last_12h":recent})
        });
        json!({"rows":rows.iter().filter(in_room).count(),
            "live":rows[first_live..].iter().filter(in_room).count(),
            "neutral":totals[0],"peak":totals[1],"hp100":totals[2]})
    });
    let row = json!({"plan":format!("{plan:?}"), "minutes":rows.len(),
        "expired":first_live, "rooms":stats});
    eprintln!("RW23={row}");
}

async fn run(plan: Plan, count: usize) -> Vec<Row> {
    let mut a = Archive::new().unwrap();
    let mut rows = Vec::new();
    let mut dropped = 0;
    let mut calls = 0;
    for tick in 0..count {
        let now = NOW + tick as u64 * MIN;
        let room = plan.room(tick);
        stage(&mut a, tick + 1, room, now, K::Ambient);
        rows.push(Row {
            room,
            arrived: now,
            ..Default::default()
        });
        let grants = plan.grants(tick);
        advance(Duration::from_secs(15)).await;
        for slot in 0..grants {
            let at = now + 15_000 + slot * 1_000;
            let expiry = a.next_deadline(at, Instant::now()).unwrap();
            let job = a.next_work("es", at, expiry).unwrap();
            let Purpose::Signal(ticket) = job.purpose else {
                panic!("expected signal")
            };
            assert!(a.signal_current(job.id, ticket, at));
            let id = job.id as usize;
            let rec = &mut rows[id - 1];
            let profile = rec.done.iter().position(Option::is_none).unwrap();
            calls += 1;
            let interrupt = !rec.preempted[profile]
                && match plan {
                    Plan::Interrupt => id == RETRY && profile == 1,
                    // Drop at most one attempt per variant, never the first view.
                    Plan::Storm => profile > 0 && calls % 5 == 0,
                    _ => false,
                };
            if interrupt {
                dropped += 1;
                rec.preempted[profile] = true;
                let cause = if matches!(plan, Plan::Storm) && calls % 10 == 0 {
                    Failure::Busy
                } else {
                    Failure::Interrupted
                };
                a.finish_signal(job.id, ticket, Err(cause));
            } else {
                a.finish_signal(job.id, ticket, Ok(&trial::result("ensayo")));
                rec.done[profile] = Some(at);
            }
            assert!(!a.signal_current(job.id, ticket, at));
            let row = &a.rows[(job.id - a.rows.front().unwrap().index) as usize];
            assert_eq!(row.index, job.id);
            assert_eq!(row.room, rec.room);
            assert!(row.on_page(rec.room, 0, at));
            // Validate the named profile with the text-free projection.
            let state = json!(acoustic_coverage(row).unwrap().0);
            assert_eq!(
                state[[0, 2, 3][profile]]["trial_state"],
                if interrupt { "pending" } else { "done" }
            );
            advance(Duration::from_secs(1)).await;
        }
        if tick + 1 == FIRST || tick + 1 == count {
            report(plan, &rows, &a, now + 15_000 + grants * 1_000);
        }
        advance(Duration::from_secs(45 - grants)).await;
    }
    assert_eq!((a.skipped, a.evicted, a.unreadable), (0, 0, 0));
    if matches!(plan, Plan::Storm) {
        assert!(dropped >= 100);
    } else {
        assert_eq!(dropped, usize::from(matches!(plan, Plan::Interrupt)));
    }
    assert_eq!(
        rows.iter().flat_map(|r| r.done).flatten().count() + dropped,
        calls
    );
    rows
}

// One direct request and one conversation per minute. Both have three
// views. No opposite channel is attached. Each four-grant window must
// still close the request and offer the fourth slot to the conversation.
#[tokio::test(start_paused = true)]
async fn rw23_sparse_rooms_get_a_complete_sample_without_costing_requests_or_first_views() {
    const WINDOWS: usize = 224;
    let mut a = Archive::new().unwrap();
    let mut rows = [[0; 2]; WINDOWS];
    let mut neutral = 0;
    let mut closed = [0; 4];
    for i in 0..WINDOWS {
        let now = NOW + i as u64 * MIN;
        let room = if i < 40 { 0 } else { Plan::Even.room(i) };
        stage(&mut a, 2 * i + 1, (room + 1) % 4, now, K::Command);
        stage(&mut a, 2 * i + 2, room, now, K::Ambient);
        advance(Duration::from_secs(15)).await;
        for slot in 0..4 {
            let at = now + 15_000 + 1_000 * slot;
            let expiry = a.next_deadline(at, Instant::now()).unwrap();
            let job = a.next_work("es", at, expiry).unwrap();
            let Purpose::Signal(ticket) = job.purpose else {
                panic!("expected signal")
            };
            assert!(a.signal_current(job.id, ticket, at));
            let index = job.id as usize - 1;
            let ambient = index % 2;
            let profile = &mut rows[index / 2][ambient];
            if slot < 3 {
                assert_eq!((index, *profile), (2 * i, slot as usize));
            } else {
                assert_eq!(ambient, 1);
                if i % 4 != 3 {
                    assert_eq!((index / 2, *profile), (neutral, 0));
                    neutral += 1;
                } else {
                    assert!(*profile > 0);
                }
                if *profile == 2 {
                    closed[a.rows[index].room] += 1;
                }
            }
            a.finish_signal(job.id, ticket, Ok(&trial::result("ensayo")));
            *profile += 1;
            advance(Duration::from_secs(1)).await;
        }
        advance(Duration::from_secs(41)).await;
    }
    assert!(rows.iter().all(|r| r[0] == 3));
    assert_eq!(neutral, 168);
    eprintln!("RW23 mixed windows={WINDOWS} neutral={neutral} closed={closed:?}");
    assert!(closed.iter().all(|&n| n > 0));
}

#[tokio::test(start_paused = true)]
async fn rw23_without_backlog_the_three_views_still_run_in_order() {
    let spare = run(Plan::Spare, 80).await;
    for r in spare {
        assert_eq!(
            r.done.map(|t| t.unwrap() - r.arrived),
            [15_000, 16_000, 17_000]
        );
    }
}

#[tokio::test(start_paused = true)]
#[ignore = "RW23 48-hour synthetic ambient backlog, aggregate coverage only"]
async fn rw23_ambient_service_under_unequal_room_pressure() {
    let mut all_rooms = true;
    for plan in [
        Plan::Even,
        Plan::Late,
        Plan::Grouped,
        Plan::Interrupt,
        Plan::Storm,
        Plan::Wider,
    ] {
        let rows = run(plan, TOTAL).await;
        let counted =
            [0, 1, 2, 3].map(|room| rows[..FIRST].iter().filter(|r| r.room == room).count());
        assert_eq!(counted, [1_105, 65, 65, 65]);
        let from = rows[TOTAL - 720].arrived;
        for room in 0..4 {
            all_rooms &= rows
                .iter()
                .any(|r| r.room == room && r.done[2].is_some_and(|t| t >= from));
        }
        if matches!(plan, Plan::Even | Plan::Interrupt) {
            let delay = rows[RETRY - 1]
                .done
                .map(|t| t.map(|t| t - rows[RETRY - 1].arrived));
            eprintln!("RW23 {plan:?} sparse_row_ms={delay:?}");
        }
    }
    assert!(all_rooms);
}
