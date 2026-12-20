//! RW23. Isolate the real signal selector with synthetic ambient arrivals
//! and a fixed number of available slots. No inference or speech access.
mod guards;
mod measure;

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
    Fixed,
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
    preempted: [usize; 3],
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

async fn run(plan: Plan, count: usize, reference: bool) -> Vec<Row> {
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
            // The first six grants are the original selector. Keep this
            // test-only control out of the two optional positions.
            if reference {
                a.order.ambient_variant_position = 0;
            }
            let job = a.next_work("es", at, expiry).unwrap();
            let Purpose::Signal(ticket) = job.purpose else {
                panic!("expected signal")
            };
            assert!(a.signal_current(job.id, ticket, at));
            let id = job.id as usize;
            let rec = &mut rows[id - 1];
            let profile = (0..3)
                .find(|&s| rec.done[s].is_none() && rec.preempted[s] < 3)
                .unwrap();
            calls += 1;
            let first = rec.preempted[profile] == 0;
            let interrupt = match plan {
                Plan::Interrupt => first && id == RETRY && profile == 1,
                // Storm protects retries. Fixed interrupts the same 144
                // grants in both arms, including any retried RPC.
                Plan::Storm => first && profile > 0 && calls % 5 == 0,
                Plan::Fixed => calls % 20 == 0,
                _ => false,
            };
            if interrupt {
                dropped += 1;
                rec.preempted[profile] += 1;
                let cause = if matches!(plan, Plan::Storm | Plan::Fixed) && calls % 40 == 0 {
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
                if !interrupt {
                    "done"
                } else if rec.preempted[profile] == 3 {
                    "unavailable"
                } else {
                    "pending"
                }
            );
            advance(Duration::from_secs(1)).await;
        }
        if tick + 1 == FIRST || tick + 1 == count {
            measure::report(reference, plan, &rows, &a, now + 15_000 + grants * 1_000);
        }
        advance(Duration::from_secs(45 - grants)).await;
    }
    assert_eq!((a.skipped, a.evicted, a.unreadable), (0, 0, 0));
    match plan {
        Plan::Storm => assert!(dropped >= 100),
        Plan::Fixed => assert_eq!(dropped, 144),
        _ => assert_eq!(dropped, usize::from(matches!(plan, Plan::Interrupt))),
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
    assert_eq!(closed.iter().sum::<usize>(), 28);
    eprintln!("RW23 mixed windows={WINDOWS} neutral={neutral} closed={closed:?}");
    assert!(closed.iter().all(|&n| n > 0));
}

#[tokio::test(start_paused = true)]
async fn rw23_without_backlog_the_three_views_still_run_in_order() {
    let spare = run(Plan::Spare, 80, false).await;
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
        Plan::Fixed,
        Plan::Even,
        Plan::Late,
        Plan::Grouped,
        Plan::Interrupt,
        Plan::Storm,
        Plan::Wider,
    ] {
        let old = run(plan, TOTAL, true).await;
        let rows = run(plan, TOTAL, false).await;
        measure::compare(plan, &old, &rows);
        if matches!(plan, Plan::Interrupt) {
            assert!(rows[RETRY - 1].done.iter().all(Option::is_some));
        }
        let counted =
            [0, 1, 2, 3].map(|room| rows[..FIRST].iter().filter(|r| r.room == room).count());
        assert_eq!(counted, [1_105, 65, 65, 65]);
        let from = rows[TOTAL - 720].arrived;
        for room in 0..4 {
            all_rooms &= rows.iter().any(|r| {
                r.room == room && r.done[1].is_some() && r.done[2].is_some_and(|t| t >= from)
            });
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
