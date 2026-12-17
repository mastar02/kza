//! Replay only synthetic inputs. Count eligible scheduler slots, not seconds
//! or decoder throughput. Never exercise a model or an action API here.
#![allow(clippy::unwrap_used)]
use super::{incomplete, signal_trials as trials, *};
use crate::pipeline::review::{Purpose, Work};

const NOW: u64 = 14_000;

fn ambient(a: &mut Archive, n: u64) {
    let u = clip(100 + n, 13_000, K::Ambient);
    assert!(a.insert(0, 1_000, &u, NOW, Some(speech(&[]))));
}

fn diagnostic(a: &mut Archive) -> u64 {
    assert!(a.insert_incomplete(0, 1_000, &incomplete::meta(1), &incomplete::bytes(), NOW));
    a.rows.back().unwrap().index
}

// One result per idle opportunity. Leave no retry pending, even when a
// transcript fails. Every non-published clip must stay unprompted.
fn step(a: &mut Archive) -> Option<(u64, SttMode)> {
    let expiry = a.next_deadline(NOW, Instant::now()).unwrap();
    let Work { id, purpose, input } = a.next_work("es", NOW, expiry)?;
    let mode = input.mode();
    let request = a.rows.iter().find(|r| r.index == id).unwrap().request();
    assert_eq!(
        !input.hotwords.is_empty(),
        request && mode == SttMode::Ambient
    );
    match purpose {
        Purpose::Transcript => a.finish(id, Err(Failure::Quality)),
        Purpose::Comparison => a.finish_comparison(
            id,
            Ok(&TranscribeResponse {
                model_id: comparison::MODEL.into(),
                ..response("frase de prueba")
            }),
        ),
        Purpose::Signal(ticket) => {
            assert!(a.signal_current(id, ticket, NOW));
            a.finish_signal(id, ticket, Ok(&trials::result("frase de prueba")));
        }
        Purpose::Padding { .. } => panic!("not an archive job"),
    }
    Some((id, mode))
}

#[test]
fn continuous_ambient_input_cannot_block_command_comparisons() {
    use SttMode::{Ambient, Review, SignalTrial};
    // A short queue that never empties, then an existing backlog with
    // older ambient rows ahead of the diagnostic. Replenish before every
    // decision, including the ones that perform a long comparison.
    let positions = [0, 8].map(|backlog| {
        let mut a = Archive::new().unwrap();
        assert!(a.insert(0, 1_000, &trials::paired(1, K::Command), NOW, None));
        for n in 0..backlog {
            ambient(&mut a, n);
        }
        let incomplete_id = diagnostic(&mut a);
        let mut seen = Vec::new();
        for n in backlog..backlog + 32 {
            ambient(&mut a, n);
            seen.push(step(&mut a).unwrap());
        }
        let slots = [1, incomplete_id].map(|id| {
            seen.iter()
                .enumerate()
                .filter_map(|(n, &(row, _))| (row == id).then_some(n + 1))
                .collect::<Vec<_>>()
        });
        assert!(
            seen.iter()
                .any(|&(id, mode)| id != 1 && id != incomplete_id && mode == Ambient)
        );
        // Stop the producer and drain. The total number of jobs per row
        // must stay unchanged, including after a failed short pass.
        for _ in seen.len()..2 * a.rows.len() + 6 {
            seen.push(step(&mut a).unwrap());
        }
        assert!(step(&mut a).is_none());
        for row in &a.rows {
            let jobs: Vec<_> = seen
                .iter()
                .filter_map(|&(id, mode)| (id == row.index).then_some(mode))
                .collect();
            if row.session.is_some() {
                assert_eq!(jobs, [Ambient, Review]);
            } else {
                assert_eq!(
                    jobs,
                    [Ambient, Review, SignalTrial, SignalTrial, SignalTrial]
                );
            }
            assert!(row.comparison.check == Check::Done);
        }
        slots
    });
    // All five jobs for each request must already have run before the
    // producer stops. A successful drain alone would hide starvation.
    eprintln!("32 slots per stream, [published, incomplete]: {positions:?}");
    assert!(positions.iter().flatten().all(|slots| slots.len() == 5));
}

#[test]
fn every_fresh_neutral_precedes_variants_of_an_older_clip() {
    let mut a = Archive::new().unwrap();
    for id in [1, 2] {
        trials::insert(&mut a, &trials::paired(id, K::Command));
    }
    let id = diagnostic(&mut a);
    // Stage the last two primary passes directly to isolate signal ordering.
    assert_eq!(a.next("es").unwrap().0, id);
    a.finish(id, Err(Failure::Quality));
    assert_eq!(a.comparison(NOW).unwrap().0, id);
    a.finish_comparison(id, Err(Failure::Quality));
    let first = [(); 3].map(|()| step(&mut a).unwrap());
    assert_eq!(first, [1, 2, id].map(|row| (row, SttMode::SignalTrial)));
    for row in trials::page(&mut a)["rows"].as_array().unwrap() {
        let views = &row["signal_trials"];
        assert_eq!(views["neutral"]["status"], "done");
        assert_eq!(views["peak"]["status"], "pending");
        assert_eq!(views["hp100"]["status"], "pending");
    }
}

#[test]
fn fresh_commands_at_every_slot_leave_room_for_background_and_diagnostics() {
    use SttMode::{Ambient, Review, SignalTrial};
    let mut a = Archive::new().unwrap();
    let diagnostic = diagnostic(&mut a);
    let mut seen = Vec::new();
    // Keep both producers active for two consecutive windows. Neither a
    // one-off ambient read nor a final drain demonstrates regular progress.
    for n in 0..96 {
        if n % 4 == 0 {
            ambient(&mut a, n);
        }
        assert!(a.insert(0, 1_000, &trials::paired(1_000 + n, K::Command), NOW, None));
        seen.push(step(&mut a).unwrap());
    }
    let turns = |id| {
        seen.iter()
            .enumerate()
            .filter_map(|(n, &(row, _))| (id == row).then_some(n + 1))
            .collect::<Vec<_>>()
    };
    let first = turns(3);
    let incomplete = turns(diagnostic);
    for window in seen.as_chunks::<48>().0 {
        let mut counts = [0; 5];
        for &(id, mode) in window {
            let row = a.rows.iter().find(|row| row.index == id).unwrap();
            match (row.request(), mode) {
                (true, Ambient) => counts[0] += 1,
                (true, Review) => counts[1] += 1,
                (true, SignalTrial) => counts[2] += 1,
                (false, Ambient) if row.session.is_some() => counts[3] += 1,
                (false, Review) if row.session.is_some() => counts[4] += 1,
                _ => (),
            }
        }
        eprintln!(
            "48 mixed slots [command short, long, profiles, ambient short, long]: {counts:?}"
        );
        assert!(counts.iter().all(|&count| count > 0));
    }
    eprintln!("96 mixed slots, first command {first:?}, diagnostic {incomplete:?}");
    assert_eq!(first.len(), 5);
    assert_eq!(incomplete.len(), 5);
}

#[test]
fn ambient_signals_share_idle_slots_with_published_and_incomplete_reads() {
    use SttMode::{Ambient, Review, SignalTrial};
    let mut a = Archive::new().unwrap();
    let diagnostic = diagnostic(&mut a);
    let mut first = Vec::new();
    let mut incomplete = Vec::new();
    // Same pressure as the unpaired stream above. Pair every conversation,
    // then inspect dispatches before either producer stops. Count scheduler
    // opportunities only, independent of decode duration and wall time.
    for window in 0_u64..2 {
        let mut counts = [0; 6];
        for offset in 0..96 {
            let n = window * 96 + offset;
            if n.is_multiple_of(4) {
                let u = trials::paired(100 + n, K::Ambient);
                assert!(a.insert(0, 1_000, &u, NOW, Some(speech(&[]))));
            }
            assert!(a.insert(0, 1_000, &trials::paired(1_000 + n, K::Command), NOW, None));
            let (id, mode) = step(&mut a).unwrap();
            if id == diagnostic {
                incomplete.push(mode);
                continue;
            }
            let row = a.rows.iter().find(|row| row.index == id).unwrap();
            if id == 3 {
                assert!(row.request());
                first.push(mode);
            }
            let base = if row.request() { 0 } else { 3 };
            let stage = match mode {
                Ambient => 0,
                Review => 1,
                SignalTrial => 2,
                _ => panic!("unexpected mode"),
            };
            counts[base + stage] += 1;
        }
        eprintln!(
            "paired stream {window}, 96 slots [request short/long/views, conversation short/long/views]: {counts:?}"
        );
        assert!(counts.into_iter().all(|jobs| jobs > 0));
        assert!(counts[2] > counts[5]);
        let all = [Ambient, Review, SignalTrial, SignalTrial, SignalTrial];
        assert_eq!(first, all);
        assert_eq!(incomplete, all);
    }
}

#[test]
fn new_neutrals_cannot_exclude_variants_forever() {
    let mut a = Archive::new().unwrap();
    let mut ids = Vec::new();
    for id in 1..=12 {
        // Stage one new eligible clip before every signal decision.
        assert!(a.insert(0, 1_000, &trials::paired(id, K::Command), NOW, None));
        assert_eq!(a.next("es").unwrap().0, id);
        a.finish(id, Err(Failure::Quality));
        assert_eq!(a.comparison(NOW).unwrap().0, id);
        a.finish_comparison(id, Err(Failure::Quality));
        let (row, mode) = step(&mut a).unwrap();
        assert_eq!(mode, SttMode::SignalTrial);
        ids.push(row);
    }
    eprintln!("12 signal slots with constant arrivals: {ids:?}");
    assert_eq!(ids[..3], [1, 2, 3]);
    assert_eq!(ids.iter().filter(|&&id| id == 1).count(), 3);
}

// Complete preceding stages directly to offer exactly one fresh competitor
// for the selected class in every slot. Only the first job is interrupted.
fn compete(a: &mut Archive, mode: SttMode, n: u64) -> u64 {
    assert!(a.insert(0, 1_000, &trials::paired(n, K::Command), NOW, None));
    let (id, _) = a.next("es").unwrap();
    if n == 1 && mode == SttMode::Ambient {
        a.interrupted(id);
    } else {
        a.finish(id, Err(Failure::Operation));
    }
    if mode == SttMode::Ambient {
        return id;
    }
    let (id, _) = a.comparison(NOW).unwrap();
    if n == 1 && mode == SttMode::Review {
        a.defer_comparison(id, false);
    } else {
        a.finish_comparison(id, Err(Failure::Operation));
    }
    if mode == SttMode::Review {
        return id;
    }
    let (id, ticket, _) = trials::take(a);
    let failure = if n == 1 {
        Failure::Interrupted
    } else {
        Failure::Operation
    };
    a.finish_signal(id, ticket, Err(failure));
    id
}

#[test]
fn interrupted_work_yields_to_new_clips_without_being_excluded_by_them() {
    let positions = [SttMode::Ambient, SttMode::Review, SttMode::SignalTrial].map(|mode| {
        let mut a = Archive::new().unwrap();
        assert_eq!(compete(&mut a, mode, 1), 1);
        assert_eq!(compete(&mut a, mode, 2), 2);
        (3..=12).find(|&n| compete(&mut a, mode, n) == 1)
    });
    eprintln!("interrupted clip resumed [short, long, neutral]: {positions:?}");
    assert!(positions.iter().all(Option::is_some));
}

#[test]
fn only_a_fresh_command_can_take_an_early_long_slot_from_a_short_backlog() {
    // A due background rotation and a busy decoder can each change which
    // candidate wins. Neither can borrow the arriving command's fast path.
    let cases = [false, true].map(|busy| {
        let mut a = Archive::new().unwrap();
        let prior = if busy { 1 } else { 2 };
        for n in 1..=prior {
            assert!(a.insert(0, 1_000, &clip(n, 12_000, K::Command), NOW, None));
            assert_eq!(step(&mut a).unwrap(), (n, SttMode::Ambient));
            if busy {
                let expiry = a.next_deadline(NOW, Instant::now()).unwrap();
                let job = a.next_work("es", NOW, expiry).unwrap();
                assert!(matches!(job.purpose, Purpose::Comparison));
                a.defer_comparison(job.id, true);
            } else {
                assert_eq!(step(&mut a).unwrap(), (n, SttMode::Review));
            }
        }
        for n in 0..8 {
            ambient(&mut a, n);
        }
        let fresh = prior + 9;
        assert!(a.insert(0, 1_000, &clip(fresh, 12_000, K::Command), NOW, None));
        for shorts in 0..=5 {
            let (selected, mode) = step(&mut a).unwrap();
            if mode == SttMode::Review {
                return (fresh, selected, shorts);
            }
        }
        panic!("missed the scheduled comparison");
    });
    eprintln!("early long slot [fresh, selected, short jobs]: {cases:?}");
    assert!(
        cases
            .iter()
            .all(|&(fresh, selected, shorts)| selected == fresh || shorts == 5)
    );
}

#[test]
fn rw16_oldest_ambient_variant_has_a_turn_even_with_two_contested_rotations() {
    let mut a = Archive::new().unwrap();
    trials::insert(&mut a, &trials::paired(1, K::Ambient));
    assert_eq!(step(&mut a), Some((1, SttMode::SignalTrial)));
    // Isolate actual signal grants. Admit and qualify a later row before
    // every grant. Both original/variant and foreground/background rotations
    // remain contested. There is no claim about elapsed time or RPC retries.
    let mut positions = Vec::new();
    for slot in 1..=28 {
        let kind = if slot % 4 == 0 {
            K::Ambient
        } else {
            K::Command
        };
        let id = slot + 1;
        let u = trials::paired(id, kind);
        let talk = (kind == K::Ambient).then(|| speech(&[]));
        assert!(a.insert(0, 1_000, &u, NOW, talk));
        assert_eq!(a.next("es").unwrap().0, id);
        a.finish(id, Err(Failure::Quality));
        assert_eq!(a.comparison(NOW).unwrap().0, id);
        a.finish_comparison(id, Err(Failure::Quality));
        let (winner, mode) = step(&mut a).unwrap();
        assert_eq!(mode, SttMode::SignalTrial);
        let row = a.rows.iter().find(|r| r.index == winner).unwrap();
        assert_eq!(row.session.is_some(), slot % 4 == 0);
        if winner == 1 {
            positions.push(slot);
        }
    }
    // The first neutral already charged one original. Two more precede
    // peak. Three new originals can then precede hp100, but never four.
    assert_eq!(positions, [12, 28]);
}

#[tokio::test(start_paused = true)]
async fn rw16_each_clock_hides_only_its_own_row_before_the_shared_expiry() {
    // Vary just one clock on the first row. A 2 s shared reservation
    // still blocks both. One millisecond more can serve the second.
    for civil in [false, true] {
        for (ms, expected) in [
            (2000, None),
            (2001, Some(2)),
            (5000, Some(2)),
            (5001, Some(1)),
        ] {
            let mut a = Archive::new().unwrap();
            for id in [1, 2] {
                trials::insert(&mut a, &trials::paired(id, K::Command));
            }
            let clock = Instant::now();
            if civil {
                a.rows[0].until = NOW + ms;
            } else {
                a.rows[0].deadline = clock + Duration::from_millis(ms);
            }
            let expiry = a.next_deadline(NOW, clock).unwrap();
            assert_eq!(a.rows[0].on_page(0, 0, NOW), ms > 5000);
            let winner = a.next_signal(NOW, expiry).map(|w| w.id);
            assert_eq!(winner, expected, "civil={civil} ms={ms}");
        }
    }
}
