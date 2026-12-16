//! RW9 only narrows RW7's task-scoped exception. No queue order or
//! scheduling predicate in the consumer changes.
use super::*;
use controls::{Event, witness_for};

mod rw10;

tokio::task_local! {
    static AMBIENT_ONLY: ();
}

pub(super) fn allowed(window: &Vault, now: u64, inserted: bool) -> bool {
    AMBIENT_ONLY
        .try_with(|_| {
            window.rw9_no_padding()
                && window
                    .archive
                    .as_ref()
                    .is_some_and(|a| a.rw9_ambient_only(now, inserted))
                && rw10::allowed(window, inserted)
        })
        .unwrap_or(true)
}

async fn run<T>(candidate: bool, work: impl Future<Output = T>) -> (T, usize) {
    AMBIENT_ONLY.scope((), trial(candidate, work)).await
}

#[tokio::test(start_paused = true)]
async fn rw9_only_the_ambient_append_to_ambient_cpu_can_finish() -> Result<(), BrainError> {
    witnesses().await
}

async fn witnesses() -> Result<(), BrainError> {
    for kind in [DIRECT, TALK] {
        for event in [
            Event::Append,
            Event::LiveBefore,
            Event::LiveAfter,
            Event::Pause,
            Event::Forget,
            Event::Evict,
            Event::Expire,
            Event::FreshStatus,
            Event::StatusExpiry,
            Event::PageExpiry,
            Event::AnnotationExpiry,
            Event::RejectedAfterPurge,
        ] {
            for candidate in [false, true] {
                let (interrupted, shifted) = run(candidate, witness_for(event, kind)).await;
                let exception = kind == TALK && candidate;
                let finish = event == Event::FreshStatus || (exception && event == Event::Append);
                assert_eq!(interrupted?, !finish, "{kind} {event:?} {candidate}");
                let eligible = matches!(
                    event,
                    Event::Append
                        | Event::LiveBefore
                        | Event::LiveAfter
                        | Event::Pause
                        | Event::Forget
                );
                assert_eq!(
                    shifted,
                    usize::from(exception && eligible),
                    "{kind} {event:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn rw9_both_paddings_and_a_retry_must_finish_even_without_an_archive_row() {
    let mut v = Vault::new(0).unwrap();
    assert!(v.rw9_no_padding());
    let id = utterance_id(0);
    v.save(&id, &command().pcm_f32le, "ensayo", 10_000).unwrap();
    assert!(!v.rw9_no_padding());
    let a = v.next("es").unwrap();
    v.score(a.id, a.profile, false);
    assert!(!v.rw9_no_padding());
    let b = v.next("es").unwrap();
    v.interrupted(b.id, b.profile);
    assert!(!v.rw9_no_padding());
    let retry = v.next("es").unwrap();
    assert_eq!((retry.id, retry.profile), (b.id, b.profile));
    v.score(retry.id, retry.profile, true);
    assert!(v.rw9_no_padding());
    v.forget(&id);
    assert!(!v.rw9_no_padding());
}

fn mixed(shape: &str, period: u64) -> (Vec<Clip>, u64) {
    let cycle: &[(&'static str, u64)] = match shape {
        "return" => &[(TALK, 0), (TALK, 7), (DIRECT, 8), (CUT, 9)],
        "surge" => &[
            (TALK, 0),
            (TALK, 0),
            (TALK, 0),
            (TALK, 0),
            (TALK, 10),
            (TALK, 10),
            (DIRECT, 16),
            (DIRECT, 16),
        ],
        _ => unreachable!(),
    };
    let arrivals = (0..24)
        .map(|i| {
            let group = i / cycle.len();
            let (kind, offset) = cycle[i % cycle.len()];
            let mut clip = Clip::new(i, kind, period * group as u64 + offset);
            clip.room = (i + group) % ROOMS.len();
            clip
        })
        .collect();
    (arrivals, 24 / cycle.len() as u64 * period)
}

#[tokio::test(start_paused = true)]
async fn rw9_parked_wakeup_and_live_return_after_an_append() -> Result<(), BrainError> {
    parked().await
}

async fn parked() -> Result<(), BrainError> {
    for candidate in [false, true] {
        let plan = vec![Clip::new(0, TALK, 2)];
        let (single, shifted) = run(candidate, simulate(plan, 35, 4300, 290, true)).await;
        let single = single?;
        assert_eq!(shifted, 0);
        assert_eq!(single.calls[0].start, single.arrivals[0] + IDLE);
        assert_eq!(single.calls.len(), 5);
        assert!(single.calls.iter().all(|c| c.result == "done"));
        let (clips, _) = mixed("return", 24);
        let (series, shifted) = run(
            candidate,
            simulate(clips[..4].to_vec(), 24, 4300, 290, true),
        )
        .await;
        let series = series?;
        assert_eq!(shifted, usize::from(candidate));
        let first = series.calls.iter().find(|c| c.stage == CPU).unwrap();
        assert_eq!((first.row, first.result), (0, "dropped"));
        assert_eq!(first.end, series.arrivals[1 + usize::from(candidate)]);
    }
    Ok(())
}

// Distinguish the work interrupted from the simultaneous cause. A diagnostic
// alone cannot cancel a pass. Multiple arrivals count as a single interruption.
fn cpu_drops(run: &Run) -> Value {
    let mut result = json!({});
    for kind in [DIRECT, CUT, TALK] {
        let mut talk = 0;
        let mut command = 0;
        let mut both = 0;
        for c in run
            .calls
            .iter()
            .filter(|c| c.stage == CPU && c.result == "dropped" && run.clips[c.row].kind == kind)
        {
            let arrived = |k| {
                run.clips
                    .iter()
                    .zip(&run.arrivals)
                    .any(|(clip, t)| clip.kind == k && c.end == *t)
            };
            match (arrived(TALK), arrived(DIRECT)) {
                (true, false) => talk += 1,
                (false, true) => command += 1,
                (true, true) => both += 1,
                (false, false) => panic!("unattributed CPU cancellation"),
            }
        }
        result[kind] = json!({"talk_only":talk,"command_only":command,"both":both});
    }
    result
}

struct Block {
    name: &'static str,
    schedules: Vec<(&'static str, u64)>,
    build: fn(&str, u64) -> (Vec<Clip>, u64),
    pairs: usize,
}

fn block(extra: bool) -> Block {
    if extra {
        Block {
            name: "mixed",
            schedules: vec![("return", 24), ("surge", 31)],
            build: mixed,
            pairs: 8,
        }
    } else {
        Block {
            name: "original",
            schedules: plans().collect(),
            build: calendar,
            pairs: 44,
        }
    }
}

async fn measure(plan: &Block, emit: impl FnMut(Value)) -> Result<report::Totals, BrainError> {
    measure_costs(plan, [4300, 5000], [290, 400], emit).await
}

async fn measure_costs(
    plan: &Block,
    cpu_ms: [u64; 2],
    signal_ms: [u64; 2],
    mut emit: impl FnMut(Value),
) -> Result<report::Totals, BrainError> {
    let mut totals = report::Totals::default();
    for &(shape, period) in &plan.schedules {
        let (clips, cutoff) = (plan.build)(shape, period);
        for cpu in cpu_ms {
            for signal in signal_ms {
                let arm = |b| run(b, simulate(clips.clone(), cutoff, cpu, signal, true));
                let reverse = signal == signal_ms[1];
                let first = arm(reverse).await;
                let second = arm(!reverse).await;
                let ((a, baseline), (b, redirects)) = if reverse {
                    (second, first)
                } else {
                    (first, second)
                };
                assert_eq!(baseline, 0);
                let (a, b) = (a?, b?);
                rw10::check_unchanged(&a, &b, redirects);
                let mut row = totals.compare(&a, &b, redirects, (shape, period, cpu, signal));
                row["block"] = json!(plan.name);
                row["cpu_cancellations_by_target"] = json!({"a":cpu_drops(&a),"b":cpu_drops(&b)});
                emit(row);
            }
        }
    }
    Ok(totals)
}

async fn curve(extra: bool, interrupted: bool) -> Result<bool, BrainError> {
    let plan = block(extra);
    let totals = measure(&plan, |mut row| {
        row["schema"] = json!("rw9-pair-v1");
        eprintln!("RW9={row}");
    })
    .await?;
    let mut sum = totals.summary(plan.pairs, interrupted);
    sum["schema"] = json!("rw9-summary-v1");
    sum["block"] = json!(plan.name);
    eprintln!("RW9={sum}");
    Ok(sum["reject"].as_bool().unwrap())
}

#[tokio::test(start_paused = true)]
#[ignore = "RW9 synthetic service curve; aggregate JSON only"]
async fn rw9_ambient_only_service_curve() -> Result<(), BrainError> {
    let interrupted = AMBIENT_ONLY.scope((), controls::rejected()).await?;
    let original = curve(false, interrupted).await?;
    let mixed = curve(true, interrupted).await?;
    eprintln!(
        "RW9={}",
        json!({"schema":"rw9-verdict-v1","original_reject":original,
        "mixed_reject":mixed,"reject":original || mixed})
    );
    Ok(())
}
