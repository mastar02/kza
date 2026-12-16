//! RW7. A task-scoped counterfactual for an append during a CPU review.
//! The queue, clocks, quotas, idle checks and interrupt channel stay live.
use super::*;
use std::cell::Cell;

mod controls;
mod report;
mod rw9;

tokio::task_local! {
    static DEFERRED: Cell<usize>;
}

fn eligible(window: &Vault, now: u64, inserted: bool) -> Option<usize> {
    let archive = window.archive.as_ref()?;
    if window.closed.is_cancelled()
        || !archive.rw7_running(now)
        || !rw9::allowed(window, now, inserted)
        || window.next_expiry(now)? <= Instant::now() + COMPARISON_RPC
    {
        return None;
    }
    Some(archive.retained_rows())
}

pub(in crate::pipeline::review) fn before(
    window: &Vault,
    capture: &Capture<'_>,
    now: u64,
) -> Option<usize> {
    if !matches!(capture, Capture::Conversation(..)) {
        return None;
    }
    DEFERRED.try_with(|_| eligible(window, now, false)).ok()?
}

pub(in crate::pipeline::review) fn deferred(
    window: &Vault,
    before: Option<usize>,
    now: u64,
) -> bool {
    // Check under the original store lock. Even a single eviction rules
    // out a pure append. Never drain an earlier pending change.
    let Some(count) = before else {
        return false;
    };
    if eligible(window, now, true) != Some(count + 1) {
        return false;
    }
    DEFERRED.with(|n| n.set(n.get() + 1));
    true
}

async fn trial<T>(candidate: bool, work: impl Future<Output = T>) -> (T, usize) {
    if !candidate {
        return (work.await, 0);
    }
    DEFERRED
        .scope(Cell::new(0), async {
            let output = work.await;
            (output, DEFERRED.with(Cell::get))
        })
        .await
}

fn calendar(shape: &str, period: u64) -> (Vec<Clip>, u64) {
    let group = match shape {
        "talk" => 1,
        "quartets" => 4,
        _ => return (arrivals(shape, period), 24 * period),
    };
    let clips = (0..24)
        .map(|i| Clip::new(i, TALK, (i as u64 / group) * period))
        .collect();
    (clips, 24 / group * period)
}

fn plans() -> impl Iterator<Item = (&'static str, u64)> {
    ["even", "together", "burst"]
        .into_iter()
        .flat_map(|shape| [6, 10, 20].map(|period| (shape, period)))
        .chain([("talk", 9), ("quartets", 9)])
}

#[tokio::test(start_paused = true)]
#[ignore = "RW7 synthetic paired service curve; aggregate JSON only"]
async fn rw7_ambient_service_curve() -> Result<(), BrainError> {
    let purge_interrupted = controls::rejected().await?;
    let mut totals = report::Totals::default();
    for (shape, period) in plans() {
        let (clips, cutoff) = calendar(shape, period);
        for cpu in [4300, 5000] {
            for signal in [290, 400] {
                let run = |b| trial(b, simulate(clips.clone(), cutoff, cpu, signal, true));
                let reverse = signal == 400;
                let first = run(reverse).await;
                let second = run(!reverse).await;
                let ((a, baseline), (b, redirected)) = if reverse {
                    (second, first)
                } else {
                    (first, second)
                };
                assert_eq!(baseline, 0);
                let result = totals.compare(&a?, &b?, redirected, (shape, period, cpu, signal));
                eprintln!("RW7={result}");
            }
        }
    }
    eprintln!("RW7={}", totals.finish(purge_interrupted));
    Ok(())
}
