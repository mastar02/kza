//! RW24. A synthetic serial handoff between a finished transcript and its
//! own CPU pass. The second live delivery wins a tie with the first CPU.
#[path = "rw24/guards.rs"]
mod guards;
#[path = "rw24/pressure.rs"]
mod pressure;
use super::*;

#[derive(Default)]
struct Trial {
    offer: Option<(String, u64, Instant)>,
    debt: Duration,
    grants: Vec<(u64, Instant, Instant)>,
}

tokio::task_local! { static TRIAL: RefCell<Trial>; }

pub(in crate::pipeline::review) fn offer(generation: &str, id: u64, after: Instant) {
    let _ = TRIAL.try_with(|t| {
        t.borrow_mut().offer = Some((generation.to_owned(), id, after));
    });
}

pub(in crate::pipeline::review) fn take(
    window: &mut Vault,
    generation: &str,
    now: u64,
    after: Instant,
    expiry: Instant,
    arm: impl FnOnce() -> bool,
) -> Option<Work> {
    TRIAL
        .try_with(|t| {
            let mut trial = t.borrow_mut();
            let (expected, id, due) = trial.offer.take()?;
            if due != after || expected != generation || after <= Instant::now() {
                return None;
            }
            let mut status = CommandReviewStatus::default();
            window.summarize(&mut status);
            if status.compared != status.retained || !arm() {
                return None;
            }
            let job = window.archive.as_mut()?.rw24_comparison(id, now, expiry)?;
            let at = Instant::now();
            trial.debt = after.saturating_duration_since(at);
            trial.grants.push((id, at, after));
            Some(job)
        })
        .ok()
        .flatten()
}

// Repay the entire lead before another dispatch, including after an
// interruption or Busy. Never advance a short RPC on the strength of
// this CPU having started or finished early.
pub(in crate::pipeline::review) fn settle(after: Instant) -> Instant {
    let debt = TRIAL
        .try_with(|t| std::mem::take(&mut t.borrow_mut().debt))
        .unwrap_or_default();
    if debt.is_zero() {
        after
    } else {
        after.max(Instant::now()) + debt
    }
}

pub(in super::super) fn certified(read: &Call, cpu: &Call) -> bool {
    TRIAL
        .try_with(|t| {
            read.stage == 1
                && read.result == "done"
                && cpu.stage == CPU
                && read.row == cpu.row
                && cpu.start == read.end
                && t.borrow().grants.contains(&(
                    read.row as u64 + 1,
                    cpu.start,
                    read.start + MIN_GAP,
                ))
        })
        .unwrap_or(false)
}

async fn candidate(
    future: impl Future<Output = Result<Run, BrainError>>,
) -> Result<Run, BrainError> {
    TRIAL
        .scope(RefCell::default(), async {
            let run = future.await?;
            let mut advances = 0;
            for (i, pair) in run.calls.windows(2).enumerate() {
                let (prev, next) = (&pair[0], &pair[1]);
                assert!(next.start >= prev.end);
                if next.start < prev.start + MIN_GAP {
                    assert!(certified(prev, next));
                    advances += 1;
                    if let Some(later) = run.calls.get(i + 2) {
                        let gap = if next.result == "busy" { IDLE } else { MIN_GAP };
                        let lead = prev.start + MIN_GAP - next.start;
                        assert!(later.start >= next.end.max(next.start + gap) + lead);
                    }
                }
            }
            assert_eq!(advances, TRIAL.with(|t| t.borrow().grants.len()));
            Ok(run)
        })
        .await
}

async fn compare(clips: Vec<Clip>) -> Result<(Run, Run), BrainError> {
    let test = || simulate(clips.clone(), 20, CPU_MS, SIGNAL_MS, true);
    let a = test().await?;
    let b = candidate(test()).await?;
    Ok((a, b))
}

fn cpu(run: &Run) -> &Call {
    run.calls.iter().find(|c| c.stage == CPU).unwrap()
}

fn gpu(run: &Run) -> Vec<(usize, usize, Duration)> {
    run.calls
        .iter()
        .filter(|c| c.stage != CPU)
        .map(|c| (c.row, c.stage, c.start - run.arrivals[0]))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn rw24_first_cpu_can_finish_in_a_five_second_window_after_its_own_read()
-> Result<(), BrainError> {
    let (a, b) = compare(vec![Clip::new(0, TALK, 0), Clip::new(1, TALK, 10)]).await?;
    for run in [&a, &b] {
        let read = &run.calls[0];
        let c = cpu(run);
        assert_eq!((read.stage, c.row, c.start >= read.end), (1, 0, true));
        assert_eq!(read.start - run.arrivals[0], IDLE);
        assert_eq!(read.end - read.start, Duration::from_millis(215));
        assert_eq!(c.due - c.start, Duration::from_millis(CPU_MS));
        eprintln!(
            "RW24 first_gap_ms={} outcome={} finish_margin_ms={}",
            (c.start - read.end).as_millis(),
            c.result,
            10_000 - (c.due - run.arrivals[0]).as_millis() as i64
        );
    }
    assert_eq!(cpu(&a).result, "dropped");
    assert_eq!(cpu(&a).end, a.arrivals[1]);
    assert_eq!(cpu(&b).result, "done");
    assert!(cpu(&b).end < b.arrivals[1]);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw24_isolated_command_advances_only_cpu_and_keeps_every_gpu_start()
-> Result<(), BrainError> {
    let (a, b) = compare(vec![Clip::new(0, DIRECT, 0)]).await?;
    assert_eq!(gpu(&a).len(), 7);
    assert_eq!(gpu(&a), gpu(&b));
    assert_eq!(a.calls.len(), b.calls.len());
    let start = |run: &Run| cpu(run).start - run.arrivals[0];
    assert_eq!(start(&a), IDLE + 3 * MIN_GAP);
    assert!(start(&b) < start(&a));
    Ok(())
}
