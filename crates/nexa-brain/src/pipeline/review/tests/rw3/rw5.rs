//! RW5. Keep the real consumer and isolate the one experimental release time
//! to this task. No fixture calendar or future inference latency enters ready().
mod pressure;
mod report;
use super::*;
use std::cell::Cell;

const SIGNAL: usize = 3;
const EARLY: Duration = Duration::from_millis(750);
const WINDOW: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Default)]
struct Trial {
    candidate: bool,
    live: bool,
    quick: Option<Instant>,
    advanced: Option<Instant>,
}

tokio::task_local! { static TRIAL: Cell<Trial>; }

pub(super) fn minimum() -> Duration {
    if TRIAL.try_with(|t| t.get().candidate).unwrap_or(false) {
        EARLY
    } else {
        MIN_GAP
    }
}

pub(super) fn record(c: &Call) {
    let _ = TRIAL.try_with(|cell| {
        let mut trial = cell.get();
        if trial.quick.is_some_and(|s| c.start < s + MIN_GAP) {
            trial.advanced = Some(c.start);
        }
        trial.quick = (c.stage == SIGNAL
            && c.result == "done"
            && c.end <= c.start + Duration::from_millis(400))
        .then_some(c.start);
        cell.set(trial);
    });
}

pub(in crate::pipeline::review) fn ready(
    state: &State,
    after: Instant,
    normal: Instant,
) -> Instant {
    let Ok(Trial {
        candidate: true,
        quick: Some(start),
        advanced,
        ..
    }) = TRIAL.try_with(Cell::get)
    else {
        return normal;
    };
    let early = start + EARLY;
    if after != start + MIN_GAP
        || normal != after
        || Instant::now() >= normal
        || advanced.is_some_and(|last| early < last + WINDOW)
    {
        return normal;
    }
    // Recheck the real queue on each wake, even if an incomplete arrival
    // added a non-signal job while the worker was already waiting.
    let Some(window) = &state.window else {
        return normal;
    };
    let mut pending = CommandReviewStatus::default();
    window.summarize(&mut pending);
    let rows = pending.saved_requests + pending.saved_segments;
    if rows > 0
        && pending.compared == pending.retained
        && pending.rechecked + pending.recheck_failed == rows
        && pending.comparison_completed + pending.comparison_failed == rows
    {
        early.max(state.last_live + IDLE)
    } else {
        normal
    }
}

pub(super) fn pulse(review: &Review, tick: u64) {
    if tick > 0 && tick.is_multiple_of(13) && TRIAL.try_with(|t| t.get().live).unwrap_or(false) {
        review.activity();
    }
}

// Use the same paired rows and rolling pressure windows without
// activating the RW5 release policy or applying its grid-level criteria.
pub(super) fn paired_pressure(a: &Run, b: &Run) -> Value {
    report::Totals::default().compare(a, b, false)
}

fn check(run: &Run, candidate: bool, live: bool) -> usize {
    let mut advanced = Vec::new();
    for w in run.calls.windows(2) {
        let (first, next) = (&w[0], &w[1]);
        if next.start < first.start + MIN_GAP {
            assert!(candidate);
            assert_eq!(
                (first.stage, next.stage, first.result),
                (SIGNAL, SIGNAL, "done")
            );
            assert!(first.end <= first.start + Duration::from_millis(400));
            assert!(next.start >= first.start + EARLY);
            advanced.push(next.start);
        }
    }
    assert!(advanced.windows(2).all(|w| w[1] >= w[0] + WINDOW));
    if live {
        for tick in (13..=run.clips.last().unwrap().due).step_by(13) {
            let at = run.arrivals[0] + Duration::from_secs(tick);
            for call in &run.calls {
                assert!(call.end <= at || call.start >= at + IDLE);
            }
        }
    }
    advanced.len()
}

fn four_rooms() -> Vec<Clip> {
    (0..72)
        .map(|i| {
            // Interleave the two full-frame classes. Direct durations must
            // differ by something other than the 160 ms padding difference.
            let n = i / 3;
            let mut c = Clip::new(n, [DIRECT, CUT, TALK][i % 3], (i / 4) as u64 * 30);
            c.room = i % 4;
            if c.kind != CUT {
                c.ms = 800 + 80 * (4 * (n / 2) + n % 2 + 2 * usize::from(c.kind == TALK)) as u64;
            }
            c
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn rw5_rechecks_the_backlog_before_releasing_a_shortened_wait() -> Result<(), BrainError> {
    for (candidate, cut, expected) in [
        (false, false, MIN_GAP),
        (true, false, EARLY),
        (true, true, MIN_GAP),
    ] {
        let mut clips = vec![Clip::new(0, DIRECT, 0)];
        if cut {
            // The first signal takes 12.30..12.70 s. An incomplete
            // arrives before the potential 13.05 s release.
            clips.push(Clip::new(1, CUT, 13));
        }
        let run = TRIAL
            .scope(
                Cell::new(Trial {
                    candidate,
                    ..Default::default()
                }),
                simulate(clips, 60, 4300, 400, true),
            )
            .await?;
        check(&run, candidate, false);
        let i = run.calls.iter().position(|c| c.stage == SIGNAL).unwrap();
        let start = run.calls[i].start;
        if cut {
            assert!(run.calls[i].end < run.arrivals[1] && run.arrivals[1] < start + EARLY);
        }
        assert_eq!(run.calls[i + 1].start - start, expected);
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
#[ignore = "RW5 paired synthetic service curve; aggregate JSON only"]
async fn rw5_paired_service_curve() -> Result<(), BrainError> {
    let mut all = report::Totals::default();
    let mut plans = grid();
    assert_eq!(plans.len(), 36);
    plans.extend([("four_rooms", 30, 4600, 400), ("live", 20, 4600, 400)]);
    for (index, (shape, period, cpu, signal)) in plans.into_iter().enumerate() {
        let live = shape == "live";
        let (clips, seconds) = if shape == "four_rooms" {
            (four_rooms(), 18 * period)
        } else {
            (
                arrivals(if live { "together" } else { shape }, period),
                24 * period,
            )
        };
        let arm = |candidate| {
            TRIAL.scope(
                Cell::new(Trial {
                    candidate,
                    live,
                    ..Default::default()
                }),
                simulate(clips.clone(), seconds, cpu, signal, true),
            )
        };
        let a = arm(false).await?;
        let b = arm(true).await?;
        check(&a, false, live);
        let advances = check(&b, true, live);
        let mut row = all.compare(&a, &b, index < 36);
        row["advances"] = json!(advances);
        row["a"] = metrics::summary(&a, shape, period, cpu, signal);
        row["b"] = metrics::summary(&b, shape, period, cpu, signal);
        eprintln!("RW5={row}");
    }
    eprintln!("RW5_TOTAL={}", all.finish());
    Ok(())
}
