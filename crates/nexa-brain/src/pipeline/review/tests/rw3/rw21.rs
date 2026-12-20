//! RW21. Add virtual time to the existing CPU call on RW19's four-room
//! calendar. No extra dispatch, authority, native model or change to the chooser.
use super::*;
use rw19::{COMMAND, CPU_MS, SIGNAL_MS, calendar};

const SIGNAL: usize = 3;
const SLOW_MS: u64 = 6_006;
const CONTROL_ROWS: usize = 8;
const ROWS: usize = 44;
const EXTRAS: [u64; 8] = [0, 130, 180, 220, 350, 425, 650, 900];

#[derive(Clone, Copy)]
struct Load {
    extra_ms: u64,
    command_only: bool,
}

tokio::task_local! { static LOAD: Load; }

// The cost becomes visible only after the real consumer has picked its job.
// An interrupted attempt conservatively reserves its entire nominal CPU time.
pub(super) fn cost(base: u64, stage: usize, kind: &str) -> u64 {
    if stage == CPU
        && let Ok(load) = LOAD.try_with(|l| *l)
        && (!load.command_only || kind == DIRECT)
    {
        return base + load.extra_ms;
    }
    base
}

async fn calendar_run(rows: usize, period: u64, base: u64) -> Result<Run, BrainError> {
    simulate(
        calendar(period, rows),
        period * rows as u64,
        base,
        SIGNAL_MS,
        true,
    )
    .await
}

async fn exercise(rows: usize, period: u64, base: u64, load: Load) -> Result<Run, BrainError> {
    let run = LOAD.scope(load, calendar_run(rows, period, base)).await?;
    assert_eq!(cost(base, CPU, DIRECT), base);
    assert_eq!(run.clips[COMMAND].kind, DIRECT);
    assert_eq!(
        run.clips.iter().filter(|c| c.kind == TALK).count(),
        rows - 1
    );
    for c in &run.calls {
        let extra = if c.row == COMMAND || !load.command_only {
            load.extra_ms
        } else {
            0
        };
        let expected = [215, 215, base + extra, SIGNAL_MS][c.stage];
        assert_eq!(c.due - c.start, Duration::from_millis(expected));
    }
    Ok(run)
}

// Count work present in the calendar, not just the subset that got an RPC.
// metrics::verify independently checks every archived row after the drain.
#[derive(Default, serde::Serialize)]
struct Progress {
    jobs: [usize; 4],
    before: [usize; 4],
    late: [usize; 4],
    lost: [usize; 4],
    dropped: [usize; 4],
    busy: usize,
    command_before: [usize; 4],
    command_cpu_ms: Option<u128>,
    command_signals_ms: Option<u128>,
}

fn progress(run: &Run) -> Progress {
    let mut p = Progress::default();
    for clip in &run.clips {
        for (stage, total) in p.jobs.iter_mut().enumerate() {
            *total += clip.jobs(stage);
        }
    }
    let n = run.clips.len();
    assert_eq!(p.jobs, [2, n, n, n * 3 + 1]);
    p.lost = p.jobs;
    for c in &run.calls {
        match c.result {
            "done" => {
                p.lost[c.stage] -= 1;
                if c.end < run.cutoff {
                    p.before[c.stage] += 1;
                    p.command_before[c.stage] += usize::from(c.row == COMMAND);
                } else {
                    p.late[c.stage] += 1;
                }
            }
            "dropped" => {
                assert!(run.arrivals.contains(&c.end));
                p.dropped[c.stage] += 1;
            }
            "busy" => {
                assert_eq!(c.stage, CPU);
                p.busy += 1;
            }
            _ => panic!("unexpected synthetic outcome"),
        }
    }
    assert_eq!(p.lost[CPU], run.failures.iter().flatten().count());
    let finish = |stage| {
        run.calls
            .iter()
            .filter(|c| c.row == COMMAND && c.stage == stage && c.result == "done")
            .nth(run.clips[COMMAND].jobs(stage) - 1)
            .map(|c| (c.end - run.arrivals[COMMAND]).as_millis())
    };
    p.command_cpu_ms = finish(CPU);
    p.command_signals_ms = finish(SIGNAL);
    assert_eq!(p.command_cpu_ms.is_some(), run.failures[COMMAND].is_none());
    p
}

#[tokio::test(start_paused = true)]
async fn rw21_zero_cost_preserves_the_unscoped_trace() -> Result<(), BrainError> {
    let period = 10;
    let reference = calendar_run(CONTROL_ROWS, period, CPU_MS).await?;
    let p = progress(&reference);
    assert_eq!(p.lost, [0; 4]);
    assert!(p.command_cpu_ms.is_some() && p.command_signals_ms.is_some());
    let trace = |run: &Run| {
        let t = run.arrivals[0];
        run.calls
            .iter()
            .map(|c| (c.row, c.stage, c.start - t, c.due - t, c.end - t, c.result))
            .collect::<Vec<_>>()
    };
    for command_only in [true, false] {
        let run = exercise(
            CONTROL_ROWS,
            period,
            CPU_MS,
            Load {
                extra_ms: 0,
                command_only,
            },
        )
        .await?;
        assert_eq!(trace(&run), trace(&reference));
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw21_only_real_completions_count_during_refill() -> Result<(), BrainError> {
    // Each idle gap is 5 s. 4,360 + 650 ms cannot fit even as the first job.
    // Verify the conversation control still runs with a selective surcharge.
    for command_only in [true, false] {
        let run = exercise(
            CONTROL_ROWS,
            10,
            CPU_MS,
            Load {
                extra_ms: 650,
                command_only,
            },
        )
        .await?;
        let p = progress(&run);
        assert_eq!(p.command_before[CPU], 0);
        assert_eq!(p.before[CPU] > 0, command_only);
        assert!(p.late[CPU] > 0);
        assert!(p.dropped[CPU] > 0);
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
#[ignore = "RW21 synthetic load sweep; fixed costs and aggregate counts only"]
async fn rw21_measured_pair_pressure() -> Result<(), BrainError> {
    // Fixed costs, not a joint latency distribution. 130/180/220 ms bracket
    // warm synthetic pair timings. 900 ms stresses every attempt, not a
    // once-per-process cold load. RW19 contains one direct order, no follow-up.
    for base in [CPU_MS, SLOW_MS] {
        for period in [10, 12, 14] {
            let reference = calendar_run(ROWS, period, base).await?;
            for extra_ms in EXTRAS {
                for command_only in [true, false] {
                    let load = Load {
                        extra_ms,
                        command_only,
                    };
                    let run = exercise(ROWS, period, base, load).await?;
                    let p = progress(&run);
                    // RW5 aligns arrivals and compares only completed rows for
                    // latency. Missing in both arms is a separate denominator.
                    let paired = rw5::paired_pressure(&reference, &run);
                    // CPU first in an otherwise empty gap. A delivery wins a tie.
                    let spare =
                        period as i64 * 1000 - IDLE.as_millis() as i64 - (base + extra_ms) as i64;
                    if spare <= 0 {
                        assert_eq!(p.command_before[CPU], 0);
                        if !command_only {
                            assert_eq!(p.before[CPU], 0);
                        }
                    }
                    let row = json!({
                        "base_ms":base, "period_s":period, "extra_ms":extra_ms,
                        "command_only":command_only, "second_margin_ms":spare - 215,
                        "signal_margin_ms":spare - SIGNAL_MS as i64, "progress":p,
                        "stages":STAGES, "command_failure":run.failures[COMMAND],
                        "paired_cpu":paired["cpu"], "paired_signals":paired["signal"],
                        "drain_ms":paired["pressure"]["b"]["drain_ms"],
                    });
                    eprintln!("RW21={row}");
                }
            }
        }
    }
    Ok(())
}
