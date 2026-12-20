//! Reconcile simulated RPC completions with the private archive before reporting.
use super::*;

pub(super) fn verify(
    brain: &Brain,
    clips: &[Clip],
    calls: &[Call],
    arrivals: &[Instant],
) -> Vec<Option<String>> {
    for pair in calls.windows(2) {
        assert!(
            pair[1].start >= pair[0].start + rw5::minimum() || rw24::certified(&pair[0], &pair[1])
        );
        if !overlap::enabled() {
            assert!(pair[1].start >= pair[0].end);
        }
    }
    if overlap::enabled() {
        overlap::verify(calls);
    }
    for c in calls {
        assert!(c.start >= arrivals[c.row]);
        for (clip, at) in clips.iter().zip(arrivals) {
            if clip.kind != CUT && *at <= c.start {
                assert!(c.start >= *at + IDLE);
            }
        }
    }

    let mut state = brain.review.lock();
    let window = state.window.as_mut().unwrap();
    let mut out = CommandReviewStatus::default();
    window.summarize(&mut out);
    assert_eq!((out.archive_evicted, out.archive_skipped), (0, 0));
    let finished = |i: usize, stage: usize| {
        calls
            .iter()
            .filter(|c| c.row == i && c.stage == stage && c.result == "done")
            .count()
    };
    let missed_padding: usize = clips
        .iter()
        .enumerate()
        .map(|(i, c)| c.jobs(0) - finished(i, 0))
        .sum();
    assert_eq!(out.errors as usize, missed_padding);
    assert_eq!(
        out.compared as usize,
        (0..clips.len()).filter(|&i| finished(i, 0) == 2).count()
    );

    let archive = window.archive.as_mut().unwrap();
    let mut seen = vec![false; clips.len()];
    let mut failures = vec![None; clips.len()];
    // A basic page intentionally hides all signal trials for follow-ups.
    let detail = if clips.iter().any(|clip| clip.kind == FOLLOW) {
        archive::Detail::TurnSignals
    } else {
        archive::Detail::Basic
    };
    for (room, name) in brain.review.scope.iter().enumerate() {
        let page = archive
            .private_page(room, name, 0, brain.now(), detail)
            .unwrap();
        for row in page["rows"].as_array().unwrap() {
            let i = row["index"].as_u64().unwrap() as usize - 1;
            assert!(!std::mem::replace(&mut seen[i], true));
            assert_eq!(row["kind"], clips[i].kind);
            assert_eq!(name, ROOMS[clips[i].room]);
            assert_eq!(row["duration_ms"], clips[i].ms);
            assert_eq!(row["check"], "done");
            assert_eq!(finished(i, 1), 1);
            let third = &row["evaluation"];
            let failure = third["third_failure"].as_str();
            assert!(matches!(
                failure,
                None | Some("interrupted" | "busy" | "timeout")
            ));
            failures[i] = failure.map(str::to_owned);
            assert_eq!(
                third["status"],
                if failure.is_some() {
                    "unavailable"
                } else {
                    "done"
                }
            );
            assert_eq!(finished(i, CPU), usize::from(failure.is_none()));
            let signals = row["signal_trials"].as_object().unwrap();
            assert_eq!(signals.len(), clips[i].jobs(3));
            assert!(
                signals
                    .values()
                    .all(|v| v["status"] == "done" || v["failure"] == "interrupted")
            );
            assert_eq!(
                signals.values().filter(|v| v["status"] == "done").count(),
                finished(i, 3)
            );
        }
    }
    assert!(seen.into_iter().all(|v| v));
    failures
}

fn distribution(mut ms: Vec<u64>) -> Value {
    ms.sort_unstable();
    let n = ms.len();
    let rank = |p: usize| ms.get((p * n).div_ceil(100).saturating_sub(1));
    json!({"n":n,"p50_ms":rank(50),"p95_ms":rank(95),"max_ms":ms.last()})
}

pub(super) fn stages(run: &Run, include: impl Fn(&Clip) -> bool) -> Value {
    let mut out = json!({});
    for (s, label) in STAGES.into_iter().enumerate() {
        let eligible = |i: usize| include(&run.clips[i]) && run.clips[i].jobs(s) > 0;
        let jobs: usize = run
            .clips
            .iter()
            .filter(|c| include(c))
            .map(|c| c.jobs(s))
            .sum();
        if jobs == 0 {
            continue;
        }
        let calls: Vec<_> = run
            .calls
            .iter()
            .filter(|c| c.stage == s && eligible(c.row))
            .collect();
        let mut first = Vec::new();
        let mut complete = Vec::new();
        let mut delayed = 0;
        let mut rows = 0;
        let mut timeout = 0;
        let mut terminal_busy = 0;
        for i in (0..run.clips.len()).filter(|&i| eligible(i)) {
            rows += 1;
            let elapsed = |t: Instant| (t - run.arrivals[i]).as_millis() as u64;
            let row = || calls.iter().copied().filter(move |c| c.row == i);
            if let Some(c) = row().next() {
                first.push(elapsed(c.start));
                delayed += usize::from(c.start >= run.cutoff);
            }
            let mut done = row().filter(|c| c.result == "done");
            if let Some(c) = done.nth(run.clips[i].jobs(s) - 1) {
                complete.push(elapsed(c.end));
            }
            if s == CPU {
                match run.failures[i].as_deref() {
                    Some("timeout") => timeout += 1,
                    Some("busy") => terminal_busy += 1,
                    _ => {}
                }
            }
        }
        let done = calls.iter().filter(|c| c.result == "done").count();
        let at_cut = calls
            .iter()
            .filter(|c| c.result == "done" && c.end < run.cutoff)
            .count();
        let spent: u64 = calls
            .iter()
            .filter(|c| c.result == "dropped")
            .map(|c| (c.end - c.start).as_millis() as u64)
            .sum();
        let unfinished = jobs - done;
        out[label] = json!({
            "rows":rows, "jobs":jobs, "calls":calls.len(),
            "done_at_cut":at_cut,"unfinished_at_cut":jobs-at_cut,
            "unstarted_rows_at_cut":rows-first.len()+delayed,
            "first":distribution(first),"complete":distribution(complete),
            "done_after_drain":done, "discarded":unfinished,
            "timeout":timeout, "terminal_busy":terminal_busy,
            "terminal_interrupted":unfinished-timeout-terminal_busy,
            "busy_replies":calls.iter().filter(|c| c.result=="busy").count(),
            "dropped_calls":calls.iter().filter(|c| c.result=="dropped").count(),
            "dropped_ms":spent
        });
    }
    out
}

pub(super) fn summary(run: &Run, shape: &str, period: u64, cpu: u64, signal: u64) -> Value {
    let mut report = json!({
        "schema":"rw3-v1","shape":shape,"period_s":period,"cpu_ms":cpu,"signal_ms":signal,
        "clips":run.clips.len(),"overall":stages(run,|_|true),
        "by_class":{},"by_room":{}
    });
    for kind in [DIRECT, CUT, TALK] {
        report["by_class"][kind] = stages(run, |c| c.kind == kind);
    }
    for (room, name) in ROOMS.into_iter().enumerate() {
        report["by_room"][name] = stages(run, |c| c.room == room);
    }
    report
}
