//! Reconcile actual row states with aggregate RW25 and successful calls.
//! Only synthetic ordinal positions are paired. No transcript, room, row
//! index or microphone data leaves the fixture.
use super::*;
use std::ops::Range;

pub(super) struct Input {
    pub(super) clip: Clip,
    pub(super) peer: bool,
}

#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub(super) struct Checks {
    done: [usize; 4],
    pending: [usize; 4],
    failed: [bool; 4],
}

impl Checks {
    fn add(&mut self, stage: usize, state: &Value) {
        match state.as_str().unwrap() {
            "done" => self.done[stage] += 1,
            "pending" => self.pending[stage] += 1,
            "unavailable" => self.failed[stage] = true,
            _ => panic!("unknown review state"),
        }
    }

    fn pending(&self) -> bool {
        self.pending.iter().any(|&count| count > 0)
    }
    fn failed(&self) -> bool {
        self.failed.contains(&true)
    }
    fn complete(&self) -> bool {
        !self.pending() && !self.failed()
    }

    // RW28 never treats an absent or partial observation as a success.
    pub(super) fn finished_command(&self, input: &Input) -> bool {
        input.clip.kind == DIRECT
            && self.complete()
            && self.done == [0, 1, 1, 3 + usize::from(input.peer)]
    }
}

// Read exactly the requested contiguous range. Before each insertion only
// the two oldest published rows can leave. Each final snapshot also walks
// every page of every remaining room, with the real per-page cursor.
pub(super) fn read(brain: &Brain, inputs: &[Input], range: Range<usize>) -> Vec<(Instant, Checks)> {
    let mut state = brain.review.lock();
    let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
    let mut seen = vec![None; range.len()];
    let at = Instant::now();
    for (room, name) in brain.review.scope.iter().enumerate() {
        if !inputs[range.clone()]
            .iter()
            .any(|i| ROOMS[i.clip.room] == name)
        {
            continue;
        }
        let mut before = range.end as u64 + 1;
        loop {
            let page = a.page(room, name, before, brain.now()).unwrap();
            let rows = page["rows"].as_array().unwrap();
            for r in rows {
                let index = r["index"].as_u64().unwrap();
                assert!(index > 0 && index < before);
                before = index;
                let i = index as usize - 1;
                if i < range.start {
                    break;
                }
                let input = &inputs[i];
                assert!(name == ROOMS[input.clip.room] && r["kind"] == input.clip.kind);
                assert_eq!(r["duration_ms"], input.clip.ms);
                let mut checks = Checks::default();
                checks.add(1, &r["check"]);
                checks.add(CPU, &r["evaluation"]["status"]);
                let views = r["signal_trials"].as_object().unwrap();
                assert_eq!(views.contains_key("other_neutral"), input.peer);
                assert_eq!(views.len(), 3 + usize::from(input.peer));
                for view in views.values() {
                    checks.add(3, &view["status"]);
                }
                assert!(seen[i - range.start].replace((at, checks)).is_none());
            }
            if before <= range.start as u64 + 1 || !rows.last().is_some_and(|v| v["older"] == true)
            {
                break;
            }
        }
    }
    seen.into_iter().map(Option::unwrap).collect()
}

#[derive(PartialEq, Eq)]
struct Outcome {
    command: bool,
    peer: bool,
    evicted: bool,
    age_ms: u64,
    checks: Checks,
    comparison_ms: Option<u64>,
    completion_ms: Option<u64>,
}

pub(super) struct Snapshot {
    rows: Vec<Outcome>,
    pub(super) summary: Value,
}

impl Snapshot {
    pub(super) fn same_rows(&self, other: &Self) -> bool {
        self.rows == other.rows
    }

    pub(super) fn paired(&self, other: &Self) -> Value {
        assert_eq!(self.rows.len(), other.rows.len());
        let mut out = json!({});
        for (command, name) in [(true, DIRECT), (false, TALK)] {
            let mut peer_added = 0;
            let mut peer_lost = 0;
            let mut cpu_gains = 0;
            let mut cpu_losses = 0;
            let mut gains = 0;
            let mut losses = 0;
            let mut rescued = 0;
            let mut carried = 0;
            let mut slower = 0;
            let mut faster = 0;
            let mut comparable = 0;
            for (a, b) in self.rows.iter().zip(&other.rows) {
                assert_eq!(a.command, b.command);
                if a.command != command {
                    continue;
                }
                cpu_gains += usize::from(a.comparison_ms.is_none() && b.comparison_ms.is_some());
                cpu_losses += usize::from(a.comparison_ms.is_some() && b.comparison_ms.is_none());
                // A newly admitted peer also adds a signal job. Compare
                // whole-row completion only on identical obligations.
                if a.peer == b.peer {
                    gains += usize::from(!a.checks.complete() && b.checks.complete());
                    losses += usize::from(a.checks.complete() && !b.checks.complete());
                    if a.evicted && a.checks.pending() {
                        rescued += usize::from(b.checks.complete());
                        carried += usize::from(!b.evicted && b.checks.pending());
                    }
                } else {
                    peer_added += usize::from(b.peer);
                    peer_lost += usize::from(a.peer);
                }
                if let (Some(left), Some(right)) = (a.comparison_ms, b.comparison_ms) {
                    comparable += 1;
                    slower += usize::from(right > left);
                    faster += usize::from(right < left);
                }
            }
            out[name] = json!({
                "gained_comparison":cpu_gains,"lost_comparison":cpu_losses,
                "peer_added":peer_added,"peer_lost":peer_lost,
                "same_jobs":{"gained_complete":gains, "lost_complete":losses,
                    "evicted_pending_to_complete":rescued,"evicted_pending_to_pending_retained":carried},
                "comparison_both":comparable,"comparison_faster":faster,"comparison_slower":slower
            });
        }
        out
    }
}

fn elapsed(at: Instant, start: Instant) -> u64 {
    at.checked_duration_since(start).unwrap().as_millis() as u64
}

fn distribution(mut values: Vec<u64>) -> Value {
    values.sort_unstable();
    let n = values.len();
    let rank = |p: usize| values.get((p * n).div_ceil(100).saturating_sub(1));
    json!({"n":n,"p50":rank(50),"p95":rank(95),"max":values.last()})
}

fn group(rows: &[Outcome], evicted: bool, expected: v1::ArchiveWorkRows) -> Value {
    let mut total = v1::ArchiveWorkRows::default();
    let mut report = json!({});
    for (command, name) in [(true, DIRECT), (false, TALK)] {
        let sample: Vec<_> = rows
            .iter()
            .filter(|r| r.evicted == evicted && r.command == command)
            .collect();
        let n = sample.len() as u32;
        let count = |f: fn(&Outcome) -> bool| sample.iter().filter(|r| f(r)).count() as u32;
        let pending = count(|r| r.checks.pending());
        let failed = count(|r| r.checks.failed());
        let complete = count(|r| r.checks.complete());
        let compared = count(|r| r.comparison_ms.is_some());
        let waits = [1, CPU, 3].map(|stage| {
            sample
                .iter()
                .filter(|r| r.checks.pending[stage] > 0)
                .count() as u32
        });
        let failures = [1, CPU, 3]
            .map(|stage| sample.iter().filter(|r| r.checks.failed[stage]).count() as u32);
        total.rows += n;
        total.trials_eligible += n;
        total.recheck_pending += waits[0];
        total.comparison_pending += waits[1];
        total.trials_pending += waits[2];
        total.recheck_failed += failures[0];
        total.comparison_failed += failures[1];
        total.trials_failed += failures[2];
        total.any_pending += pending;
        total.any_failed += failed;
        total.trials_completed += count(|r| r.checks.pending[3] == 0 && !r.checks.failed[3]);
        total.completed += complete;
        total.completed_with_trials += complete;
        // Count running jobs at full nominal cost. No extrapolation of
        // retries, gaps, CPU occupancy or the separate padding queue.
        let jobs = [1, CPU, 3].map(|s| sample.iter().map(|r| r.checks.pending[s]).sum::<usize>());
        let nominal: u64 = jobs
            .iter()
            .zip(&COST[1..])
            .map(|(n, ms)| *n as u64 * ms)
            .sum();
        report[name] = json!({
            "rows":n,"paired_channel":count(|r| r.peer),"any_pending":pending,
            "any_failed":failed,"completed":complete,"comparison_done":compared,
            "pending_by_stage":waits,"failed_by_stage":failures,
            "pending_jobs_by_stage":jobs,"pending_nominal_ms":nominal,
            "residence_ms":distribution(sample.iter().map(|r| r.age_ms).collect()),
            "pending_age_ms":distribution(sample.iter().filter(|r| r.checks.pending()).map(|r| r.age_ms).collect()),
            "comparison_ms":distribution(sample.iter().filter_map(|r| r.comparison_ms).collect()),
            "completion_ms":distribution(sample.iter().filter_map(|r| r.completion_ms).collect()),
        });
    }
    assert_eq!(total, expected);
    report
}

pub(super) fn snapshot(
    brain: &Brain,
    lane: &Lane,
    inputs: &[Input],
    lost: &[(Instant, Checks)],
    start: Instant,
) -> Snapshot {
    let now = Instant::now();
    let live = read(brain, inputs, lost.len()..inputs.len());
    let status = brain.review.snapshot(brain.now());
    let work = status.archive_work.unwrap();
    assert_eq!((status.archive_skipped, status.archive_unreadable), (0, 0));
    assert_eq!(work.expired.unwrap(), Default::default());
    assert_eq!(status.archive_evicted as usize, lost.len());
    assert!(!live.is_empty());
    let mut times = vec![[None; 4]; inputs.len()];
    let mut done = vec![[0usize; 4]; inputs.len()];
    let mut attempts = [0usize; 4];
    let mut interrupted = [0usize; 4];
    let mut busy = 0;
    let mut running = 0;
    for call in lane.calls.lock().unwrap().iter() {
        attempts[call.stage] += 1;
        match call.result {
            "done" => assert_eq!(call.end, call.due),
            "busy" => busy += 1,
            "dropped" => interrupted[call.stage] += 1,
            "running" => running += 1,
            _ => panic!("unknown RPC state"),
        }
        // Separate padding vault.
        if call.stage == 0 {
            continue;
        }
        let i = call.row;
        let arrival = start + Duration::from_secs(inputs[i].clip.due);
        let end = lost.get(i).map_or(now, |(at, _)| *at);
        assert!(call.start >= arrival + IDLE && call.end <= end);
        if call.result == "done" {
            done[i][call.stage] += 1;
            times[i][call.stage] = Some(elapsed(call.end, arrival));
        }
    }
    let mut rows = Vec::new();
    for (i, &(at, checks)) in lost.iter().chain(&live).enumerate() {
        let source = &inputs[i];
        assert_eq!(checks.done, done[i]);
        let completion_ms = checks
            .complete()
            .then(|| times[i].iter().flatten().max().copied().unwrap());
        rows.push(Outcome {
            command: source.clip.kind == DIRECT,
            peer: source.peer,
            evicted: i < lost.len(),
            age_ms: elapsed(at, start + Duration::from_secs(source.clip.due)),
            checks,
            comparison_ms: times[i][CPU],
            completion_ms,
        });
    }
    assert!(running <= 1);
    let summary = json!({
        "elapsed_ms":elapsed(now,start),"used_bytes":occupancy(brain).1,
        "attempts":attempts,"interrupted":interrupted,"busy":busy,"running":running,
        "retained":group(&rows,false,work.retained.unwrap()),
        "evicted":group(&rows,true,work.evicted.unwrap()),
    });
    Snapshot { rows, summary }
}

#[test]
fn rw28_rejects_a_missing_pending_or_failed_job_at_any_stage() {
    for peer in [false, true] {
        let mut input = Input {
            clip: COMMAND,
            peer,
        };
        let complete = Checks {
            done: [0, 1, 1, 3 + usize::from(peer)],
            ..Default::default()
        };
        assert!(complete.finished_command(&input));
        assert!(!Checks::default().finished_command(&input));
        for stage in [1, CPU, 3] {
            let mut checks = complete;
            checks.done[stage] -= 1;
            assert!(!checks.finished_command(&input));
            checks.pending[stage] = 1;
            assert!(!checks.finished_command(&input));
            checks.pending[stage] = 0;
            checks.failed[stage] = true;
            assert!(!checks.finished_command(&input));
            checks.done = complete.done;
            assert!(!checks.finished_command(&input));
            checks.failed[stage] = false;
            checks.pending[stage] = 1;
            assert!(!checks.finished_command(&input));
        }
        input.clip = TALKING;
        assert!(!complete.finished_command(&input));
    }
}
