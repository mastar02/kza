//! Paired queue outcomes, with conservative bounds on native reservations.
use super::*;

#[derive(Default, serde::Serialize)]
pub(super) struct Block {
    pairs: usize,
    vetoed: usize,
    overlaps: usize,
    second_rows: usize,
    second_ms: [u64; 2],
    dropped: [usize; 2],
    busy: [usize; 2],
}

fn exposures(run: &Run) -> [Vec<u64>; 2] {
    assert_eq!(run.arrivals.len(), run.clips.len());
    let live = run
        .clips
        .iter()
        .zip(&run.arrivals)
        .filter(|(clip, _)| clip.kind == DIRECT)
        .map(|(_, at)| gpu_remaining(&run.calls, *at))
        .collect();
    let mut risk = vec![0; run.clips.len()];
    for signal in run.calls.iter().filter(|c| c.stage == 3) {
        if run.calls.iter().any(|cpu| {
            cpu.stage == CPU
                && cpu.result != "busy"
                && cpu.start < reserved(signal)
                && signal.start < reserved(cpu)
        }) {
            risk[signal.row] += 1;
        }
    }
    [live, risk]
}

fn delta(a: &[u64], b: &[u64]) -> Value {
    assert_eq!(a.len(), b.len());
    json!({"n":a.len(),"sum":[a.iter().sum::<u64>(),b.iter().sum::<u64>()],
        "increased": a.iter().zip(b).filter(|(x,y)| y>x).count()})
}

fn second(run: &Run) -> Vec<u64> {
    run.arrivals
        .iter()
        .enumerate()
        .map(|(i, at)| {
            let mut completed = run
                .calls
                .iter()
                .filter(|c| c.stage == 1 && c.row == i && c.result == "done");
            let end = completed.next().unwrap().end;
            assert!(completed.next().is_none());
            (end - *at).as_millis() as u64
        })
        .collect()
}

// metrics::stages omits a stage exactly when no clip has an eligible
// job. An empty completion distribution has n=0 and an explicit null p95.
fn observed(
    scope: &Value,
    clips: &[Clip],
    room: Option<usize>,
    stage: usize,
) -> Result<(u64, Option<u64>), &'static str> {
    let eligible = clips
        .iter()
        .filter(|c| room.is_none_or(|i| c.room == i) && c.jobs(stage) > 0);
    let rows = eligible.clone().count() as u64;
    let jobs = eligible.map(|c| c.jobs(stage) as u64).sum::<u64>();
    let entry = scope.as_object().ok_or("scope")?.get(STAGES[stage]);
    if jobs == 0 && entry.is_none() {
        return Ok((0, None));
    }
    let entry = entry.ok_or("missing stage")?;
    if jobs == 0 || entry["jobs"].as_u64() != Some(jobs) || entry["rows"].as_u64() != Some(rows) {
        return Err("stage inventory");
    }
    let busy = entry["busy_replies"].as_u64().ok_or("busy replies")?;
    let completed = &entry["complete"];
    let n = completed["n"].as_u64().ok_or("completion count")?;
    let p95 = completed.get("p95_ms").ok_or("missing p95")?;
    if n == 0 && p95.is_null() {
        Ok((busy, None))
    } else if n > 0 && n <= rows {
        Ok((busy, Some(p95.as_u64().ok_or("invalid p95")?)))
    } else {
        Err("completion distribution")
    }
}

fn vetoes(row: &Value, clips: &[Clip]) -> Result<Vec<Value>, &'static str> {
    let mut out = row["vetoes"].as_array().unwrap().clone();
    for (s, name) in STAGES.into_iter().enumerate() {
        let busy = |k: &str| observed(&row[k]["overall"], clips, None, s);
        if busy("b")?.0 > busy("a")?.0 {
            out.push(json!(format!("{name}_extra_busy")));
        }
    }
    // RW7 already applies the CPU and signal p95 vetoes. Check the
    // inventory for those too before accepting the inherited verdict.
    for (i, room) in ROOMS.into_iter().enumerate() {
        for (s, name) in STAGES.into_iter().enumerate() {
            let metrics = |k: &str| observed(&row[k]["by_room"][room], clips, Some(i), s);
            let (a, b) = (metrics("a")?.1, metrics("b")?.1);
            if s < CPU
                && let Some(ms) = a
                && b.is_none_or(|other| other > ms)
            {
                out.push(json!(format!("{room}_{name}_p95")));
            }
        }
    }
    for lane in ["cpu", "gpu"] {
        for field in ["starts_5s", "reserved_5s_ms"] {
            let peak = |k: &str| {
                row["paired"]["pressure"][k]["overall"][lane][field]
                    .as_u64()
                    .unwrap()
            };
            if peak("b") > peak("a") {
                out.push(json!(format!("{lane}_{field}_increase")));
            }
        }
    }
    for field in ["live_gpu_remaining_ms", "signal_cpu_exposure"] {
        if row[field]["increased"].as_u64().unwrap() > 0 {
            out.push(json!(field));
        }
    }
    Ok(out)
}

impl Block {
    pub(super) fn compare(&mut self, a: &Run, b: &Run, trial: (&str, u64, u64, u64)) -> Value {
        let overlaps = b.calls.windows(2).filter(|p| p[1].start < p[0].end).count();
        if overlaps == 0 {
            same_work(a, b);
        }
        let mut row = report::Totals::default().compare(a, b, overlaps, trial);
        row.as_object_mut().unwrap().remove("redirected_appends");
        row["schema"] = json!("rw12-pair-v1");
        row["overlaps"] = json!(overlaps);
        let [xa, ya] = exposures(a);
        let [xb, yb] = exposures(b);
        row["live_gpu_remaining_ms"] = delta(&xa, &xb);
        row["signal_cpu_exposure"] = delta(&ya, &yb);
        let paired = delta(&second(a), &second(b));
        let reasons = vetoes(&row, &a.clips).unwrap();
        self.second_rows += paired["n"].as_u64().unwrap() as usize;
        for (i, r) in [a, b].into_iter().enumerate() {
            self.second_ms[i] += paired["sum"][i].as_u64().unwrap();
            self.dropped[i] += r.calls.iter().filter(|c| c.result == "dropped").count();
            self.busy[i] += r.calls.iter().filter(|c| c.result == "busy").count();
        }
        row["paired_second_ms"] = paired;
        self.pairs += 1;
        self.vetoed += usize::from(!reasons.is_empty());
        self.overlaps += overlaps;
        row["vetoes"] = json!(reasons);
        row
    }
}

pub(super) fn summary(a: &Block, b: &Block, live: [u64; 2]) -> Value {
    assert_eq!((a.pairs, b.pairs), (16, 4));
    assert_eq!((a.second_rows, b.second_rows), (16 * 24, 4 * 24));
    assert!(b.overlaps > 0);
    let change = |x: &Block| x.second_ms[1].cmp(&x.second_ms[0]);
    let gain =
        [a, b].iter().all(|x| !change(x).is_gt()) && [a, b].iter().any(|x| change(x).is_lt());
    let reject = !gain || a.vetoed + b.vetoed > 0 || live[1] > live[0];
    json!({"schema":"rw12-summary-v1","arm_order":["a","b"],
        "validation":a,"pressure":b,"activity_gpu_remaining_ms":live,
        "activity_veto":live[1]>live[0],"second_gain":gain,"reject":reject,
        "synthetic_only":true,"production_authorized_by_report":false})
}

#[test]
fn rw12_exposure_or_a_slower_block_cannot_be_offset_by_another_block() {
    let mut x = Block {
        pairs: 16,
        second_rows: 16 * 24,
        second_ms: [500, 500],
        ..Block::default()
    };
    let y = Block {
        pairs: 4,
        second_rows: 4 * 24,
        overlaps: 4,
        second_ms: [500, 450],
        ..Block::default()
    };
    assert_eq!(summary(&x, &y, [0, 0])["reject"], false);
    assert_eq!(summary(&x, &y, [0, 1])["reject"], true);
    x.vetoed = 1;
    assert_eq!(summary(&x, &y, [0, 0])["reject"], true);
    x.vetoed = 0;
    x.second_ms[1] += 1;
    assert_eq!(summary(&x, &y, [0, 0])["reject"], true);
    assert_eq!(delta(&[2, 0], &[0, 1])["increased"], 1);
}

#[tokio::test(start_paused = true)]
async fn rw12_one_full_pair_checks_real_metrics_and_rejects_schema_drift() -> Result<(), BrainError>
{
    let clips = pressure()[..6].to_vec();
    let replay = || simulate(clips.clone(), 64, CPU_MS[0], SIGNAL_MS[0], true);
    let a = replay().await?;
    let b = overlap::candidate(replay()).await?;
    let mut block = Block::default();
    let report = block.compare(&a, &b, ("pressure", 64, CPU_MS[0], SIGNAL_MS[0]));
    assert_eq!((block.pairs, block.overlaps, block.second_rows), (1, 1, 6));
    assert!(block.second_ms[1] < block.second_ms[0]);
    assert_eq!(block.busy, [0, 0]);
    assert!(report["a"]["overall"].get("padding").is_none());
    assert_eq!(report["live_gpu_remaining_ms"]["n"], 0);
    assert_eq!(report["signal_cpu_exposure"]["n"], clips.len());

    let mut changed = report.clone();
    changed["b"]["overall"]["cpu"]["busy_replies"] = json!(1);
    let room = ROOMS[0];
    changed["b"]["by_room"][room]["second"]["complete"]["p95_ms"] = json!(999_999);
    changed["paired"]["pressure"]["b"]["overall"]["gpu"]["starts_5s"] = json!(99);
    changed["signal_cpu_exposure"]["increased"] = json!(1);
    let reasons = vetoes(&changed, &clips).unwrap();
    for reason in [
        "cpu_extra_busy",
        "living_second_p95",
        "gpu_starts_5s_increase",
        "signal_cpu_exposure",
    ] {
        assert!(reasons.contains(&json!(reason)));
    }
    for (path, field) in [
        ("/overall/second", "busy_replies"),
        ("/by_room/living/second/complete", "p95_ms"),
        ("/by_room/hall/cpu/complete", "p95_ms"),
        ("/by_room/cocina", "signal"),
    ] {
        let mut bad = report.clone();
        for k in ["a", "b"] {
            bad[k]
                .pointer_mut(path)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(field)
                .unwrap();
        }
        assert!(vetoes(&bad, &clips).is_err());
    }
    let mut empty = report.clone();
    let dist = &mut empty["b"]["by_room"][room]["second"]["complete"];
    dist["n"] = json!(0);
    dist["p95_ms"] = Value::Null;
    assert!(
        vetoes(&empty, &clips)
            .unwrap()
            .contains(&json!("living_second_p95"))
    );
    empty["b"]["by_room"][room]["second"]["complete"]["n"] = json!(1);
    assert!(vetoes(&empty, &clips).is_err());
    let mut wrong = report;
    wrong["a"]["overall"]["padding"] = json!({"jobs":1,"busy_replies":0});
    assert!(vetoes(&wrong, &clips).is_err());
    Ok(())
}

#[test]
fn rw12_signal_exposure_uses_residual_cpu_and_half_open_intervals() {
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut run = Run {
        clips: vec![Clip::new(0, TALK, 0), Clip::new(1, DIRECT, 2)],
        arrivals: vec![at(0), at(2_000)],
        calls: vec![
            Call {
                row: 0,
                stage: CPU,
                start: t,
                due: at(4_000),
                end: at(1_000),
                result: "dropped",
            },
            Call {
                row: 0,
                stage: 3,
                start: at(1_900),
                due: at(2_200),
                end: at(2_000),
                result: "dropped",
            },
        ],
        cutoff: at(5_000),
        failures: vec![None; 2],
    };
    assert_eq!(exposures(&run), [vec![200], vec![1, 0]]);
    run.calls[0].due = at(1_900);
    assert_eq!(exposures(&run), [vec![200], vec![0, 0]]);
    run.calls[0].due = at(4_000);
    run.calls[0].result = "busy";
    assert_eq!(exposures(&run), [vec![200], vec![0, 0]]);
}
