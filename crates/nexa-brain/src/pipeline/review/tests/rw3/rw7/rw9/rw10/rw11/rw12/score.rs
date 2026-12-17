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

fn vetoes(row: &Value) -> Vec<Value> {
    let mut out = row["vetoes"].as_array().unwrap().clone();
    for name in STAGES {
        let busy = |k: &str| row[k]["overall"][name]["busy_replies"].as_u64();
        if busy("b") > busy("a") {
            out.push(json!(format!("{name}_extra_busy")));
        }
    }
    // The RW7 comparison already includes CPU and signal p95, completions
    // per row, drops, and RW5's absolute GPU ceilings and pressure windows.
    for room in ROOMS {
        for stage in ["padding", "second"] {
            let p95 = |k: &str| row[k]["by_room"][room][stage]["complete"]["p95_ms"].as_u64();
            if let Some(ms) = p95("a")
                && p95("b").is_none_or(|other| other > ms)
            {
                out.push(json!(format!("{room}_{stage}_p95")));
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
    out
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
        self.second_rows += paired["n"].as_u64().unwrap() as usize;
        for (i, r) in [a, b].into_iter().enumerate() {
            self.second_ms[i] += paired["sum"][i].as_u64().unwrap();
            self.dropped[i] += r.calls.iter().filter(|c| c.result == "dropped").count();
            self.busy[i] += r.calls.iter().filter(|c| c.result == "busy").count();
        }
        row["paired_second_ms"] = paired;
        let reasons = vetoes(&row);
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
