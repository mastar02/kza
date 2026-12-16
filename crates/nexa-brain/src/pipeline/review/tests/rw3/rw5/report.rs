//! Compare only identical arrivals. Missing completions have their own
//! denominators and cannot turn into an apparent latency improvement.
use super::*;

#[derive(Default, serde::Serialize)]
struct Paired {
    gained: usize,
    lost: usize,
    missing_both: usize,
    faster: usize,
    same: usize,
    slower: usize,
    a_ms: u64,
    b_ms: u64,
}

fn paired(a: &Run, b: &Run, stage: usize, keep: impl Fn(&Clip) -> bool) -> Paired {
    let finish = |r: &Run, i: usize| {
        r.calls
            .iter()
            .filter(|c| c.row == i && c.stage == stage && c.result == "done")
            .nth(r.clips[i].jobs(stage) - 1)
            .map(|c| (c.end - r.arrivals[i]).as_millis() as u64)
    };
    let mut pair = Paired::default();
    for i in (0..a.clips.len()).filter(|&i| keep(&a.clips[i])) {
        match (finish(a, i), finish(b, i)) {
            (None, None) => pair.missing_both += 1,
            (Some(_), None) => pair.lost += 1,
            (None, Some(_)) => pair.gained += 1,
            (Some(x), Some(y)) => {
                pair.a_ms += x;
                pair.b_ms += y;
                match y.cmp(&x) {
                    std::cmp::Ordering::Less => pair.faster += 1,
                    std::cmp::Ordering::Equal => pair.same += 1,
                    std::cmp::Ordering::Greater => pair.slower += 1,
                }
            }
        }
    }
    pair
}

#[derive(Default, serde::Serialize)]
pub(super) struct Totals {
    pairs: usize,
    vetoed: usize,
    grid_signal_rows_paired: usize,
    grid_signal_a_ms: u64,
    grid_signal_b_ms: u64,
}

impl Totals {
    pub(super) fn compare(&mut self, a: &Run, b: &Run, grid: bool) -> Value {
        assert_eq!(a.clips, b.clips);
        let timeline = |r: &Run| {
            r.arrivals
                .iter()
                .map(|t| *t - r.arrivals[0])
                .collect::<Vec<_>>()
        };
        assert_eq!(timeline(a), timeline(b));
        assert_eq!(a.cutoff - a.arrivals[0], b.cutoff - b.arrivals[0]);
        let cpu = paired(a, b, CPU, |_| true);
        let signal = paired(a, b, SIGNAL, |_| true);
        let group = |keep: &dyn Fn(&Clip) -> bool| json!({"cpu": paired(a, b, CPU, keep), "signal": paired(a, b, SIGNAL, keep)});
        let mut by_class = json!({});
        let mut by_room = json!({});
        for kind in [DIRECT, CUT, TALK] {
            by_class[kind] = group(&|c| c.kind == kind);
        }
        for (i, room) in ROOMS.iter().enumerate() {
            by_room[*room] = group(&|c| c.room == i);
        }
        if grid {
            self.grid_signal_rows_paired += signal.faster + signal.same + signal.slower;
            self.grid_signal_a_ms += signal.a_ms;
            self.grid_signal_b_ms += signal.b_ms;
        }
        let left = pressure::summary(a);
        let right = pressure::summary(b);
        let mut limits = json!({});
        let mut vetoes = Vec::new();
        for (name, limit) in [("starts_5s", 6), ("reserved_5s_ms", 2250)] {
            let x = left["overall"]["gpu"][name].as_u64().unwrap();
            let y = right["overall"]["gpu"][name].as_u64().unwrap();
            limits[name] = json!({
                "a":x, "b":y, "limit":limit, "prior":x>limit, "new":x<=limit && y>limit,
                "worse":x>limit && y>x, "resolved":x>limit && y<=limit
            });
            if y > limit {
                vetoes.push(format!("gpu_{name}"));
            }
        }
        for (stage, name) in STAGES.into_iter().enumerate() {
            let count = |run: &Run, result: &str| {
                run.calls
                    .iter()
                    .filter(|c| c.stage == stage && c.result == result)
                    .count()
            };
            if count(b, "dropped") > count(a, "dropped") {
                vetoes.push(format!("{name}_extra_cancellations"));
            }
            if count(b, "done") < count(a, "done") {
                vetoes.push(format!("{name}_extra_discarded"));
            }
        }
        for (name, lost) in [("cpu", cpu.lost), ("signal", signal.lost)] {
            if lost > 0 {
                vetoes.push(format!("{name}_lost_rows"));
            }
        }
        self.pairs += 1;
        self.vetoed += usize::from(!vetoes.is_empty());
        json!({"schema":"rw5-v1", "cpu":cpu, "signal":signal,
            "by_class":by_class, "by_room":by_room,
            "pressure":{"a":left, "b":right}, "gpu_limits":limits, "vetoes":vetoes})
    }

    pub(super) fn finish(&self) -> Value {
        assert_eq!(self.pairs, 38);
        let no_gain = self.grid_signal_b_ms >= self.grid_signal_a_ms;
        json!({"totals": self, "no_gain":no_gain, "reject":no_gain || self.vetoed > 0})
    }
}
