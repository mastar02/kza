//! Count actual RPC outcomes separately from the number of inserts.
//! Several inserts can coalesce into one interrupt.
use super::*;

#[derive(Default, serde::Serialize)]
pub(super) struct Totals {
    pairs: usize,
    vetoed: usize,
    redirected: usize,
    cpu_dropped: [usize; 2],
    cpu_done: [usize; 2],
    cpu_started: [usize; 2],
    gpu_started: [usize; 2],
}

fn breakdown(run: &Run) -> Value {
    let mut out = json!({});
    for (s, name) in STAGES.into_iter().enumerate() {
        let mut talk_only = 0;
        let mut simultaneous = 0;
        let mut direct = 0;
        let mut started = 0;
        for c in run.calls.iter().filter(|c| c.stage == s) {
            started += usize::from(c.result != "busy");
            if c.result != "dropped" {
                continue;
            }
            let arrived = |kind| {
                run.clips
                    .iter()
                    .zip(&run.arrivals)
                    .any(|(clip, at)| clip.kind == kind && c.end == *at)
            };
            match (arrived(TALK), arrived(DIRECT)) {
                (true, false) => talk_only += 1,
                (true, true) => simultaneous += 1,
                (false, true) => direct += 1,
                (false, false) => panic!("unattributed interruption"),
            }
        }
        out[name] = json!({"estimated_starts":started,"dropped_at_talk_only":talk_only,
            "dropped_at_both":simultaneous,"dropped_at_command_only":direct});
    }
    out
}

fn lost_completions(a: &Run, b: &Run, stage: usize) -> usize {
    let done = |run: &Run, i| {
        run.calls
            .iter()
            .filter(|c| c.row == i && c.stage == stage && c.result == "done")
            .count()
    };
    (0..a.clips.len())
        .filter(|&i| done(b, i) < done(a, i))
        .count()
}

impl Totals {
    pub(super) fn compare(
        &mut self,
        a: &Run,
        b: &Run,
        redirected: usize,
        (shape, period, cpu, signal): (&str, u64, u64, u64),
    ) -> Value {
        let comparison = rw5::paired_pressure(a, b);
        let summary = |run| metrics::summary(run, shape, period, cpu, signal);
        let left = summary(a);
        let right = summary(b);
        if redirected == 0 {
            assert_eq!(left, right);
        }
        let mut vetoes = comparison["vetoes"].as_array().unwrap().clone();
        let mut losses = json!({});
        for (stage, name) in STAGES.into_iter().enumerate() {
            let lost = lost_completions(a, b, stage);
            losses[name] = json!(lost);
            if lost > 0 {
                vetoes.push(json!(format!("{name}_lost_completions")));
            }
        }
        for room in ROOMS {
            for name in ["cpu", "signal"] {
                let p95 = |v: &Value| v["by_room"][room][name]["complete"]["p95_ms"].as_u64();
                if let Some(x) = p95(&left)
                    && p95(&right).is_none_or(|y| y > x)
                {
                    vetoes.push(json!(format!("{room}_{name}_p95")));
                }
            }
        }
        self.pairs += 1;
        self.redirected += redirected;
        self.vetoed += usize::from(!vetoes.is_empty());
        for (i, run) in [a, b].into_iter().enumerate() {
            for call in &run.calls {
                assert!(matches!(call.result, "done" | "dropped" | "busy"));
                if call.stage == CPU {
                    self.cpu_done[i] += usize::from(call.result == "done");
                    self.cpu_started[i] += usize::from(call.result != "busy");
                    self.cpu_dropped[i] += usize::from(call.result == "dropped");
                } else {
                    self.gpu_started[i] += usize::from(call.result != "busy");
                }
            }
        }
        json!({"schema":"rw7-pair-v1", "redirected_appends":redirected,
            "a":left,"b":right, "initiations":{"a":breakdown(a),"b":breakdown(b)},
            "paired":comparison,"lost_rows_by_stage":losses,"vetoes":vetoes})
    }

    pub(super) fn finish(&self, purge_interrupted: bool) -> Value {
        assert!(self.redirected > 0);
        self.summary(44, purge_interrupted)
    }

    pub(super) fn summary(&self, expected: usize, purge_interrupted: bool) -> Value {
        assert_eq!(self.pairs, expected);
        let fewer_cancellations = self.cpu_dropped[1] < self.cpu_dropped[0];
        json!({"schema":"rw7-summary-v1","arm_order":["a","b"],"totals":self,
            "fewer_cpu_cancellations":fewer_cancellations,
            "rejected_after_purge_interrupts_both":purge_interrupted,
            "reject": !purge_interrupted || !fewer_cancellations || self.vetoed > 0})
    }
}
