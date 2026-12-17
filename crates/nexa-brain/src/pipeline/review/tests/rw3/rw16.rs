//! RW16. Measure individual signal waits on the production consumer, not
//! just the first/last RPC of a row. The Tokio clock and ML costs are synthetic.
use super::*;

const SIGNAL: usize = 3;
const GROUPS: u64 = 8;
const COST_MS: [u64; 4] = [215, 215, 4573, 383];

fn calendar(period: u64, spread: bool) -> Vec<Clip> {
    let mut clips = Vec::new();
    for i in 0..GROUPS {
        let due = i * period;
        let k = 3 * i as usize;
        // Three distinct rooms per group. The incomplete arrival never
        // resets IDLE. Move just the conversation, preserving every payload.
        clips.push(Clip::new(k, DIRECT, due));
        clips.push(Clip::new(k + 1, CUT, due + 1));
        clips.push(Clip::new(
            k + 2,
            TALK,
            due + if spread { period / 2 } else { 0 },
        ));
    }
    clips.sort_by_key(|c| c.due);
    clips
}

#[derive(Default)]
struct Class {
    admitted: usize,
    cpu_failed: usize,
    before_last: usize,
    closed: usize,
    drained: usize,
    interrupted: usize,
    ready_ms: u128,
    wait_ms: [u128; 4],
    total_ms: u128,
}

fn measure(run: &Run, kind: &str) -> Class {
    let mut m = Class::default();
    let last = *run.arrivals.last().unwrap();
    for (i, clip) in run.clips.iter().enumerate().filter(|(_, c)| c.kind == kind) {
        m.admitted += 1;
        m.cpu_failed += usize::from(run.failures[i].is_some());
        let arrival = run.arrivals[i];
        let calls = run.calls.iter().filter(|c| c.row == i);
        // Both terminal CPU success and failure make the first view eligible.
        let mut ready = calls.clone().rfind(|c| c.stage == CPU).unwrap().end;
        m.ready_ms = m.ready_ms.max((ready - arrival).as_millis());
        let mut views = 0;
        for c in calls.filter(|c| c.stage == SIGNAL) {
            assert!(c.start >= ready);
            assert_eq!(c.due - c.start, Duration::from_millis(COST_MS[SIGNAL]));
            if c.result == "dropped" {
                m.interrupted += 1;
                continue;
            }
            assert_eq!(c.result, "done");
            // The first ready profile is consumed in series order. Only
            // direct clips have other_neutral. Include aborted work and idle
            // holds in elapsed time to the successful attempt's start.
            let slot = views + usize::from(kind != DIRECT && views > 0);
            m.wait_ms[slot] = m.wait_ms[slot].max((c.start - ready).as_millis());
            views += 1;
            ready = c.end;
        }
        // Never infer a profile by position if an attempt exhausted its
        // retries. simulate() also reconciles done counts with archived views.
        assert_eq!(views, clip.jobs(SIGNAL));
        m.before_last += usize::from(ready < last);
        m.closed += usize::from(ready < run.cutoff);
        m.drained += usize::from(ready < run.cutoff + Duration::from_secs(600));
        m.total_ms = m.total_ms.max((ready - arrival).as_millis());
    }
    m
}

#[tokio::test(start_paused = true)]
#[ignore = "RW16 synthetic service curve; aggregate JSON only"]
async fn rw16_signal_latency_during_refill_and_after_drain() -> Result<(), BrainError> {
    // Same 24 authenticated admissions under three loads and two phases.
    // At 12 s, spreading gives only 1 s after IDLE before each next live
    // arrival, too little for a 4573 ms CPU pass even in an empty queue.
    for period in [48, 24, 12] {
        for spread in [false, true] {
            let run = simulate(
                calendar(period, spread),
                GROUPS * period,
                COST_MS[CPU],
                COST_MS[SIGNAL],
                true,
            )
            .await?;
            for kind in [DIRECT, CUT, TALK] {
                let m = measure(&run, kind);
                let record = json!({
                    "period_s": period, "spread": spread, "kind": kind,
                    "admitted": m.admitted, "cpu_failed": m.cpu_failed,
                    "before_last": m.before_last, "closed": m.closed, "drained": m.drained,
                    "interrupted": m.interrupted, "max_ready_ms": m.ready_ms,
                    "max_wait_ms": {
                        "neutral": m.wait_ms[0],
                        "other_neutral": (kind == DIRECT).then_some(m.wait_ms[1]),
                        "peak": m.wait_ms[2], "hp100": m.wait_ms[3],
                    },
                    "max_total_ms": m.total_ms,
                });
                eprintln!("RW16={record}");
                assert_eq!(m.cpu_failed, 0);
                if period == 48 {
                    assert_eq!(m.closed, m.admitted);
                    assert!(m.before_last >= m.admitted - 1);
                }
                if period == 12 && spread {
                    assert_eq!(m.before_last, 0);
                }
                assert_eq!(m.admitted, GROUPS as usize);
                assert_eq!(m.drained, m.admitted);
                assert_eq!(m.wait_ms[1] > 0, kind == DIRECT);
            }
        }
    }
    Ok(())
}
