//! RW22. Charge only the pair requested on the wire by the real consumer.
//! Durations are virtual. The ML double supplies no live evidence or marks.
#[path = "rw24.rs"]
pub(in crate::pipeline::review) mod rw24;

use super::*;
use rw19::{CPU_MS, SIGNAL_MS};
use std::cell::RefCell;
use v1::SpanishPairRecipe;

const RECIPE: i32 = SpanishPairRecipe::EsRnnt160V1 as i32;

#[derive(Clone, Copy, Default)]
struct Cost {
    warm: u64,
    cold: u64,
}

#[derive(Default)]
struct Meter {
    cost: Cost,
    recipes: Vec<i32>,
    started: bool,
}

tokio::task_local! { static METER: RefCell<Meter>; }

// Busy replies reserve nothing. As in RW21 a dropped CPU call keeps its
// full reservation. Assume the first accepted load survives cancellation,
// so only the per-attempt cost recurs on a retry.
pub(super) fn extra(recipe: i32, busy: bool) -> u64 {
    METER
        .try_with(|m| {
            let mut meter = m.borrow_mut();
            meter.recipes.push(recipe);
            if recipe != RECIPE || busy {
                return 0;
            }
            let first = !std::mem::replace(&mut meter.started, true);
            meter.cost.warm + if first { meter.cost.cold } else { 0 }
        })
        .unwrap_or(0)
}

fn calendar(period: u64, burst: bool) -> Vec<Clip> {
    // Distinct 80 ms steps also separate the two padding RPCs of any
    // two commands (their originals are 240 ms apart). Follow-ups refer
    // to the preceding command in the same room. Each burst has four
    // arrivals spaced by IDLE, then quiet until the next group.
    (0..44)
        .map(|i| {
            let kind = match i {
                3 | 21 | 42 => FOLLOW,
                _ if i % 3 == 2 => DIRECT,
                _ => TALK,
            };
            let n = i as u64;
            Clip {
                kind,
                room: (i - usize::from(kind == FOLLOW)) % 4,
                ms: 800 + 80 * n,
                due: if burst {
                    n / 4 * 4 * period + n % 4 * IDLE.as_secs()
                } else {
                    n * period
                },
            }
        })
        .collect()
}

#[derive(Default, serde::Serialize)]
struct Billing {
    eligible_rows: usize,
    accepted_attempts: usize,
    busy: usize,
    canceled: usize,
    completed: usize,
    reserved_extra_ms: u64,
    first_canceled: bool,
}

// Reconcile the independent calendar, raw RPC flags and timestamps after
// the drain. Neither a missing task local nor a silent opt-out can pass.
fn check(run: &Run, recipes: &[i32], base: u64, cost: Cost) -> Billing {
    assert_eq!(recipes.len(), run.calls.len());
    let eligible = |c: &Clip| matches!(c.kind, DIRECT | FOLLOW) && c.ms <= 4_000;
    let mut seen = vec![false; run.clips.len()];
    let mut bill = Billing::default();
    for (call, &recipe) in run.calls.iter().zip(recipes) {
        let expected = call.stage == CPU && eligible(&run.clips[call.row]);
        assert_eq!(recipe, if expected { RECIPE } else { 0 });
        let mut ms = [215, 215, base, SIGNAL_MS][call.stage];
        if expected {
            seen[call.row] = true;
            if call.result == "busy" {
                bill.busy += 1;
            } else {
                let mut extra = cost.warm;
                if bill.accepted_attempts == 0 {
                    bill.first_canceled = call.result == "dropped";
                    extra += cost.cold;
                }
                ms += extra;
                bill.reserved_extra_ms += extra;
                bill.accepted_attempts += 1;
                bill.canceled += usize::from(call.result == "dropped");
                bill.completed += usize::from(call.result == "done");
            }
        }
        assert_eq!(call.due - call.start, Duration::from_millis(ms));
        match call.result {
            "done" => assert_eq!(call.end, call.due),
            "busy" => assert_eq!(call.end, call.start),
            "dropped" => assert!(run.arrivals.contains(&call.end) && call.end <= call.due),
            _ => panic!("unaccounted RPC"),
        }
    }
    assert!(run.clips.iter().map(eligible).eq(seen.iter().copied()));
    bill.eligible_rows = seen.iter().filter(|&&s| s).count();
    assert!(bill.accepted_attempts > 0);
    assert_eq!(bill.completed + bill.canceled, bill.accepted_attempts);
    assert_eq!(
        bill.reserved_extra_ms,
        bill.accepted_attempts as u64 * cost.warm + cost.cold
    );
    bill
}

async fn measure(
    clips: &[Clip],
    period: u64,
    base: u64,
    cost: Cost,
) -> Result<(Run, Billing), BrainError> {
    let meter = Meter {
        cost,
        ..Default::default()
    };
    let seconds = clips.len() as u64 * period;
    let result = METER
        .scope(RefCell::new(meter), async {
            let run = simulate(clips.to_vec(), seconds, base, SIGNAL_MS, true).await?;
            let bill = METER.with(|m| check(&run, &m.borrow().recipes, base, cost));
            Ok((run, bill))
        })
        .await;
    assert_eq!(extra(RECIPE, false), 0);
    result
}

#[tokio::test(start_paused = true)]
async fn rw22_bills_the_wire_pair_once_cold_then_warm() -> Result<(), BrainError> {
    let period = 20;
    let all = calendar(period, false);
    let mut clips = all[..4].to_vec();
    clips.push(Clip {
        due: 4 * period,
        ..all[41]
    });
    let (a, _) = measure(&clips, period, CPU_MS, Cost::default()).await?;
    let (b, bill) = measure(
        &clips,
        period,
        CPU_MS,
        Cost {
            warm: 130,
            cold: 650,
        },
    )
    .await?;
    assert_eq!(
        (bill.eligible_rows, bill.accepted_attempts, bill.completed),
        (2, 2, 2)
    );
    assert_eq!(bill.reserved_extra_ms, 910);
    // Actual arrival-to-completion deltas catch an inert timer even if the
    // accounting described the intended cost. Neither long nor ambient pays.
    let finish = |run: &Run, row: usize| {
        let call = run
            .calls
            .iter()
            .find(|c| c.row == row && c.stage == CPU && c.result == "done")
            .unwrap();
        (call.end - run.arrivals[row]).as_millis()
    };
    for (row, delta) in [0, 0, 780, 130, 0].into_iter().enumerate() {
        assert_eq!(finish(&b, row), finish(&a, row) + delta);
    }
    Ok(())
}

// RW3 counts attempts and completed jobs. Count complete rows too, since
// seeing the first signal does not imply all three or four were served.
fn stages(run: &Run, keep: impl Fn(&Clip) -> bool) -> Value {
    let mut totals = metrics::stages(run, &keep);
    for (s, name) in STAGES.into_iter().enumerate() {
        if let Some(stage) = totals.get_mut(name) {
            let mut before = 0;
            let mut missing = 0;
            for (i, clip) in run
                .clips
                .iter()
                .enumerate()
                .filter(|(_, c)| keep(c) && c.jobs(s) > 0)
            {
                let last = run
                    .calls
                    .iter()
                    .filter(|c| c.row == i && c.stage == s && c.result == "done")
                    .nth(clip.jobs(s) - 1);
                before += usize::from(last.is_some_and(|c| c.end < run.cutoff));
                missing += usize::from(last.is_none());
            }
            stage["complete_rows_at_cut"] = json!(before);
            stage["missing_rows"] = json!(missing);
        }
    }
    totals
}

#[tokio::test(start_paused = true)]
#[ignore = "RW22 synthetic request traffic and virtual CPU costs, aggregate JSON only"]
async fn rw22_dense_request_pressure() -> Result<(), BrainError> {
    for base in [CPU_MS, 6_006] {
        for period in [10, 12, 14] {
            for burst in [false, true] {
                let clips = calendar(period, burst);
                let counts = [DIRECT, FOLLOW, TALK]
                    .map(|kind| clips.iter().filter(|c| c.kind == kind).count());
                assert_eq!(counts, [14, 3, 27]);
                let baseline = measure(&clips, period, base, Cost::default()).await?;
                for warm in [0, 130, 210] {
                    for cold in [0, 650, 1_000] {
                        let measured = if (warm, cold) == (0, 0) {
                            None
                        } else {
                            Some(measure(&clips, period, base, Cost { warm, cold }).await?)
                        };
                        let (run, bill) = measured.as_ref().unwrap_or(&baseline);
                        // The last direct and follow-up are over four seconds.
                        assert_eq!(bill.eligible_rows, 15);
                        let paired = rw5::paired_pressure(&baseline.0, run);
                        let mut classes = json!({});
                        for kind in [DIRECT, FOLLOW, TALK] {
                            classes[kind] = stages(run, |c| c.kind == kind);
                        }
                        let row = json!({
                            "base_ms": base, "period_s": period, "burst": burst,
                            "warm_ms": warm, "cold_ms": cold, "billing": bill,
                            "overall": stages(run, |_| true), "by_class": classes,
                            "paired_cpu": paired["cpu"], "paired_signals": paired["signal"],
                            "drain_ms": paired["pressure"]["b"]["drain_ms"]
                        });
                        eprintln!("RW22={row}");
                    }
                }
            }
        }
    }
    Ok(())
}
