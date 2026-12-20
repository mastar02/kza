//! Pair identical arrivals and wire recipe costs. A gain before the cutoff
//! is not a veto waiver for another row, another stage or an extra drop.
use super::*;

fn summary(run: &Run) -> Value {
    let mut classes = json!({});
    for kind in [DIRECT, FOLLOW, TALK] {
        classes[kind] = stages(run, |c| c.kind == kind);
    }
    let advances = run
        .calls
        .windows(2)
        .filter(|c| c[1].start < c[0].start + MIN_GAP)
        .count();
    let shared = run
        .calls
        .iter()
        .filter(|c| {
            c.stage == 3
                && run.calls.iter().any(|p| {
                    p.stage == CPU && p.result == "dropped" && p.start <= c.start && p.due > c.start
                })
        })
        .count();
    // A cancelled GPU job may outlive the RPC at a new live arrival.
    let residual: Vec<_> = run
        .arrivals
        .iter()
        .map(|at| {
            run.calls
                .iter()
                .filter(|c| c.stage != CPU && c.start < *at && c.result == "dropped")
                .map(|c| c.due.saturating_duration_since(*at).as_millis())
                .sum::<u128>()
        })
        .collect();
    json!({"advances":advances,"shared":shared,"gpu_residual_ms":residual,
        "overall":stages(run, |_| true), "classes":classes})
}

async fn block(shape: &str) -> Result<(), BrainError> {
    let mut granted = 0;
    for period in [10, 12, 14] {
        let clips = if shape == "sparse" {
            rw19::calendar(period, 44)
        } else {
            calendar(period, shape == "burst")
        };
        for base in [CPU_MS, 6006] {
            for (warm, cold) in [(0, 0), (130, 0), (210, 0), (210, 1000)] {
                let run = || async {
                    let (run, _) = measure(&clips, period, base, Cost { warm, cold }).await?;
                    Ok(run)
                };
                let a = run().await?;
                let b = candidate(run()).await?;
                let paired = rw5::paired_pressure(&a, &b);
                let left = summary(&a);
                let right = summary(&b);
                assert_eq!(left["advances"], 0);
                granted += right["advances"].as_u64().unwrap();
                let result = json!({"shape":shape,"period":period,"base":base,
                    "warm":warm,"cold":cold,"a":left,"b":right,
                    "cpu":paired["cpu"],"signal":paired["signal"],
                    "pressure_a":paired["pressure"]["a"]["overall"],
                    "pressure_b":paired["pressure"]["b"]["overall"],
                    "vetoes":paired["vetoes"]});
                eprintln!("RW24={result}");
            }
        }
    }
    // Four simultaneous pending reads can veto every offer.
    if shape != "burst" {
        assert!(granted > 0, "no early CPU pass");
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
#[ignore = "RW24 serial CPU experiment on the RW21 calendar"]
async fn rw24_pressure_sparse() -> Result<(), BrainError> {
    block("sparse").await
}

#[tokio::test(start_paused = true)]
#[ignore = "RW24 serial CPU experiment on the dense RW22 calendar"]
async fn rw24_pressure_dense() -> Result<(), BrainError> {
    block("dense").await
}

#[tokio::test(start_paused = true)]
#[ignore = "RW24 serial CPU experiment on the burst RW22 calendar"]
async fn rw24_pressure_burst() -> Result<(), BrainError> {
    block("burst").await
}
