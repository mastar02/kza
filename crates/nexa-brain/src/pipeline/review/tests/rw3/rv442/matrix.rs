//! RV442 scheduling conditions. Same fixtures, deadlines and costs on both
//! sides. All times are from Tokio's synthetic clock; no runtime observations.
use super::*;

#[derive(Clone, Copy)]
enum Alternative {
    Credit,
    Wait,
}

impl Alternative {
    fn label(self) -> &'static str {
        match self {
            Self::Credit => "credit",
            Self::Wait => "wait",
        }
    }
    async fn run<T>(self, f: impl std::future::Future<Output = T>) -> T {
        match self {
            Self::Credit => credit(f).await,
            Self::Wait => rv443::run(f).await,
        }
    }
}

fn totals(run: &Run, alternative: bool) -> Value {
    for i in 0..run.clips.len() {
        let calls = || run.calls.iter().filter(|c| c.row == i && c.stage == CPU);
        let count = calls().count();
        let occupied = calls().filter(|c| c.result == "busy").count();
        assert!(occupied <= 3 && count - occupied <= 4);
        assert!(count <= if alternative { 6 } else { 4 });
        if occupied == 3 {
            assert_eq!(calls().next_back().unwrap().result, "busy");
            assert_eq!(run.failures[i].as_deref(), Some("busy"));
        }
    }
    let drain = run
        .calls
        .iter()
        .map(|c| c.end.saturating_duration_since(run.cutoff).as_millis())
        .max()
        .unwrap();
    let finished = STAGES.map(|s| {
        let i = STAGES.iter().position(|stage| *stage == s).unwrap();
        run.calls
            .iter()
            .filter(|c| c.end < run.cutoff && c.result == "done" && c.stage == i)
            .count()
    });
    let cpu = run.calls.iter().filter(|c| c.stage == CPU);
    let busy = cpu.clone().filter(|c| c.result == "busy").count();
    let dropped = cpu.clone().filter(|c| c.result == "dropped").count();
    let completed = cpu.clone().filter(|c| c.result == "done").count();
    json!({"drain_ms":drain,"before_cut":finished,"completed":completed,"busy":busy,
        "calls":cpu.count(),"dropped":dropped,"n":run.clips.len()})
}

fn emit(alt: Alternative, key: Value, a: &Run, b: &Run) {
    let report = rw5::paired_pressure(a, b);
    let cpu = &report["cpu"];
    for stage in ["cpu", "signal"] {
        let n = ["gained", "lost", "missing_both", "same", "slower", "faster"]
            .into_iter()
            .map(|name| report[stage][name].as_u64().unwrap())
            .sum::<u64>();
        assert_eq!(n, a.clips.len() as u64);
    }
    let before = totals(a, false);
    let after = totals(b, matches!(alt, Alternative::Credit));
    let nx = |v: &Value| v.as_u64().unwrap();
    assert_eq!(
        nx(&before["completed"]) + nx(&cpu["gained"]),
        nx(&after["completed"]) + nx(&cpu["lost"])
    );
    let mut veto = report["vetoes"].as_array().unwrap().clone();
    if key["focus"] == true && b.failures[0].is_some() {
        veto.push(json!("unrecovered"));
    }
    let row = json!({"profile":alt.label(),"case":key,"before":before,"after":after,
        "cpu":cpu,"signal":report["signal"],"direct":report["by_class"][DIRECT],
        "bounds":report["gpu_limits"],"veto":veto});
    eprintln!("RV442={row}");
}

fn pulses() -> Vec<Pulse> {
    let base = Pulse::focus();
    let mut cases = vec![];
    for cpu in [5099, 5100, 5101, 5102, 5950, 9000, 13000] {
        for second in [10200, 10201, 10202] {
            for residual in [true, false] {
                cases.push(Pulse {
                    cpu,
                    second,
                    residual,
                    ..base
                });
            }
        }
    }
    for rivals in [0, 1, 3, 6] {
        for extra in [
            None,
            Some(10203),
            Some(15199),
            Some(15201),
            Some(19000),
            Some(20201),
            Some(21201),
            Some(25400),
        ] {
            if rivals != 0 || extra.is_some() {
                cases.push(Pulse {
                    extra,
                    rivals,
                    ..base
                });
            }
        }
    }
    assert_eq!(cases.len(), 73);
    cases
}

async fn focused(alt: Alternative) -> Result<(), BrainError> {
    for p in pulses() {
        let a = p.run().await?;
        let b = alt.run(p.run()).await?;
        let focus =
            p.residual && p.second == 10200 && p.cpu == 5101 && p.rivals == 0 && p.extra.is_none();
        if focus {
            assert_eq!(a.failures[0].as_deref(), Some("interrupted"));
        }
        let key = json!({"group":"burst","focus":focus,"cpu_ms":p.cpu,"second_ms":p.second,
            "extra_ms":p.extra,"residual":p.residual,"rivals":p.rivals});
        emit(alt, key, &a, &b);
    }
    Ok(())
}

async fn capacity(alt: Alternative) -> Result<(), BrainError> {
    let mut scenarios = grid();
    assert_eq!(scenarios.len(), 36);
    for shape in ["even", "together", "burst"] {
        for period in [20u64, 10, 6] {
            for cpu in [5101, 5950, 9000, 13000] {
                for signal in [290, 400] {
                    scenarios.push((shape, period, cpu, signal));
                }
            }
        }
    }
    assert_eq!(scenarios.len(), 108);
    for (i, (shape, period, cpu, signal)) in scenarios.into_iter().enumerate() {
        let task = || simulate(arrivals(shape, period), 24 * period, cpu, signal, true);
        let a = task().await?;
        let b = alt.run(task()).await?;
        let key = json!({"group":if i<36 {"original"}else{"long"},"shape":shape,
            "period_s":period,"cpu_ms":cpu,"signal_ms":signal});
        emit(alt, key, &a, &b);
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
#[ignore = "RV442 synthetic pulses and rivals"]
async fn rv442_focus_credit() -> Result<(), BrainError> {
    focused(Alternative::Credit).await
}

#[tokio::test(start_paused = true)]
#[ignore = "RV442 synthetic capacity grid"]
async fn rv442_capacity_credit() -> Result<(), BrainError> {
    capacity(Alternative::Credit).await
}

#[tokio::test(start_paused = true)]
#[ignore = "RV443 synthetic pulses and rivals"]
async fn rv442_focus_wait() -> Result<(), BrainError> {
    focused(Alternative::Wait).await
}

#[tokio::test(start_paused = true)]
#[ignore = "RV443 synthetic capacity grid"]
async fn rv442_capacity_wait() -> Result<(), BrainError> {
    capacity(Alternative::Wait).await
}
