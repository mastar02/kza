//! One extra condition for the RW9 experiment, scoped to this task.
//! No use of the future arrival schedule, worker costs or room identity.
use super::*;

mod rw11;

tokio::task_local! {
    static SINGLE: ();
}

pub(super) fn allowed(window: &Vault, inserted: bool) -> bool {
    SINGLE
        .try_with(|_| {
            window
                .archive
                .as_ref()
                .is_some_and(|a| a.rw10_no_other_cpu(inserted))
        })
        .unwrap_or(true)
}

fn same_work(a: &Run, b: &Run) {
    assert_eq!(a.clips, b.clips);
    assert_eq!(a.failures, b.failures);
    assert_eq!(a.calls.len(), b.calls.len());
    let timeline = |run: &Run, c: &Call| {
        let t = run.arrivals[0];
        (c.stage, c.row, c.start - t, c.due - t, c.end - t, c.result)
    };
    for (left, right) in a.calls.iter().zip(&b.calls) {
        assert_eq!(timeline(a, left), timeline(b, right));
    }
}

pub(super) fn check_unchanged(a: &Run, b: &Run, redirects: usize) {
    if redirects == 0 && SINGLE.try_with(|_| ()).is_ok() {
        same_work(a, b);
    }
}

#[tokio::test(start_paused = true)]
async fn rw10_rechecks_every_rw9_witness_and_stops_on_shutdown() -> Result<(), BrainError> {
    SINGLE
        .scope((), async {
            witnesses().await?;
            parked().await?;
            for candidate in [false, true] {
                let (dropped, shifted) = run(candidate, witness_for(Event::Shutdown, TALK)).await;
                assert!(dropped?);
                assert_eq!(shifted, usize::from(candidate));
            }
            Ok(())
        })
        .await
}

#[tokio::test(start_paused = true)]
async fn rw10_a_prior_or_simultaneous_backlog_restores_the_interrupt() -> Result<(), BrainError> {
    // RW9 alone would finish the first call in both cases. B must see even
    // the append immediately before this one in the same polling turn.
    for (due, rw9_shifts, rw10_shifts) in [([0, 0, 9], 1, 0), ([0, 8, 8], 2, 1)] {
        let replay = |candidate| {
            let clips = due
                .into_iter()
                .enumerate()
                .map(|(i, t)| Clip::new(i, TALK, t))
                .collect();
            run(candidate, simulate(clips, 60, 4300, 290, true))
        };
        let (a, base) = replay(false).await;
        let (previous, shifted) = replay(true).await;
        let (b, restricted) = SINGLE.scope((), replay(true)).await;
        assert_eq!((base, shifted, restricted), (0, rw9_shifts, rw10_shifts));
        let (a, previous, b) = (a?, previous?, b?);
        let first = |r: &Run| {
            let c = r.calls.iter().find(|c| c.stage == CPU).unwrap();
            (c.result, c.end == r.arrivals[2])
        };
        assert_eq!(first(&previous), ("done", false));
        assert_eq!(first(&b), ("dropped", true));
        same_work(&a, &b);
    }
    Ok(())
}

fn duets(shape: &str, period: u64) -> (Vec<Clip>, u64) {
    assert_eq!((shape, period), ("duets", 96));
    let offsets = [0, 8, 40, 40, 49, 49];
    let clips = (0..24)
        .map(|i| {
            let cycle = i / offsets.len();
            let mut clip = Clip::new(i, TALK, cycle as u64 * period + offsets[i % offsets.len()]);
            clip.room = (i + cycle) % ROOMS.len();
            clip
        })
        .collect();
    (clips, 4 * period)
}

#[derive(Default, serde::Serialize)]
struct Global {
    pairs: usize,
    vetoed: u64,
    cpu_dropped: [u64; 2],
}

impl Global {
    fn include(&mut self, plan: &Block, summary: &mut Value) {
        let report = &summary["totals"];
        // The producer checks the count too. Reconcile its receipt locally
        // before aggregating the observed number, not the plan's forecast.
        let measured = usize::try_from(report["pairs"].as_u64().unwrap()).unwrap();
        assert_eq!(measured, plan.pairs, "reported pair count");
        let drops = [0_usize, 1].map(|i| report["cpu_dropped"][i].as_u64().unwrap());
        let shifts = report["redirected"].as_u64().unwrap();
        let vetoes = report["vetoed"].as_u64().unwrap();
        self.vetoed += vetoes;
        self.pairs += measured;
        for (total, n) in self.cpu_dropped.iter_mut().zip(drops) {
            *total += n;
        }
        // Keep RW9's standalone criterion visible. RW10 assesses the
        // reduction across blocks. No individual veto can be offset.
        let previous = summary.as_object_mut().unwrap().remove("reject").unwrap();
        summary["rw9_standalone_reject"] = previous;
        summary["schema"] = json!("rw10-summary-v1");
        summary["block"] = json!(plan.name);
        summary["opportunity"] = json!(shifts > 0);
        summary["no_gain"] = json!(drops[1] >= drops[0]);
    }

    fn reduced(&self) -> bool {
        self.cpu_dropped[1] < self.cpu_dropped[0]
    }

    fn reject(&self, interrupted: bool, reduced_52: bool) -> bool {
        !interrupted || !reduced_52 || !self.reduced() || self.vetoed > 0
    }
}

#[test]
fn rw10_a_control_gain_cannot_hide_a_veto_or_a_tie_in_the_original_curve() {
    let mut outcomes = Global {
        pairs: 56,
        vetoed: 0,
        cpu_dropped: [2, 1],
    };
    assert!(!outcomes.reject(true, true));
    assert!(outcomes.reject(false, true));
    assert!(outcomes.reject(true, false));
    outcomes.vetoed = 1;
    assert!(outcomes.reject(true, true));
}

async fn purge_under_single() -> Result<bool, BrainError> {
    // with() fails outside this experiment. Keep both nested scopes in
    // force when exercising the rejected-append path, not just the grid.
    AMBIENT_ONLY
        .scope((), async {
            SINGLE.with(|_| ());
            controls::rejected().await
        })
        .await
}

async fn study() -> Result<(), BrainError> {
    let interrupted = purge_under_single().await?;
    let mut all = Global::default();
    let mut reduced_52 = false;
    let control = Block {
        name: "duets",
        schedules: vec![("duets", 96)],
        build: duets,
        pairs: 4,
    };
    for plan in [block(false), block(true), control] {
        let totals = measure(&plan, |mut row| {
            row["schema"] = json!("rw10-pair-v1");
            eprintln!("RW10={row}");
        })
        .await?;
        let mut summary = totals.summary(plan.pairs, interrupted);
        all.include(&plan, &mut summary);
        eprintln!("RW10={summary}");
        if all.pairs == 52 {
            reduced_52 = all.reduced();
            eprintln!(
                "RW10={}",
                json!({"schema":"rw10-first52-v1","totals":all,"fewer_cpu_cancellations":reduced_52})
            );
        }
    }
    assert_eq!(all.pairs, 56);
    eprintln!(
        "RW10={}",
        json!({"schema":"rw10-verdict-v1","totals":all,
        "fewer_first_52":reduced_52, "fewer_all_56":all.reduced(),
        "purge_interrupted":interrupted, "reject":all.reject(interrupted,reduced_52)})
    );
    Ok(())
}

#[tokio::test(start_paused = true)]
#[ignore = "RW10 synthetic service curve; aggregate JSON only"]
async fn rw10_idle_cpu_service_curve() -> Result<(), BrainError> {
    SINGLE.scope((), study()).await
}
