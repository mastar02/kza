//! RV442. One task, one synthetic archive and one generation per run.
//! Only the paired experiment can enable credits for a denied CPU permit.
mod matrix;
use super::*;
use std::{cell::RefCell, collections::BTreeMap};

const OCCUPIED: &str = "review busy";
tokio::task_local! {
    static DENIED: RefCell<BTreeMap<u64, u8>>;
}

pub(in crate::pipeline::review) fn note(id: u64, status: &Status) {
    if status.code() == tonic::Code::ResourceExhausted && status.message() == OCCUPIED {
        let _ = DENIED.try_with(|d| {
            let mut counts = d.borrow_mut();
            let n = counts.entry(id).or_default();
            *n += 1;
            assert!(*n <= 3);
        });
    }
}

pub(in crate::pipeline::review) fn debits(id: u64, dispatches: u8, busy: u8) -> u8 {
    DENIED
        .try_with(|d| {
            let denied = d.borrow().get(&id).copied().unwrap_or_default();
            assert!(denied <= busy && busy <= dispatches);
            dispatches - denied
        })
        .unwrap_or(dispatches)
}

async fn credit<T>(f: impl std::future::Future<Output = T>) -> T {
    DENIED.scope(RefCell::default(), f).await
}

#[tokio::test(start_paused = true)]
async fn credit_requires_exact_local_refusal_in_same_run_and_row() {
    let occupied = Status::resource_exhausted(OCCUPIED);
    note(1, &occupied);
    assert_eq!(debits(1, 3, 1), 3);
    credit(async {
        for s in [
            Status::cancelled(OCCUPIED),
            Status::resource_exhausted("review resources exhausted"),
            Status::resource_exhausted("review busy "),
            Status::unknown(OCCUPIED),
        ] {
            note(1, &s);
            assert_eq!(debits(1, 4, 1), 4);
        }
        note(1, &occupied);
        assert_eq!(debits(1, 4, 1), 3);
        assert_eq!(debits(2, 4, 1), 4);
        credit(async {
            assert_eq!(debits(1, 4, 1), 4);
        })
        .await;
        note(1, &occupied);
        assert_eq!(debits(1, 6, 2), 4);
    })
    .await;
    assert_eq!(debits(1, 4, 1), 4);
}

#[derive(Clone, Copy, Debug)]
struct Pulse {
    cpu: u64,
    second: u64,
    residual: bool,
    extra: Option<u64>,
    rivals: usize,
}

impl Pulse {
    fn focus() -> Self {
        Self {
            cpu: 5101,
            second: 10200,
            residual: true,
            extra: None,
            rivals: 0,
        }
    }

    async fn run(self) -> Result<Run, BrainError> {
        let mut clips = vec![Clip::new(0, DIRECT, 0)];
        for i in 1..=self.rivals {
            clips.push(Clip::new(i, [DIRECT, TALK, CUT][(i - 1) % 3], 19));
        }
        let lane = Arc::new(Lane {
            clips,
            cost: [215, 215, self.cpu, 290],
            residual: self.residual,
            calls: Mutex::default(),
        });
        let dir = tempfile::tempdir()?;
        let brain = open(dir.path(), lane.clone()).await?;
        let clear = AmbientControlStatus::default();
        let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
        advance(Duration::from_secs(10)).await;
        let start = Instant::now();
        let first = start + Duration::from_secs(8);
        let cutoff = first + Duration::from_secs(30);
        let mut times = vec![100, self.second];
        times.extend(self.extra);
        assert!(times.windows(2).all(|x| x[0] < x[1]));
        let at = |ms| first + Duration::from_millis(ms);
        let mut arrivals = vec![start];
        admit(
            &brain,
            &mut session,
            &ReviewGrant::default(),
            0,
            lane.clips[0],
        );
        let feed = async {
            let pulses = async {
                for &t in &times {
                    sleep_until(at(t)).await;
                    assert_eq!(Instant::now(), at(t));
                    brain.review.activity();
                }
            };
            let others = async {
                if self.rivals > 0 {
                    sleep_until(start + Duration::from_secs(19)).await;
                    let grant = session.renew(&clear, brain.now()).unwrap();
                    for (i, &clip) in lane.clips.iter().enumerate().skip(1) {
                        admit(&brain, &mut session, &grant, i, clip);
                        arrivals.push(Instant::now());
                    }
                }
            };
            tokio::join!(biased; pulses,others);
            sleep_until(cutoff + Duration::from_secs(600)).await;
            brain.shutdown();
        };
        tokio::join!(biased; feed,brain.run_command_review());
        let calls = std::mem::take(&mut *lane.calls.lock().unwrap());
        let failures = metrics::verify(&brain, &lane.clips, &calls, &arrivals);
        let cpu = calls.iter().find(|c| c.stage == CPU).unwrap();
        assert_eq!(
            (cpu.start, cpu.end, cpu.result),
            (first, at(100), "dropped")
        );
        for t in times {
            assert!(
                calls
                    .iter()
                    .all(|c| c.end <= at(t) || c.start >= at(t) + IDLE)
            );
        }
        Ok(Run {
            clips: lane.clips.clone(),
            calls,
            arrivals,
            cutoff,
            failures,
        })
    }
}

fn cpu_path(run: &Run) -> Vec<&'static str> {
    run.calls
        .iter()
        .filter(|c| c.stage == CPU && c.row == 0)
        .map(|c| c.result)
        .collect()
}

#[tokio::test(start_paused = true)]
async fn rv442_credit_restores_the_read_only_after_a_new_idle_period() -> Result<(), BrainError> {
    let case = Pulse::focus();
    let a = case.run().await?;
    let b = credit(case.run()).await?;
    assert_eq!(cpu_path(&a), ["dropped", "busy", "dropped", "busy"]);
    assert_eq!(a.failures[0].as_deref(), Some("interrupted"));
    assert_eq!(cpu_path(&b), ["dropped", "busy", "dropped", "busy", "done"]);
    assert_eq!(b.failures, [None]);
    let cpu = b
        .calls
        .iter()
        .filter(|c| c.stage == CPU)
        .collect::<Vec<_>>();
    assert!(cpu[4].start >= cpu[3].end + IDLE);
    assert!(cpu[4].start > cpu[2].due);
    let again = case.run().await?;
    assert_eq!(cpu_path(&a), cpu_path(&again));
    Ok(())
}
