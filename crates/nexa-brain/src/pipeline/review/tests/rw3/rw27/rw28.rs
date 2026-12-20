//! RW28. Two runs of RW27 A, one with read-only accounting at each
//! admission. No compact archive in the workload and no new job queue.
//! Independent one-row probes verify exact S16 savings on the RW17 fixture.
//! The estimate is limited to archive reservations on these two fixtures.
//! It cannot establish RSS, encryption overhead or processing improvements.
mod ledger;
pub(super) mod rw29;

use super::*;
use ledger::{Clock, Ledger};

type Usage = (usize, usize); // retained count, reserved bytes

#[derive(Clone, Copy)]
struct Charge {
    compact: usize,
    saved: usize,
}

#[derive(Clone, Copy)]
struct Charges {
    command: Charge,
    talk: Charge,
}

impl Charges {
    fn for_clip(self, clip: Clip) -> Charge {
        match clip.kind {
            DIRECT if clip.ms == COMMAND.ms => self.command,
            TALK if clip.ms == TALKING.ms => self.talk,
            _ => panic!("RW28 requires the two calibrated RW17 fixtures"),
        }
    }
}

async fn measure(clip: Clip, setup: Option<Setup>) -> Result<usize, BrainError> {
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane(COST)).await?;
    configure(&brain, PILOT_BYTES, setup);
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let grant = session.renew(&clear, brain.now()).unwrap();
    // No worker. The command includes the largest opposite-channel
    // reservation, even though its PCM is released by a successful trial.
    admit(&brain, &mut session, &grant, 0, clip);
    let (count, bytes) = occupancy(&brain);
    assert_eq!(count, 1);
    brain.shutdown();
    Ok(bytes)
}

async fn calibrate(clip: Clip) -> Result<Charge, BrainError> {
    let raw = measure(clip, None).await?;
    let compact = measure(clip, CANDIDATE).await?;
    let saved = raw.checked_sub(compact).unwrap();
    assert_eq!(saved, clip.ms as usize * 16 * 2);
    assert!(compact > saved);
    Ok(Charge { compact, saved })
}

// Only synthetic positions and timings. Compare the complete sequence,
// including interrupted attempts and any work still running at each cut.
#[derive(PartialEq, Eq)]
struct Job {
    row: usize,
    stage: usize,
    start: Duration,
    due: Duration,
    end: Duration,
    state: &'static str,
}

#[derive(Default)]
pub(super) struct Audit {
    arrivals: Vec<(Clip, bool, Usage, Usage)>,
    attempts: Vec<Vec<Job>>,
    ledger: Option<Ledger>,
    reports: Vec<Value>,
    pub(super) encrypted: bool,
    actual: Vec<Value>,
}

impl Audit {
    pub(super) fn stop(&mut self) {
        self.ledger = None;
    }

    pub(super) fn arrival(
        &mut self,
        brain: &Brain,
        before: Usage,
        after: Usage,
        inputs: &[Input],
        lost: &[(Instant, score::Checks)],
    ) {
        let input = inputs.last().unwrap();
        self.arrivals.push((input.clip, input.peer, before, after));
        if let Some(ledger) = &mut self.ledger {
            ledger.arrival(Clock::now(brain), before, after, inputs, lost);
            if self.encrypted {
                let state = brain.review.lock();
                let archive = state.window.as_ref().unwrap().archive.as_ref().unwrap();
                assert!(ledger.matches(archive));
            }
        }
    }

    pub(super) fn observe(&mut self, brain: &Brain, lane: &Lane, start: Instant) {
        self.attempts.push(
            lane.calls
                .lock()
                .unwrap()
                .iter()
                .map(|c| Job {
                    row: c.row,
                    stage: c.stage,
                    start: c.start - start,
                    due: c.due - start,
                    end: c.end - start,
                    state: c.result,
                })
                .collect(),
        );
        if self.encrypted {
            self.actual.push(rw29::report(brain));
        }
        if let Some(ledger) = &mut self.ledger {
            self.reports
                .push(ledger.report(Clock::now(brain), occupancy(brain)));
        }
    }
}

async fn study(cycles: usize, limit: usize, encrypted: bool) -> Result<(), BrainError> {
    let charges = Charges {
        command: calibrate(COMMAND).await?,
        talk: calibrate(TALKING).await?,
    };
    for rooms in [3, 4] {
        let mut reference = Audit::default();
        let mut observed = Audit {
            encrypted,
            ledger: Some(Ledger::new(limit, charges)),
            ..Default::default()
        };
        let a = run(rooms, cycles, limit, None, Some(&mut reference)).await?;
        let setup = encrypted.then_some(archive::Archive::enable_rw29 as Setup);
        let b = run(rooms, cycles, limit, setup, Some(&mut observed)).await?;
        assert!(reference.arrivals == observed.arrivals && reference.attempts == observed.attempts);
        assert_eq!((a.first_bytes, a.peak_bytes), (b.first_bytes, b.peak_bytes));
        assert_eq!(observed.reports.len(), 2);
        let mut phases = json!({});
        for (i, name, left, right) in [
            (0, "load", &a.load, &b.load),
            (1, "recovery", &a.recovery, &b.recovery),
        ] {
            let shadow = &observed.reports[i];
            assert!(left.same_rows(right) && left.summary == right.summary);
            let direct = &left.summary["evicted"][DIRECT];
            assert_eq!(direct["rows"], shadow["evicted_commands"]);
            assert_eq!(direct["completed"], shadow["eligible_complete"]);
            assert_eq!(left.summary["used_bytes"], shadow["active_raw_bytes"]);
            let active = &left.summary["retained"];
            let commands = active[DIRECT]["rows"].as_u64().unwrap();
            let conversations = active[TALK]["rows"].as_u64().unwrap();
            assert_eq!(shadow["active_rows"], commands + conversations);
            assert_eq!(
                shadow["primary_savings_bytes"],
                commands * charges.command.saved as u64 + conversations * charges.talk.saved as u64
            );
            let visible = commands + shadow["extra_visible"].as_u64().unwrap();
            assert!(visible <= commands + direct["rows"].as_u64().unwrap());
            phases[name] = json!({"a":left.summary, "shadow":shadow,"visible_commands":visible});
            if encrypted {
                let actual = &observed.actual[i];
                rw29::verify(actual, shadow);
                phases[name]["encrypted"] = actual.clone();
            }
        }
        let result = json!({
            "schema":if encrypted { "rw29-v1" } else { "rw28-v1" },"rooms":rooms,"cycles":cycles,"period_s":TICK,
            "recovery_s":180,"limit_bytes":limit,"cost_ms":COST,
            "command_charge_upper_bytes":charges.command.compact,
            "arrivals":reference.arrivals.len(),"phases":phases,
        });
        let tag = if encrypted { "RW29" } else { "RW28" };
        eprintln!("\n{tag} {result}");
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw28_pilot() -> Result<(), BrainError> {
    study(10, PILOT_BYTES, false).await
}

#[tokio::test(start_paused = true)]
#[ignore = "RW28 repeat RW27 A with and without the accounting observer, 768 MiB, three and four rooms"]
async fn rw28_full() -> Result<(), BrainError> {
    study(3_000, archive::LIMIT_MIB as usize * 1024 * 1024, false).await
}

// The ten-cycle pilot loses its first command before all trials finish.
// This independent fixture first allows a real command to finish, then
// fills the active archive with exactly three conversations.
#[tokio::test(start_paused = true)]
async fn rw28_complete_command_leaves_a_and_never_returns_to_work() -> Result<(), BrainError> {
    let charges = Charges {
        command: calibrate(COMMAND).await?,
        talk: calibrate(TALKING).await?,
    };
    let limit = 3 * (charges.talk.compact + charges.talk.saved);
    let mut audit = Audit {
        ledger: Some(Ledger::new(limit, charges)),
        ..Default::default()
    };
    let lane = lane(COST);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    configure(&brain, limit, None);
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let first = Instant::now();
    let feed = async {
        let mut inputs = Vec::new();
        for i in 0..4 {
            if i == 1 {
                for t in 1..=28 {
                    sleep_until(first + Duration::from_secs(t)).await;
                    session.renew(&clear, brain.now()).unwrap();
                }
            }
            let grant = session.renew(&clear, brain.now()).unwrap();
            let clip = if i == 0 {
                COMMAND
            } else {
                Clip {
                    room: i,
                    due: 28,
                    ..TALKING
                }
            };
            let lost = score::read(&brain, &inputs, 0..usize::from(i == 3));
            let before = occupancy(&brain);
            admit(&brain, &mut session, &grant, i, clip);
            inputs.push(Input { clip, peer: i == 0 });
            audit.arrival(&brain, before, occupancy(&brain), &inputs, &lost);
        }
        assert_eq!(occupancy(&brain), (3, limit));
        let active = brain.review.snapshot(brain.now()).archive_work.unwrap();
        assert_eq!(active.evicted.unwrap().completed, 1);
        let cut = lane.calls.lock().unwrap().len();
        sleep_until(first + Duration::from_secs(90)).await;
        {
            let calls = lane.calls.lock().unwrap();
            assert!(calls.len() > cut && calls[cut..].iter().all(|c| c.row != 0));
        }
        audit.observe(&brain, &lane, first);
        assert_eq!(audit.reports[0]["extra_visible"], 1);
        assert_eq!(
            audit.reports[0]["extra_reserved_bytes"],
            charges.command.compact
        );
        let paused = brain
            .review
            .configure(request_state(false, ""), brain.clock.clone())
            .await
            .unwrap();
        audit.stop();
        assert!(paused.archive_work.is_none() && audit.ledger.is_none());
        brain.shutdown();
    };
    let worker = TRACE.scope(brain.review.clone(), brain.run_command_review());
    tokio::join!(biased; feed, worker);
    Ok(())
}
