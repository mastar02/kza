//! RW27-P. Fixed arrivals and RPC costs on the real review worker. Run the
//! same calendar with two fresh, private archives. No simulated byte credit.
//! The load phase and a fixed recovery period are separate observations.
//! Virtual time measures queueing and service, never compression wall time.
//! Run with --release --lib rw27_pilot -- --nocapture, or rw27_full
//! with --ignored --nocapture. Read only the lines beginning with RW27.
//! The fixed recovery period is not a drain-until-success. Each latency
//! distribution counts observed successes, alongside pending/failed rows.
mod controls;
mod rw28;
mod rw30;
mod rw31;
mod score;

use super::*;
use score::{Input, Snapshot};

// The A/A calibration remains a separate regression when B is linked.
type Setup = fn(&mut archive::Archive);
const CANDIDATE: Option<Setup> = Some(archive::Archive::enable_compact_audio);
const TICK: u64 = 14;
const COMMAND: Clip = Clip {
    kind: DIRECT,
    room: 0,
    ms: 800,
    due: 0,
};
const TALKING: Clip = Clip {
    kind: TALK,
    room: 0,
    ms: 4_000,
    due: 0,
};
const COST: [u64; 4] = [215, 215, rw19::CPU_MS, rw19::SIGNAL_MS];
const PILOT_BYTES: usize = 1536 * 1024;

tokio::task_local! { static TRACE: Arc<Review>; }

// Durations identify the two classes, not individual jobs. Match each
// non-padding RPC to the one running archive row. The ordinal is local.
pub(super) fn row(stage: usize, default: usize) -> usize {
    if stage == 0 {
        return default;
    }
    TRACE
        .try_with(|review| {
            let state = review.lock();
            let archive = state.window.as_ref().unwrap().archive.as_ref().unwrap();
            archive.running_synthetic_row()
        })
        .unwrap_or(default)
}

fn lane(cost: [u64; 4]) -> Arc<Lane> {
    Arc::new(Lane {
        clips: vec![COMMAND, TALKING],
        cost,
        residual: true,
        calls: Mutex::default(),
    })
}

fn configure(brain: &Brain, bytes: usize, setup: Option<Setup>) {
    let mut state = brain.review.lock();
    let archive = state.window.as_mut().unwrap().archive.as_mut().unwrap();
    if let Some(enable) = setup {
        enable(archive);
    }
    archive.cap_synthetic_bytes(bytes);
    assert_eq!(archive.synthetic_usage(), 0);
}

fn occupancy(brain: &Brain) -> (usize, usize) {
    let state = brain.review.lock();
    let archive = state.window.as_ref().unwrap().archive.as_ref().unwrap();
    (archive.retained_rows(), archive.synthetic_usage())
}

struct Arm {
    first_bytes: usize,
    peak_bytes: usize,
    load: Snapshot,
    recovery: Snapshot,
}

async fn run(
    rooms: usize,
    cycles: usize,
    bytes: usize,
    setup: Option<Setup>,
    mut audit: Option<&mut rw28::Audit>,
) -> Result<Arm, BrainError> {
    let monitor = audit.as_ref().is_some_and(|audit| audit.encrypted);
    let lane = lane(COST);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    configure(&brain, bytes, setup);
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let first = Instant::now();
    let loading = TICK * cycles as u64;
    let feed = async {
        let mut inputs = Vec::new();
        let mut lost = Vec::new();
        let mut peak_bytes = 0;
        let mut first_bytes = 0;
        for t in 0..loading {
            sleep_until(first + Duration::from_secs(t)).await;
            let grant = session.renew(&clear, brain.now()).unwrap();
            if !t.is_multiple_of(TICK) {
                continue;
            }
            let cycle = (t / TICK) as usize;
            // Two simultaneous background arrivals, plus a command in a
            // distinct room every sixth cycle. RW17 PCM in both arms.
            for (offset, source) in [TALKING, TALKING, COMMAND].into_iter().enumerate() {
                if source.kind == DIRECT && cycle % 6 != 1 {
                    continue;
                }
                let clip = Clip {
                    room: (cycle + cycle / 6 + offset) % rooms,
                    due: t,
                    ..source
                };
                let i = inputs.len();
                let head = lost.len();
                // Published rows only, no expiry in this schedule. One
                // conversation can displace at most a command plus another
                // conversation. Read their actual checks before the insert.
                let old = score::read(&brain, &inputs, head..(head + 2).min(i));
                let before = audit.as_ref().map(|_| occupancy(&brain));
                let delivered = deliver(&brain, &mut session, &grant, i, clip);
                let (kept, used) = occupancy(&brain);
                assert!(used <= bytes && kept > 0);
                if i == 0 {
                    first_bytes = used;
                }
                peak_bytes = peak_bytes.max(used);
                let removed = i + 1 - kept - head;
                assert!(removed <= old.len());
                lost.extend(old.into_iter().take(removed));
                assert_eq!(Instant::now(), first + Duration::from_secs(t));
                inputs.push(Input {
                    clip,
                    peer: clip.kind == DIRECT && delivered,
                });
                if let (Some(audit), Some(before)) = (&mut audit, before) {
                    audit.arrival(&brain, before, (kept, used), &inputs, &lost[head..]);
                }
            }
        }
        let observe = || score::snapshot(&brain, &lane, &inputs, &lost, first);
        sleep_until(first + Duration::from_secs(loading)).await;
        let load = observe();
        if let Some(audit) = &mut audit {
            audit.observe(&brain, &lane, first);
        }
        sleep_until(first + Duration::from_secs(loading + 180)).await;
        let recovery = observe();
        if let Some(audit) = &mut audit {
            audit.observe(&brain, &lane, first);
            audit.stop();
        }
        brain.shutdown();
        Arm {
            first_bytes,
            peak_bytes,
            load,
            recovery,
        }
    };
    let worker = TRACE.scope(brain.review.clone(), brain.run_command_review());
    let paired = async { tokio::join!(biased; feed, worker).0 };
    if monitor {
        return Ok(rw28::rw29::monitored(&brain, paired).await);
    }
    Ok(paired.await)
}

async fn compare(cycles: usize, bytes: usize, candidate: Option<Setup>) -> Result<(), BrainError> {
    for rooms in [3, 4] {
        let a = run(rooms, cycles, bytes, None, None).await?;
        let b = run(rooms, cycles, bytes, candidate, None).await?;
        // Calibrate pressure only on the reference pilot. Zero pending
        // losses is a valid outcome for the candidate or the long run.
        if bytes == PILOT_BYTES {
            assert!(
                a.load.summary["evicted"][TALK]["any_pending"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
        }
        let describe = |arm: &Arm| {
            json!({
                "first_bytes":arm.first_bytes,"peak_bytes":arm.peak_bytes,
                "load":arm.load.summary,"recovery":arm.recovery.summary,
            })
        };
        if candidate.is_none() {
            assert_eq!(describe(&a), describe(&b));
            assert!(a.load.same_rows(&b.load) && a.recovery.same_rows(&b.recovery));
        } else {
            assert_eq!(
                a.first_bytes.checked_sub(b.first_bytes),
                Some(TALKING.ms as usize * 16 * 2)
            );
        }
        let report = json!({
            "schema":"rw27-p-v1","mode":if candidate.is_some() {"ab"} else {"aa"},
            "rooms":rooms,"cycles":cycles,"limit_bytes":bytes,
            "stages":STAGES,"archive_stages":&STAGES[1..],
            "cost_ms":COST,"period_s":TICK,"recovery_s":180,
            "a":describe(&a),"b":describe(&b),
            "paired_load":a.load.paired(&b.load),
            "paired_recovery":a.recovery.paired(&b.recovery),
        });
        eprintln!("\nRW27 {report}");
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw27_pilot() -> Result<(), BrainError> {
    compare(10, PILOT_BYTES, CANDIDATE).await
}

#[tokio::test(start_paused = true)]
async fn same_format_calibrates_the_archive_study() -> Result<(), BrainError> {
    compare(10, PILOT_BYTES, None).await
}

#[tokio::test(start_paused = true)]
#[ignore = "RW27 long pressure test. Two independent 768 MiB archives per room count, sequentially"]
async fn rw27_full() -> Result<(), BrainError> {
    compare(3_000, archive::LIMIT_MIB as usize * 1024 * 1024, CANDIDATE).await
}
