//! RW30. One conversation and one direct command in distinct rotating rooms
//! per RW27 tick. Each run starts from an empty, independently capped archive.
//! Observe bytes just after ordinary insertion, before polling the offer.
//! The reference A/A uses the unchanged RW27 delivery instead. No credit,
//! refund, timing change or extra review request enters either worker.
//! Ages start at admission. Evicted rows freeze at the instant of removal.
//! In a fresh archive, even keeping every peer for all 1,200 cycles costs
//! at most 783,091,200 bytes. The 128 MiB schedule necessarily displaces
//! rows in both formats. The smaller pilot uses an artificial 640 KiB cap.
mod identity;
mod report;

use super::*;

const LENGTHS: [u64; 5] = [1920, 2960, 3760, 4640, 5840];
const LARGE: usize = archive::LIMIT_MIB as usize * 1024 * 1024;
const RECOVERY: u64 = 180;
// Independent prediction from signal_trials::other_reservation. Verify the
// actual debit on every attachment and the exact one-byte boundary in isolation.
const EXTRA: usize = 16 + 512 + 16 + 64;
// Even the largest primary (<400 KiB) displaces fewer than eight minima
// (each body alone is >= 61,440 bytes). The optional debit cannot evict.
// Only published rows, always well below the row limit, never near expiry.
const WATCH: usize = 8;

fn saved(clip: Clip) -> usize {
    clip.ms as usize * 16 * 2
}

fn reserve(clip: Clip) -> usize {
    saved(clip) + EXTRA
}

fn worker_lane() -> Arc<Lane> {
    Arc::new(Lane {
        clips: std::iter::once(TALKING)
            .chain(LENGTHS.map(|ms| Clip { ms, ..COMMAND }))
            .collect(),
        cost: COST,
        residual: true,
        calls: Mutex::default(),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Entry {
    clip: Clip,
    before: usize,
    primary: usize,
    used: usize,
    removed: usize,
    offered: bool,
    attached: bool,
}

// Mirror the direct branch of rw3::deliver. Its combined return value
// otherwise hides the exact post-eviction, pre-attachment occupancy.
fn direct(brain: &Brain, session: &mut Session, i: usize, clip: Clip) -> (usize, bool, bool) {
    let samples = clip.ms as usize * 16;
    let energy = [2048u64, 1024].map(|s| s * s * samples as u64).to_vec();
    let now = brain.now();
    let u = AudioUtterance {
        room_id: ROOMS[clip.room].into(),
        utterance_id: utterance_id(i),
        sample_rate: 16_000,
        audio_start_bound_unix_ms: now - clip.ms,
        captured_at_unix_ms: now - clip.ms + 80,
        kind: UtteranceKind::Command.into(),
        speech_ratio: 1.0,
        pcm_f32le: 0.0625_f32.to_le_bytes().repeat(samples),
        channels: Some(v1::ChannelComparison {
            live_channel: Some(0),
            voice_frames: (samples / 1280) as u32,
            energy: energy.clone(),
            voice_energy: energy,
            background_energy: vec![0; 2],
            clipped_samples: vec![0; 2],
            zero_frames: vec![0; 2],
            ..Default::default()
        }),
        ..Default::default()
    };
    let review = &brain.review;
    review.attempt(&u, now);
    let admitted = occupancy(brain);
    review.activity();
    review.retain(&u, "ensayo", now);
    review.annotate(&u, "ensayo", true, now);
    assert_eq!(occupancy(brain), admitted);
    let Some(delivery) = session.next().now_or_never() else {
        return (admitted.1, false, false);
    };
    let fetch = delivery.expect("synthetic session closed");
    assert!(fetch.utterance_id == u.utterance_id && fetch.samples as usize == samples);
    let pcm = Zeroizing::new((-1024i16).to_le_bytes().repeat(samples));
    let ok = session.accept(
        seal(&fetch, pcm).unwrap(),
        &AmbientControlStatus::default(),
        now,
    );
    assert_eq!(
        occupancy(brain),
        (admitted.0, admitted.1 + usize::from(ok) * reserve(clip))
    );
    (admitted.1, true, ok)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Peer {
    Absent,
    Pending,
    Done,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tick {
    mono: Instant,
    wall: u64,
}

impl Tick {
    fn now(brain: &Brain) -> Self {
        Self {
            mono: Instant::now(),
            wall: brain.now(),
        }
    }

    fn elapsed(self, start: Self) -> u64 {
        let ms = self
            .mono
            .checked_duration_since(start.mono)
            .unwrap()
            .as_millis() as u64;
        assert_eq!(self.wall.checked_sub(start.wall), Some(ms));
        ms
    }
}

// Keep the cursor ordinal, opposite state, RW27 checks and observation
// clock together even when the same insertion retires several rows.
struct Retired {
    ordinal: usize,
    state: Peer,
    checks: score::Checks,
    at: Tick,
}

#[derive(Default)]
struct Ledger {
    start: Option<Tick>,
    inputs: Vec<Input>,
    entries: Vec<Entry>,
    retired: Vec<Retired>,
}

impl Ledger {
    // The acoustic cursor needs no transcript. For the oldest absent
    // prefix the room must have no row at or before this ordinal. Every
    // present row, including a conversation, must match the exact capture.
    fn observe(&self, brain: &Brain, i: usize) -> Option<Peer> {
        let input = &self.inputs[i];
        let clip = input.clip;
        let state = brain.review.lock();
        let archive = state.window.as_ref().unwrap().archive.as_ref().unwrap();
        let name = ROOMS[clip.room];
        let room = brain.review.scope.iter().position(|v| v == name).unwrap();
        let page = archive
            .acoustic_page(room, name, i as u64 + 2, brain.now(), false)
            .unwrap();
        let row = page["rows"].as_array().unwrap().first()?;
        let at = self.start.unwrap().wall + clip.due * 1000 - clip.ms + 80;
        assert!(row["index"] == i + 1 && row["kind"] == clip.kind && row["at_ms"] == at);
        let status = match row["trial_coverage"][1]["trial_state"].as_str().unwrap() {
            "absent" => Peer::Absent,
            "pending" => Peer::Pending,
            "done" => Peer::Done,
            "unavailable" => Peer::Failed,
            _ => panic!("unexpected peer state"),
        };
        assert_eq!(input.peer, status != Peer::Absent);
        Some(status)
    }

    fn insert(
        &mut self,
        brain: &Brain,
        session: &mut Session,
        grant: &ReviewGrant,
        clip: Clip,
        original: bool,
        limit: usize,
    ) {
        assert!(matches!(clip.kind, DIRECT | TALK));
        let now = Tick::now(brain);
        assert_eq!(now.elapsed(*self.start.get_or_insert(now)), clip.due * 1000);
        let i = self.inputs.len();
        let head = self.retired.len();
        let (count, before) = occupancy(brain);
        assert_eq!(count, i - head);
        let watch = head..(head + WATCH).min(i);
        let checks = score::read(brain, &self.inputs, watch.clone());
        assert_eq!(checks.len(), watch.len());
        let prior: Vec<_> = watch
            .zip(checks)
            .map(|(ordinal, (at, checks))| {
                assert_eq!(at, now.mono);
                Retired {
                    ordinal,
                    state: self.observe(brain, ordinal).unwrap(),
                    checks,
                    at: now,
                }
            })
            .collect();
        let (primary, offered, attached) = if clip.kind == DIRECT && !original {
            direct(brain, session, i, clip)
        } else {
            // Calibration only. The measured runs never reconstruct free
            // space from whether a fetch was returned.
            let ok = deliver(brain, session, grant, i, clip) && clip.kind == DIRECT;
            (occupancy(brain).1 - usize::from(ok) * reserve(clip), ok, ok)
        };
        let (kept, used) = occupancy(brain);
        assert!(used <= limit && primary <= used && kept > 0);
        let removed = (count + 1).checked_sub(kept).unwrap();
        assert!(removed <= prior.len());
        self.inputs.push(Input {
            clip,
            peer: attached,
        });
        let expected = if attached {
            Peer::Pending
        } else {
            Peer::Absent
        };
        assert!(self.observe(brain, i) == Some(expected));
        // The count alone cannot prove FIFO. Verify every missing ordinal
        // before assigning its old checks. A fresh insertion and precisely
        // this many removals leave no room for any other loss.
        for old in prior.into_iter().take(removed) {
            assert_eq!(old.ordinal, self.retired.len());
            assert!(self.observe(brain, old.ordinal).is_none());
            self.retired.push(old);
        }
        if removed > 0 && self.retired.len() < i {
            assert!(self.observe(brain, self.retired.len()).is_some());
        }
        assert_eq!(kept, self.inputs.len() - self.retired.len());
        assert_eq!(Tick::now(brain), now);
        self.entries.push(Entry {
            clip,
            before,
            primary,
            used,
            removed,
            offered,
            attached,
        });
    }

    fn phase(&self, brain: &Brain, lane: &Lane, start: Instant) -> Phase {
        let now = Tick::now(brain);
        let origin = self.start.unwrap();
        assert_eq!(start, origin.mono);
        let lost: Vec<_> = self
            .retired
            .iter()
            .enumerate()
            .map(|(i, row)| {
                assert_eq!(row.ordinal, i, "retired capture out of order");
                (row.at.mono, row.checks)
            })
            .collect();
        // RW27 independently reconciles all retained indices, RPCs and
        // eviction totals and requires zero expired or skipped rows.
        let work = score::snapshot(brain, lane, &self.inputs, &lost, start);
        let mut peers = Vec::new();
        for (i, input) in self.inputs.iter().enumerate() {
            let (state, at, evicted) = match self.retired.get(i) {
                Some(row) => (row.state, row.at, true),
                None => (self.observe(brain, i).unwrap(), now, false),
            };
            let age_ms = at
                .elapsed(origin)
                .checked_sub(input.clip.due * 1000)
                .unwrap();
            if input.clip.kind == DIRECT {
                peers.push(Standing {
                    ms: input.clip.ms,
                    state,
                    age_ms,
                    evicted,
                });
            }
        }
        assert_eq!(Tick::now(brain), now);
        Phase { work, peers }
    }
}

#[derive(PartialEq, Eq)]
struct Standing {
    ms: u64,
    state: Peer,
    age_ms: u64,
    evicted: bool,
}

struct Phase {
    work: Snapshot,
    peers: Vec<Standing>,
}

type Job = (usize, usize, Duration, Duration, Duration, &'static str);

struct Trial {
    entries: Vec<Entry>,
    load: Phase,
    recovery: Phase,
    calls: Vec<Job>,
}

async fn trial(
    cycles: usize,
    limit: usize,
    setup: Option<Setup>,
    original: bool,
) -> Result<Trial, BrainError> {
    let lane = worker_lane();
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    configure(&brain, limit, setup);
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let first = Instant::now();
    let loading = cycles as u64 * TICK;
    assert!(loading + RECOVERY + 75 < u64::from(vault::MAX_HOURS) * 3600 && cycles * 2 < 8192);
    let feed = async {
        let mut ledger = Ledger::default();
        for t in 0..loading {
            sleep_until(first + Duration::from_secs(t)).await;
            let grant = session.renew(&clear, brain.now()).unwrap();
            if !t.is_multiple_of(TICK) {
                continue;
            }
            let cycle = (t / TICK) as usize;
            let command = Clip {
                ms: LENGTHS[cycle % LENGTHS.len()],
                ..COMMAND
            };
            for (source, offset) in [(TALKING, 0), (command, 2)] {
                let clip = Clip {
                    room: (cycle + offset) % 4,
                    due: t,
                    ..source
                };
                ledger.insert(&brain, &mut session, &grant, clip, original, limit);
                assert_eq!(Instant::now(), first + Duration::from_secs(t));
            }
        }
        sleep_until(first + Duration::from_secs(loading)).await;
        let load = ledger.phase(&brain, &lane, first);
        sleep_until(first + Duration::from_secs(loading + RECOVERY)).await;
        let recovery = ledger.phase(&brain, &lane, first);
        let calls = lane
            .calls
            .lock()
            .unwrap()
            .iter()
            .map(|c| {
                (
                    c.row,
                    c.stage,
                    c.start - first,
                    c.due - first,
                    c.end - first,
                    c.result,
                )
            })
            .collect();
        brain.shutdown();
        Trial {
            entries: ledger.entries,
            load,
            recovery,
            calls,
        }
    };
    let worker = TRACE.scope(brain.review.clone(), brain.run_command_review());
    let (result, ()) = tokio::join!(biased; feed, worker);
    Ok(result)
}

fn same(a: &Trial, b: &Trial) {
    assert!(a.entries == b.entries && a.calls == b.calls);
    for (x, y) in [(&a.load, &b.load), (&a.recovery, &b.recovery)] {
        assert!(x.peers == y.peers && x.work.same_rows(&y.work));
        assert_eq!(x.work.summary, y.work.summary);
    }
}

async fn study(cycles: usize, tight: usize) -> Result<(), BrainError> {
    for (limit, pressure) in [(LARGE, false), (tight, true)] {
        let a = trial(cycles, limit, None, false).await?;
        if pressure {
            let original = trial(cycles, limit, None, true).await?;
            same(&a, &original);
        }
        let b = trial(cycles, limit, CANDIDATE, false).await?;
        assert_eq!(a.entries.len(), 2 * cycles);
        assert_eq!(a.entries.len(), b.entries.len());
        for (x, y) in a.entries.iter().zip(&b.entries) {
            assert_eq!(x.clip, y.clip);
            if !pressure {
                assert_eq!((x.removed, y.removed), (0, 0));
                assert_eq!(x.primary - x.before, y.primary - y.before + saved(x.clip));
            }
        }
        for arm in [&a, &b] {
            assert_eq!(arm.entries.iter().any(|e| e.removed > 0), pressure);
            assert!(arm.entries.iter().any(|e| e.attached));
            assert_eq!(
                pressure,
                arm.entries
                    .iter()
                    .any(|e| { e.clip.kind == DIRECT && limit - e.primary < reserve(e.clip) })
            );
            assert!(arm.calls.iter().any(|c| c.1 == 3));
            assert!(arm.calls.iter().any(|c| c.1 == CPU));
        }
        let result = json!({
            "schema":"rw30-v1","synthetic_only":true,"pressure":pressure,
            "aa_checked":pressure,"rooms":4,"cycles":cycles,"period_s":TICK,
            "recovery_s":RECOVERY,"limit_bytes":limit,"cost_ms":COST,
            "background_ms":TALKING.ms,"direct_ms":LENGTHS,"opposite_extra_bytes":EXTRA,
            "a":report::describe(&a,limit,true),"b":report::describe(&b,limit,false),
            "paired_attach":report::paired(&a,&b),
            "paired_load":a.load.work.paired(&b.load.work),
            "paired_recovery":a.recovery.work.paired(&b.recovery.work),
        });
        eprintln!("\nRW30 {result}");
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw30_pilot() -> Result<(), BrainError> {
    study(5, 640 * 1024).await
}

#[tokio::test(start_paused = true)]
#[ignore = "RW30. 4h40 of matched virtual arrivals per run, 768 and 128 MiB, sequential archives"]
async fn rw30_full() -> Result<(), BrainError> {
    study(1_200, 128 * 1024 * 1024).await
}

// Single-row controls. No worker, prior row, eviction or asynchronous
// refund can contribute to these measurements.
async fn isolated(limit: usize, setup: Option<Setup>, epoch: u64) -> Result<Entry, BrainError> {
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), worker_lane()).await?;
    configure(&brain, limit, setup);
    let clear = AmbientControlStatus::default();
    let mut session = brain
        .review
        .pair_session(epoch, brain.now(), clear)
        .unwrap();
    advance(Duration::from_secs(10)).await;
    let grant = session.renew(&clear, brain.now()).unwrap();
    let mut ledger = Ledger::default();
    let clip = Clip {
        ms: LENGTHS[0],
        ..COMMAND
    };
    ledger.insert(&brain, &mut session, &grant, clip, false, limit);
    let row = ledger.entries[0];
    assert_eq!((row.before, row.removed), (0, 0));
    brain.shutdown();
    Ok(row)
}

#[tokio::test(start_paused = true)]
async fn rw30_exact_debit_and_same_primary_marginal_byte() -> Result<(), BrainError> {
    let baseline = isolated(LARGE, None, 0).await?;
    let cost = reserve(baseline.clip);
    assert!(baseline.attached);
    assert_eq!(baseline.used - baseline.primary, cost);
    for slack in [cost - 1, cost] {
        let row = isolated(baseline.primary + slack, None, 0).await?;
        assert_eq!(row.offered, slack == cost);
        assert_eq!(row.attached, row.offered);
    }
    // Same cap for raw and compact. Saving the body pays exactly the
    // opposite PCM. Metadata still needs 608 real bytes in the archive.
    for slack in [EXTRA - 1, EXTRA] {
        let limit = baseline.primary + slack;
        let a = isolated(limit, None, 0).await?;
        let b = isolated(limit, CANDIDATE, 0).await?;
        assert_eq!(a.primary - b.primary, saved(a.clip));
        assert!(!a.offered);
        assert_eq!((b.offered, b.attached), (slack == EXTRA, slack == EXTRA));
        let budget = report::admissions(&[a], limit, true);
        let spot = &budget["all"]["raw_only"];
        assert_eq!(spot["saving_alone_covers_peer"], 0);
        assert_eq!(spot["saving_covers_observed_gap"], usize::from(b.attached));
        assert_eq!(spot["remaining_gap_bytes"]["max"], EXTRA - slack);
        assert!(
            report::admissions(&[b], limit, false)["all"]
                .get("raw_only")
                .is_none()
        );
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw30_epoch_mismatch_is_not_a_capacity_loss() -> Result<(), BrainError> {
    // The synthetic publication carries epoch 0. A different session
    // cannot ask for its other channel, regardless of available bytes.
    let row = isolated(LARGE, None, 1).await?;
    assert!(!row.offered && !row.attached);
    let report = report::admissions(&[row], LARGE, true);
    assert_eq!(report["all"]["rejected_with_budget"], 1);
    assert_eq!(report["all"]["rejected_short"], 0);
    Ok(())
}
