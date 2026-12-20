//! RW17. Exercise the real review consumer with recurring conversation
//! labels. Only the source room changes between the two calendars.
use super::*;

const PERIOD: Duration = Duration::from_secs(14);
const COMMAND_EVERY: usize = 60;
const FULL: usize = 3_000;
const COMMAND: Clip = Clip {
    kind: DIRECT,
    room: 1,
    ms: 800,
    due: 0,
};
const BACKGROUND: Clip = Clip {
    kind: TALK,
    room: 0,
    ms: 4_000,
    due: 0,
};

// Follow the normal cursor even when the first command has scrolled off
// the newest page. Check the sealed partner's own status for each command.
fn commands(brain: &Brain, expected: &str) -> Vec<u64> {
    let revision = brain.review.lock().generation.clone();
    let mut before = 0;
    let mut indices = Vec::new();
    loop {
        let query = json!({
            "view":"private_review", "room_id":ROOMS[COMMAND.room],
            "revision":revision, "before":before
        });
        let page = brain
            .review
            .transcript_page(&query.to_string(), brain.now())
            .unwrap();
        let document: Value = serde_json::from_str(&page).unwrap();
        let rows = document["rows"].as_array().unwrap();
        for row in rows {
            let index = row["index"].as_u64().unwrap();
            assert!(before == 0 || index < before);
            before = index;
            if row["kind"] == DIRECT {
                // The fixture's audio bound is 80 ms before capture.
                let bound = row["at_ms"].as_u64().unwrap() - 80;
                let lifetime = u64::from(vault::MAX_HOURS) * 3600 - 60;
                assert_eq!(row["expires_at"], bound / 1000 + lifetime);
                assert_eq!(row["check"], "done");
                assert_eq!(row["evaluation"]["status"], expected);
                for view in ["neutral", "other_neutral", "peak", "hp100"] {
                    assert_eq!(row["signal_trials"][view]["status"], expected);
                }
                indices.push(index);
            }
        }
        if !rows.last().is_some_and(|row| row["older"] == true) {
            return indices;
        }
    }
}

async fn rotation(rooms: usize, cycles: usize) -> Result<(), BrainError> {
    // Repeated lengths identify the two classes in Lane; private indices
    // identify individual commands, including the one that leaves storage.
    // Every synthetic RPC fits MIN_GAP. After IDLE, 9 dispatches fit in
    // each period. A talk needs 5, and a command adds 8 once in 60 periods.
    // Keep the actual 18 s reservation, regardless of the observed cost.
    let lane = Arc::new(Lane {
        clips: vec![BACKGROUND, COMMAND],
        cost: [215, 215, 900, 383],
        residual: false,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let control = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), control).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let mut inserted = 0;
    let mut orders = 0;
    let feed = async {
        for sec in 0..cycles as u64 * PERIOD.as_secs() {
            sleep_until(start + Duration::from_secs(sec)).await;
            let grant = session.renew(&control, brain.now()).unwrap();
            assert!(nexa_proto::pair::incomplete::enabled(&grant));
            if !sec.is_multiple_of(PERIOD.as_secs()) {
                continue;
            }
            let i = (sec / PERIOD.as_secs()) as usize;
            let talk = Clip {
                room: i % rooms,
                ..BACKGROUND
            };
            admit(&brain, &mut session, &grant, inserted, talk);
            inserted += 1;
            if i % COMMAND_EVERY == 3 {
                assert_ne!(talk.room, COMMAND.room);
                admit(&brain, &mut session, &grant, inserted, COMMAND);
                inserted += 1;
                orders += 1;
            }
            if cycles == FULL && i >= 3 {
                // A 4 s talk was captured 3.92 s before admission. Renewal
                // after 56 s beats the earlier civil cutoff by 80 ms.
                let state = brain.review.lock();
                let vault = state.window.as_ref().unwrap();
                let ready = state.last_live + IDLE;
                assert!(vault.next_expiry(brain.now()).unwrap() > ready + COMPARISON_RPC);
                let wait = vault
                    .archive
                    .as_ref()
                    .unwrap()
                    .idle_wait(brain.now(), PERIOD * 4);
                // Both clocks are active. The earlier civil cutoff is
                // 3.92 s before the former monotonic scheduling limit.
                let horizon = (Instant::now() + wait) - ready;
                assert_eq!(
                    horizon + Duration::from_millis(BACKGROUND.ms - 80),
                    Duration::from_secs(if rooms == 4 { 13 } else { 27 })
                );
            }
            // The oldest command is still available 100 periods before
            // the full run ends. Verify its progress before eviction.
            if i + 1 == FULL - 100 {
                let snapshot = brain.review.snapshot(brain.now());
                assert_eq!(snapshot.archive_evicted, 0);
                let ids = commands(&brain, "done");
                assert_eq!(ids.len(), orders);
                assert_eq!(ids.last(), Some(&5));
            }
        }
        sleep_until(start + PERIOD * cycles as u32).await;
        let snapshot = brain.review.snapshot(brain.now());
        let ids = commands(&brain, "done");
        let mut counts = [[0_usize; 4]; 2];
        for call in lane.calls.lock().unwrap().iter() {
            counts[call.row][call.stage] += 1;
            assert_eq!(call.result, "done");
        }
        eprintln!(
            "RW17 rooms={rooms} cycles={cycles} elapsed_s={} calls={counts:?} orders={orders} retained={} evicted={}",
            start.elapsed().as_secs(),
            ids.len(),
            snapshot.archive_evicted
        );
        assert_eq!(snapshot.archive_skipped, 0);
        assert_eq!(snapshot.archive_unreadable, 0);
        assert_eq!(
            snapshot.rechecked + snapshot.archive_evicted,
            inserted as u32
        );
        assert_eq!(snapshot.saved_requests as usize, ids.len());
        let work = snapshot.archive_work.unwrap();
        assert_eq!(work.expired.unwrap().rows, 0);
        assert_eq!(work.evicted.unwrap().rows, snapshot.archive_evicted);
        assert_eq!(work.retained.unwrap().rows, snapshot.rechecked);
        for group in [work.retained.unwrap(), work.evicted.unwrap()] {
            assert_eq!(group.completed_with_trials, group.rows);
            assert_eq!((group.any_pending, group.any_failed), (0, 0));
        }
        assert_eq!(counts[0], [0, cycles, cycles, 3 * cycles]);
        assert_eq!(counts[1], [orders * 2, orders, orders, 4 * orders]);
        if cycles == FULL {
            assert!(snapshot.archive_evicted > 0);
            assert_eq!(ids.len(), orders - 1);
            assert!(!ids.contains(&5));
        } else {
            assert_eq!(ids, [5]);
            sleep_until(start + PERIOD * cycles as u32 + Duration::from_secs(180)).await;
            assert_eq!(commands(&brain, "done"), [5]);
        }
        brain.shutdown();
    };
    tokio::join!(biased; feed, brain.run_command_review());
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw17_command_and_other_channel_finish_while_labels_rotate() -> Result<(), BrainError> {
    // Check the private page during replenishment. A successful drain
    // after the conversations stop cannot establish progress under load.
    rotation(3, 12).await?;
    rotation(4, 12).await
}

#[tokio::test(start_paused = true)]
#[ignore = "RW17 full 768 MiB synthetic archive, aggregate counters only"]
async fn rw17_rotating_labels_no_longer_hold_a_command_until_eviction() -> Result<(), BrainError> {
    rotation(3, FULL).await?;
    rotation(4, FULL).await
}

/// Observe the consumer without status calls, renewals or other work at
/// the cutoff. The original CPU dispatch must survive the label's expiry,
/// with its original timeout, and without retaining the speaker center.
async fn cross_label_deadline(cost: u64, expected: &str) -> Result<(), BrainError> {
    let clips = rw14::first_pair(37);
    let lane = Arc::new(Lane {
        clips: clips.to_vec(),
        cost: [215, 215, cost, 290],
        residual: false,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let ms = |offset| start + Duration::from_millis(offset);
    let feed = async {
        for second in 0..=37 {
            sleep_until(start + Duration::from_secs(second)).await;
            let grant = session.renew(&clear, brain.now()).unwrap();
            if let Some(i) = clips.iter().position(|c| c.due == second) {
                admit(&brain, &mut session, &grant, i, clips[i]);
            }
        }
        let label_remaining = || {
            let state = brain.review.lock();
            let archive = state.window.as_ref().unwrap().archive.as_ref().unwrap();
            assert_eq!(archive.retained_rows(), 2);
            archive.idle_wait(brain.now(), PERIOD)
        };
        let check_cpu = |result: &str, finish: Option<Instant>| {
            let calls = lane.calls.lock().unwrap();
            let mut cpu = calls.iter().filter(|c| c.row == 1 && c.stage == CPU);
            let call = cpu.next().unwrap();
            assert!(cpu.next().is_none());
            assert_eq!(call.start, ms(45000));
            assert_eq!(call.result, result);
            if let Some(instant) = finish {
                assert_eq!(call.end, instant);
            }
        };
        sleep_until(ms(53600)).await;
        assert_eq!(label_remaining(), Duration::from_millis(80));
        check_cpu("running", None);
        sleep_until(ms(53700)).await;
        // If the old entry were still present, idle_wait would be zero.
        assert_eq!(label_remaining(), PERIOD);
        check_cpu("running", None);
        let end = ms(45000) + Duration::from_millis(cost).min(COMPARISON_RPC);
        sleep_until(end + Duration::from_millis(10)).await;
        check_cpu(expected, Some(end));
        brain.shutdown();
    };
    tokio::join!(biased; feed, brain.run_command_review());
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw17_purge_centers_during_a_single_read_and_preserve_its_timeout() -> Result<(), BrainError>
{
    cross_label_deadline(12_000, "done").await?;
    cross_label_deadline(20_000, "dropped").await
}

#[tokio::test(start_paused = true)]
async fn rw17_revocation_between_the_outer_waiter_and_the_rpc_prevents_first_poll()
-> Result<(), BrainError> {
    let dir = tempfile::tempdir()?;
    let brain = open(
        dir.path(),
        Arc::new(Lane {
            clips: vec![],
            cost: [215, 215, 12_000, 290],
            residual: false,
            calls: Mutex::default(),
        }),
    )
    .await?;
    let generation = brain.review.lock().generation.clone();
    let polls = std::cell::Cell::new(0);
    let rpc = || async {
        polls.set(polls.get() + 1);
    };
    assert_eq!(brain.with_label_expiry(&generation, rpc()).await, Some(()));
    assert_eq!(polls.get(), 1);
    assert_eq!(brain.with_label_expiry("obsolete", rpc()).await, None);
    assert_eq!(polls.get(), 1);
    let transition = brain.review.register_change().unwrap();
    assert_eq!(brain.with_label_expiry(&generation, rpc()).await, None);
    assert_eq!(polls.get(), 1);
    drop(transition);
    assert_eq!(brain.with_label_expiry(&generation, rpc()).await, Some(()));
    let window = brain.review.lock().window.take().unwrap();
    assert_eq!(brain.with_label_expiry(&generation, rpc()).await, None);
    brain.review.lock().window = Some(window);
    assert_eq!(polls.get(), 2);
    brain.shutdown.cancel();
    assert_eq!(brain.with_label_expiry(&generation, rpc()).await, None);
    assert_eq!(polls.get(), 2);
    Ok(())
}
