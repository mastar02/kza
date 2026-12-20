//! RW30-Q. Force one insertion to evict a completed opposite trial and a
//! pending one. Two distinct ordinals even share a length and capture time.
use super::*;

async fn several(limit: usize, victims: usize) -> Result<(), BrainError> {
    let lane = worker_lane();
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    configure(&brain, limit, None);
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let feed = async {
        let mut ledger = Ledger::default();
        for room in 0..4 {
            if room == 1 {
                for t in 1..=28 {
                    sleep_until(start + Duration::from_secs(t)).await;
                    session.renew(&clear, brain.now()).unwrap();
                }
            }
            let grant = session.renew(&clear, brain.now()).unwrap();
            let clip = Clip {
                room,
                ms: if room == 3 { LENGTHS[4] } else { LENGTHS[0] },
                due: if room == 0 { 0 } else { 28 },
                ..COMMAND
            };
            ledger.insert(&brain, &mut session, &grant, clip, false, limit);
            if room == 2 {
                assert!(ledger.retired.is_empty());
                let before = ledger.phase(&brain, &lane, start);
                assert!(before.peers[0].state == Peer::Done);
                assert!(before.peers[1].state == Peer::Pending);
                assert!(before.peers[2].state == Peer::Absent);
            }
        }
        assert_eq!(ledger.entries[3].removed, victims);
        assert_eq!(ledger.retired.len(), victims);
        // The clock remains live for survivors only. Stay below the five
        // seconds of idle time required before any new job can run.
        for delta in [0, 2] {
            sleep_until(start + Duration::from_secs(28 + delta)).await;
            let after = ledger.phase(&brain, &lane, start);
            assert_eq!(after.peers.len(), 4);
            for (i, expected) in [Peer::Done, Peer::Pending, Peer::Absent, Peer::Absent]
                .into_iter()
                .enumerate()
            {
                let row = &after.peers[i];
                assert!(row.state == expected);
                assert_eq!(row.evicted, i < victims);
                let age = if i == 0 {
                    28
                } else if i < victims {
                    0
                } else {
                    delta
                };
                assert_eq!(row.age_ms, age * 1000);
            }
        }
        brain.shutdown();
    };
    let worker = TRACE.scope(brain.review.clone(), brain.run_command_review());
    tokio::join!(biased; feed, worker);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw30_multiple_evictions_keep_distinct_trials_and_ages() -> Result<(), BrainError> {
    several(535_000, 2).await?;
    several(500_000, 3).await
}
