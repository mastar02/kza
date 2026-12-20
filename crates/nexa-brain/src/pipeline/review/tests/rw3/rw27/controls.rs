//! Isolate natural expiry, capacity, timeout and pause from the main calendar.
use super::*;

#[tokio::test(start_paused = true)]
async fn rw27_either_clock_retires_a_pending_row_once() -> Result<(), BrainError> {
    for setup in [None, CANDIDATE] {
        for civil in [true, false] {
            let dir = tempfile::tempdir()?;
            let brain = open(dir.path(), lane(COST)).await?;
            configure(&brain, PILOT_BYTES, setup);
            let clear = AmbientControlStatus::default();
            let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
            advance(Duration::from_secs(10)).await;
            let now = brain.now();
            let grant = session.renew(&clear, now).unwrap();
            admit(&brain, &mut session, &grant, 0, TALKING);
            let initial = brain.review.snapshot(now).archive_work.unwrap();
            assert_eq!(initial.retained.unwrap().any_pending, 1);
            let left = u64::from(vault::MAX_HOURS) * 3_600_000 - 60_000 - TALKING.ms;
            if !civil {
                advance(Duration::from_millis(left - 1)).await;
            }
            let end = if civil { now + left } else { now };
            let before = brain.review.snapshot(end - u64::from(civil));
            assert_eq!(before.archive_work, Some(initial));
            if !civil {
                advance(Duration::from_millis(1)).await;
            }
            let after = brain.review.snapshot(end).archive_work.unwrap();
            assert_eq!(after.retained.unwrap().rows, 0);
            assert_eq!(after.evicted.unwrap().rows, 0);
            assert_eq!(after.expired, initial.retained);
            assert_eq!(brain.review.snapshot(end + left).archive_work, Some(after));
            brain.shutdown();
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Event {
    Refill,
    Pause,
    Timeout,
}

async fn interrupt(setup: Option<Setup>, event: Event) -> Result<(), BrainError> {
    let mut cost = COST;
    cost[CPU] = COMPARISON_RPC.as_millis() as u64 + 100;
    let lane = lane(cost);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    // Exactly one synthetic 4 s conversation fits in either representation.
    configure(&brain, 270_000, setup);
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let first = Instant::now();
    let feed = async {
        let grant = session.renew(&clear, brain.now()).unwrap();
        admit(&brain, &mut session, &grant, 0, TALKING);
        sleep_until(first + Duration::from_secs(7)).await;
        {
            let calls = lane.calls.lock().unwrap();
            let call = calls.last().unwrap();
            assert_eq!((call.stage, call.result), (CPU, "running"));
        }
        let before = brain.review.snapshot(brain.now()).archive_work.unwrap();
        assert_eq!(before.retained.unwrap().comparison_pending, 1);
        match event {
            Event::Refill => {
                let grant = session.renew(&clear, brain.now()).unwrap();
                admit(&brain, &mut session, &grant, 1, TALKING);
            }
            Event::Pause => {
                let old = brain.review.lock().generation.clone();
                let paused = brain
                    .review
                    .configure(request_state(false, ""), brain.clock.clone())
                    .await
                    .unwrap();
                assert!(
                    paused.archive_work.is_none() && session.renew(&clear, brain.now()).is_none()
                );
                let fresh = brain
                    .review
                    .configure(all_present(&paused.revision), brain.clock.clone())
                    .await
                    .unwrap();
                assert_ne!(old, fresh.revision);
                configure(&brain, 270_000, setup);
            }
            Event::Timeout => {}
        }
        sleep_until(first + Duration::from_secs(34)).await;
        let after = brain.review.snapshot(brain.now()).archive_work.unwrap();
        assert_eq!(after.expired.unwrap().rows, 0);
        if event == Event::Pause {
            assert_eq!(after.retained.unwrap().rows, 0);
            assert_eq!(after.evicted.unwrap().rows, 0);
            assert_eq!(occupancy(&brain), (0, 0));
        } else {
            let retained = after.retained.unwrap();
            assert_eq!(retained.rows, 1);
            assert_eq!((retained.comparison_failed, retained.any_failed), (1, 1));
            assert_eq!((retained.comparison_pending, retained.completed), (0, 0));
            if event == Event::Refill {
                assert_eq!(after.evicted, before.retained);
            } else {
                assert_eq!(after.evicted.unwrap().rows, 0);
            }
        }
        brain.shutdown();
    };
    let worker = TRACE.scope(brain.review.clone(), brain.run_command_review());
    tokio::join!(biased; feed, worker);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw27_refill_pause_resume_and_terminal_failure_during_an_rpc() -> Result<(), BrainError> {
    for setup in [None, CANDIDATE] {
        for event in [Event::Refill, Event::Pause, Event::Timeout] {
            interrupt(setup, event).await?;
        }
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw27_peer_only_counts_when_the_fourth_job_fits() -> Result<(), BrainError> {
    for setup in [None, CANDIDATE] {
        let dir = tempfile::tempdir()?;
        let brain = open(dir.path(), lane(COST)).await?;
        // A single 800 ms command fits. The real optional reservation
        // fits too only if storing the primary actually saves space.
        configure(&brain, 70_000, setup);
        let clear = AmbientControlStatus::default();
        let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
        advance(Duration::from_secs(10)).await;
        let grant = session.renew(&clear, brain.now()).unwrap();
        let peer = deliver(&brain, &mut session, &grant, 0, COMMAND);
        assert_eq!(peer, setup.is_some());
        let inputs = [Input {
            clip: COMMAND,
            peer,
        }];
        let checks = score::read(&brain, &inputs, 0..1);
        assert_eq!(checks.len(), 1);
        assert!(occupancy(&brain).1 <= 70_000);
        brain.shutdown();
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw27_reconciles_the_full_cursor_across_multiple_private_pages() -> Result<(), BrainError> {
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane(COST)).await?;
    configure(&brain, 8 * 1024 * 1024, CANDIDATE);
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let mut inputs = Vec::new();
    for i in 0..28 {
        let grant = session.renew(&clear, brain.now()).unwrap();
        admit(&brain, &mut session, &grant, i, TALKING);
        inputs.push(Input {
            clip: TALKING,
            peer: false,
        });
        advance(Duration::from_secs(1)).await;
    }
    assert_eq!(score::read(&brain, &inputs, 0..28).len(), 28);
    assert_eq!(score::read(&brain, &inputs, 2..27).len(), 25);
    brain.shutdown();
    Ok(())
}
