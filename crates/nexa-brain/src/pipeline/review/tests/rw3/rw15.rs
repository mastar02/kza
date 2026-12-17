//! RW15. Observe the real consumer through its RPC boundary. No direct
//! Notify access, private state mutation or artificial budget adjustments.
use super::*;

fn lane(stage: usize) -> Arc<Lane> {
    let mut cost = [215, 215, 4300, 290];
    if stage != CPU {
        cost[stage] = 1850; // > MIN_GAP, still below ACTIVE_RPC.
    }
    Arc::new(Lane {
        clips: vec![Clip::new(0, DIRECT, 0)],
        cost,
        residual: false,
        calls: Mutex::default(),
    })
}

async fn command(brain: &Brain, lane: &Lane) {
    let mut session = brain
        .review
        .pair_session(0, brain.now(), AmbientControlStatus::default())
        .unwrap();
    advance(Duration::from_secs(10)).await;
    admit(
        brain,
        &mut session,
        &ReviewGrant::default(),
        0,
        lane.clips[0],
    );
}

fn pending(lane: &Lane, stage: usize) {
    let calls = lane.calls.lock().unwrap();
    let c = calls.last().unwrap();
    assert_eq!((c.stage, c.result), (stage, "running"));
    assert!(c.start < Instant::now() && Instant::now() < c.due);
}

#[tokio::test(start_paused = true)]
async fn rw15_first_poll_after_idle_does_not_charge_a_stored_wake() -> Result<(), BrainError> {
    let lane = lane(CPU);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    command(&brain, &lane).await;
    let ready = Instant::now() + IDLE;
    // The consumer first gets a poll when the whole idle interval has
    // already elapsed. No live activity takes place during either trial.
    advance(IDLE).await;
    let stop = async {
        sleep_until(ready + Duration::from_secs(30)).await;
        brain.shutdown();
    };
    tokio::join!(biased; stop, brain.run_command_review());
    let calls = lane.calls.lock().unwrap();
    assert_eq!(calls[0].start, ready);
    assert_eq!(calls.len(), 8);
    assert!(calls.iter().all(|c| c.result == "done"));
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Event {
    Single,
    Burst,
    Voice,
}

async fn exercise(stage: usize, events: &[Event]) -> Result<(), BrainError> {
    let lane = lane(stage);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    command(&brain, &lane).await;
    let start = Instant::now();
    let first = start + Duration::from_millis([5000, 7000, 8000, 12300][stage]);
    let mut changes = Vec::new();
    let feed = async {
        for (i, event) in events.iter().enumerate() {
            // The first interruption is after MIN_GAP. Further ones fall
            // inside the next RPC even if it started one slot late.
            let spacing = if stage == CPU { 2300 } else { 1500 };
            sleep_until(first + Duration::from_millis(1100 + spacing * i as u64)).await;
            pending(&lane, stage);
            changes.push(Instant::now());
            // Independent erasure fences need not target the active clip.
            // Two completions can run between polls of the single reader.
            brain.review.forget(&utterance_id(10 + i * 2));
            match event {
                Event::Single => {}
                Event::Burst => brain.review.forget(&utterance_id(11 + i * 2)),
                Event::Voice => brain.review.activity(),
            }
        }
        sleep_until(start + Duration::from_secs(45)).await;
        brain.shutdown();
    };
    tokio::join!(biased; feed, brain.run_command_review());
    let calls = lane.calls.lock().unwrap();
    let failures = metrics::verify(&brain, &lane.clips, &calls, &[start]);
    let chosen = calls
        .iter()
        .filter(|c| c.stage == stage)
        .collect::<Vec<_>>();
    eprintln!(
        "RW15 stage={} events={events:?} rpc_ms={:?} third={failures:?}",
        STAGES[stage],
        chosen
            .iter()
            .map(|c| ((c.start - start).as_millis(), c.result))
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        chosen
            .iter()
            .filter(|c| c.result == "dropped")
            .map(|c| c.end)
            .collect::<Vec<_>>(),
        changes
    );
    let spent = matches!((stage, events.len()), (0, 2) | (CPU, 4) | (3, 3));
    assert_eq!(
        failures[0].as_deref(),
        (stage == CPU && spent).then_some("interrupted")
    );
    assert_eq!(calls.len(), 8 + changes.len() - usize::from(spent));
    assert_eq!(chosen[0].start, first);
    for (i, (&at, event)) in changes.iter().zip(events).enumerate() {
        if spent && i + 1 == events.len() {
            break;
        }
        let ready = if matches!(event, Event::Voice) {
            at + IDLE
        } else {
            at
        };
        assert_eq!(chosen[i + 1].start, ready.max(chosen[i].start + MIN_GAP));
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw15_two_interrupted_comparisons_can_still_finish() -> Result<(), BrainError> {
    exercise(CPU, &[Event::Single; 2]).await?;
    exercise(CPU, &[Event::Burst; 2]).await
}

#[tokio::test(start_paused = true)]
async fn rw15_real_comparison_interruptions_still_exhaust_the_budget() -> Result<(), BrainError> {
    exercise(CPU, &[Event::Single; 4]).await
}

#[tokio::test(start_paused = true)]
async fn rw15_signal_does_not_spend_an_attempt_before_dispatch() -> Result<(), BrainError> {
    exercise(3, &[Event::Burst, Event::Single]).await
}

#[tokio::test(start_paused = true)]
async fn rw15_padding_keeps_its_one_retry() -> Result<(), BrainError> {
    exercise(0, &[Event::Burst]).await
}

#[tokio::test(start_paused = true)]
async fn rw15_transcript_does_not_lose_a_slot() -> Result<(), BrainError> {
    exercise(1, &[Event::Burst]).await
}

#[tokio::test(start_paused = true)]
async fn rw15_voice_still_forces_a_new_idle_period() -> Result<(), BrainError> {
    exercise(CPU, &[Event::Voice]).await
}

#[tokio::test(start_paused = true)]
async fn rw15_pending_pause_cancels_before_rotation_and_never_revives_old_work()
-> Result<(), BrainError> {
    let mut lane = lane(CPU);
    Arc::get_mut(&mut lane)
        .unwrap()
        .clips
        .push(Clip::new(1, DIRECT, 0));
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    command(&brain, &lane).await;
    let review = &brain.review;
    let old = review.status(brain.now()).await.revision;
    let lease = review.evaluation_window().unwrap();
    let at = Instant::now() + Duration::from_millis(9100);
    let feed = async {
        sleep_until(at).await;
        pending(&lane, CPU);
        // Simulate a status reader already holding the transition gate.
        // register_change must interrupt immediately, before the writer
        // can persist a guest pause or rotate the generation.
        let guard = review.transition.read().await;
        let pause = review.configure(request_state(false, ""), brain.clock.clone());
        tokio::pin!(pause);
        assert!(pause.as_mut().now_or_never().is_none());
        assert!(lease.is_cancelled());
        assert!(review.evaluation_window().is_none());
        sleep_until(at + IDLE * 2).await;
        {
            let calls = lane.calls.lock().unwrap();
            assert_eq!(calls.len(), 4);
            assert_eq!((calls[3].end, calls[3].result), (at, "dropped"));
        }
        drop(guard);
        let paused = pause.await.unwrap();
        assert!(!paused.enabled && paused.revision != old);
        assert_eq!(paused.saved_requests, 0);
        assert!(review.evaluation_window().is_none());
        let next = review
            .configure(all_present(&paused.revision), brain.clock.clone())
            .await
            .unwrap();
        assert!(next.enabled && next.revision != paused.revision && next.revision != old);
        assert_eq!(next.saved_requests, 0);
        assert!(lease.is_cancelled());

        let mut session = review
            .pair_session(0, brain.now(), AmbientControlStatus::default())
            .unwrap();
        sleep_until(Instant::now() + Duration::from_secs(10)).await;
        let arrival = Instant::now();
        admit(
            &brain,
            &mut session,
            &ReviewGrant::default(),
            1,
            lane.clips[1],
        );
        sleep_until(arrival + Duration::from_secs(35)).await;
        let status = review.status(brain.now()).await;
        assert_eq!((status.saved_requests, status.comparison_completed), (1, 1));
        brain.shutdown();
        arrival
    };
    let (arrival, ()) = tokio::join!(biased; feed, brain.run_command_review());
    let calls = lane.calls.lock().unwrap();
    assert_eq!(calls.len(), 4 + 8);
    assert!(calls[..4].iter().all(|c| c.row == 0));
    assert_eq!(calls[4].start, arrival + IDLE);
    assert!(calls[4..].iter().all(|c| c.row == 1 && c.result == "done"));
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw15_signal_and_padding_still_stop_after_real_interruptions() -> Result<(), BrainError> {
    exercise(0, &[Event::Single; 2]).await?;
    exercise(3, &[Event::Single; 3]).await
}

#[tokio::test(start_paused = true)]
async fn rw15_expiry_precedes_the_first_reservation_despite_an_old_notice() -> Result<(), BrainError>
{
    let lane = lane(CPU);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    command(&brain, &lane).await;
    advance(Duration::from_secs(24 * 3600)).await;
    let stop = async {
        // No status observer doing a purge on the worker's behalf.
        tokio::time::sleep(IDLE).await;
        let state = brain.review.lock();
        let window = state.window.as_ref().unwrap();
        assert_eq!(window.archive.as_ref().unwrap().retained_rows(), 0);
        drop(state);
        brain.shutdown();
    };
    tokio::join!(biased; stop, brain.run_command_review());
    assert!(lane.calls.lock().unwrap().is_empty());
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw15_live_bursts_keep_the_reader_parked_until_the_last_idle_deadline()
-> Result<(), BrainError> {
    let lane = lane(CPU);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    command(&brain, &lane).await;
    let start = Instant::now();
    let feed = async {
        for i in 1..=16 {
            sleep_until(start + Duration::from_millis(500 * i)).await;
            brain.review.activity();
            brain.review.activity();
        }
        let ready = Instant::now() + IDLE;
        sleep_until(ready + Duration::from_secs(30)).await;
        brain.shutdown();
        ready
    };
    let (ready, ()) = tokio::join!(biased; feed, brain.run_command_review());
    let calls = lane.calls.lock().unwrap();
    assert_eq!(calls[0].start, ready);
    assert_eq!(calls.len(), 8);
    assert!(calls.iter().all(|c| c.result == "done"));
    Ok(())
}
