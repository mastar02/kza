//! The state counters never purge. Vary wall time independently of Tokio and
//! inject a notice inside the returning RPC, after the outer biased poll.
mod observer;
use super::*;
use std::sync::atomic::{AtomicI64, Ordering};

#[derive(Debug)]
struct Offset {
    clock: Arc<dyn BrainClock>,
    shift: AtomicI64,
}

impl Clock for Offset {
    fn now(&self) -> i64 {
        self.clock.now() + self.shift.load(Ordering::Relaxed)
    }
    fn monotonic(&self) -> Duration {
        self.clock.monotonic()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Event {
    Civil,
    Simultaneous,
    Monotonic,
    Timeout,
    Pause,
    Erase,
    ExternalExpiry,
    Voice,
    OwnerExpiry,
    RaceNotice,
    RacePause,
    RaceExpiry,
    CompleteRequest,
    PendingSignal,
    Incoming,
    Guests,
    Failed,
    Padding,
}

const DAY: i64 = 86_400_000;

tokio::task_local! {
    static RETURN: (Event, Arc<Review>, Arc<Offset>);
}

pub(super) fn at_return() {
    let _ = RETURN.try_with(|(event, review, offset)| match event {
        // An unrelated erasure leaves the owner alive and the generation
        // unchanged. Only the originally armed waiter sees this fence.
        Event::RaceNotice => review.forget(&utterance_id(100)),
        Event::RacePause => drop(review.register_change().unwrap()),
        Event::Simultaneous => assert_eq!(
            counters(review)
                .archive_work
                .unwrap()
                .expired
                .unwrap()
                .completed_with_trials,
            1
        ),
        Event::RaceExpiry => offset.shift.store(DAY, Ordering::Relaxed),
        _ => {}
    });
}

fn lane(cost: u64) -> Arc<Lane> {
    Arc::new(Lane {
        clips: vec![OLD, REQUEST],
        cost: [215, 215, cost, rw19::SIGNAL_MS],
        residual: false,
        calls: Mutex::default(),
    })
}

pub(super) fn counters(review: &Review) -> CommandReviewStatus {
    let mut status = CommandReviewStatus::default();
    review
        .lock()
        .window
        .as_ref()
        .unwrap()
        .summarize(&mut status);
    status
}

async fn check(event: Event) -> Result<(), BrainError> {
    check_at(event, 10_000).await
}

async fn check_at(event: Event, due_ms: u64) -> Result<(), BrainError> {
    check_history(event, due_ms, History::Clean).await
}

async fn check_history(event: Event, due_ms: u64, history: History) -> Result<(), BrainError> {
    use Event::*;
    let interrupt_ms = due_ms - 1900;
    let dir = tempfile::tempdir()?;
    let old = lane(if event == Failed {
        20_000
    } else {
        rw19::CPU_MS
    });
    let mut brain = open(dir.path(), Arc::new(Measured(old, history))).await?;
    let review = brain.review.clone();
    let mut session = review
        .pair_session(0, brain.now(), AmbientControlStatus::default())
        .unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    if event == CompleteRequest {
        attempt(&brain, &mut session, 0);
    } else {
        admit(&brain, &mut session, &ReviewGrant::default(), 0, OLD);
        if event == Timeout {
            // Two distinct retirement wakes during one comparison.
            advance(Duration::from_secs(8)).await;
            admit(&brain, &mut session, &ReviewGrant::default(), 1, OLD);
        }
    }
    let end = if event == PendingSignal { 11 } else { 65 };
    tokio::select! {
        _ = sleep_until(start + Duration::from_secs(end)) => (),
        _ = brain.run_command_review() => panic!("early shutdown"),
    }
    let prior = counters(&review).archive_work.unwrap().retained.unwrap();
    assert_eq!(prior.rows, 1 + u32::from(event == Timeout));
    assert_eq!(prior.trials_pending, u32::from(event == PendingSignal));
    assert_eq!(prior.comparison_failed, u32::from(event == Failed));
    if matches!(history, History::Trial(_)) {
        assert_eq!(prior.any_pending, 0);
        history.check(&prior, 1, 0);
    } else {
        assert_eq!(
            prior.completed_with_trials,
            prior.rows - u32::from(matches!(event, Failed | PendingSignal))
        );
    }
    if event == Padding {
        // Even an already scored padding clip retains the full reservation.
        let mut state = review.lock();
        let window = state.window.as_mut().unwrap();
        let bound = brain.now() - start.elapsed().as_millis() as u64 - OLD.ms;
        window.save("control", &[0; 4], "ensayo", bound).unwrap();
        for _ in 0..2 {
            let t = window.next("es").unwrap();
            window.score(t.id, t.profile, true);
        }
    }
    let clip = if event == CompleteRequest {
        REQUEST
    } else {
        OLD
    };
    let due = start + Duration::from_millis(vault::MAX_HOURS as u64 * 3_600_000 - 60_000 - clip.ms);
    let arrival = due - Duration::from_millis(due_ms);
    advance(arrival - Instant::now()).await;
    attempt(&brain, &mut session, HISTORY);
    if event == Padding {
        let status = counters(&review);
        assert_eq!((status.retained, status.compared, status.errors), (1, 1, 0));
        let state = review.lock();
        let window = state.window.as_ref().unwrap();
        assert_eq!(
            window.expiry_for(brain.now(), Instant::now(), true),
            Some(due)
        );
    }

    let newer = lane(match event {
        Timeout => 20_000,
        Simultaneous => due_ms - 6000,
        _ => rw19::CPU_MS,
    });
    let offset = Arc::new(Offset {
        clock: brain.clock.clone(),
        shift: AtomicI64::new(match event {
            Civil => 1000,
            Monotonic => -1000,
            _ => 0,
        }),
    });
    let fresh = Arc::get_mut(&mut brain).unwrap();
    fresh.clock = offset.clone();
    fresh.ml = Arc::new(Measured(newer.clone(), History::Clean));
    let at = |ms| arrival + Duration::from_millis(ms);
    let protected = matches!(event, CompleteRequest | PendingSignal | Failed | Padding);
    let feed = async {
        sleep_until(at(interrupt_ms)).await;
        let cpu = || {
            let calls = newer.calls.lock().unwrap();
            calls
                .iter()
                .find(|c| c.stage == CPU && c.row == 1)
                .map(|c| (c.start, c.result, c.end))
        };
        if protected {
            assert!(cpu().is_none(), "{event:?}");
        } else {
            let (start, result, _) = cpu().unwrap_or_else(|| panic!("missing CPU for {event:?}"));
            assert_eq!((start, result), (at(6000), "running"), "{event:?}");
        }
        // Hold a pending transition through the cutoff. Purging must not
        // require its completion or an external status or page request.
        let _pause = (event == Pause).then(|| review.register_change().unwrap());
        match event {
            Guests => {
                let closed = review.lock().window.as_ref().unwrap().closed.clone();
                let status = review
                    .configure(request_state(false, ""), brain.clock.clone())
                    .await
                    .unwrap();
                assert!(!status.enabled && status.private_mode && closed.is_cancelled());
                assert!(review.lock().window.is_none());
                assert_eq!(cpu(), Some((at(6000), "dropped", at(interrupt_ms))));
                let clear = AmbientControlStatus::default();
                assert!(session.renew(&clear, brain.now()).is_none());
                // Let both the old expiry and nominal CPU completion pass
                // without a status reader, shutdown or fresh admission.
                sleep_until(due.max(at(10_360)) + MIN_GAP).await;
                assert!(review.lock().window.is_none());
                assert_eq!(newer.calls.lock().unwrap().len(), 2);
                let paused = review.snapshot(brain.now());
                assert!(!paused.enabled && paused.private_mode);
                assert!(paused.archive_work.is_none());
                assert_eq!(paused.retained, 0);
                let resumed = review
                    .configure(all_present(&paused.revision), brain.clock.clone())
                    .await
                    .unwrap();
                assert!(resumed.enabled && resumed.private_mode);
                assert_ne!(resumed.revision, paused.revision);
                assert!(session.renew(&clear, brain.now()).is_none());
                assert_eq!(resumed.archive_work.unwrap().retained.unwrap().rows, 0);
                let mut fresh = review.pair_session(0, brain.now(), clear).unwrap();
                sleep_until(Instant::now() + IDLE + MIN_GAP).await;
                assert_eq!(newer.calls.lock().unwrap().len(), 2);
                // Positive control for the same worker and a fresh grant.
                let arrival = Instant::now();
                attempt(&brain, &mut fresh, HISTORY + 1);
                sleep_until(arrival + Duration::from_secs(16)).await;
                let rows = counters(&review).archive_work.unwrap().retained.unwrap();
                assert_eq!((rows.rows, rows.completed_with_trials), (1, 1));
                let calls = newer.calls.lock().unwrap();
                assert_eq!(calls.len(), 2 + 6);
                assert_eq!(calls[2].start, arrival + IDLE);
                assert!(calls[2..].iter().all(|c| c.result == "done"));
                brain.shutdown();
                return;
            }
            Incoming => attempt(&brain, &mut session, HISTORY + 1),
            Erase => review.forget(&utterance_id(HISTORY)),
            Voice => review.activity(),
            ExternalExpiry => {
                review.snapshot(brain.now() + 2000);
            }
            OwnerExpiry => offset.shift.store(DAY, Ordering::Relaxed),
            _ => {}
        }
        let boundary = if event == Civil {
            at(due_ms - 1000)
        } else {
            due
        };
        sleep_until(boundary - Duration::from_millis(1)).await;
        let before = counters(&review);
        assert_eq!(
            before.archive_work.unwrap().expired.unwrap().rows,
            u32::from(event == ExternalExpiry)
        );
        assert_eq!(before.retained, u32::from(event == Padding));
        sleep_until(boundary + Duration::from_millis(1)).await;
        let after = counters(&review);
        let expired = after.archive_work.unwrap().expired.unwrap();
        assert_eq!(
            expired.rows,
            1 + u32::from(event == OwnerExpiry),
            "{event:?}"
        );
        assert_eq!(
            expired.completed_with_trials,
            prior.completed_with_trials.min(1)
        );
        assert_eq!(after.retained, 0);
        if matches!(history, History::Trial(_)) {
            assert_eq!(expired, prior);
        }
        if event == Timeout {
            sleep_until(at(18_001)).await;
            assert_eq!(
                counters(&review).archive_work.unwrap().expired.unwrap(),
                prior
            );
            assert_eq!(cpu().unwrap().1, "running");
            sleep_until(at(24_001)).await;
        } else {
            sleep_until(at(10_400)).await;
        }
        let (started, result, ended) = cpu().unwrap();
        let work = counters(&review).archive_work.unwrap();
        let rows = work.retained.unwrap();
        let retired = work.expired.unwrap();
        assert_eq!(work.evicted.unwrap().rows, 0);
        assert_eq!(
            rows.rows + retired.rows,
            prior.rows + 1 + u32::from(event == Incoming) - u32::from(event == Erase)
        );
        assert_eq!(rows.comparison_failed, u32::from(event == Timeout));
        match event {
            CompleteRequest | PendingSignal | Failed | Padding => {
                assert!(started >= due);
                assert_eq!(result, "running");
            }
            Civil | Monotonic | Simultaneous => {
                let end = if event == Simultaneous {
                    due
                } else {
                    at(10_360)
                };
                assert_eq!((result, ended), ("done", end));
                assert_eq!(rows.comparison_pending, 0);
            }
            Guests => unreachable!(),
            Pause | Erase | ExternalExpiry | Voice | Incoming => {
                assert_eq!((result, ended), ("dropped", at(interrupt_ms)), "{event:?}");
                assert_eq!(
                    rows.comparison_pending,
                    u32::from(event != Erase) + u32::from(event == Incoming)
                );
            }
            Timeout => assert_eq!((result, ended), ("dropped", started + COMPARISON_RPC)),
            OwnerExpiry | RaceExpiry => {
                assert_eq!(rows.rows, 0);
                assert_eq!(retired.comparison_pending, 1);
                let expected = if event == OwnerExpiry {
                    ("dropped", due)
                } else {
                    ("done", at(10_360))
                };
                assert_eq!((result, ended), expected);
            }
            RaceNotice | RacePause => {
                assert_eq!((result, ended), ("done", at(10_360)));
                assert_eq!(rows.comparison_pending, 1);
            }
        }
        if event == Incoming {
            // The second request preempts the first but does not revoke it.
            // Both retain a peer view and must finish after renewed quiet.
            sleep_until(at(30_000)).await;
            let done = counters(&review).archive_work.unwrap().retained.unwrap();
            assert_eq!((done.rows, done.completed_with_trials), (2, 2));
            let calls = newer.calls.lock().unwrap();
            let resumed = &calls[2..];
            assert_eq!(resumed.len(), 11);
            assert_eq!(resumed[0].start, at(interrupt_ms) + IDLE);
            assert!(resumed.iter().all(|c| c.result == "done"));
            for (stage, n) in [(1, 1), (CPU, 2), (SIGNAL, 8)] {
                assert_eq!(resumed.iter().filter(|c| c.stage == stage).count(), n);
            }
        }
        brain.shutdown();
    };
    let worker = RETURN.scope(
        (event, review.clone(), offset.clone()),
        brain.run_command_review(),
    );
    tokio::join!(biased; feed, worker);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw80_either_clock_purges_during_cpu_without_resetting_its_timeout()
-> Result<(), BrainError> {
    for event in [
        Event::Civil,
        Event::Simultaneous,
        Event::Monotonic,
        Event::Timeout,
        Event::OwnerExpiry,
    ] {
        check(event).await?;
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw80_revocation_and_removal_win_even_on_the_returning_poll() -> Result<(), BrainError> {
    for event in [
        Event::Pause,
        Event::Erase,
        Event::ExternalExpiry,
        Event::Voice,
        Event::RaceNotice,
        Event::RacePause,
        Event::RaceExpiry,
    ] {
        check(event).await?;
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw80_pending_failed_and_padding_keep_the_full_reservation() -> Result<(), BrainError> {
    for event in [
        Event::CompleteRequest,
        Event::PendingSignal,
        Event::Failed,
        Event::Padding,
    ] {
        check(event).await?;
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw130_short_boundary_keeps_retirement_preemption_and_timeout() -> Result<(), BrainError> {
    // 5 s idle + 1 s short pass spacing, then exactly 2 s to expiry.
    // Exercise the same guards during the RPC and on the return poll.
    for event in [
        Event::Civil,
        Event::Monotonic,
        Event::OwnerExpiry,
        Event::Simultaneous,
        Event::ExternalExpiry,
        Event::Timeout,
        Event::Voice,
        Event::Incoming,
        Event::Guests,
        Event::Pause,
        Event::Erase,
        Event::RaceNotice,
        Event::RacePause,
        Event::RaceExpiry,
        Event::CompleteRequest,
        Event::PendingSignal,
        Event::Failed,
        Event::Padding,
    ] {
        // The 1 s wall-clock advance must still leave the transcript a
        // full 2 s reservation. Its following CPU slot then sees 1.5 s.
        check_at(event, if event == Event::Civil { 8500 } else { 8000 }).await?;
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw188_trial_failure_preserves_both_expiries_and_privacy_fences() -> Result<(), BrainError>
{
    for event in [
        Event::Civil,
        Event::Monotonic,
        Event::ExternalExpiry,
        Event::Guests,
        Event::Pause,
        Event::RacePause,
        Event::Erase,
    ] {
        check_history(event, 10_000, History::Trial(rw188::Fault::Quality(1))).await?;
    }
    Ok(())
}
