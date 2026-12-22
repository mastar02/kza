//! RV443. Test-only, per-row delay for the last try after both a busy reply
//! and a further interruption. No knowledge of the native release or future input.
use super::*;

tokio::task_local! { static ACTIVE: (); }

pub(super) async fn run<T>(f: impl std::future::Future<Output = T>) -> T {
    ACTIVE.scope((), f).await
}

pub(in crate::pipeline::review) fn enabled() -> bool {
    ACTIVE.try_with(|_| ()).is_ok()
}

pub(in crate::pipeline::review) fn release() -> Option<Instant> {
    enabled().then(|| Instant::now() + IDLE + MIN_GAP)
}

fn lane() -> Arc<Lane> {
    Arc::new(Lane {
        clips: vec![Clip::new(0, DIRECT, 0), Clip::new(1, CUT, 0)],
        cost: [215, 215, 5101, 290],
        residual: true,
        calls: Mutex::default(),
    })
}

fn ms(t: u64) -> Duration {
    Duration::from_millis(t)
}

async fn pulses(brain: &Brain, first: Instant, second_ms: u64) {
    for offset in [100, second_ms] {
        sleep_until(first + ms(offset)).await;
        brain.review.activity();
    }
}

#[derive(Clone, Copy)]
enum Extra {
    Quiet,
    Live,
    Cut(u64),
    Pause,
}

async fn burst(second_ms: u64, extra: Extra) -> Result<Vec<Call>, BrainError> {
    let lane = lane();
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let review = &brain.review;
    let clear = AmbientControlStatus::default();
    let mut session = review.pair_session(0, brain.now(), clear).unwrap();
    advance(ms(10000)).await;
    let arrival = Instant::now();
    let first = arrival + ms(8000);
    let mut arrivals = vec![arrival];
    admit(
        &brain,
        &mut session,
        &ReviewGrant::default(),
        0,
        lane.clips[0],
    );
    let feed = async {
        pulses(&brain, first, second_ms).await;
        match extra {
            Extra::Quiet => {}
            Extra::Live => {
                sleep_until(first + ms(20900)).await;
                review.activity();
            }
            Extra::Cut(at) => {
                sleep_until(first + ms(at)).await;
                let grant = session.renew(&clear, brain.now()).unwrap();
                admit(&brain, &mut session, &grant, 1, lane.clips[1]);
                arrivals.push(Instant::now());
            }
            Extra::Pause => {
                sleep_until(first + ms(15700)).await;
                let lease = review.evaluation_window().unwrap();
                let paused = review
                    .configure(request_state(false, ""), brain.clock.clone())
                    .await
                    .unwrap();
                assert!(lease.is_cancelled() && !paused.enabled);
                let resumed = review
                    .configure(all_present(&paused.revision), brain.clock.clone())
                    .await
                    .unwrap();
                assert!(resumed.enabled && resumed.revision != paused.revision);
            }
        }
        sleep_until(first + ms(60000)).await;
        brain.shutdown();
    };
    tokio::join!(biased; feed, brain.run_command_review());
    let calls = std::mem::take(&mut *lane.calls.lock().unwrap());
    let cpu = calls
        .iter()
        .filter(|c| c.stage == CPU && c.row == 0)
        .collect::<Vec<_>>();
    assert_eq!(cpu.len(), if matches!(extra, Extra::Pause) { 3 } else { 4 });
    for (call, (start, end, outcome)) in cpu.iter().zip([
        (0, 100, "dropped"),
        (5100, 5100, "busy"),
        (10100, second_ms, "dropped"),
    ]) {
        assert_eq!(
            (call.start, call.end, call.result),
            (first + ms(start), first + ms(end), outcome)
        );
    }
    if matches!(extra, Extra::Pause) {
        assert_eq!(review.snapshot(brain.now()).saved_requests, 0);
        assert_eq!(calls.last().unwrap().end, first + ms(second_ms));
    } else {
        let failures = metrics::verify(&brain, &lane.clips[..arrivals.len()], &calls, &arrivals);
        let missed = (cpu[3].result != "done").then_some("interrupted");
        assert_eq!(failures[0].as_deref(), missed);
        assert!(failures[1..].iter().all(Option::is_none));
        assert_eq!(
            calls
                .iter()
                .filter(|c| c.row == 0 && c.stage == 3 && c.result == "done")
                .count(),
            4
        );
    }
    Ok(calls)
}

fn last_try(calls: &[Call]) -> (Duration, Duration, &'static str) {
    let mut cpu = calls.iter().filter(|c| c.row == 0 && c.stage == CPU);
    let first = cpu.next().unwrap().start;
    let last = cpu.next_back().unwrap();
    (last.start - first, last.end - first, last.result)
}

#[tokio::test(start_paused = true)]
async fn rv443_recovers_rv440_but_loses_a_completed_comparison_to_later_activity()
-> Result<(), BrainError> {
    for (second, extra, normal, candidate) in [
        (
            10200,
            Extra::Quiet,
            (15200, 15200, "busy"),
            (16200, 21301, "done"),
        ),
        (
            10202,
            Extra::Quiet,
            (15202, 20303, "done"),
            (16202, 21303, "done"),
        ),
        (
            10202,
            Extra::Live,
            (15202, 20303, "done"),
            (16202, 20900, "dropped"),
        ),
    ] {
        for (got, (start, end, outcome)) in [
            (burst(second, extra).await?, normal),
            (run(burst(second, extra)).await?, candidate),
        ] {
            assert_eq!(last_try(&got), (ms(start), ms(end), outcome));
        }
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rv443_revoke_while_waiting_discards_the_held_row() -> Result<(), BrainError> {
    run(burst(10200, Extra::Pause)).await?;
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rv443_other_work_can_use_the_gap_but_may_arrive_during_the_shifted_rpc()
-> Result<(), BrainError> {
    let start = |calls: &[Call]| {
        let origin = calls.iter().find(|c| c.stage == CPU).unwrap().start;
        let other = calls.iter().find(|c| c.row == 1).unwrap();
        assert_eq!((other.stage, other.result), (1, "done"));
        other.start - origin
    };
    let waiting = run(burst(10202, Extra::Cut(15500))).await?;
    assert_eq!(start(&waiting), ms(15500));
    // A later arrival cannot interrupt either CPU. It exposes a delay
    // even though the scheduler never holds back a different ready row.
    let control = burst(10202, Extra::Cut(16400)).await?;
    let shifted = run(burst(10202, Extra::Cut(16400))).await?;
    assert_eq!(start(&shifted), start(&control) + MIN_GAP);
    Ok(())
}

// Let the real consumer produce the three preceding attempts just before
// expiry. At the last slot step the civil clock separately from Tokio's.
async fn boundary(civil: bool, left_ms: u64) -> Result<(), BrainError> {
    let lane = lane();
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let review = &brain.review;
    let mut session = review
        .pair_session(0, brain.now(), AmbientControlStatus::default())
        .unwrap();
    advance(ms(10000)).await;
    let clip = lane.clips[0];
    admit(&brain, &mut session, &ReviewGrant::default(), 0, clip);
    let ttl = Duration::from_secs(u64::from(vault::MAX_HOURS) * 3600 - 60);
    let due = Instant::now() + ttl - ms(clip.ms);
    let slot = due - ms(left_ms + u64::from(civil));
    let first = slot - ms(15202);
    advance(first - ms(8000) - Instant::now()).await;
    review.activity();
    let feed = async {
        pulses(&brain, first, 10202).await;
        sleep_until(slot - ms(1)).await;
    };
    tokio::select! {
        _ = feed => (),
        _ = brain.run_command_review() => panic!("unexpected shutdown"),
    }
    advance(ms(1)).await;
    assert_eq!(Instant::now(), slot);
    assert_eq!(
        lane.calls
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.stage == CPU)
            .map(|c| c.result)
            .collect::<Vec<_>>(),
        ["dropped", "busy", "dropped"]
    );
    let wall = || {
        if civil {
            brain.now() + 1
        } else {
            brain.now() - 1
        }
    };
    {
        let state = review.lock();
        let window = state.window.as_ref().unwrap();
        assert_eq!(
            window.expiry_for(wall(), slot, true),
            Some(slot + ms(left_ms))
        );
    }
    let poll = || {
        let (idle, job) = review.schedule(wall(), "es", false, first + ms(10100) + MIN_GAP);
        (idle, job.map(|(_, job)| job.input.mode()))
    };
    let (idle, job) = poll();
    if left_ms > 19000 {
        assert_eq!((idle, job), (MIN_GAP, None));
        advance(MIN_GAP - ms(1)).await;
        assert_eq!(poll(), (ms(1), None));
        advance(ms(1)).await;
        assert_eq!(poll().1, Some(SttMode::Review));
    } else {
        // A full 18 s budget must still fit strictly. A last chance
        // now must not be lost by delaying to an exact expiry boundary.
        assert_eq!(job, (left_ms > 18000).then_some(SttMode::Review));
    }
    advance(ms(left_ms) - (Instant::now() - slot)).await;
    let work = review.snapshot(wall()).archive_work.unwrap();
    assert_eq!(work.retained.unwrap().rows, 0);
    assert_eq!(work.expired.unwrap().rows, 1);
    brain.shutdown();
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rv443_both_expiries_veto_delay_at_the_exact_reservation_boundary() -> Result<(), BrainError>
{
    for civil in [false, true] {
        for left in [18000, 18001, 19000, 19001] {
            run(boundary(civil, left)).await?;
        }
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rv443_unchanged_limits_on_three_busy_or_four_actual_interruptions()
-> Result<(), BrainError> {
    for residual in [false, true] {
        let mut lane = lane();
        let config = Arc::get_mut(&mut lane).unwrap();
        config.residual = residual;
        config.cost[CPU] = 16000;
        let dir = tempfile::tempdir()?;
        let brain = open(dir.path(), lane.clone()).await?;
        let mut session = brain
            .review
            .pair_session(0, brain.now(), AmbientControlStatus::default())
            .unwrap();
        advance(ms(10000)).await;
        let arrival = Instant::now();
        admit(
            &brain,
            &mut session,
            &ReviewGrant::default(),
            0,
            lane.clips[0],
        );
        let first = arrival + ms(8000);
        let feed = async {
            for t in [100, 5200, 10300, 15400] {
                sleep_until(first + ms(t)).await;
                brain.review.activity();
                if residual {
                    break;
                }
            }
            sleep_until(first + ms(60000)).await;
            brain.shutdown();
        };
        tokio::join!(biased; feed, run(brain.run_command_review()));
        let calls = lane.calls.lock().unwrap();
        let got = calls
            .iter()
            .filter(|c| c.stage == CPU)
            .map(|c| ((c.start - first).as_millis(), c.result))
            .collect::<Vec<_>>();
        let (expected, cause) = if residual {
            (
                [
                    (0, "dropped"),
                    (5100, "busy"),
                    (10100, "busy"),
                    (15100, "busy"),
                ],
                "busy",
            )
        } else {
            (
                [
                    (0, "dropped"),
                    (5100, "dropped"),
                    (10200, "dropped"),
                    (15300, "dropped"),
                ],
                "interrupted",
            )
        };
        assert_eq!(got, expected);
        let failures = metrics::verify(&brain, &lane.clips[..1], &calls, &[arrival]);
        assert_eq!(failures[0].as_deref(), Some(cause));
    }
    Ok(())
}
