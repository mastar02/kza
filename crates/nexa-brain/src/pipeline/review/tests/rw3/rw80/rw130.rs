//! RW130. One low-priority worker, synthetic clocks, no live ML service.
use super::*;

const ROWS: usize = 8;

#[tokio::test(start_paused = true)]
async fn rw130_idle_budget_under_refill_and_after_quiet() -> Result<(), BrainError> {
    // Identical arrivals. A 15 s period gives strictly less than 10 s
    // after IDLE (a simultaneous arrival wins). Count only work that
    // actually completed before the cutoff, then reconcile the drain.
    for cpu_ms in [6000, 10000] {
        let clips = (0..ROWS)
            .map(|i| Clip::new(i, TALK, i as u64 * 15))
            .collect();
        let run = simulate(clips, ROWS as u64 * 15, cpu_ms, rw19::SIGNAL_MS, false).await?;
        let before = [1, CPU, SIGNAL].map(|stage| {
            run.calls
                .iter()
                .filter(|c| c.stage == stage && c.result == "done" && c.end < run.cutoff)
                .count()
        });
        let drops = run.calls.iter().filter(|c| c.result == "dropped").count();
        let failed = run.failures.iter().flatten().count();
        let drain_ms = run
            .calls
            .last()
            .unwrap()
            .end
            .saturating_duration_since(run.cutoff)
            .as_millis();
        eprintln!(
            "RW130 cpu_ms={cpu_ms} horizon_s=120 done={before:?} dropped={drops} terminal={failed} drain_ms={drain_ms}"
        );
        assert_eq!(failed, 0);
        assert_eq!(run.calls.len(), ROWS * 5 + drops);
        for row in 0..ROWS {
            let completed = run
                .calls
                .iter()
                .filter(|c| c.row == row && c.result == "done")
                .map(|c| c.stage)
                .collect::<Vec<_>>();
            assert_eq!(completed, [1, CPU, SIGNAL, SIGNAL, SIGNAL], "row {row}");
        }
        if cpu_ms == 6000 {
            assert_eq!(before, [ROWS, ROWS, 3 * ROWS]);
            assert_eq!((drops, drain_ms), (0, 0));
        } else {
            assert_eq!(before, [ROWS - 1, 0, 0]);
            assert_eq!(drops, ROWS - 1);
            let interrupted = run.calls.iter().filter(|c| c.result == "dropped");
            for (call, arrival) in interrupted.zip(&run.arrivals[1..]) {
                assert_eq!((call.stage, call.end), (CPU, *arrival));
            }
            // After the last IDLE, eight full CPUs, one second read and
            // 24 signals. The final signal needs no following MIN_GAP.
            assert_eq!(drain_ms, 94_000 + u128::from(rw19::SIGNAL_MS));
        }
    }
    Ok(())
}

// Eight completed conversations expire two seconds apart. Move the
// fresh arrival by one millisecond, holding all other work identical.
// Short reads still need their entire shared reservation. The third
// read can purge the unrelated old rows without restarting its RPC.
async fn expiration(margin_ms: u64, padding: bool) -> Result<Duration, BrainError> {
    let lane = Arc::new(Lane {
        clips: vec![OLD, REQUEST, AMBIENT],
        cost: [215, 215, 6000, rw19::SIGNAL_MS],
        residual: false,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), Arc::new(Measured(lane.clone(), History::Clean))).await?;
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let due =
        start + Duration::from_millis(u64::from(vault::MAX_HOURS) * 3_600_000 - 60_000 - OLD.ms);
    let ready = if padding {
        IDLE + 3 * MIN_GAP
    } else {
        IDLE + MIN_GAP
    };
    let arrival = due - ready - Duration::from_millis(margin_ms);
    // No reader call that could purge or wake the consumer on its behalf.
    let counts = || controls::counters(&brain.review).archive_work.unwrap();
    let feed = async {
        for i in 0..ROWS {
            sleep_until(start + ACTIVE_RPC * i as u32).await;
            admit(&brain, &mut session, &ReviewGrant::default(), i, OLD);
        }
        sleep_until(start + Duration::from_secs(120)).await;
        let history = counts().retained.unwrap();
        assert_eq!(history.completed_with_trials, ROWS as u32);
        advance(arrival - Instant::now()).await;
        assert_eq!(Instant::now(), arrival);
        // The peer session is separately renewable after the jump. TALK
        // itself is admitted by review.speech under the current generation.
        let grant = session.renew(&clear, brain.now()).unwrap();
        assert_eq!(grant.issued_at_unix_ms, brain.now());
        admit(&brain, &mut session, &grant, ROWS, AMBIENT);
        sleep_until(arrival + IDLE + Duration::from_millis(500)).await;
        let pending = counts().retained.unwrap();
        assert_eq!(pending.rows, ROWS as u32 + 1);
        assert_eq!(pending.recheck_pending, 0);
        assert_eq!(pending.comparison_pending, 1);
        assert_eq!(pending.trials_pending, 1);
        {
            let mut state = brain.review.lock();
            let window = state.window.as_mut().unwrap();
            if padding {
                // Isolate the padding queue without adding another archive
                // row. Two actual RPCs on the first clip exhaust the streak.
                let pcm = 0.0625_f32.to_le_bytes().repeat(REQUEST.ms as usize * 16);
                for id in ["first", "waiting"] {
                    window
                        .save(id, &pcm, "ensayo", brain.now() - REQUEST.ms)
                        .unwrap();
                }
            }
            assert_eq!(window.next_expiry(brain.now()), Some(due));
            assert!(
                window
                    .expiry_for(brain.now(), Instant::now(), true)
                    .unwrap()
                    > due + COMPARISON_RPC
            );
        }
        for i in 0..ROWS {
            sleep_until(due + ACTIVE_RPC * i as u32 + Duration::from_millis(1)).await;
            assert_eq!(
                counts().expired.unwrap().completed_with_trials,
                i as u32 + 1
            );
        }
        sleep_until(due + Duration::from_secs(30)).await;
        let status = controls::counters(&brain.review);
        let work = status.archive_work.unwrap();
        assert_eq!(work.expired.unwrap(), history);
        assert_eq!(work.retained.unwrap().completed_with_trials, 1);
        let pads = if padding { 2 } else { 0 };
        assert_eq!(
            (status.retained, status.compared, status.errors),
            (pads, pads, 0)
        );
        assert_eq!((status.matches_160, status.matches_320), (pads, pads));
        let calls = lane.calls.lock().unwrap();
        assert!(calls.iter().all(|c| c.result == "done"));
        let (old, new) = calls.split_at(ROWS * 5);
        assert!(old.iter().all(|c| c.row == 0));
        assert_eq!(new.len(), 5 + 2 * pads as usize);
        let archive = new.iter().filter(|c| c.stage != 0).collect::<Vec<_>>();
        assert_eq!(
            archive.iter().map(|c| c.stage).collect::<Vec<_>>(),
            [1, CPU, SIGNAL, SIGNAL, SIGNAL]
        );
        assert!(archive.iter().all(|c| c.row == 2));
        assert_eq!(archive[0].start, arrival + IDLE);
        let end = due + ACTIVE_RPC * (ROWS as u32 - 1);
        if padding {
            let pads = new.iter().filter(|c| c.stage == 0).collect::<Vec<_>>();
            assert_eq!(pads.len(), 4);
            assert!(pads.iter().all(|c| c.row == 1));
            assert_eq!(pads[0].start, arrival + IDLE + MIN_GAP);
            assert_eq!(pads[1].start, arrival + IDLE + 2 * MIN_GAP);
            assert!(pads[2].start >= end);
        }
        let first_cpu = archive[1].start - arrival;
        let signal = archive[2].start - arrival;
        assert!(archive[2].start >= end);
        let study = if padding { "RW130-padding" } else { "RW130" };
        eprintln!(
            "{study} margin_ms={margin_ms} cpu_ms={} signal_ms={}",
            first_cpu.as_millis(),
            signal.as_millis()
        );
        brain.shutdown();
        first_cpu
    };
    let (first, ()) = tokio::join!(biased; feed, brain.run_command_review());
    Ok(first)
}

#[tokio::test(start_paused = true)]
async fn rw130_settled_expiries_do_not_exhaust_the_long_comparison_reservation()
-> Result<(), BrainError> {
    let ready = IDLE + MIN_GAP;
    assert_eq!(expiration(2001, false).await?, ready);
    assert_eq!(expiration(2000, false).await?, ready);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw130_pending_padding_veto_survives_a_full_streak_and_chained_expiries()
-> Result<(), BrainError> {
    let ready = IDLE + 3 * MIN_GAP;
    // Above the short reservation, normal rotation gives CPU its turn.
    assert_eq!(expiration(2001, true).await?, ready);
    // At equality the short queue vetoes any bypass until the last expiry.
    assert_eq!(
        expiration(2000, true).await?,
        ready + ACTIVE_RPC * ROWS as u32
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Queue {
    Padding,
    Second,
    Signal,
    Owner(u64),
}

async fn boundary(case: Queue) -> Result<(), BrainError> {
    let lane = Arc::new(Lane {
        clips: vec![OLD, REQUEST, AMBIENT],
        cost: [215, 215, 750, rw19::SIGNAL_MS],
        residual: false,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), Arc::new(Measured(lane.clone(), History::Clean))).await?;
    let clear = AmbientControlStatus::default();
    let review = &brain.review;
    let mut session = review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let ttl = Duration::from_secs(u64::from(vault::MAX_HOURS) * 3600 - 60);
    let due = start + ttl - Duration::from_millis(OLD.ms);
    let edge = due - ACTIVE_RPC;
    admit(&brain, &mut session, &ReviewGrant::default(), 0, OLD);
    tokio::select! {
        _ = sleep_until(start + Duration::from_secs(16)) => (),
        _ = brain.run_command_review() => panic!("early shutdown"),
    }
    let arrival = match case {
        Queue::Owner(ms) => edge + Duration::from_millis(ms + AMBIENT.ms) - ttl,
        _ => edge - Duration::from_secs(16),
    };
    advance(arrival - Instant::now()).await;
    let grant = session.renew(&clear, brain.now()).unwrap();
    admit(&brain, &mut session, &grant, 1, AMBIENT);
    if matches!(case, Queue::Second | Queue::Signal) {
        attempt(&brain, &mut session, 2);
    }
    // Build a queue between RPCs. A 750 ms fake CPU cost leaves a
    // 250 ms gap before the worker can actually open the ready signal.
    let until = if case == Queue::Signal { 7800 } else { 5500 };
    tokio::select! {
        _ = sleep_until(arrival + Duration::from_millis(until)) => (),
        _ = brain.run_command_review() => panic!("early shutdown"),
    }
    {
        let calls = lane.calls.lock().unwrap();
        assert!(calls.iter().all(|c| c.result == "done"));
        let got = calls[5..]
            .iter()
            .map(|c| (c.row, c.stage))
            .collect::<Vec<_>>();
        match case {
            Queue::Second => assert_eq!(got, [(1, 1)]),
            Queue::Signal => assert_eq!(got, [(1, 1), (2, 1), (1, CPU)]),
            _ => assert_eq!(got, [(2, 1)]),
        }
    }
    advance(edge - Instant::now()).await;
    assert_eq!(Instant::now(), edge);
    {
        let mut state = review.lock();
        let window = state.window.as_mut().unwrap();
        assert_eq!(window.next_expiry(brain.now()), Some(due));
        if let Queue::Owner(ms) = case {
            assert_eq!(
                window.expiry_for(brain.now(), edge, true),
                Some(edge + Duration::from_millis(ms))
            );
        }
        if case == Queue::Padding {
            window
                .save("control", &[0; 4], "ensayo", brain.now())
                .unwrap();
        }
    }
    let pick = || {
        review
            .schedule(brain.now(), "es", false, Instant::now())
            .1
            .map(|(_, job)| job.input.mode())
    };
    assert!(review.schedule(brain.now(), "es", true, edge).1.is_none());
    assert!(
        review
            .schedule_if(brain.now(), "es", false, edge, || false)
            .1
            .is_none()
    );
    if let Queue::Owner(ms) = case {
        // A wall clock one millisecond ahead leaves at most 18 s even
        // when the monotonic deadline would still allow the comparison.
        assert!(
            review
                .schedule(brain.now() + 1, "es", false, edge)
                .1
                .is_none()
        );
        let pause = review.register_change().unwrap();
        assert!(pick().is_none());
        drop(pause);
        assert_eq!(pick(), (ms > 18_000).then_some(SttMode::Review));
    } else {
        // Conversely, stale wall time cannot buy an extra millisecond
        // past the monotonic reservation. Arming does not spend a trial.
        let mut armed = false;
        let (_, job) = review.schedule_if(brain.now() - 1, "es", false, edge, || {
            armed = true;
            true
        });
        assert!(armed && job.is_none(), "{case:?}");
        assert!(pick().is_none(), "{case:?}");
        advance(ACTIVE_RPC - Duration::from_millis(1)).await;
        assert!(pick().is_none(), "{case:?}");
        advance(Duration::from_millis(1)).await;
        let expected = match case {
            Queue::Padding => SttMode::Command,
            Queue::Second => SttMode::Ambient,
            Queue::Signal => SttMode::SignalTrial,
            Queue::Owner(_) => unreachable!(),
        };
        assert_eq!(pick(), Some(expected), "{case:?}");
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw130_keep_own_deadline_and_short_queue_priority() -> Result<(), BrainError> {
    for case in [
        Queue::Owner(18_000),
        Queue::Owner(18_001),
        Queue::Padding,
        Queue::Second,
        Queue::Signal,
    ] {
        boundary(case).await?;
    }
    Ok(())
}
