//! Arrivals within the 785 ms made available by the fast transcript.
//! Use the normal review producer, cancellation channels and session.
use super::*;

#[derive(Clone, Copy, Debug)]
enum Event {
    Voice,
    Erase,
    Pause,
    Command,
    CutBefore,
    CutAfter,
    Timeout,
}

async fn episode(event: Event, early: bool) -> Result<Vec<Call>, BrainError> {
    let mut clips = vec![Clip::new(0, TALK, 0)];
    let mut cost = [215, 215, CPU_MS, SIGNAL_MS];
    match event {
        Event::Voice => cost[CPU] = 6006,
        Event::Timeout => cost[CPU] = 20_000,
        Event::Command => clips.push(Clip::new(1, DIRECT, 0)),
        Event::CutBefore | Event::CutAfter => clips.push(Clip::new(1, CUT, 0)),
        _ => {}
    }
    let lane = Arc::new(Lane {
        clips,
        cost,
        residual: true,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let b = open(dir.path(), lane.clone()).await?;
    let r = &b.review;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, b.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    admit(&b, &mut session, &ReviewGrant::default(), 0, lane.clips[0]);
    let when = start
        + Duration::from_millis(if matches!(event, Event::CutBefore) {
            5200
        } else {
            5300
        });
    let feed = async {
        sleep_until(when).await;
        match event {
            Event::Voice => r.activity(),
            Event::Erase => r.forget(&utterance_id(0)),
            Event::Pause => {
                let old = r.evaluation_window().unwrap();
                let guard = r.transition.read().await;
                let pause = r.configure(request_state(false, ""), b.clock.clone());
                tokio::pin!(pause);
                assert!(pause.as_mut().now_or_never().is_none());
                assert!(old.is_cancelled());
                sleep_until(when + IDLE).await;
                assert_eq!(lane.calls.lock().unwrap().last().unwrap().end, when);
                drop(guard);
                assert!(!pause.await.unwrap().enabled);
            }
            Event::Command | Event::CutBefore | Event::CutAfter => {
                let grant = session.renew(&clear, b.now()).unwrap();
                admit(&b, &mut session, &grant, 1, lane.clips[1]);
            }
            Event::Timeout => {}
        }
        sleep_until(start + Duration::from_secs(50)).await;
        b.shutdown();
    };
    let worker = async {
        if early {
            TRIAL
                .scope(RefCell::default(), b.run_command_review())
                .await;
        } else {
            b.run_command_review().await;
        }
    };
    tokio::join!(biased; feed, worker);
    let calls = std::mem::take(&mut *lane.calls.lock().unwrap());
    assert_eq!(calls[0].start, start + IDLE);
    let advanced = early && !matches!(event, Event::CutBefore);
    if advanced {
        assert_eq!(
            (calls[1].stage, calls[1].row, calls[1].start),
            (CPU, 0, calls[0].end)
        );
    }
    for (i, pair) in calls.windows(2).enumerate() {
        assert!(pair[1].start >= pair[0].end);
        assert!(pair[1].start >= pair[0].start + MIN_GAP || (advanced && i == 0));
    }
    if matches!(event, Event::Pause | Event::Erase) {
        assert_eq!(calls.len(), 2);
        assert_eq!(r.status(b.now()).await.saved_segments, 0);
    }
    if advanced
        && matches!(
            event,
            Event::Voice | Event::Command | Event::Pause | Event::Erase
        )
    {
        assert_eq!((calls[1].result, calls[1].end), ("dropped", when));
    }
    if matches!(event, Event::Voice | Event::Command) {
        let resumed = calls.iter().find(|c| c.start >= when).unwrap();
        assert_eq!(resumed.start, when + IDLE);
        if matches!(event, Event::Command) {
            assert_eq!((resumed.stage, resumed.row), (0, 1));
            assert_eq!(
                calls
                    .iter()
                    .filter(|c| c.row == 1 && c.result == "done")
                    .count(),
                8
            );
        }
    }
    Ok(calls)
}

#[tokio::test(start_paused = true)]
async fn rw24_a_pending_pause_erasure_or_command_still_stops_the_advanced_cpu()
-> Result<(), BrainError> {
    for event in [Event::Pause, Event::Erase, Event::Command] {
        episode(event, true).await?;
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw24_timeout_and_residual_busy_still_pay_their_full_budgets() -> Result<(), BrainError> {
    let timeout = episode(Event::Timeout, true).await?;
    assert_eq!(timeout[1].end - timeout[1].start, COMPARISON_RPC);
    assert_eq!(timeout[1].result, "dropped");
    assert_eq!(timeout.iter().filter(|c| c.stage == CPU).count(), 1);
    let a = episode(Event::Voice, false).await?;
    let b = episode(Event::Voice, true).await?;
    assert_eq!(a[1].result, "done");
    assert_eq!(b[2].result, "busy");
    assert_eq!(b[3].start, b[2].end + IDLE);
    assert_eq!(b[3].result, "done");
    let lag = (b[3].end - b[0].start) - (a[1].end - a[0].start);
    eprintln!("RW24 residual_voice_cpu_lag_ms={}", lag.as_millis());
    assert_eq!(lag, IDLE);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw24_a_new_diagnostic_vetoes_an_offer_but_cannot_preempt_a_running_cpu()
-> Result<(), BrainError> {
    for event in [Event::CutBefore, Event::CutAfter] {
        let a = episode(event, false).await?;
        let b = episode(event, true).await?;
        let delay = |calls: &[Call]| {
            let c = calls.iter().find(|c| c.row == 1 && c.stage == 1).unwrap();
            assert_eq!(c.result, "done");
            c.start - calls[0].start
        };
        let extra = delay(&b) - delay(&a);
        eprintln!("RW24 {event:?} diagnostic_lag_ms={}", extra.as_millis());
        assert_eq!(delay(&a), MIN_GAP);
        if matches!(event, Event::CutBefore) {
            assert_eq!(extra, Duration::ZERO);
        } else {
            // The diagnostic cannot interrupt a running comparison. The
            // second ordinary pass also makes a signal due before its read.
            assert_eq!((b[2].stage, b[2].row), (3, 0));
            assert_eq!(
                b[2].start,
                b[0].start + MIN_GAP + Duration::from_millis(CPU_MS)
            );
            assert_eq!(extra, Duration::from_millis(CPU_MS) + MIN_GAP);
        }
    }
    Ok(())
}

// Only the elapsed fraction of MIN_GAP may be borrowed. The full CPU
// reservation must still fit on both clocks at the ordinary start time.
#[tokio::test(start_paused = true)]
async fn rw24_rechecks_the_ordinary_slot_deadlines_and_all_revocation_gates()
-> Result<(), BrainError> {
    for condition in [
        "allowed",
        "wall",
        "monotonic",
        "busy",
        "wake",
        "padding",
        "generation",
        "live",
        "closed",
    ] {
        let dir = tempfile::tempdir()?;
        let b = open(
            dir.path(),
            Arc::new(Lane {
                clips: vec![],
                cost: [0; 4],
                residual: false,
                calls: Mutex::default(),
            }),
        )
        .await?;
        let r = &b.review;
        let mut session = r
            .pair_session(0, b.now(), AmbientControlStatus::default())
            .unwrap();
        advance(Duration::from_secs(10)).await;
        admit(
            &b,
            &mut session,
            &ReviewGrant::default(),
            0,
            Clip::new(0, TALK, 0),
        );
        advance(IDLE).await;
        let mut now = b.now();
        let expiry = r.lock().window.as_ref().unwrap().next_expiry(now).unwrap();
        let advance_to_boundary = expiry - Instant::now() - MIN_GAP - COMPARISON_RPC;
        match condition {
            "wall" => now += advance_to_boundary.as_millis() as u64,
            "monotonic" => advance(advance_to_boundary).await,
            _ => {}
        }
        let after = Instant::now() + MIN_GAP;
        let (generation, work) = r.schedule(now, "es", false, Instant::now()).1.unwrap();
        assert!(matches!(work.purpose, Purpose::Transcript));
        let id = work.id;
        drop(work);
        advance(Duration::from_millis(215)).await;
        now += 215;
        {
            let mut state = r.lock();
            let w = state.window.as_mut().unwrap();
            if matches!(condition, "wall" | "monotonic") {
                assert_eq!(w.next_expiry(now), Some(after + COMPARISON_RPC));
            }
            w.archive.as_mut().unwrap().finish(
                id,
                Ok(&TranscribeResponse {
                    text: "ensayo".into(),
                    avg_logprob: -0.2,
                    compression_ratio: 1.0,
                    ..Default::default()
                }),
            );
            if condition == "padding" {
                w.save("pending", &[0; 256], "ensayo", now).unwrap();
            }
            if condition == "closed" {
                w.closed.cancel();
            }
        }
        if condition == "live" {
            r.activity();
        }
        TRIAL
            .scope(RefCell::default(), async {
                offer(
                    if condition == "generation" {
                        "stale"
                    } else {
                        &generation
                    },
                    id,
                    after,
                );
                let (_, job) = r.schedule_if(now, "es", condition == "busy", after, || {
                    condition != "wake"
                });
                assert_eq!(job.is_some(), condition == "allowed", "{condition}");
                if let Some((g, work)) = job {
                    assert_eq!((g, work.id), (generation, id));
                    assert!(matches!(work.purpose, Purpose::Comparison));
                }
            })
            .await;
    }
    Ok(())
}
