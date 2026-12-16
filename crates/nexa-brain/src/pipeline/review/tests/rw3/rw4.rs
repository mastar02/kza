//! Only an authenticated incomplete insertion may wake without interrupting.
use super::*;

#[tokio::test(start_paused = true)]
async fn rw4_incomplete_burst_wakes_a_parked_consumer_and_drains_once() -> Result<(), BrainError> {
    // Leave the worker waiting on an empty archive. One coalesced wake must
    // suffice for one diagnostic per room, without a subsequent live event.
    let clips = (0..4).map(|i| Clip::new(i, CUT, 2)).collect();
    let run = simulate(clips, 45, 4300, 290, false).await?;
    assert_eq!(run.calls[0].start, run.arrivals[0]);
    assert_eq!(run.calls.len(), 4 * 5);
    assert!(
        run.calls
            .iter()
            .all(|c| c.result == "done" && c.end < run.cutoff)
    );
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw4_live_activity_still_preempts_and_restores_the_idle_floor() -> Result<(), BrainError> {
    for kind in [DIRECT, TALK] {
        let clips = vec![
            Clip::new(0, DIRECT, 0),
            Clip::new(1, CUT, 9),
            // A distinct duration keeps requests identifiable under both paddings.
            Clip::new(3, kind, 10),
        ];
        let run = simulate(clips, 60, 4300, 290, true).await?;
        let direct: Vec<_> = run
            .calls
            .iter()
            .filter(|c| c.stage == CPU && c.row == 0)
            .collect();
        assert_eq!(direct.len(), 2);
        assert!(direct[0].start < run.arrivals[1]);
        assert_eq!(direct[0].end, run.arrivals[2]);
        assert_eq!(direct[0].result, "dropped");
        assert_eq!(direct[1].result, "done");
        assert!(direct[1].start >= run.arrivals[2] + IDLE);
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw4_pause_and_erasure_interrupt_despite_a_pending_diagnostic() -> Result<(), BrainError> {
    for pause in [true, false] {
        let lane = Arc::new(Lane {
            clips: vec![Clip::new(0, DIRECT, 0), Clip::new(1, CUT, 9)],
            cost: [215, 215, 4300, 290],
            residual: false,
            calls: Mutex::default(),
        });
        let dir = tempfile::tempdir()?;
        let brain = open(dir.path(), lane.clone()).await?;
        let clear = AmbientControlStatus::default();
        let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
        advance(Duration::from_secs(10)).await;
        let start = Instant::now();
        let feed = async {
            admit(
                &brain,
                &mut session,
                &ReviewGrant::default(),
                0,
                lane.clips[0],
            );
            sleep_until(start + Duration::from_secs(9)).await;
            let grant = session.renew(&clear, brain.now()).unwrap();
            admit(&brain, &mut session, &grant, 1, lane.clips[1]);
            sleep_until(start + Duration::from_secs(10)).await;
            assert!(
                lane.calls
                    .lock()
                    .unwrap()
                    .last()
                    .is_some_and(|c| c.row == 0 && c.stage == CPU && c.result == "running")
            );
            let at = Instant::now();
            if pause {
                let status = brain
                    .review
                    .configure(request_state(false, ""), brain.clock.clone())
                    .await
                    .unwrap();
                assert!(!status.enabled);
            } else {
                brain.review.forget(&utterance_id(0));
            }
            assert!(session.cancelled.is_cancelled());
            sleep_until(at + Duration::from_secs(60)).await;
            let status = brain.review.status(brain.now()).await;
            assert_eq!(status.retained, 0);
            // Erasing just the command must preserve the independent row.
            let kept = u32::from(!pause);
            assert_eq!(status.saved_requests, kept);
            assert_eq!(status.comparison_completed, kept);
            brain.shutdown();
            at
        };
        let (at, ()) = tokio::join!(biased; feed, brain.run_command_review());
        let calls = lane.calls.lock().unwrap();
        let mut direct = calls.iter().filter(|c| c.row == 0 && c.stage == CPU);
        let interrupted = direct.next().unwrap();
        assert_eq!(interrupted.result, "dropped");
        assert_eq!(interrupted.end, at);
        assert!(direct.next().is_none());
        assert_eq!(
            calls.iter().filter(|c| c.row == 1).count(),
            if pause { 0 } else { 5 }
        );
    }
    Ok(())
}
