//! RV440. Two live interruptions can exhaust a four-attempt comparison
//! when the native CPU permit outlives each canceled RPC. Only synthetic
//! activity notices here, with no extra rows competing for the next slot.
use super::*;

async fn burst(residual: bool, second_ms: u64) -> Result<(), BrainError> {
    let lane = Arc::new(Lane {
        clips: vec![Clip::new(0, DIRECT, 0)],
        cost: [215, 215, 5101, 290],
        residual,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let mut session = brain
        .review
        .pair_session(0, brain.now(), AmbientControlStatus::default())
        .unwrap();
    advance(Duration::from_secs(10)).await;
    let arrival = Instant::now();
    admit(
        &brain,
        &mut session,
        &ReviewGrant::default(),
        0,
        lane.clips[0],
    );

    // After idle, two paddings and one short read, t=0 is the first REVIEW.
    let first = arrival + Duration::from_secs(8);
    let at = |ms| first + Duration::from_millis(ms);
    let feed = async {
        for ms in [100, second_ms] {
            sleep_until(at(ms)).await;
            {
                let calls = lane.calls.lock().unwrap();
                let current = calls.last().unwrap();
                assert_eq!((current.stage, current.result), (CPU, "running"));
                assert!(current.start < at(ms) && at(ms) < current.due);
            }
            brain.review.activity();
        }
        let retained = || {
            brain
                .review
                .snapshot(brain.now())
                .archive_work
                .unwrap()
                .retained
                .unwrap()
        };
        sleep_until(at(second_ms) + IDLE - Duration::from_millis(1)).await;
        let before = retained();
        assert_eq!(
            (before.comparison_pending, before.comparison_failed),
            (1, 0)
        );

        // Plenty of quiet time after both residuals end, even for another RPC.
        sleep_until(at(60_000)).await;
        let after = retained();
        assert_eq!(
            (after.rows, after.any_pending, after.trials_completed),
            (1, 0, 1)
        );
        let lost = u32::from(residual && second_ms == 10200);
        assert_eq!((after.comparison_failed, after.completed), (lost, 1 - lost));
        brain.shutdown();
    };
    tokio::join!(biased; feed, brain.run_command_review());
    let calls = lane.calls.lock().unwrap();
    let failures = metrics::verify(&brain, &lane.clips, &calls, &[arrival]);
    let cpu = calls.iter().filter(|c| c.stage == CPU).collect::<Vec<_>>();
    assert_eq!((cpu[0].start, cpu[0].end), (first, at(100)));
    assert_eq!(cpu[0].due, at(5101));
    assert_eq!(cpu[1].start, cpu[0].end + IDLE);
    if residual {
        // The permit has 1 ms left. A busy reply charges another attempt
        // without starting a new decode, and the consumer waits another IDLE.
        assert_eq!(cpu[1].start, at(5100));
        assert_eq!(cpu[1].end, cpu[1].start);
        assert_eq!(cpu[2].start, at(10100));
        assert_eq!(cpu[2].due, at(15201));
    }
    let last = cpu.last().unwrap();
    assert_eq!(cpu[cpu.len() - 2].end, at(second_ms));
    assert_eq!(last.start, at(second_ms) + IDLE);
    let outcomes = cpu.iter().map(|c| c.result).collect::<Vec<_>>();
    match (residual, second_ms) {
        (true, 10200) => {
            assert_eq!(outcomes, ["dropped", "busy", "dropped", "busy"]);
            assert_eq!(last.end, at(15200));
            assert_eq!(failures[0].as_deref(), Some("interrupted"));
        }
        (true, 10201 | 10202) => {
            assert_eq!(outcomes, ["dropped", "busy", "dropped", "done"]);
            assert_eq!(failures, [None]);
        }
        (false, 10200) => {
            assert_eq!(outcomes, ["dropped", "dropped", "done"]);
            assert_eq!(failures, [None]);
        }
        _ => unreachable!(),
    }
    // The unavailable third read neither evicts the row nor loses other jobs.
    assert_eq!(
        calls
            .iter()
            .filter(|c| c.stage != CPU && c.result == "done")
            .count(),
        7
    );
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rv440_two_live_interruptions_and_two_busy_replies_share_the_retry_limit()
-> Result<(), BrainError> {
    for second_ms in [10200, 10201, 10202] {
        burst(true, second_ms).await?;
    }
    // Same two activity notices with immediate native release.
    burst(false, 10200).await
}
