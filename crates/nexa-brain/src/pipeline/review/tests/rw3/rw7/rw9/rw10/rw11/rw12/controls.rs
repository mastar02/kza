//! Active and tied interrupts are controls, not simulated user responses.
use super::*;
use crate::pipeline::review::tests::request_state;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    Live,
    Tie,
    StartedTie,
    Pause,
    Purge,
}

async fn witness(stop: Stop) -> Result<u64, BrainError> {
    let mut clips = pressure();
    clips.truncate(6);
    let lane = Arc::new(Lane {
        clips,
        cost: [215, 215, CPU_MS[0], SIGNAL_MS[0]],
        residual: true,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let review = &brain.review;
    let clear = AmbientControlStatus::default();
    let mut session = review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let stop_at = at(if matches!(stop, Stop::Tie | Stop::StartedTie) {
        11_000
    } else {
        11_100
    });
    let feed = async {
        for tick in 0..=4 {
            sleep_until(start + Duration::from_secs(tick)).await;
            let grant = session.renew(&clear, brain.now()).unwrap();
            for (i, clip) in lane.clips.iter().enumerate() {
                if clip.due == tick {
                    admit(&brain, &mut session, &grant, i, *clip);
                }
            }
        }
        sleep_until(stop_at).await;
        match stop {
            Stop::Live | Stop::Tie => review.activity(),
            Stop::StartedTie => {
                // Let the opportunity win the poll, not the clock tick.
                tokio::task::yield_now().await;
                assert_eq!(Instant::now(), stop_at);
                review.activity();
            }
            Stop::Pause => {
                let status = review
                    .configure(request_state(false, ""), brain.clock.clone())
                    .await
                    .unwrap();
                assert!(!status.enabled);
            }
            Stop::Purge => {
                let now = brain.now() + u64::from(vault::MAX_HOURS) * 3_600_000;
                let status = review.status(now).await;
                assert_eq!((status.saved_segments, status.saved_requests), (0, 0));
            }
        }
        // Beyond the entire original CPU reservation, but within the next IDLE.
        sleep_until(at(14_900)).await;
        let state = review.lock();
        if stop == Stop::Pause {
            assert!(state.window.is_none());
        } else {
            let mut out = CommandReviewStatus::default();
            let window = state.window.as_ref().unwrap();
            window.summarize(&mut out);
            if overlap::enabled() && matches!(stop, Stop::Live | Stop::StartedTie) {
                let row = lane.calls.lock().unwrap()[6].row;
                assert!(
                    window
                        .archive
                        .as_ref()
                        .unwrap()
                        .rw12_requeued(row as u64 + 1)
                );
            }
            assert_eq!((out.comparison_completed, out.comparison_failed), (0, 0));
            let prior = if stop == Stop::Purge { 0 } else { 5 };
            assert_eq!((out.rechecked, out.recheck_failed), (prior, 0));
        }
        drop(state);
        brain.shutdown();
    };
    tokio::join!(biased; feed, overlap::consumer(&brain));
    let calls = lane.calls.lock().unwrap();
    assert!(
        calls[..5]
            .iter()
            .all(|c| c.stage == 1 && c.result == "done")
    );
    assert_eq!((calls[5].stage, calls[5].start), (CPU, at(10_000)));
    let nested = overlap::enabled() && stop != Stop::Tie;
    assert_eq!(calls.len(), 6 + usize::from(nested));
    if nested {
        assert_eq!((calls[6].stage, calls[6].start), (1, at(11_000)));
    }
    for c in &calls[5..] {
        assert_eq!((c.result, c.end), ("dropped", stop_at));
    }
    overlap::verify(&calls);
    Ok(gpu_remaining(&calls, stop_at))
}

pub(super) async fn check() -> Result<[u64; 2], BrainError> {
    let mut live = [0, 0];
    for stop in [Stop::Live, Stop::Tie, Stop::Pause, Stop::Purge] {
        let exposure = [
            witness(stop).await?,
            overlap::candidate(witness(stop)).await?,
        ];
        if stop == Stop::Tie {
            assert_eq!(exposure, [0, 0]);
        } else {
            // This is reservation arithmetic, not a latency measurement.
            assert_eq!(exposure, [0, 215 - 100]);
        }
        if stop == Stop::Live {
            live = exposure;
        }
    }
    Ok(live)
}

#[tokio::test(start_paused = true)]
async fn rw12_tie_after_dispatch_keeps_the_entire_gpu_reservation() -> Result<(), BrainError> {
    assert_eq!(witness(Stop::StartedTie).await?, 0);
    assert_eq!(overlap::candidate(witness(Stop::StartedTie)).await?, 215);
    Ok(())
}

#[tokio::test(start_paused = true)]
#[should_panic(expected = "RW12 CPU budget")]
async fn rw12_rejects_calendars_that_cannot_guarantee_start_spacing() {
    let _ = overlap::candidate(simulate(pressure(), 256, 1999, SIGNAL_MS[0], true)).await;
}
