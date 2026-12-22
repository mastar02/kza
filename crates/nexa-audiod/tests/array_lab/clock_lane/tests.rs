use super::*;

const N: usize = 80;

fn inputs(n: usize) -> [Input; 4] {
    std::array::from_fn(|id| {
        let mut pcm = vec![0.001; n * FRAME_SAMPLES];
        // The eighth trailing quiet frame is exactly the final frame.
        pcm[40 * FRAME_SAMPLES..72 * FRAME_SAMPLES].fill(0.0625);
        if id == 0 {
            pcm[40 * FRAME_SAMPLES..41 * FRAME_SAMPLES].fill(0.125);
        }
        Input {
            pcm: pcm.into(),
            // Unrelated proxy labels must never drive either model.
            voiced: vec![false; n],
            feed: None,
            trigger: 5,
            score: 1.,
        }
    })
}

struct Voice;
impl VadEngine for Voice {
    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        Ok(if pcm[0] >= 0.0625 { 0.94 } else { 0.01 })
    }
}

struct Wake;
impl WakeEngine for Wake {
    fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        Ok(if pcm[0] == 0.125 { 0.9 } else { 0.02 })
    }

    fn additional_score(&self) -> Option<f32> {
        panic!("secondary lane must not run")
    }
}

#[tokio::test]
async fn paced_sources_advance_during_one_stall_and_match_unobserved_control() {
    let _fixture = crate::verified::PIPELINE_FIXTURE.lock().await;
    let run = |delay, observe| {
        play(
            inputs(N),
            std::array::from_fn(|_| (Voice, Wake)),
            delay,
            observe,
        )
    };
    let control = run(0, false).await;
    assert!(control.frames.iter().all(Vec::is_empty));
    let baseline = run(0, true).await;
    let observed = run(800, true).await;
    for result in [&control, &baseline, &observed] {
        assert!(result.start.elapsed() >= PERIOD * N as u32);
        assert_eq!(result.publications.len(), 1);
        let u = &result.publications[0];
        assert_eq!(u.room_id, ROOMS[0]);
        assert_eq!(u.kind(), UtteranceKind::Command);
        assert!(u.uncontested_wake && !u.ambiguous_source && !u.leading_speech_cut);
        assert!(u.pcm_f32le == control.publications[0].pcm_f32le);
        for (id, room) in ROOMS.into_iter().enumerate() {
            let wins = u64::from(id == 0);
            assert_eq!(
                result.counts[room],
                json!({
                    "detected":wins,"no_speech":0,"incomplete":0,"selected":wins,
                    "yielded":0,"published":wins,"dropped":0,"recovered":0
                })
            );
        }
    }
    let (begin, end) = observed.stall;
    assert!(end >= begin + Duration::from_millis(800));
    for (id, frames) in observed.frames.iter().enumerate() {
        assert_eq!(frames.len(), N);
        assert!(
            frames
                .iter()
                .any(|f| (begin..end).contains(&f.queued_at.unwrap()))
        );
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(frame.vad, if (40..72).contains(&i) { 0.94 } else { 0.01 });
            assert_eq!(frame.score, if i == 40 && id == 0 { 0.9 } else { 0.02 });
            assert_eq!(frame.dispatch_at.is_some(), id == 0 && i == N - 1);
            let at_zero = baseline.frames[id][i];
            assert_eq!(frame.dispatch_at.is_some(), at_zero.dispatch_at.is_some());
            assert_eq!(
                (frame.rms, frame.vad, frame.score),
                (at_zero.rms, at_zero.vad, at_zero.score)
            );
        }
        if id == 0 {
            assert!(frames[46].observed_at <= begin && frames[47].observed_at >= end);
        } else {
            assert!(frames.iter().any(|f| (begin..end).contains(&f.observed_at)));
        }
    }
}

#[test]
fn only_the_planned_cadences_and_complete_waves_are_admissible() {
    let mut signals = inputs(N);
    for ms in [0, 40, 240, 640, 800] {
        assert_eq!(plan(&signals, ms, true), N);
    }
    for (ms, on) in [(40, false), (1, true), (641, true), (u64::MAX, true)] {
        assert!(std::panic::catch_unwind(|| plan(&signals, ms, on)).is_err());
    }
    assert_eq!(plan(&inputs(188), 0, false), 188);
    for len in [79, 189] {
        assert!(std::panic::catch_unwind(|| plan(&inputs(len), 0, true)).is_err());
    }
    signals[1].voiced.pop();
    assert!(std::panic::catch_unwind(|| plan(&signals, 0, true)).is_err());
    signals[1].voiced.push(false);
    signals[3].pcm = signals[3].pcm[..N * FRAME_SAMPLES - 1].into();
    assert!(std::panic::catch_unwind(|| plan(&signals, 0, true)).is_err());
}

#[test]
fn missing_or_inconsistent_timing_cannot_become_a_witness() {
    let start = Instant::now() - Duration::from_secs(1);
    let row = LabClockFrame {
        epoch: 9,
        sequence: 1,
        queued_at: Some(start + PERIOD),
        observed_at: start + PERIOD + Duration::from_millis(1),
        rms: 0.,
        vad: 0.,
        score: 0.,
        speaking: false,
        dispatch_at: None,
    };
    let pcm = [0.; FRAME_SAMPLES];
    verify(&[row], &pcm, 9, start);
    for bad in [
        LabClockFrame { epoch: 10, ..row },
        LabClockFrame { sequence: 2, ..row },
        LabClockFrame {
            queued_at: None,
            ..row
        },
        LabClockFrame {
            queued_at: Some(start),
            ..row
        },
        LabClockFrame {
            queued_at: Some(start + PERIOD * 2),
            ..row
        },
        LabClockFrame {
            dispatch_at: Some(start),
            ..row
        },
        LabClockFrame {
            speaking: true,
            ..row
        },
        LabClockFrame { rms: 0.1, ..row },
        LabClockFrame {
            vad: f32::NAN,
            ..row
        },
        LabClockFrame { score: 1.01, ..row },
    ] {
        assert!(std::panic::catch_unwind(|| verify(&[bad], &pcm, 9, start)).is_err());
    }
    assert!(std::panic::catch_unwind(|| verify(&[], &pcm, 9, start)).is_err());
    let second = LabClockFrame {
        sequence: 2,
        queued_at: Some(start + PERIOD * 2),
        observed_at: start + PERIOD * 2,
        ..row
    };
    let pair = [0.; 2 * FRAME_SAMPLES];
    verify(&[row, second], &pair, 9, start);
    let late = LabClockFrame {
        dispatch_at: Some(start + PERIOD * 3),
        ..row
    };
    assert!(std::panic::catch_unwind(|| verify(&[late, second], &pair, 9, start)).is_err());
}

#[test]
fn prior_drop_does_not_settle_a_second_selection() {
    let mut w = WakeCounters {
        detected: 2,
        selected: 1,
        dropped: 1,
        ..Default::default()
    };
    assert_eq!(settled(&w), Ok(false));
    w.published = 1;
    assert_eq!(settled(&w), Ok(true));
}

#[test]
fn last_frame_detection_without_endpoint_is_not_comparable() {
    let w = WakeCounters {
        detected: 1,
        ..Default::default()
    };
    assert_eq!(settled(&w), Err("unresolved primary at end of wave"));
}

#[test]
fn one_extra_clock_event_remains_visible_after_the_channel_closes() {
    let (tx, mut rx) = clock_channel(N);
    let start = Instant::now() - PERIOD * (N as u32 + 2);
    for sequence in 1..=(N + 1) as u64 {
        let at = start + PERIOD * sequence as u32;
        // Match the observer's intentionally lossy non-blocking send.
        let _ = tx.try_send(LabClockFrame {
            epoch: 0,
            sequence,
            queued_at: Some(at),
            observed_at: at,
            rms: 0.,
            vad: 0.,
            score: 0.,
            speaking: false,
            dispatch_at: None,
        });
    }
    drop(tx);
    assert!(rx.is_closed());
    let rows: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
    assert_eq!(rows.len(), N + 1);
    let pcm = vec![0.; N * FRAME_SAMPLES];
    verify(&rows[..N], &pcm, 0, start);
    assert!(std::panic::catch_unwind(|| verify(&rows, &pcm, 0, start)).is_err());
}

#[test]
fn endpoint_and_arbitration_outcomes_close_once_with_or_without_publication() {
    assert_eq!(settled(&WakeCounters::default()), Ok(true));
    let mut w = WakeCounters {
        detected: 5,
        no_speech: 1,
        incomplete: 1,
        yielded: 1,
        selected: 1,
        recovered: 1,
        published: 1,
        dropped: 1,
        ..Default::default()
    };
    // A pre-selection drop first, then the same terminal partition
    // with one selected recording dropped on the way to publication.
    assert_eq!(settled(&w), Ok(true));
    w.selected = 2;
    assert_eq!(settled(&w), Ok(true));
    w.dropped = 0;
    assert_eq!(settled(&w), Ok(false));
    w.published = 2;
    assert_eq!(settled(&w), Ok(true));
    for bad in [
        WakeCounters { recovered: 3, ..w },
        WakeCounters { selected: 3, ..w },
        WakeCounters { selected: 1, ..w },
        WakeCounters { dropped: 1, ..w },
    ] {
        assert_eq!(settled(&bad), Err("inconsistent primary counters"));
    }
}

#[tokio::test]
async fn early_worker_failure_stops_and_reaps_its_peers() {
    let (stop, mut shutdown) = watch::channel(false);
    let (finished, mut joined) = oneshot::channel();
    let mut workers = JoinSet::new();
    workers.spawn(async move {
        shutdown.wait_for(|stopping| *stopping).await.unwrap();
        finished.send(()).unwrap();
        Ok(())
    });
    workers.spawn(async { Err(CaptureError::RevisionConflict { current: 123456 }) });
    let result = supervise::<()>(
        workers,
        stop,
        Duration::from_secs(1),
        std::future::pending(),
    )
    .await;
    assert_eq!(result, Err("capture revision conflict"));
    assert_eq!(joined.try_recv(), Ok(()));
}

#[tokio::test]
async fn rejected_drain_waits_for_shutdown_and_keeps_only_the_worker_error_class() {
    let (stop, mut shutdown) = watch::channel(false);
    let mut workers = JoinSet::new();
    workers.spawn(async move {
        shutdown.wait_for(|stopping| *stopping).await.unwrap();
        std::panic::resume_unwind(Box::new("synthetic panic payload"))
    });
    let result = supervise::<()>(workers, stop, Duration::from_secs(1), async {
        Err("room fence closed")
    })
    .await;
    assert_eq!(result, Err("room worker panicked"));
    let mut workers = JoinSet::new();
    workers.spawn(std::future::pending::<RoomExit>()).abort();
    assert_eq!(
        failure(workers.join_next().await.unwrap()),
        Some("room worker cancelled")
    );
}

#[tokio::test]
#[should_panic(expected = "unresolved primary at end of wave")]
async fn a_final_trigger_is_not_a_final_dispatch() {
    let _fixture = crate::verified::PIPELINE_FIXTURE.lock().await;
    let mut signals = inputs(N);
    let desk = Arc::make_mut(&mut signals[0].pcm);
    desk.fill(0.001);
    desk[(N - 1) * FRAME_SAMPLES..].fill(0.125);
    play(signals, std::array::from_fn(|_| (Voice, Wake)), 0, true).await;
}

#[tokio::test]
async fn a_drain_timeout_still_waits_for_the_room_to_retire() {
    let (stop, mut shutdown) = watch::channel(false);
    let (finished, mut joined) = oneshot::channel();
    let mut workers = JoinSet::new();
    workers.spawn(async move {
        shutdown.wait_for(|stopping| *stopping).await.unwrap();
        finished.send(()).unwrap();
        Ok(())
    });
    let result = supervise::<()>(workers, stop, Duration::ZERO, std::future::pending()).await;
    assert_eq!(result, Err("room drain timeout"));
    assert_eq!(joined.try_recv(), Ok(()));
}
