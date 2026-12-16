//! A command must not splice speech around a missing piece of PCM.

use super::*;

struct Chunks(mpsc::Receiver<(bool, Vec<f32>)>);

impl CaptureSource for Chunks {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut output: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some((lost, samples)) = self.0.recv().await {
            if lost {
                output.mark_discontinuity();
            }
            output
                .push(&samples)
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

pub(super) struct CountReset(pub(super) Arc<AtomicUsize>);

impl WakeEngine for CountReset {
    fn reset(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Detector.wake_score(samples)
    }
}

impl VadEngine for CountReset {
    fn reset(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Detector.speech_probability(samples)
    }
}

pub(super) fn clean_command() -> Vec<f32> {
    let mut samples = vec![0.8; FRAME_SAMPLES];
    samples.resize(5 * FRAME_SAMPLES, 0.2);
    samples.resize(15 * FRAME_SAMPLES, 0.);
    samples
}

#[tokio::test]
async fn continuous_xruns_cannot_extend_the_frame_deadline_or_prime_the_reopened_mic() {
    struct Xruns {
        starts: Arc<AtomicUsize>,
        losses: Arc<AtomicUsize>,
    }
    impl CaptureSource for Xruns {
        async fn start(&mut self) -> Result<(), AudioError> {
            self.starts.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        async fn run(
            &mut self,
            mut producer: CaptureProducer,
            _: Arc<CaptureCounters>,
        ) -> Result<(), AudioError> {
            if self.starts.load(Ordering::Relaxed) == 1 {
                loop {
                    producer.mark_discontinuity();
                    producer
                        .push(&[0.99; FRAME_SAMPLES])
                        .await
                        .map_err(|_| AudioError::Unavailable)?;
                    self.losses.fetch_add(1, Ordering::Relaxed);
                    tokio::time::sleep(Duration::from_millis(80)).await;
                }
            }
            producer
                .push(&clean_command())
                .await
                .map_err(|_| AudioError::Unavailable)?;
            std::future::pending().await
        }
        async fn stop(&mut self) -> Result<(), AudioError> {
            Ok(())
        }
    }
    tokio::time::timeout(Duration::from_secs(6), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let starts = Arc::new(AtomicUsize::new(0));
        let losses = Arc::new(AtomicUsize::new(0));
        let source = Xruns {
            starts: starts.clone(),
            losses: losses.clone(),
        };
        let t = Instant::now();
        let worker = tokio::spawn(
            RoomPipeline::new(&room("living"), source, Detector, Detector, 0.4).run(
                service.clone(),
                Arc::new(SharedShadow::new(Shadow)),
                shutdown,
            ),
        );
        let fresh = stream.next().await.unwrap().unwrap();
        assert!(t.elapsed() >= Duration::from_secs(2));
        assert_eq!(starts.load(Ordering::Relaxed), 2);
        assert!(losses.load(Ordering::Relaxed) > 1);
        assert_eq!(&fresh.pcm_f32le[..4], &0.8_f32.to_le_bytes());
        assert_eq!(fresh.kind(), UtteranceKind::Command);
        assert!(fresh.audio_start_bound_unix_ms > 0 && fresh.follow_up_of.is_empty());
        let mic = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .microphones
            .remove(0);
        assert_eq!((mic.recoveries, mic.wake.unwrap().detected), (1, 1));
        assert_quiet(&mut stream).await;
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn signal_faults_break_on_a_partial_frame_gap_without_losing_totals() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (tx, rx) = mpsc::channel(4);
        let (stop, shutdown) = watch::channel(false);
        let resets = Arc::new(AtomicUsize::new(0));
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                Chunks(rx),
                CountReset(resets.clone()),
                CountReset(resets.clone()),
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown,
            ),
        );
        // No XVF watchdog on this source. Track both zero and exact repeats.
        for run in 1..=2 {
            for _ in 0..5 {
                tx.send((false, vec![0.; 15 * FRAME_SAMPLES]))
                    .await
                    .unwrap();
            }
            wait_for_frames(&service, run * 75).await;
            let mic = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner()
                .microphones
                .remove(0);
            let faults = mic.signal_faults.unwrap();
            assert_eq!(mic.frames_captured, run * 75);
            assert_eq!(
                (faults.frozen, faults.near_zero, faults.clipping),
                (run, run, 0)
            );
            assert_eq!(mic.recoveries, 0);
            if run == 1 {
                tx.send((false, vec![0.; FRAME_SAMPLES / 2])).await.unwrap();
                tx.send((true, vec![0.; FRAME_SAMPLES])).await.unwrap();
                while resets.load(Ordering::Relaxed) < 4 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
        }
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

async fn cut_and_recover(follow_up: bool) {
    let (_, service) = services();
    let (tx, rx) = mpsc::channel(4);
    let (stop, shutdown) = watch::channel(false);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let resets = Arc::new(AtomicUsize::new(0));
    let transcribed = Arc::new(AtomicUsize::new(0));
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("living"),
            Chunks(rx),
            CountReset(resets.clone()),
            CountReset(resets.clone()),
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(CountShadow(transcribed.clone()))),
            shutdown,
        ),
    );
    if follow_up {
        tx.send((false, clean_command())).await.unwrap();
        let start = stream.next().await.unwrap().unwrap();
        assert_eq!(start.kind(), UtteranceKind::Command);
    }
    // Several voiced frames ending mid-read. Losing a short negation here
    // could reverse the intent while leaving perfectly transcribable words.
    let mut before = vec![0.14; 5 * FRAME_SAMPLES + FRAME_SAMPLES / 2];
    if !follow_up {
        before[..FRAME_SAMPLES].fill(0.8);
    }
    tx.send((false, before)).await.unwrap();
    wait_for_frames(&service, if follow_up { 20 } else { 5 }).await;
    assert_eq!(resets.load(Ordering::Relaxed), 2);
    // The selected chunk includes the mixed frame and a backlog of speech
    // and silence, all observed in a single producer write.
    let mut after = vec![0.16; 2 * FRAME_SAMPLES + FRAME_SAMPLES / 2];
    after.resize(after.len() + 12 * FRAME_SAMPLES, 0.);
    tx.send((true, after)).await.unwrap();
    tokio::select! {
        next = stream.next() => panic!("published a truncated {:?}", next.unwrap().unwrap().kind()),
        () = async {
            while resets.load(Ordering::Relaxed) < 4 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        } => (),
    }
    assert_eq!(transcribed.load(Ordering::Relaxed), usize::from(follow_up));

    // Speech alone after a gap must not inherit a continuation. A new
    // complete wake is allowed without reopening hardware or the room.
    let mut unlinked = vec![0.04; 4 * FRAME_SAMPLES];
    unlinked.resize(13 * FRAME_SAMPLES, 0.);
    tx.send((false, unlinked)).await.unwrap();
    tx.send((false, clean_command())).await.unwrap();
    let clean = stream.next().await.unwrap().unwrap();
    assert_eq!(clean.kind(), UtteranceKind::Command);
    assert!(clean.follow_up_of.is_empty());
    assert!(clean.uncontested_wake);
    for sample in clean.pcm_f32le.as_chunks::<4>().0 {
        assert!(![0.14, 0.16].contains(&f32::from_le_bytes(*sample)));
    }
    assert_eq!(
        transcribed.load(Ordering::Relaxed),
        1 + usize::from(follow_up)
    );
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let status = &snapshot.microphones[0];
    assert_eq!(status.recoveries, 0);
    let wake = status.wake.as_ref().unwrap();
    assert_eq!(wake.dropped, u64::from(!follow_up));
    assert_eq!(wake.published, 1 + u64::from(follow_up));
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
}

#[tokio::test]
async fn lost_samples_cannot_turn_a_partial_request_into_a_command() {
    tokio::time::timeout(Duration::from_secs(4), cut_and_recover(false))
        .await
        .unwrap();
}

#[tokio::test]
async fn lost_samples_revoke_a_partial_follow_up_and_its_parent() {
    tokio::time::timeout(Duration::from_secs(4), cut_and_recover(true))
        .await
        .unwrap();
}

#[tokio::test]
async fn a_gap_during_a_partial_read_clears_the_hardware_watchdog() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (tx, rx) = mpsc::channel(4);
        let (stop, shutdown) = watch::channel(false);
        let events = Arc::new(watchdog::Events::unmuted());
        let resets = Arc::new(AtomicUsize::new(0));
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                watchdog::Mic(Chunks(rx), events.clone()),
                Simulation,
                CountReset(resets.clone()),
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown,
            ),
        );
        for turn in 1..=2 {
            for n in [24, 24, 24, 2] {
                tx.send((false, vec![0.001; FRAME_SAMPLES * n]))
                    .await
                    .unwrap();
            }
            wait_for_frames(&service, turn * 74).await;
            assert_eq!(events.reboots.load(Ordering::Relaxed), 0);
            assert_eq!(events.checks.load(Ordering::Relaxed), 0);
            if turn == 1 {
                tx.send((false, vec![0.001; FRAME_SAMPLES - 1]))
                    .await
                    .unwrap();
                tx.send((true, vec![0.001])).await.unwrap();
                while resets.load(Ordering::Relaxed) < 2 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
        }
        tx.send((false, vec![0.001; FRAME_SAMPLES])).await.unwrap();
        while events.checks.load(Ordering::Relaxed) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(events.reboots.load(Ordering::Relaxed), 0);
        tx.send((false, vec![0.001; FRAME_SAMPLES])).await.unwrap();
        while events.reboots.load(Ordering::Relaxed) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_gap_in_the_preferred_room_cancels_instead_of_releasing_the_reserve() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let arbiter = nexa_audiod::arbiter::WakeArbiter::default();
        let resets = Arc::new(AtomicUsize::new(0));
        let workers = ["living", "hall"].map(|id| {
            let (tx, rx) = mpsc::channel(4);
            let pipe = RoomPipeline::new(
                &room(id),
                Chunks(rx),
                CountReset(resets.clone()),
                CountReset(resets.clone()),
                0.4,
            )
            .with_arbiter(arbiter.clone());
            (
                tx,
                tokio::spawn(pipe.run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown.clone(),
                )),
            )
        });
        let mut louder = vec![0.95; FRAME_SAMPLES];
        louder.resize(5 * FRAME_SAMPLES, 0.35);
        workers[0].0.send((false, louder)).await.unwrap();
        wait_for_input(&service, Some("living"), 5).await;
        workers[1].0.send((false, clean_command())).await.unwrap();
        wait_for_input(&service, Some("hall"), 15).await;
        assert_quiet(&mut stream).await;
        workers[0]
            .0
            .send((true, vec![0.; FRAME_SAMPLES]))
            .await
            .unwrap();
        while resets.load(Ordering::Relaxed) < 6 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        workers[1]
            .0
            .send((false, vec![0.; 3 * FRAME_SAMPLES]))
            .await
            .unwrap();
        wait_for_input(&service, Some("hall"), 18).await;
        assert_quiet(&mut stream).await;
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let wake = |id| {
            snapshot
                .microphones
                .iter()
                .find(|r| r.room_id == id)
                .unwrap()
                .wake
                .as_ref()
                .unwrap()
        };
        assert_eq!(wake("hall").yielded, 1);
        assert_eq!(wake("hall").recovered, 0);
        assert_eq!(wake("living").dropped, 1);
        workers[1].0.send((false, clean_command())).await.unwrap();
        let fresh = stream.next().await.unwrap().unwrap();
        assert_eq!(fresh.room_id, "hall");
        assert!(fresh.uncontested_wake);
        assert_eq!(fresh.kind(), UtteranceKind::Command);
        stop.send_replace(true);
        for (_, worker) in workers {
            worker.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}
