//! Real frame cadence, one shared arbiter and no physical devices.
use super::*;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_proto::v1::MicCaptureState;

const ROOMS: [&str; 4] = ["escritorio", "cocina", "hall", "living"];
const IDLE: f32 = 0.001;
const TRIGGER: f32 = 0.8;

enum Input {
    Disconnect,
    Partial { stall: bool },
    Command(f32),
}

struct Mic(mpsc::Receiver<Input>);

impl CaptureSource for Mic {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut tick = tokio::time::interval(Duration::from_millis(80));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut speech = None;
        loop {
            tick.tick().await;
            let sample = match self.0.try_recv() {
                Ok(Input::Disconnect) => return Err(AudioError::Unavailable),
                Ok(Input::Partial { stall }) => {
                    // A leftover half-frame would introduce a foreign wake or corrupt the next clip.
                    producer.push(&[0.73; FRAME_SAMPLES / 2]).await.unwrap();
                    if stall {
                        return std::future::pending().await;
                    }
                    return Err(AudioError::Unavailable);
                }
                Ok(Input::Command(tag)) => {
                    speech = Some(std::iter::repeat_n(tag, 5));
                    TRIGGER
                }
                Err(mpsc::error::TryRecvError::Empty) => {
                    speech.as_mut().and_then(Iterator::next).unwrap_or(IDLE)
                }
                Err(mpsc::error::TryRecvError::Disconnected) => return Ok(()),
            };
            match producer.push(&[sample; FRAME_SAMPLES]).await {
                Ok(()) => (),
                Err(PushError::Closed) => return Ok(()),
                Err(PushError::Full) => return Err(AudioError::Unavailable),
            }
        }
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

async fn wait_for_capture(service: &AudioService<Ma1260, Simulation>, recovered: bool) {
    loop {
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        if !snapshot.stale
            && ROOMS.iter().enumerate().all(|(index, name)| {
                snapshot.microphones.iter().any(|mic| {
                    mic.room_id == *name
                        && mic.state() == MicCaptureState::Receiving
                        && mic.frames_captured >= 4
                        && mic.recoveries == u64::from(recovered && index != 0)
                })
            })
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn four_rooms_keep_commands_isolated_across_concurrent_capture_failures() {
    tokio::time::timeout(Duration::from_secs(25), async {
        let (capture, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let arbiter = WakeArbiter::default();
        let shadow = Arc::new(SharedShadow::new(SilentShadowStub));
        let mut inputs = Vec::new();
        let mut workers = Vec::new();
        for name in ROOMS {
            let (tx, rx) = mpsc::channel(2);
            inputs.push(tx);
            let pipeline = RoomPipeline::new(&room(name), Mic(rx), Detector, Detector, 0.4)
                .with_arbiter(arbiter.clone());
            workers.push(tokio::spawn(pipeline.run(
                service.clone(),
                shadow.clone(),
                shutdown.clone(),
            )));
        }
        let supervisor = tokio::spawn(run_capture_control(capture.clone(), shutdown));
        wait_for_capture(&service, false).await;
        inputs[1].send(Input::Disconnect).await.unwrap();
        inputs[2]
            .send(Input::Partial { stall: false })
            .await
            .unwrap();
        inputs[3]
            .send(Input::Partial { stall: true })
            .await
            .unwrap();

        let mut ids = std::collections::HashSet::new();
        for (i, name) in ROOMS.iter().enumerate() {
            if i != 0 {
                // Keep successive commands outside the arbiter's 1.5 s overlap window.
                tokio::time::sleep(Duration::from_millis(1600)).await;
                wait_for_capture(&service, true).await;
            }
            let tag = [0.10, 0.15, 0.20, 0.25][i];
            inputs[i].send(Input::Command(tag)).await.unwrap();
            let clip = stream.next().await.unwrap().unwrap();
            assert_eq!(clip.room_id, *name);
            assert_eq!(clip.kind(), UtteranceKind::Command);
            assert!(clip.uncontested_wake);
            assert!(ids.insert(clip.utterance_id));
            assert_eq!(clip.sample_rate, 16_000);
            let (frames, tail) = clip.pcm_f32le.as_chunks::<{ FRAME_SAMPLES * 4 }>();
            assert!(tail.is_empty());
            let levels: Vec<_> = frames
                .iter()
                .map(|frame| {
                    let (samples, _) = frame.as_chunks::<4>();
                    assert!(
                        samples.iter().all(|s| *s == samples[0]),
                        "partial frame in {name}"
                    );
                    f32::from_le_bytes(samples[0])
                })
                .collect();
            let start = levels.iter().position(|&s| s != IDLE).unwrap();
            let (voice, rest) = levels[start..].split_at(6);
            assert_eq!(
                voice,
                [TRIGGER, tag, tag, tag, tag, tag],
                "wrong voice in {name}"
            );
            assert!(rest.iter().all(|&s| s == IDLE), "foreign samples in {name}");
        }
        assert_quiet(&mut stream).await;
        wait_for_capture(&service, true).await;
        let health = service
            .get_health(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        for expected in [
            "utterances_published=4",
            "utterances_dropped=0",
            "utterances_lagged=0",
        ] {
            assert!(
                health
                    .detail
                    .split(';')
                    .any(|entry| entry.trim() == expected),
                "{}",
                health.detail
            );
        }
        stop.send_replace(true);
        for worker in workers {
            worker.await.unwrap().unwrap();
        }
        supervisor.await.unwrap().unwrap();
        assert_eq!(capture.lock().unwrap().status().live_capture_owners, 0);
    })
    .await
    .unwrap();
}
