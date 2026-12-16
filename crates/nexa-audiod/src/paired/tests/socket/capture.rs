//! Accelerated, in-memory microphone to real local review socket. No devices.
use super::*;
use crate::{
    capture_seal::{CaptureControl, CaptureState},
    grpc::AudioService,
    hw::{amp::Ma1260, simulation::Simulation},
    runtime::{RoomPipeline, SharedShadow},
    traits::{AudioError, CaptureCounters, CaptureSource, ShadowStt, VadEngine, WakeEngine},
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::{
    Empty, SubscribeUtterancesRequest, audio_service_server::AudioService as AudioRpc,
};
use tokio_stream::StreamExt;

mod coverage;
mod floor;
mod peer;

struct Mic(mpsc::Receiver<f32>);

impl CaptureSource for Mic {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some(level) = self.0.recv().await {
            producer
                .push(&[level; N])
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        Ok(())
    }
}

struct Detector;
impl WakeEngine for Detector {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] > 0.5 { 0.9 } else { 0. })
    }
}

impl VadEngine for Detector {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] != 0. { 1. } else { 0. })
    }
}

impl ShadowStt for Detector {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        panic!("a rejected capture is not a transcription request")
    }
}

fn service() -> Arc<AudioService<Ma1260, Simulation>> {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    Arc::new(
        AudioService::new(
            Arc::new(Mutex::new(capture)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap()
        .with_private_comparison(true),
    )
}

enum Trial {
    Rejected,
    Mono,
    Stereo(u8),
}

async fn run(trial: Trial) {
    let measure = matches!(trial, Trial::Mono);
    let mut service = service();
    let observed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    if let Trial::Stereo(live) = trial {
        let called = observed.clone();
        let hub = Arc::get_mut(&mut service).unwrap().paired.as_mut().unwrap();
        hub.peer = Some(Arc::new(move |pcm, valid| {
            // Only the fifth window ends on frame 75 of a run. The others
            // end on 25 or 50. Check every sample before returning a bit.
            assert!(valid());
            assert_eq!(pcm.len(), 25 * N * 2);
            let window = called.load(std::sync::atomic::Ordering::Acquire);
            let last = [124_i16, 149, 199, 224, 1, 278, 303, 353, 378][window];
            for (i, raw) in pcm.as_chunks::<{ 2 * N }>().0.iter().enumerate() {
                let level = if i == 24 { last } else { 512 };
                assert!(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .all(|pair| *pair == level.to_le_bytes())
                );
            }
            called.fetch_add(1, std::sync::atomic::Ordering::Release);
            Some(if window == 4 { live == 0 } else { live == 1 })
        }));
    }
    let hub = service.paired.as_ref().unwrap();
    let mut req = Request::new(SubscribeUtterancesRequest {
        include_ambient: true,
    });
    let (witness, _local) = UnixStream::pair().unwrap();
    req.extensions_mut().insert(witness.connect_info());
    let mut public = service
        .subscribe_utterances(req)
        .await
        .unwrap()
        .into_inner();
    let (feed, samples) = mpsc::channel(10);
    let (stop, shutdown) = watch::channel(false);
    let mut room = RoomDefinition {
        room_id: ROOM.into(),
        name: ROOM.into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: 1,
        default_light: None,
        default_climate: None,
        xvf_tuning: XvfTuning {
            pp_agc_max_gain: 16.,
            pp_attns_mode: 1,
            pp_attns_slope: 1.,
            pp_min_nn: 0.4,
        },
    };
    let meter = coverage::Crossings::default();
    let shadow = Arc::new(SharedShadow::new(Detector));
    let (worker, stereo) = if let Trial::Stereo(live) = trial {
        room.mic_channel = live;
        let (pairs, input) = mpsc::channel(8);
        let mic = floor::Stereo(live, input);
        let pipeline = RoomPipeline::new(&room, mic, Detector, meter.clone(), 0.4);
        (
            tokio::spawn(pipeline.run(service.clone(), shadow, shutdown.clone())),
            Some(pairs),
        )
    } else {
        let pipeline = RoomPipeline::new(&room, Mic(samples), Detector, meter.clone(), 0.4);
        (
            tokio::spawn(pipeline.run(service.clone(), shadow, shutdown.clone())),
            None,
        )
    };
    until(|| hub.sources.lock().unwrap().contains_key(ROOM)).await;
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let path = dir.path().join("brain.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let (open, incoming) = oneshot::channel();
    let (send, recv) = mpsc::channel(4);
    let server = tokio::spawn(
        Server::builder()
            .add_service(ReviewIngressServer::new(Brain(Mutex::new(Some((
                open, recv,
            ))))))
            .serve_with_incoming(UnixListenerStream::new(listener)),
    );
    let client = service.clone();
    let client = tokio::spawn(async move { client.review_pairs(path, shutdown).await });
    let finish = async move {
        stop.send(true).unwrap();
        worker.await.unwrap().unwrap();
        client.await.unwrap();
        server.abort();
        let _ = server.await;
    };
    let mut stream = incoming.await.unwrap();
    assert!(matches!(
        stream.message().await.unwrap().unwrap().body,
        Some(Frame::Hello(_))
    ));
    let since = unix_ms() - 1;
    let renew = || async {
        let mut permit = ReviewGrant {
            issued_at_unix_ms: unix_ms(),
            since_unix_ms: since,
            ..grant()
        };
        let issued = permit.issued_at_unix_ms;
        let keys = pair::incomplete::issue(&mut permit).unwrap();
        send.send(Ok(ReviewDirective {
            body: Some(Directive::Grant(permit)),
        }))
        .await
        .unwrap();
        until(|| hub.sources.lock().unwrap()[ROOM].incomplete.latest() == Some(issued)).await;
        keys
    };
    if measure {
        coverage::silence(&service, &feed, 48).await;
        assert_eq!(meter.count(), 0);
    }
    let _first = renew().await;
    // Health advances *before* inference. Observing the second frame
    // proves the first post-grant ring boundary was already sampled
    // while at most two frames were in flight.
    // Use a relative count. The private test already fed 48 frames
    // before the grant. An absolute wait for two frames returns early
    // and can let the whole pre-roll enter the ring before its boundary.
    let renewed = unix_ms();
    until(|| unix_ms() > renewed).await;
    if let Some(pairs) = stereo {
        // Let the accelerated producer reach each opportunity without
        // running ahead of the worker. Only this fixture serializes the
        // blocking pool, so the barrier also waits for the bit to commit.
        for (i, end) in [125, 150, 200, 225, 250, 279, 304, 354, 379]
            .into_iter()
            .enumerate()
        {
            floor::through(&service, &pairs, end).await;
            until(|| observed.load(std::sync::atomic::Ordering::Acquire) == i + 1).await;
            tokio::task::spawn_blocking(|| ()).await.unwrap();
        }
        floor::through(&service, &pairs, 420).await;
        coverage::verify_absent(&service, &witness).await;
        let _next = renew().await;
        floor::through(&service, &pairs, 840).await;
        floor::verify(&service, &witness).await;
        let legacy = coverage::view(&service, Some(witness.connect_info()), &["hf5"])
            .await
            .unwrap();
        let voice = legacy.channel_floor.unwrap().peer_voice.unwrap();
        assert!(legacy.channel_floor.unwrap().early_voice.is_none());
        assert_eq!(voice.opportunities, 1);
        assert_eq!(voice.assessed, 1);
        assert_eq!(
            voice.speech_like,
            u64::from(matches!(trial, Trial::Stereo(0)))
        );
        let mut full = coverage::view(&service, Some(witness.connect_info()), &["hf6"])
            .await
            .unwrap();
        let mut soft = coverage::view(&service, Some(witness.connect_info()), &["hf9"])
            .await
            .unwrap();
        // Of 750 measured frames one lost stereo and 300 were at floor.
        // All 449 others have one 2 LSB sample and a 512 LSB peer.
        assert_eq!(
            soft.channel_floor.as_mut().unwrap().soft.take(),
            Some(nexa_proto::v1::PrivateSoftPairs {
                frames: 449,
                peer_raised: 449,
                peer_strong: 449,
            })
        );
        assert_eq!(soft, full);
        let early = full
            .channel_floor
            .as_mut()
            .unwrap()
            .early_voice
            .take()
            .unwrap();
        assert_eq!((early.opportunities, early.assessed), (8, 8));
        assert_eq!(
            early.speech_like,
            if matches!(trial, Trial::Stereo(1)) {
                8
            } else {
                0
            }
        );
        assert_eq!(full, legacy);
        assert_eq!(observed.load(std::sync::atomic::Ordering::Acquire), 9);
        assert!(
            timeout(Duration::from_millis(40), public.next())
                .await
                .is_err()
        );
        drop(public);
        coverage::verify_absent(&service, &witness).await;
        return finish.await;
    }
    coverage::silence(&service, &feed, 2).await;
    for _ in 0..25 {
        feed.send(0.).await.unwrap();
    }
    feed.send(0.75).await.unwrap();
    loop {
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        if snapshot.microphones[0]
            .wake
            .as_ref()
            .is_some_and(|w| w.detected == 1)
        {
            break;
        }
        sleep(Duration::from_millis(2)).await;
    }
    let mut keys = renew().await;
    for _ in 0..62 {
        feed.send(0.125).await.unwrap();
    }
    feed.send(-0.25).await.unwrap();
    let Some(Frame::Incomplete(mut msg)) = stream.message().await.unwrap().unwrap().body else {
        panic!("expected encrypted incomplete capture")
    };
    let pcm = keys.open(&mut msg).unwrap();
    assert_eq!(msg.room_id, ROOM);
    assert_eq!(msg.vad_voice_ms, 5_000);
    let (samples, extra) = pcm.as_chunks::<2>();
    assert!(extra.is_empty());
    let expected = [(0, 15 * N), (24_576, N), (4_096, 62 * N), (-8_192, N / 2)]
        .into_iter()
        .flat_map(|(level, n)| std::iter::repeat_n(level, n));
    assert!(samples.iter().copied().map(i16::from_le_bytes).eq(expected));
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let counts = snapshot.microphones[0].wake.as_ref().unwrap();
    assert_eq!(
        (
            counts.detected,
            counts.incomplete,
            counts.selected,
            counts.published,
            counts.dropped
        ),
        (1, 1, 0, 0, 0)
    );
    assert!(
        timeout(Duration::from_millis(50), public.next())
            .await
            .is_err()
    );
    assert!(
        timeout(Duration::from_millis(50), stream.message())
            .await
            .is_err()
    );
    if measure {
        coverage::silence(&service, &feed, 420).await;
        assert!(meter.count() > 200 && meter.count() < 749);
        coverage::verify_absent(&service, &witness).await;
        let _third = renew().await;
        coverage::silence(&service, &feed, 120).await;
        // An independent primary trigger on an otherwise silent input.
        // Neither its start nor its outcome comes from the private probe.
        meter.trigger();
        coverage::silence(&service, &feed, 300).await;
        coverage::verify_views(&service, &witness).await;
        assert!(
            timeout(Duration::from_millis(40), public.next())
                .await
                .is_err()
        );
        // Replace only the exact peer. Another live subscription keeps
        // ambient demand high, but cannot extend the previous grant.
        let mut req = Request::new(SubscribeUtterancesRequest {
            include_ambient: true,
        });
        req.extensions_mut().insert(witness.connect_info());
        let _replacement = service.subscribe_utterances(req).await.unwrap();
        coverage::verify_absent(&service, &witness).await;
        coverage::silence(&service, &feed, 3).await;
        let before = meter.count();
        coverage::silence(&service, &feed, 60).await;
        assert_eq!(meter.count(), before);
    }
    finish.await;
}

#[tokio::test]
async fn a_rejected_primary_travels_only_on_the_private_socket() {
    timeout(Duration::from_secs(5), run(Trial::Rejected))
        .await
        .unwrap();
}

#[tokio::test]
async fn private_meter_is_not_a_detector_or_a_public_or_durable_snapshot() {
    timeout(Duration::from_secs(8), run(Trial::Mono))
        .await
        .unwrap();
}

#[test]
fn stereo_capture_reports_the_current_frame_only_in_private_floor_blocks() {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap()
        .block_on(async {
            for live in [0, 1] {
                timeout(Duration::from_secs(8), run(Trial::Stereo(live)))
                    .await
                    .unwrap();
            }
        });
}
