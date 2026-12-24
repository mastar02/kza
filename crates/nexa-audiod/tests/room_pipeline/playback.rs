//! Real room workers and gRPC, synthetic PCM and tagged VAD/wake scores.
//! No wall-clock playback, recorded speech, model or hardware is required.

use super::*;
use hyper_util::rt::TokioIo;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_audiod::capture_seal::CaptureError;
use nexa_audiod::traits::{PlaybackOutput, PlaybackSession, PlaybackSpec};
use nexa_proto::v1::audio_service_client::AudioServiceClient;
use nexa_proto::v1::audio_service_server::AudioServiceServer;
use nexa_proto::v1::{PlayAudioChunk, PlayAudioReceipt, ZoneState};
use tokio::net::{UnixListener, UnixStream};
use tokio::task::JoinHandle;
use tokio_stream::wrappers::UnixListenerStream;
use tonic::transport::{Channel, Endpoint, Server};
use tower::service_fn;

#[path = "playback/coincident.rs"]
mod coincident;
#[path = "playback/echo_floor.rs"]
mod echo_floor;
#[path = "playback/follow_up.rs"]
mod follow_up;
#[path = "playback/in_flight.rs"]
mod in_flight;

type ServerTask = JoinHandle<Result<(), tonic::transport::Error>>;
type Mic = mpsc::Sender<Option<Vec<f32>>>;

pub(super) async fn connect<P: PlaybackOutput + 'static>(
    service: Arc<AudioService<Ma1260, P>>,
) -> (AudioServiceClient<Channel>, ServerTask, tempfile::TempDir) {
    let directory = tempfile::tempdir_in("/tmp").unwrap();
    let path = directory.path().join("play.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let server = tokio::spawn(
        Server::builder()
            .add_service(AudioServiceServer::from_arc(service))
            .serve_with_incoming(UnixListenerStream::new(listener)),
    );
    let channel = Endpoint::from_static("http://[::]:50051")
        .connect_with_connector(service_fn(move |_| {
            let path = path.clone();
            async { UnixStream::connect(path).await.map(TokioIo::new) }
        }))
        .await
        .unwrap();
    (AudioServiceClient::new(channel), server, directory)
}

// Park the synthetic speaker at drain, after every real 40 ms packet
// has advanced the service's echo reference. Tests can drain it explicitly.
#[derive(Clone, Default)]
struct Speaker(Arc<Notify>, Arc<Notify>);

impl PlaybackOutput for Speaker {
    type Session = Self;
    async fn open(&self, _: &PlaybackSpec) -> Result<Self, AudioError> {
        Ok(self.clone())
    }
}

impl PlaybackSession for Speaker {
    async fn write(&mut self, samples: &[f32]) -> Result<(), AudioError> {
        assert!(samples.len() <= 960);
        Ok(())
    }

    async fn finish(&mut self) -> Result<(), AudioError> {
        self.0.notify_one();
        self.1.notified().await;
        Ok(())
    }
}

struct Source(mpsc::Receiver<Option<Vec<f32>>>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some(input) = self.0.recv().await {
            let samples = input.ok_or(AudioError::Unavailable)?;
            // Empty input represents an XRUN plus one invalid frame.
            let samples = if samples.is_empty() {
                producer.mark_discontinuity();
                vec![0.99; FRAME_SAMPLES]
            } else {
                samples
            };
            producer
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

struct TaggedVad;
impl VadEngine for TaggedVad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] > 0.02 {
            0.96
        } else if samples[0] > 0.01 {
            0.86
        } else if samples[0] == 0.0035 {
            0.40
        } else {
            0.
        })
    }
}

fn blocks(levels: &[f32]) -> Vec<f32> {
    levels.iter().flat_map(|&x| [x; FRAME_SAMPLES]).collect()
}

// Share a non-periodic 4 kHz sequence between the 24 kHz speaker and
// 16 kHz mic, with delay, phase inversion and a weaker second reflection.
fn output(seed: usize, index: usize) -> f32 {
    let x = index as u32 ^ (seed as u32).wrapping_mul(0x9e37_79b9);
    let x = (x ^ (x >> 8)).wrapping_mul(0x045d_9f3b);
    let x = (x ^ (x >> 16)).wrapping_mul(0x045d_9f3b);
    (x as f32 / u32::MAX as f32 - 0.5) * 0.4
}

fn echo(seed: usize, delay: usize, gain: f32) -> Vec<f32> {
    let mut pcm: Vec<_> = (0..FRAME_SAMPLES)
        .map(|i| {
            let k = 2560 - 320 - delay + i / 4;
            gain * (output(seed, k) + 0.12 * output(seed, k - 51))
        })
        .collect();
    // A missed veto will even look like a wake to the fake detector.
    pcm[0] = 0.65;
    pcm
}

struct Lab {
    service: Arc<AudioService<Ma1260, Speaker>>,
    client: AudioServiceClient<Channel>,
    ready: Arc<Notify>,
    drain: Arc<Notify>,
    _socket: tempfile::TempDir,
    server: ServerTask,
    stop: watch::Sender<bool>,
    workers: Vec<JoinHandle<Result<(), CaptureError>>>,
    arbiter: WakeArbiter,
    resets: Arc<AtomicUsize>,
    commands: <AudioService<Ma1260, Speaker> as AudioRpc>::SubscribeUtterancesStream,
}

impl Lab {
    async fn new() -> Self {
        let (capture, _) = services();
        let speaker = Speaker::default();
        let ready = speaker.0.clone();
        let drain = speaker.1.clone();
        let zones = [("living", 1), ("hall", 2)].map(|(id, n)| ZoneState {
            zone_id: format!("zone_{id}"),
            room_id: id.into(),
            ma1260_zone: n,
            ..Default::default()
        });
        let service = Arc::new(
            AudioService::new(
                capture,
                Ma1260::new(Ma1260Connection::Simulation),
                speaker,
                zones,
            )
            .unwrap(),
        );
        let (client, server, socket) = connect(service.clone()).await;
        let commands = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        Self {
            service,
            client,
            ready,
            drain,
            _socket: socket,
            server,
            stop: watch::channel(false).0,
            workers: vec![],
            arbiter: WakeArbiter::default(),
            resets: Arc::default(),
            commands,
        }
    }

    fn mic(&mut self, id: &str) -> Mic {
        let (tx, rx) = mpsc::channel(8);
        self.workers.push(tokio::spawn(
            RoomPipeline::new(
                &room(id),
                Source(rx),
                TaggedVad,
                discontinuity::CountReset(self.resets.clone()),
                0.4,
            )
            .with_arbiter(self.arbiter.clone())
            .run(
                self.service.clone(),
                Arc::new(SharedShadow::new(Shadow)),
                self.stop.subscribe(),
            ),
        ));
        tx
    }

    async fn play(&self, id: &str, seed: usize) -> JoinHandle<PlayAudioReceipt> {
        let mut client = self.client.clone();
        let packet = PlayAudioChunk {
            playback_id: format!("play-{id}"),
            zone_id: format!("zone_{id}"),
            sample_rate: 24_000,
            pcm_f32le: (0..2560)
                .flat_map(|i| output(seed, i).to_le_bytes().repeat(6))
                .collect(),
            barge_in_token: format!("token-{id}"),
            is_final: true,
            priority: 1,
        };
        let task = tokio::spawn(async move {
            client
                .play_audio_stream(tokio_stream::iter([packet]))
                .await
                .unwrap()
                .into_inner()
        });
        self.ready.notified().await;
        task
    }

    async fn assert_playing(&self, room: &str, frames: u64) {
        // The health snapshot is updated before inference, so the last
        // submitted block is a fence for all preceding decisions.
        wait_for_input(&self.service, Some(room), frames).await;
        let zones = self
            .service
            .get_zones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .zones;
        assert!(
            zones.iter().any(|z| z.room_id == room && z.speaking),
            "unexpected interruption in {room} by frame {frames}"
        );
    }

    async fn xrun(&self, mic: &Mic) {
        let before = self.resets.load(Ordering::Relaxed);
        mic.send(Some(vec![])).await.unwrap();
        while self.resets.load(Ordering::Relaxed) == before {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    async fn close(self) {
        self.stop.send_replace(true);
        for worker in self.workers {
            worker.await.unwrap().unwrap();
        }
        self.server.abort();
    }
}

async fn interrupted(task: JoinHandle<PlayAudioReceipt>) {
    let receipt = task.await.unwrap();
    assert!(receipt.interrupted_by_barge_in && !receipt.completed);
}

fn percentiles(mut values: Vec<u128>) -> [u128; 3] {
    values.sort_unstable();
    [50usize, 95, 99].map(|pct| values[(pct * values.len()).div_ceil(100) - 1])
}

/// Synthetic measurements only. Audio duration counts aligned 80 ms
/// blocks, while wall time is burst injection to the UDS receipt. The
/// latter excludes generation, pacing, model inference and a physical DAC.
#[tokio::test]
#[ignore = "explicit synthetic latency run with --ignored --nocapture --test-threads 1"]
async fn playback_decision_latency() {
    let cases: [(&str, &[f32]); 5] = [
        ("wake", &[0.75]),
        ("strong", &[0.021, 0.022]),
        ("moderate", &[0.015, 0.016, 0.017]),
        ("pause", &[0.015, 0., 0.016, 0.017]),
        ("energy", &[-0.06, -0.06, -0.06]),
    ];
    let mut audio = vec![];
    let mut wall = vec![];
    for (name, levels) in cases {
        let mut times = vec![];
        for i in 0..20 {
            let elapsed = tokio::time::timeout(Duration::from_secs(5), async {
                let mut lab = Lab::new().await;
                let mic = lab.mic("living");
                let receipt = lab.play("living", i).await;
                // One frame less must not interrupt. A known matching
                // echo then resets the evidence before the timed burst.
                let mut negative = blocks(&levels[..levels.len() - 1]);
                negative.extend(echo(i, i * 105, if i % 2 == 0 { -0.6 } else { 0.5 }));
                negative.extend(blocks(&[0.]));
                mic.send(Some(negative)).await.unwrap();
                lab.assert_playing("living", levels.len() as u64 + 1).await;
                let samples = blocks(levels);
                let start = Instant::now();
                mic.send(Some(samples)).await.unwrap();
                interrupted(receipt).await;
                let elapsed = start.elapsed().as_micros();
                lab.close().await;
                elapsed
            })
            .await
            .unwrap();
            times.push(elapsed);
            audio.push(levels.len() as u128 * 80);
            wall.push(elapsed);
        }
        eprintln!(
            "synthetic {name} n={} audio_ms={} burst_to_receipt_us_p50_p95_p99={:?}",
            times.len(),
            levels.len() * 80,
            percentiles(times)
        );
    }
    eprintln!(
        "synthetic n={} lower_bound_and_echo_controls={} audio_ms_p50_p95_p99={:?} burst_to_receipt_us_p50_p95_p99={:?}",
        wall.len(),
        wall.len(),
        percentiles(audio),
        percentiles(wall)
    );
}

#[tokio::test]
async fn local_echo_and_short_impacts_spare_both_zones_before_one_shared_wake() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut lab = Lab::new().await;
        let hall = lab.mic("hall");
        let living = lab.mic("living");
        let far = lab.play("living", 111).await;
        let near = lab.play("hall", 449).await;
        for (mic, seed) in [(&hall, 449), (&living, 111)] {
            let mut negative = blocks(&[-0.06, -0.06, 0., 0.022]);
            for (delay, gain) in [(23, -0.6), (510, 0.4), (1040, -0.3), (1800, 0.8)] {
                negative.extend(echo(seed, delay, gain));
            }
            negative.extend(blocks(&[0.023, 0., 0., 0., 0.]));
            mic.send(Some(negative)).await.unwrap();
        }
        lab.assert_playing("hall", 13).await;
        lab.assert_playing("living", 13).await;
        // Independent voice dominates the simulated acoustic return.
        let mut speech = Vec::new();
        for delay in [670, 350] {
            let mut frame = echo(449, delay, 0.03);
            for (i, sample) in frame.iter_mut().enumerate() {
                *sample += 0.16 * output(1357, i / 4);
            }
            frame[0] = 0.022;
            speech.extend(frame);
        }
        hall.send(Some(speech)).await.unwrap();
        interrupted(near).await;
        lab.assert_playing("living", 13).await;
        assert_quiet(&mut lab.commands).await;
        // The near mic has already stopped its own output. A matching
        // wake from both mics can stop the other one but only publish once.
        living
            .send(Some(blocks(&[0.65, 0.03, 0.03, 0.03, 0.03])))
            .await
            .unwrap();
        interrupted(far).await;
        hall.send(Some(blocks(&[0.8, 0.14, 0.14, 0.14, 0.14])))
            .await
            .unwrap();
        wait_for_input(&lab.service, Some("hall"), 20).await;
        living.send(Some(blocks(&[0.; 12]))).await.unwrap();
        hall.send(Some(blocks(&[0.; 12]))).await.unwrap();
        let command = lab.commands.next().await.unwrap().unwrap();
        assert_eq!(command.kind(), UtteranceKind::Command);
        assert_eq!(command.room_id, "hall");
        assert!(!command.uncontested_wake);
        wait_for_input(&lab.service, Some("living"), 30).await;
        assert_quiet(&mut lab.commands).await;
        lab.close().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn xrun_drops_incomplete_speech_but_keeps_the_speaker_veto_and_echo_tail() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut lab = Lab::new().await;
        let mic = lab.mic("living");
        let receipt = lab.play("living", 244).await;
        mic.send(Some(blocks(&[0.015, 0.015]))).await.unwrap();
        lab.assert_playing("living", 2).await;
        lab.xrun(&mic).await;
        let mut negative = blocks(&[0.016, 0.016]);
        for d in [771, 451, 131] {
            negative.extend(echo(244, d, -0.4));
        }
        negative.extend(blocks(&[0.]));
        mic.send(Some(negative)).await.unwrap();
        lab.assert_playing("living", 8).await;
        mic.send(Some(blocks(&[0.023, 0.024]))).await.unwrap();
        interrupted(receipt).await;
        lab.xrun(&mic).await;
        let mut tail = echo(244, 422, 0.8);
        tail.extend(echo(244, 102, 0.8));
        tail.extend(discontinuity::clean_command());
        mic.send(Some(tail)).await.unwrap();
        let clip = lab.commands.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert_eq!(&clip.pcm_f32le[..4], &0.8_f32.to_le_bytes());
        assert!(clip.audio_start_bound_unix_ms > 0 && clip.follow_up_of.is_empty());
        assert_quiet(&mut lab.commands).await;
        lab.close().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_reopened_mic_does_not_join_bursts_across_disconnect() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut lab = Lab::new().await;
        let mic = lab.mic("living");
        let receipt = lab.play("living", 27).await;
        mic.send(Some(blocks(&[0.015, 0.015]))).await.unwrap();
        lab.assert_playing("living", 2).await;
        mic.send(None).await.unwrap();
        mic.send(Some(blocks(&[0.015, 0.015, 0.]))).await.unwrap();
        lab.assert_playing("living", 5).await;
        // Only a third voiced frame in the new capture can interrupt.
        mic.send(Some(blocks(&[0.015]))).await.unwrap();
        interrupted(receipt).await;
        assert_quiet(&mut lab.commands).await;
        lab.close().await;
    })
    .await
    .unwrap();
}

async fn assert_prefix(before: &[f32], mut after: Vec<f32>, expected: &[f32]) {
    let mut lab = Lab::new().await;
    let mic = lab.mic("living");
    let receipt = lab.play("living", 89).await;
    mic.send(Some(blocks(before))).await.unwrap();
    interrupted(receipt).await;
    after.extend(blocks(&[0.75, 0.025, 0.025, 0.025, 0.025, 0.025]));
    after.extend(blocks(&[0.; 11]));
    mic.send(Some(after)).await.unwrap();
    let command = lab.commands.next().await.unwrap().unwrap();
    assert_eq!(command.kind(), UtteranceKind::Command);
    let pcm: Vec<_> = command
        .pcm_f32le
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let levels: Vec<_> = pcm
        .as_chunks::<FRAME_SAMPLES>()
        .0
        .iter()
        .map(|block| block[0])
        .take(expected.len() + 1)
        .collect();
    assert_eq!(
        levels,
        [expected, &[0.75]].concat(),
        "capture bound = {}",
        command.audio_start_bound_unix_ms
    );
    assert!(pcm.starts_with(&blocks(expected)));
    assert!(command.audio_start_bound_unix_ms > 0);
    let decision = nexa_audiod::dsp::frame_rms(&pcm[expected.len() * FRAME_SAMPLES..]);
    assert!((command.rms - decision).abs() < 1e-5);
    assert_quiet(&mut lab.commands).await;
    lab.close().await;
}

#[tokio::test]
async fn a_late_reflection_does_not_erase_speech_between_stop_and_wake() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut tail = blocks(&[0.023]);
        tail.extend(echo(89, 118, -0.7));
        assert_prefix(&[0.021, 0.022], tail, &[0.021, 0.022, 0.023, 0.]).await;
        let mut pair = echo(89, 438, 0.5);
        pair.extend(echo(89, 118, -0.7));
        assert_prefix(&[0.021, 0.022], pair, &[0.021, 0.022, 0., 0.]).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn three_voiced_frames_of_four_keep_the_first_syllable_but_mask_the_gap() {
    tokio::time::timeout(Duration::from_secs(5), async {
        assert_prefix(
            &[0.015, -0.008, 0.016, 0.017],
            vec![],
            &[0.015, 0., 0.016, 0.017],
        )
        .await;
        assert_prefix(
            &[0.015, 0.016, -0.008, 0.017],
            vec![],
            &[0.015, 0.016, 0., 0.017],
        )
        .await;
        assert_prefix(
            &[0.015, 0., 0., 0.016, 0.017, 0.018],
            vec![],
            &[0.016, 0.017, 0.018],
        )
        .await;
    })
    .await
    .unwrap();
}
