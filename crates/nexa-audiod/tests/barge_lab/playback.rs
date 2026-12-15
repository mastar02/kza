//! Generated RPC stack directly connected in-process. No listener or output device.

use super::*;
use nexa_audiod::traits::{PlaybackOutput, PlaybackSession, PlaybackSpec};
use nexa_proto::v1::audio_service_client::AudioServiceClient;
use nexa_proto::v1::audio_service_server::AudioServiceServer;
use nexa_proto::v1::{PlayAudioChunk, PlayAudioReceipt, ZoneState};
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone)]
pub(super) struct Speaker(mpsc::UnboundedSender<Vec<f32>>);

impl PlaybackOutput for Speaker {
    type Session = Self;
    async fn open(&self, _: &PlaybackSpec) -> Result<Self, AudioError> {
        Ok(self.clone())
    }
}

impl PlaybackSession for Speaker {
    async fn write(&mut self, samples: &[f32]) -> Result<(), AudioError> {
        assert_eq!(samples.len(), 960);
        self.0
            .send(samples.to_vec())
            .map_err(|_| AudioError::Unavailable)
    }
    async fn finish(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

type Service = AudioService<Ma1260, Speaker>;
type Response = tokio::task::JoinHandle<(Instant, PlayAudioReceipt)>;

pub(super) struct Playback {
    pub service: Arc<Service>,
    stream: mpsc::Sender<PlayAudioChunk>,
    writes: mpsc::UnboundedReceiver<Vec<f32>>,
    pub previous: Option<Vec<f32>>,
    task: Option<Response>,
    pub emitted_until: usize,
    pub interrupted: Option<(usize, Instant)>,
}

impl Playback {
    pub fn new(mix: &signal::Mix<'_>) -> Self {
        let mut control = CaptureControl::restore(CaptureState::default(), true).unwrap();
        control.acknowledge_resumed(0).unwrap();
        let (speaker, writes) = mpsc::unbounded_channel();
        let service = Arc::new(
            AudioService::new(
                Arc::new(Mutex::new(control)),
                Ma1260::new(Ma1260Connection::Simulation),
                Speaker(speaker),
                [ZoneState {
                    zone_id: "zone_escritorio".into(),
                    room_id: "escritorio".into(),
                    ma1260_zone: 1,
                    ..Default::default()
                }],
            )
            .unwrap(),
        );
        let (stream, rx) = mpsc::channel(1);
        // A silent RPC would still reserve the zone and engage the playback
        // veto. Never open one for the microphone-only reference.
        let task = mix.uses_playback().then(|| {
            let mut client = AudioServiceClient::new(AudioServiceServer::from_arc(service.clone()));
            tokio::spawn(async move {
                let receipt = client
                    .play_audio_stream(ReceiverStream::new(rx))
                    .await
                    .unwrap()
                    .into_inner();
                (Instant::now(), receipt)
            })
        });
        Self {
            service,
            stream,
            writes,
            previous: None,
            task,
            emitted_until: mix.first,
            interrupted: None,
        }
    }

    // Called while the current inference is parked. The snapshot at n is
    // already fixed. No further audio may be written after a stop at n-1.
    pub async fn advance(&mut self, mix: &signal::Mix<'_>, n: usize) {
        self.previous = None;
        if n < mix.first || self.task.is_none() {
            return;
        }
        let playing = self
            .service
            .get_zones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .zones[0]
            .speaking;
        if n > mix.first && !playing {
            let (when, receipt) = self.task.take().unwrap().await.unwrap();
            assert!(receipt.interrupted_by_barge_in && !receipt.completed);
            self.interrupted = Some((n * FRAME_SAMPLES, when));
            return;
        }
        assert_eq!(self.emitted_until, n);
        let is_final = n == mix.end;
        self.stream
            .send(PlayAudioChunk {
                playback_id: "synthetic".into(),
                zone_id: "zone_escritorio".into(),
                barge_in_token: "synthetic".into(),
                sample_rate: 24_000,
                priority: 1,
                is_final,
                pcm_f32le: if is_final { Vec::new() } else { mix.packet(n) },
            })
            .await
            .unwrap();
        if is_final {
            let (_, receipt) = self.task.take().unwrap().await.unwrap();
            assert!(receipt.completed && !receipt.interrupted_by_barge_in);
        } else {
            // Two acknowledged writes prove the complete next reference is live.
            let mut packet = self.writes.recv().await.unwrap();
            packet.extend(self.writes.recv().await.unwrap());
            self.previous = Some(packet);
            self.emitted_until = n + 1;
        }
    }

    pub fn finished(&self) -> bool {
        self.task.is_none()
    }
}
