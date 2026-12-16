//! The real capture ring, frame processor, private grant and gRPC projections.
//! No access to raw peer history is needed to compare the frame counters.
use super::*;
use nexa_proto::v1::{PrivateChannelFloor, PrivateWakeCoverage};

type Pair = Option<(i16, i16)>;

pub(super) struct Stereo(pub(super) u8, pub(super) mpsc::Receiver<Pair>);

impl CaptureSource for Stereo {
    fn device(&self) -> (&str, u32) {
        ("synthetic stereo", 2)
    }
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
        let live = usize::from(self.0);
        while let Some(input) = self.1.recv().await {
            // The synthetic producer has no buffered driver samples.
            let before = producer.stereo_snapshot(Some(0));
            let (last, peer) = input.unwrap_or((1, 512));
            // Only the last sample can exceed the floor. The first stays
            // zero, so neither synthetic detector sees activity.
            let mut stereo = [[0i16; 2]; N];
            for pair in &mut stereo {
                pair[1 - live] = peer;
            }
            stereo[N - 1][live] = last;
            let mut mono = [0.; N];
            mono[N - 1] = f32::from(last) / 32768.;
            // A partial pair must invalidate the comparison alone.
            let len = if input.is_some() { N } else { N - 1 };
            producer
                .try_push_compared(&mono, stereo[..len].as_flattened(), live, before)
                .unwrap();
        }
        Ok(())
    }
}

pub(super) async fn through(
    service: &AudioService<Ma1260, Simulation>,
    feed: &mpsc::Sender<Pair>,
    end: u64,
) {
    // Keep each batch below the ring capacity. Stop at captured-frame
    // barriers, with ample neutral margins for grant opening and warm-up.
    let mut n = coverage::frames(service).await;
    while n < end {
        let next = (n + 8).min(end);
        for i in n..next {
            let input = match i {
                100..=173 | 175..=248 | 251 | 254..=327 | 329..=402 => {
                    // Mark the end of each early interval with a unique sample.
                    let marker = matches!(i, 124 | 149 | 199 | 224 | 278 | 303 | 353 | 378);
                    Some((1, if marker { i as i16 } else { 512 }))
                }
                // Frames 75..78 of the only qualifying run. A one-frame
                // shift loses a quiet peer and incorrectly gains a strong one.
                249 | 252 => Some((-1, 1)),
                250 => Some((1, 132)),
                328 => None,
                _ => Some((2, 512)),
            };
            feed.send(input).await.unwrap();
        }
        while coverage::frames(service).await < next {
            tokio::task::yield_now().await;
        }
        n = next;
    }
    assert_eq!(coverage::frames(service).await, end);
}

pub(super) async fn verify(service: &AudioService<Ma1260, Simulation>, socket: &UnixStream) {
    let owner = || Some(socket.connect_info());
    let common = PrivateWakeCoverage {
        measured_frames: 750,
        probe_frames: 7,
        probe_alone: 7,
        ..Default::default()
    };
    assert_eq!(
        coverage::view(service, owner(), &["hf4"]).await,
        Some(PrivateWakeCoverage {
            channel_floor: Some(PrivateChannelFloor {
                paired_frames: 749,
                low_frames: 74 + 78 + 74 + 74,
                sustained: 4,
                peer_quiet: 2,
                peer_raised: 2,
                peer_strong: 1,
                peer_voice: None,
                early_voice: None,
                soft: None,
                runs: 1,
            }),
            ..common
        })
    );
    assert_eq!(
        coverage::view(service, owner(), &["pc2"]).await,
        Some(PrivateWakeCoverage {
            starts: Some(Default::default()),
            ..common
        })
    );
    assert_eq!(
        coverage::view(service, owner(), &["pc1"]).await,
        Some(common)
    );
    coverage::verify_headers(service, socket).await;
}
