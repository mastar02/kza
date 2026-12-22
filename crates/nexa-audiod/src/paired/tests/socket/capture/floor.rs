//! The real capture ring, frame processor, private grant and gRPC projections.
//! No access to raw peer history is needed to compare the frame counters.
use super::*;
use nexa_proto::v1::{
    PrivateChannelFloor, PrivateResetCell, PrivateResetMatch, PrivateWakeCoverage,
};
use std::sync::atomic::AtomicUsize;

type Pair = Option<(i16, i16)>;

#[derive(Default)]
pub(super) struct Reads {
    low: AtomicUsize,
    soft: AtomicUsize,
    mixed: AtomicUsize,
    resets: AtomicUsize,
}

impl Reads {
    // The floor intervals keep their original nine markers. The two soft
    // intervals before frame 100 are constant. In the long soft tail every
    // frame has its own level, so a shifted or repeated read is observable.
    pub(super) fn assess(&self, pcm: &[u8], live: u8) -> bool {
        assert_eq!(pcm.len(), 25 * N * 2);
        // Each homogeneous peer vote must be followed by HF20 on the
        // *active* channel. Its only nonzero sample is last in each frame.
        // Identify the call by order, not by accepting either PCM shape.
        let (low, soft) = self.counts();
        let resets = self.resets.load(Ordering::Acquire);
        if resets < low + soft {
            assert_eq!(resets + 1, low + soft);
            for (i, raw) in pcm.as_chunks::<{ 2 * N }>().0.iter().enumerate() {
                let marker = match (resets, i) {
                    (6, 24) => -1_i16, // frame 249 of the sustained interval
                    (2..=10, _) => 1,
                    (0..=1 | 11..=27, _) => 2,
                    _ => panic!("unexpected live reset"),
                };
                let (body, last) = raw.split_at(2 * N - 2);
                assert!(body.iter().all(|&x| x == 0));
                assert_eq!(last, marker.to_le_bytes());
            }
            self.resets.fetch_add(1, Ordering::Release);
            return false;
        }
        let last = i16::from_le_bytes(*pcm.last_chunk().unwrap());
        if last == -513 {
            // Original S16, frames 150..=174, including the quiet markers
            // at 151..=154 and the last soft frame. Exclude witness 175.
            for (i, raw) in pcm.as_chunks::<{ 2 * N }>().0.iter().enumerate() {
                let (value, varying) = match i {
                    1 => (-512_i16, 320),
                    2 => (-160, 640),
                    3 => (0, 0),
                    4 => (-1, 960),
                    24 => (-513, 1280),
                    _ => (512, 0),
                };
                for (j, s) in raw.as_chunks::<2>().0.iter().enumerate() {
                    let expected = if j < varying && j % 2 == 0 {
                        -value
                    } else {
                        value
                    };
                    assert_eq!(*s, expected.to_le_bytes());
                }
            }
            assert_eq!(self.mixed.fetch_add(1, Ordering::Release), 0);
            return live == 0;
        }
        let soft = last >= 512;
        let counter = if soft { &self.soft } else { &self.low };
        let window = counter.load(Ordering::Acquire);
        for (i, raw) in pcm.as_chunks::<{ 2 * N }>().0.iter().enumerate() {
            let level = if soft && window >= 2 {
                513 + (25 * (window - 2) + i) as i16
            } else if !soft && i == 24 {
                [124_i16, 149, 199, 224, 1, 278, 303, 353, 378][window]
            } else {
                512
            };
            assert!(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .all(|pair| *pair == level.to_le_bytes())
            );
        }
        counter.fetch_add(1, Ordering::Release);
        if soft {
            window % 2 == usize::from(live)
        } else if window == 4 {
            live == 0
        } else {
            live == 1
        }
    }

    pub(super) fn counts(&self) -> (usize, usize) {
        (
            self.low.load(Ordering::Acquire),
            self.soft.load(Ordering::Acquire),
        )
    }

    // Only this fixture serializes the blocking pool. The barrier waits for
    // the result to commit before the accelerated producer continues.
    pub(super) async fn barrier(&self, low: usize, soft: usize) {
        until(|| self.counts() == (low, soft)).await;
        tokio::task::spawn_blocking(|| ()).await.unwrap();
        // A panic on a detached worker must fail the test here.
        assert_eq!(self.resets.load(Ordering::Acquire), low + soft);
    }

    pub(super) async fn mixed_barrier(&self) {
        until(|| self.mixed.load(Ordering::Acquire) == 1).await;
        self.barrier(2, 2).await;
    }
}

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
            // The synthetic markers occur only in the mixed interval.
            // Each complete prefix block has zero mean.
            let varying = match peer {
                -512 => 1,
                -160 => 2,
                -1 => 3,
                -513 => 4,
                _ => 0,
            };
            for (i, pair) in stereo[..320 * varying].iter_mut().enumerate() {
                if i % 2 == 0 {
                    pair[1 - live] = -peer;
                }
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
                // No change to the run lengths, HF9 soft classifications
                // or the eight early, one sustained and 17 soft windows.
                151 => Some((0, -512)),
                152 => Some((1, -160)),
                153 => Some((1, 0)),
                154 => Some((1, -1)),
                174 => Some((2, -513)),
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
                403.. => Some((2, 513 + (i - 403) as i16)),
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
                soft_voice: None,
                raw_pairs: None,
                mixed_voice: None,
                voice_pairs: None,
                reset_pairs: None,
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

// A second read is not enough: its result must also reach the closed HF20
// block. The two later soft windows must not leak into this projection.
pub(super) async fn verify_resets(
    service: &AudioService<Ma1260, Simulation>,
    socket: &UnixStream,
    activity: &PrivateWakeCoverage,
) {
    let mut current = coverage::view(service, Some(socket.connect_info()), &["hf20"])
        .await
        .unwrap();
    let resets = current
        .channel_floor
        .as_mut()
        .unwrap()
        .reset_pairs
        .take()
        .unwrap();
    assert_eq!(&current, activity);
    let floor = activity.channel_floor.unwrap();
    for (row, peer) in [
        (resets.early, floor.early_voice),
        (resets.sustained, floor.peer_voice),
        (resets.soft, floor.soft_voice),
    ] {
        let peer = peer.unwrap();
        assert_eq!(
            row,
            Some(PrivateResetMatch {
                quiet: Some(PrivateResetCell {
                    known: peer.assessed,
                    peer_known: peer.speech_like,
                    active: 0,
                    both: 0,
                }),
                brief: Some(Default::default()),
                sustained: Some(Default::default()),
            })
        );
    }
}
