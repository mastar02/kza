//! HF142-S. Hold the final 25 idle frames and the entire probe fixed.
//! Changing one earlier frame moves the rolling p20 across a quiet utterance.
//! The probabilities are scripted. This tests capture, not intelligibility.
use super::*;
use futures_util::FutureExt;
use nexa_audiod::dsp::{NoiseFloorTracker, frame_rms};

const HISTORY: usize = 125;
const QUIET: usize = 8;
const S16: f32 = 32768.;

struct Votes {
    frames: usize,
    until: usize,
    seen: mpsc::UnboundedSender<f32>,
}

impl VadEngine for Votes {
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        let voice = (HISTORY..self.until).contains(&self.frames);
        self.frames += 1;
        self.seen.send(frame_rms(frame)).unwrap();
        Ok(if voice { 0.9 } else { 0.1 })
    }
}

struct Pulse {
    enabled: bool,
    frames: usize,
}

impl WakeEngine for Pulse {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        self.frames += 1;
        Ok(if self.enabled && self.frames == HISTORY {
            0.9
        } else {
            0.
        })
    }
}

// Return the published length in frames, including any retained prefix.
// Guard VAD counts the *entire* probe, even when none of it is published.
async fn replay(low: usize, body: &[i16], primary: bool) -> Option<usize> {
    let n = body.len();
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: true,
        }))
        .await
        .unwrap()
        .into_inner();
    let mut commands = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(1);
    let (seen, mut levels) = mpsc::unbounded_channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("living"),
            FrameSource(rx),
            Votes {
                frames: 0,
                until: HISTORY + n,
                seen,
            },
            Pulse {
                enabled: primary,
                frames: 0,
            },
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(CountShadow(calls.clone()))),
            shutdown,
        ),
    );

    // The last quiet frame is a fence. Its entry into inference proves the
    // eighth quiet frame has finished synchronous ambient publication.
    let end = HISTORY + n + QUIET;
    let mut pcm = vec![40_i16; end + 1];
    pcm[..HISTORY - low].fill(100);
    pcm[HISTORY..HISTORY + n].copy_from_slice(body);
    let mut floor = NoiseFloorTracker::default();
    for (i, unit) in pcm.iter_mut().enumerate() {
        if i % 2 == 1 {
            *unit = -*unit; // avoid identical consecutive buffers
        }
        let sample = f32::from(*unit) / S16;
        tx.send(Ok(sample)).await.unwrap();
        let rms = levels.recv().await.unwrap();
        assert_eq!(rms, sample.abs());
        if i < HISTORY {
            floor.observe(rms);
        }
    }
    // A separate tracker sees the actual idle levels. The room's threshold
    // is checked independently through publication at adjacent S16 units.
    let expected = match low {
        25 => 88., // sorted ranks 24 and 25 are 40 and 100, interpolated at 24.8
        26 => 40.,
        _ => unreachable!(),
    };
    assert!((floor.floor() * S16 - expected).abs() < 0.001);

    let clip = if primary {
        let u = commands.next().await.unwrap().unwrap();
        assert!(stream.next().await.unwrap().unwrap() == u);
        Some(u)
    } else {
        stream
            .next()
            .now_or_never()
            .map(|item| item.unwrap().unwrap())
    };
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let mic = &snapshot.microphones[0];
    assert_eq!(mic.frames_captured, pcm.len() as u64);
    let w = mic.wake.as_ref().unwrap();
    assert_eq!(w.guard_normal_frames, end as u64);
    assert_eq!(w.guard_normal_voice_frames, n as u64);
    assert_eq!(w.guard_blocked_frames, 0);
    assert_eq!(
        (w.detected, w.published),
        (u64::from(primary), u64::from(primary))
    );
    assert_eq!((w.no_speech, w.incomplete, w.dropped), (0, 0, 0));
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(commands.next().now_or_never().is_none());
    assert!(stream.next().now_or_never().is_none());
    assert_eq!(calls.load(Ordering::Relaxed), usize::from(primary));
    let health = service
        .get_health(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert!(health.detail.contains(&format!(
        "utterances_published={}; utterances_dropped=0; utterances_lagged=0;",
        usize::from(clip.is_some())
    )));
    clip.map(|u| {
        let (frames, rest) = u.pcm_f32le.as_chunks::<{ FRAME_SAMPLES * 4 }>();
        assert!(rest.is_empty());
        assert_eq!(u.sample_rate, 16_000);
        assert_eq!(u.capture_epoch, 0);
        assert!(u.follow_up_of.is_empty());
        let retained = if primary {
            assert_eq!(u.kind(), UtteranceKind::Command);
            assert!(u.uncontested_wake);
            // 15 frames before the pulse, the pulse itself, body and tail.
            &pcm[HISTORY - 16..end]
        } else {
            assert_eq!(u.kind(), UtteranceKind::Ambient);
            // Only the six leading frames may be present without a vote.
            // The eight quiet frames count in the ratio but are trimmed.
            let votes = frames.len().checked_sub(6).unwrap();
            assert!((10..=n).contains(&votes));
            assert_eq!(u.speech_ratio, votes as f32 / (votes + QUIET) as f32);
            assert!(u.parakeet_shadow_text.is_empty());
            &pcm[HISTORY + n - votes - 6..HISTORY + n]
        };
        assert_eq!(frames.len(), retained.len());
        for (frame, &unit) in frames.iter().zip(retained) {
            let sample = (f32::from(unit) / S16).to_le_bytes();
            assert!(
                frame
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|bytes| bytes == &sample)
            );
        }
        frames.len()
    })
}

#[tokio::test]
async fn one_older_idle_frame_changes_ambient_capture_at_ten_votes() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for low in [25, 26] {
            assert_eq!(replay(low, &[150; 9], false).await, None);
        }
        assert_eq!(replay(25, &[150; 10], false).await, None);
        assert_eq!(replay(26, &[150; 10], false).await, Some(6 + 10));

        // The louder suffix opens either room. With the higher floor,
        // six weak frames survive as prefix but none count toward the ratio.
        let probe = [[150; 10], [159; 10]].concat();
        assert_eq!(replay(25, &probe, false).await, Some(6 + 10));
        assert_eq!(replay(26, &probe, false).await, Some(6 + 20));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn adjacent_s16_levels_bracket_both_ambient_thresholds() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for (low, first) in [(25, 159), (26, 72)] {
            assert_eq!(replay(low, &[first - 1; 10], false).await, None);
            assert_eq!(replay(low, &[first; 10], false).await, Some(6 + 10));
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn primary_retains_the_same_quiet_probe_below_the_ambient_threshold() {
    tokio::time::timeout(Duration::from_secs(5), async {
        assert_eq!(replay(25, &[150; 10], true).await, Some(16 + 10 + QUIET));
    })
    .await
    .unwrap();
}
