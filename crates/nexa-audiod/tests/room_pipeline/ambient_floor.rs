//! HF142-S / HF144-S. Exercise the ambient floor with scripted VAD and wake
//! scores. A separate tracker estimates p20 from the levels received by VAD.
//! Only the published clips and counters are observations of the room loop.
use std::ops::Range;

use super::*;
use Mode::{CommandsOnly, Primary, Review};
use futures_util::FutureExt;
use nexa_audiod::dsp::{NoiseFloorTracker, frame_rms};

const HISTORY: usize = 125;
const QUIET: usize = 8;
const S16: f32 = 32768.;

struct Votes {
    frames: usize,
    voiced: Range<usize>,
    seen: mpsc::UnboundedSender<f32>,
}

impl VadEngine for Votes {
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        let voice = self.voiced.contains(&self.frames);
        self.frames += 1;
        self.seen.send(frame_rms(frame)).unwrap();
        Ok(if voice { 0.9 } else { 0.1 })
    }
}

struct Pulse {
    at: Option<usize>,
    frames: usize,
}

impl WakeEngine for Pulse {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        self.frames += 1;
        Ok(if self.at == Some(self.frames) {
            0.9
        } else {
            0.
        })
    }
}

enum Mode {
    Review,
    Primary,
    CommandsOnly,
}

fn idle(low: usize) -> [i16; HISTORY] {
    let mut levels = [100; HISTORY];
    levels[HISTORY - low..].fill(40);
    levels
}

// Return the published length in frames, including any retained prefix.
// Guard VAD counts the *entire* probe, even when none of it is published.
async fn replay(history: &[i16], body: &[i16], mode: Mode) -> Option<usize> {
    let start = history.len();
    let primary = matches!(mode, Primary);
    let n = body.len();
    let (_, service) = services();
    let mut review = if matches!(mode, CommandsOnly) {
        None
    } else {
        Some(
            service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                    include_ambient: true,
                }))
                .await
                .unwrap()
                .into_inner(),
        )
    };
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
                voiced: start..start + n,
                seen,
            },
            Pulse {
                at: primary.then_some(start),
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
    let end = start + n + QUIET;
    let mut pcm = [history, body, &[40; QUIET + 1]].concat();
    let mut floor = NoiseFloorTracker::default();
    for (i, unit) in pcm.iter_mut().enumerate() {
        if i % 2 == 1 {
            *unit = -*unit; // avoid identical consecutive buffers
        }
        let sample = f32::from(*unit) / S16;
        tx.send(Ok(sample)).await.unwrap();
        let rms = levels.recv().await.unwrap();
        assert_eq!(rms, sample.abs());
        if i < start {
            floor.observe(rms);
        }
    }
    // A separate tracker sees the actual idle levels. The room's threshold
    // is checked independently through publication at adjacent S16 units.
    let window = &history[start - HISTORY..];
    let expected = match window.iter().filter(|&&level| level == 40).count() {
        25 => 88., // sorted ranks 24 and 25 are 40 and 100, interpolated at 24.8
        26 => 40.,
        _ => unreachable!(),
    };
    assert!((floor.floor() * S16 - expected).abs() < 0.001);

    let clip = if primary {
        let u = commands.next().await.unwrap().unwrap();
        assert!(review.as_mut().unwrap().next().await.unwrap().unwrap() == u);
        Some(u)
    } else {
        // With no opt-in stream inspect the sole subscriber directly.
        review
            .as_mut()
            .unwrap_or(&mut commands)
            .next()
            .now_or_never()
            .map(|item| item.unwrap().unwrap())
    };
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(snapshot.microphones.len(), 1);
    let mic = &snapshot.microphones[0];
    assert_eq!(mic.room_id, "living");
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
    if let Some(mut stream) = review {
        assert!(stream.next().now_or_never().is_none());
    }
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
        assert_eq!(u.room_id, "living");
        assert_eq!(u.sample_rate, 16_000);
        assert!((1..=u.captured_at_unix_ms).contains(&u.audio_start_bound_unix_ms));
        assert!(!u.ambiguous_source && !u.continues_segment && !u.has_doa);
        assert_eq!(u.capture_epoch, 0);
        assert!(u.follow_up_of.is_empty());
        let retained = if primary {
            assert_eq!(u.kind(), UtteranceKind::Command);
            assert!(u.uncontested_wake);
            assert_eq!(u.wake_score, 0.9);
            // 15 frames before the pulse, the pulse itself, body and tail.
            &pcm[start - 16..end]
        } else {
            assert_eq!(u.kind(), UtteranceKind::Ambient);
            assert!(!u.uncontested_wake);
            assert_eq!(u.wake_score, 0.);
            // Only the six leading frames may be present without a vote.
            // The eight quiet frames count in the ratio but are trimmed.
            let votes = frames.len().checked_sub(6).unwrap();
            assert!((10..=n).contains(&votes));
            assert_eq!(u.speech_ratio, votes as f32 / (votes + QUIET) as f32);
            assert!(u.parakeet_shadow_text.is_empty());
            assert_eq!(u.parakeet_latency_ms, 0);
            &pcm[start + n - votes - 6..start + n]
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
            assert_eq!(replay(&idle(low), &[150; 9], Review).await, None);
        }
        assert_eq!(replay(&idle(25), &[150; 10], Review).await, None);
        assert_eq!(replay(&idle(26), &[150; 10], Review).await, Some(6 + 10));

        // The low floor permits opening on the weak frames. At the high
        // floor the loud suffix opens a segment and needs all ten votes.
        // Six weak frames survive as prefix only on successful publication.
        let short = [&[150; 10][..], &[159; 9]].concat();
        assert_eq!(replay(&idle(25), &short, Review).await, None);
        assert_eq!(replay(&idle(26), &short, Review).await, Some(6 + 19));

        let probe = [[150; 10], [159; 10]].concat();
        assert_eq!(replay(&idle(25), &probe, Review).await, Some(6 + 10));
        assert_eq!(replay(&idle(26), &probe, Review).await, Some(6 + 20));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn adjacent_s16_levels_bracket_both_ambient_thresholds() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for (low, first) in [(25, 159), (26, 72)] {
            assert_eq!(replay(&idle(low), &[first - 1; 10], Review).await, None);
            assert_eq!(replay(&idle(low), &[first; 10], Review).await, Some(6 + 10));
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn primary_retains_the_same_quiet_probe_below_the_ambient_threshold() {
    tokio::time::timeout(Duration::from_secs(5), async {
        assert_eq!(
            replay(&idle(25), &[150; 10], Primary).await,
            Some(16 + 10 + QUIET)
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn frame_126_evicts_the_oldest_idle_observation() {
    tokio::time::timeout(Duration::from_secs(10), async {
        // Same multiset, swapped first two levels. Both prefixes have 26
        // low observations. Frame 126 is high in both histories.
        let mut low_first = [100; HISTORY + 1];
        low_first[0] = 40;
        low_first[100..HISTORY].fill(40);
        let mut high_first = low_first;
        high_first.swap(0, 1);
        for history in [&low_first, &high_first] {
            assert_eq!(
                replay(&history[..HISTORY], &[150; 10], Review).await,
                Some(6 + 10)
            );
        }
        // Evicting 40 leaves 25 lows (p20 = 88). Evicting 100 leaves
        // 26 lows (p20 = 40). Keeping both would erase this distinction.
        assert_eq!(replay(&low_first, &[150; 10], Review).await, None);
        assert_eq!(replay(&high_first, &[150; 10], Review).await, Some(6 + 10));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn eligible_ambient_probe_stays_out_of_a_commands_only_subscription() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let history = idle(26);
        assert_eq!(replay(&history, &[150; 10], Review).await, Some(6 + 10));
        assert_eq!(replay(&history, &[150; 10], CommandsOnly).await, None);
    })
    .await
    .unwrap();
}

#[path = "ambient_floor/short.rs"]
mod short;
