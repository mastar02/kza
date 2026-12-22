//! Exposure at the quiet-tail boundary. The additional verifier is synthetic.
//! There is no Brain, recognition of a request or authorization in this test.
use super::*;

const MARKS: [f32; 3] = [0.005, 0.006, 0.007];

struct BoundaryVad([f32; 3]);

impl VadEngine for BoundaryVad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if let Some(index) = MARKS.iter().position(|&level| level == samples[0]) {
            return Ok(self.0[index]);
        }
        Detector.speech_probability(samples)
    }
}

// ExtraVerifier expects the bank marker at offset 16. Here an earlier
// pre-roll vote can advance the secondary decision and change that offset.
struct Witness {
    expected: Arc<[f32]>,
    calls: Arc<AtomicUsize>,
}

impl ShadowStt for Witness {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        let pad = 4 * FRAME_SAMPLES;
        assert_eq!(self.calls.fetch_add(1, Ordering::Relaxed), 0);
        assert_eq!(samples.len(), self.expected.len() + 2 * pad);
        assert!(samples[..pad].iter().all(|&s| s == 0.));
        assert!(samples[pad..samples.len() - pad] == *self.expected);
        assert!(samples[samples.len() - pad..].iter().all(|&s| s == 0.));
        Ok("verified".into())
    }
}

async fn run(
    votes: [f32; 3],
    notice: bool,
    state: CommandTailState,
    secondary_start: Option<usize>,
    follow_start: usize,
) {
    // Identical PCM in every arm. Only the detector votes at ticks
    // 22, 23 and 24 vary. Tick 25 starts the same voiced phrase,
    // with the same bank-only crossing at tick 35.
    let sample = |tick| match tick {
        17 => 0.0008, // distinct quiet frames in the longer secondary prefix
        18 => 0.0009,
        22 => MARKS[0],
        23 => MARKS[1],
        24 => MARKS[2],
        25.. => voice(tick - 25),
        _ => QUIET,
    };
    let secondary = secondary_start.filter(|_| notice);
    let (start, end) = match secondary {
        Some(start) => (start, 57), // retains eight trailing quiet frames
        None => (follow_start, 49), // follow-up trims trailing quiet
    };
    let expected: Arc<[f32]> = (start..=end)
        .flat_map(|i| std::iter::repeat_n(sample(i), FRAME_SAMPLES))
        .collect();
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(64);
    let calls = Arc::new(AtomicUsize::new(0));
    let shadow = Arc::new(SharedShadow::new(Witness {
        expected: expected.clone(),
        calls: calls.clone(),
    }));
    let desk = Arc::default();
    let wake = Wake {
        crossing: Crossing::Bank,
        bank: Some(0.),
        desk: Arc::clone(&desk),
    };
    let pipeline = RoomPipeline::new(&room(DESK), FrameSource(rx), BoundaryVad(votes), wake, 0.4)
        .with_arbiter(WakeArbiter::default())
        .with_quiet_context()
        .with_follow_up_window(WINDOW);
    let worker = tokio::spawn(pipeline.run(service.clone(), shadow, shutdown));
    frames(&tx, 1, 0.8).await;
    frames(&tx, 4, 0.2).await;
    frames(&tx, 9, QUIET).await;
    let first = stream.next().await.unwrap().unwrap();
    assert_eq!(first.kind(), Command);
    assert_eq!(first.room_id, DESK);
    assert!(!first.utterance_id.is_empty());
    assert!(first.uncontested_wake && !first.ambiguous_source && !first.leading_speech_cut);
    assert!(first.follow_up_of.is_empty() && first.parakeet_shadow_text.is_empty());
    assert_eq!(first.pcm_f32le.len(), 14 * FRAME_SAMPLES * 4);
    if notice {
        reject(&service, &first, Receipt::Exact).await;
    }
    // Real pacing also clears the arbiter's recent-primary veto, which
    // would otherwise mask the effect of sending or omitting the notice.
    let start_time = Instant::now();
    for tick in 1..=64 {
        let due = Duration::from_millis(80 * tick as u64);
        tokio::time::sleep_until((start_time + due).into()).await;
        frames(&tx, 1, sample(tick)).await;
        if tick == 23 && state != CommandTailState::Continued {
            // Capture alone is not an inference barrier. The observation
            // must still be live before we provide the decisive last tick.
            wait_for_input(&service, Some(DESK), 14 + 23).await;
            assert!(tail(&service, &first).now_or_never().is_none());
        }
        if tick == 24 {
            // The RPC waits for the terminal decision or invalidation.
            assert_eq!(tail(&service, &first).await, state, "{votes:?} {notice}");
        }
    }
    let second = stream.next().await.unwrap().unwrap();
    let bank = secondary.is_some();
    assert_eq!(
        second.kind(),
        if bank { MultiRateWake } else { FollowUp },
        "{votes:?} {notice}"
    );
    assert_eq!(second.capture_epoch, first.capture_epoch);
    assert_eq!(second.room_id, DESK);
    assert!(!second.utterance_id.is_empty());
    assert_ne!(second.utterance_id, first.utterance_id);
    assert!(!second.leading_speech_cut && !second.ambiguous_source);
    assert_eq!(second.uncontested_wake, bank);
    assert_eq!(
        second.follow_up_of,
        if bank { "" } else { &first.utterance_id }
    );
    assert_eq!(second.wake_score, if bank { 0.81 } else { 0. });
    assert_eq!(
        second.parakeet_shadow_text,
        if bank { "verified" } else { "" }
    );
    assert_eq!(
        second.pcm_f32le.len(),
        expected.len() * 4,
        "{votes:?} {notice}"
    );
    assert!(
        second
            .pcm_f32le
            .iter()
            .copied()
            .eq(expected.iter().copied().flat_map(f32::to_le_bytes))
    );
    wait_for_frames(&service, 14 + 64).await;
    assert_quiet(&mut stream).await;
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    let seen = desk.lock().unwrap();
    assert_eq!(seen.len(), 14 + 64);
    assert!(seen[14..].iter().map(|&(_, s)| s).eq((1..=64).map(sample)));
    assert_eq!(calls.load(Ordering::Relaxed), usize::from(bank));
    assert!(stream.next().now_or_never().is_none());
}

// A single sub-0.5 vote can count for the secondary pre-roll without
// opening a follow-up. At exactly 0.5 the segment is already in use.
#[tokio::test]
async fn a_quiet_tail_and_an_idle_follow_up_are_separate_release_conditions() {
    use CommandTailState::{Continued, Quiet, Unspecified};
    tokio::time::timeout(Duration::from_secs(10), async {
        let mut runs = tokio::task::JoinSet::new();
        for (votes, state, secondary, follow) in [
            ([0., 0., 0.], Quiet, Some(19), 21),
            ([0., 0.3499, 0.], Quiet, Some(19), 21),
            ([0., 0.35, 0.], Quiet, Some(17), 21),
            ([0., 0.49, 0.], Quiet, Some(17), 21),
            ([0.35, 0., 0.], Quiet, Some(16), 21),
            ([0.35, 0.35, 0.], Continued, None, 21),
            ([0., 0., 0.35], Unspecified, None, 21),
            ([0., 0.50, 0.], Quiet, None, 19),
        ] {
            for notice in [false, true] {
                runs.spawn(run(votes, notice, state, secondary, follow));
            }
        }
        while let Some(result) = runs.join_next().await {
            result.unwrap();
        }
    })
    .await
    .unwrap();
}
