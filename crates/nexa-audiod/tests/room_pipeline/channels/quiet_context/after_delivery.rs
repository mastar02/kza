//! LP177. Independent primaries have an entire fresh lookback after the
//! earlier secondary has been verified and published.
use super::*;
use tracing::instrument::WithSubscriber;
use tracing_subscriber::layer::SubscriberExt;

const GAP: usize = 80;
const BODY: usize = 16;
const END: usize = W0 + 1 + BODY + 8;

async fn sequence(wake: impl WakeEngine + 'static, secondary: bool, cut: bool) -> [usize; 2] {
    with_gap(wake, secondary, cut, GAP).await
}

async fn with_gap(
    wake: impl WakeEngine + 'static,
    secondary: bool,
    cut: bool,
    first_gap: usize,
) -> [usize; 2] {
    let (_, service) = services();
    let mut stream = subscribe(&service, false).await;
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(64);
    let calls = Arc::new(AtomicUsize::new(0));
    let worker = tokio::spawn(
        RoomPipeline::new(&room("escritorio"), FrameSource(rx), Detector, wake, 0.4)
            .with_quiet_context()
            .with_follow_up_window(Duration::ZERO)
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(ExtraVerifier(calls.clone()))),
                shutdown,
            ),
    );

    // The control feeds the very same samples without the additional detector.
    synthetic_candidate(&tx).await;
    let mut sent = 60;
    wait_for_frames(&service, sent).await;
    let mut ids = Vec::new();
    if secondary {
        // Observe the publication before feeding any part of the new history.
        let prior = stream.next().await.unwrap().unwrap();
        assert_eq!(prior.kind(), UtteranceKind::MultiRateWake);
        assert_eq!((prior.capture_epoch, prior.sample_rate), (0, 16_000));
        assert_eq!(prior.wake_score, 0.81);
        assert_eq!(prior.parakeet_shadow_text, "verified");
        assert!(prior.uncontested_wake && prior.follow_up_of.is_empty());
        assert!(!prior.leading_speech_cut && !prior.ambiguous_source);
        assert!(!prior.utterance_id.is_empty());
        ids.push(prior.utterance_id);
    }
    assert_eq!(calls.load(Ordering::Relaxed), usize::from(secondary));

    let mut kept = [0; 2];
    for (n, width) in kept.iter_mut().enumerate() {
        let gap = if n == 0 { first_gap } else { GAP };
        frames(&tx, gap, 0.001).await;
        sent += gap as u64;
        wait_for_frames(&service, sent).await;
        let mut levels = [0.0; END + 4];
        for (i, level) in levels.iter_mut().enumerate() {
            *level = match i {
                W0 => [0.75, 0.875][n],
                0..=3 if cut => (2048 + i) as f32 / 32768.,
                // The W−16 rise precedes the main VAD run at W−15.
                8 => 256. / 32768.,
                _ if (BASE..=W0 + BODY).contains(&i) => (4096 + i) as f32 / 32768.,
                _ => (32 + i) as f32 / 32768.,
            };
            frames(&tx, 1, *level).await;
        }
        sent += levels.len() as u64;
        wait_for_frames(&service, sent).await;
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert_eq!((clip.capture_epoch, clip.sample_rate), (0, 16_000));
        assert_eq!(clip.wake_score, 0.9);
        assert!(clip.uncontested_wake && !clip.ambiguous_source);
        assert_eq!(clip.leading_speech_cut, cut);
        assert!(clip.follow_up_of.is_empty() && clip.parakeet_shadow_text.is_empty());
        assert!(!clip.utterance_id.is_empty() && !ids.contains(&clip.utterance_id));
        ids.push(clip.utterance_id);
        assert!((1..=clip.captured_at_unix_ms).contains(&clip.audio_start_bound_unix_ms));

        // Both widths must preserve every sample through the original endpoint
        // and the decision RMS computed on the same 15-frame prefix.
        let start = END - clip.pcm_f32le.len() / (4 * FRAME_SAMPLES);
        *width = W0 - start;
        assert!(matches!(*width, 15 | 18));
        let expected: Vec<_> = levels[start..END]
            .iter()
            .flat_map(|&level| std::iter::repeat_n(level, FRAME_SAMPLES))
            .collect();
        assert!(
            clip.pcm_f32le
                .iter()
                .copied()
                .eq(expected.iter().copied().flat_map(f32::to_le_bytes))
        );
        assert_eq!(
            clip.rms.to_bits(),
            frame_rms(&expected[(BASE - start) * FRAME_SAMPLES..]).to_bits()
        );
    }
    let wake = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner()
        .microphones[0]
        .wake
        .unwrap();
    let total = 2 + u64::from(secondary);
    assert_eq!(
        (wake.detected, wake.selected, wake.published),
        (total, total, total)
    );
    assert_eq!(
        wake.dropped + wake.yielded + wake.incomplete + wake.recovered + wake.no_speech,
        0
    );
    assert_eq!(calls.load(Ordering::Relaxed), usize::from(secondary));
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(stream.next().now_or_never().is_none());
    kept
}

#[tokio::test]
async fn a_complete_pcm_ring_does_not_imply_full_guard_retirement() {
    // The secondary ends on frame 57 (49 voiced or earlier + 8 quiet).
    // Three fresh frames, the gap and 24 pre-trigger frames precede W.
    for (gap, width) in [(32, 15), (33, 18)] {
        let actual = tokio::time::timeout(
            Duration::from_secs(5),
            with_gap(SecondView::default(), true, false, gap),
        )
        .await
        .unwrap();
        assert_eq!(actual, [width, 18], "gap={gap}");
    }
}

#[tokio::test]
async fn fresh_history_is_sufficient_without_a_prior_publication() {
    let control = tokio::time::timeout(Duration::from_secs(5), sequence(Detector, false, false))
        .await
        .unwrap();
    assert_eq!(control, [18, 18]);
}

#[tokio::test]
async fn a_spent_secondary_never_excuses_an_independent_cut() {
    let cut = tokio::time::timeout(
        Duration::from_secs(5),
        sequence(SecondView::default(), true, true),
    )
    .await
    .unwrap();
    assert_eq!(cut, [15, 15]);
}

#[tokio::test]
async fn both_independent_primaries_keep_their_fresh_history_after_delivery() {
    let actual = tokio::time::timeout(
        Duration::from_secs(5),
        sequence(SecondView::default(), true, false),
    )
    .await
    .unwrap();
    assert_eq!(actual, [18, 18]);
}

// LP179. Stop at the secondary's actual endpoint (frame 57). In particular,
// neither synthetic_candidate's three trailing frames nor W0 precede a near wake.
struct HeldVerifier {
    hold: Option<(Arc<Notify>, std::sync::mpsc::Receiver<()>)>,
    check: ExtraVerifier,
}

impl ShadowStt for HeldVerifier {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        if let Some((entered, release)) = self.hold.take() {
            entered.notify_one();
            release
                .recv_timeout(Duration::from_secs(4))
                .map_err(|_| AudioError::Unavailable)?;
        }
        self.check.transcribe(samples)
    }
}

// Fence the precise disposition while the primary stays open. A verifier
// timeout or a queue drop must not satisfy the same counter assertion.
#[derive(Clone)]
struct Superseded(Arc<Notify>);

impl tracing::field::Visit for Superseded {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "cause" && value == "quiet_proof_invalid" {
            self.0.notify_one();
        }
    }
    fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {}
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Superseded {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().fields().field("wake_dropped").is_some() {
            event.record(&mut self.clone());
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Timing {
    BeforeClaim,
    AfterClaim,
    Spent { gap: usize },
}

async fn counts(service: &AudioService<Ma1260, Simulation>) -> nexa_proto::v1::WakeCounters {
    service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner()
        .microphones[0]
        .wake
        .unwrap()
}

fn checked_receipt(clip: nexa_proto::v1::AudioUtterance) -> String {
    assert_eq!(clip.kind(), UtteranceKind::MultiRateWake);
    assert_eq!(clip.parakeet_shadow_text, "verified");
    assert_eq!(clip.pcm_f32le.len(), (16 + 1 + 14 + 8) * FRAME_SAMPLES * 4);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && !clip.leading_speech_cut);
    clip.utterance_id
}

fn check_primary(clip: &nexa_proto::v1::AudioUtterance, levels: &[f32], added: usize) {
    assert_eq!(clip.wake_score, 0.9);
    assert!((1..=clip.captured_at_unix_ms).contains(&clip.audio_start_bound_unix_ms));
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert_eq!((clip.capture_epoch, clip.sample_rate), (0, 16_000));
    assert!(clip.uncontested_wake && !clip.ambiguous_source && !clip.leading_speech_cut);
    assert!(clip.follow_up_of.is_empty() && clip.parakeet_shadow_text.is_empty());
    let pcm: Vec<_> = levels
        .iter()
        .flat_map(|&x| std::iter::repeat_n(x, FRAME_SAMPLES))
        .collect();
    assert_eq!(clip.pcm_f32le.len(), 4 * pcm.len());
    assert!(
        clip.pcm_f32le
            .iter()
            .copied()
            .eq(pcm.iter().copied().flat_map(f32::to_le_bytes))
    );
    assert_eq!(
        clip.rms.to_bits(),
        frame_rms(&pcm[added * FRAME_SAMPLES..]).to_bits()
    );
}

async fn near(timing: Timing, since_secondary: usize) -> usize {
    let (_, service) = services();
    let mut stream = subscribe(&service, false).await;
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(64);
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Notify::new());
    let (allow, release) = std::sync::mpsc::channel();
    let superseded = Arc::new(Notify::new());
    let reporter = tracing_subscriber::registry().with(Superseded(superseded.clone()));
    let verifier = HeldVerifier {
        // The paused-clock matrix needs only a published receipt. Reserve the
        // blocking handshake for the real-time before/after-claim comparison.
        hold: match timing {
            Timing::Spent { .. } => None,
            Timing::BeforeClaim | Timing::AfterClaim => Some((entered.clone(), release)),
        },
        check: ExtraVerifier(calls.clone()),
    };
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("escritorio"),
            FrameSource(rx),
            Detector,
            SecondView::default(),
            0.4,
        )
        .with_quiet_context()
        .with_follow_up_window(Duration::ZERO)
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(verifier)),
            shutdown,
        )
        .with_subscriber(reporter),
    );
    for (n, x) in [(24, 0.001), (10, 0.04), (1, 0.3), (14, 0.04), (8, 0.001)] {
        frames(&tx, n, x).await;
    }
    let mut ids = Vec::new();
    let mut fresh = 0;
    if let Timing::Spent { gap } = timing {
        ids.push(checked_receipt(stream.next().await.unwrap().unwrap()));
        let mut first = vec![0.0008; gap];
        first.push(0.75);
        first.extend([0.06; 7]);
        first.extend([0.001; 8]);
        for &x in &first {
            frames(&tx, 1, x).await;
        }
        let clip = stream.next().await.unwrap().unwrap();
        // Even with no fresh prefix the previous speech and endpoint silence
        // must be absent. The claim drains the PCM and spends the receipt.
        check_primary(&clip, &first, 0);
        ids.push(clip.utterance_id);
        fresh = first.len();
    } else {
        entered.notified().await;
    }

    // The next primary has a full new ring with a W-16 rise. Count every
    // intervening frame, including the first primary and its endpoint.
    let mut levels = [0.001; END];
    levels[8] = 256. / 32768.;
    levels[BASE..=W0 + BODY].fill(0.125);
    levels[W0] = 0.875;
    frames(&tx, since_secondary - fresh - W0, 0.001).await;
    let fence = if timing == Timing::AfterClaim {
        W0 + 2
    } else {
        W0
    };
    for &x in &levels[..fence] {
        frames(&tx, 1, x).await;
    }
    wait_for_frames(&service, (57 + since_secondary + fence - W0) as u64).await;
    if !matches!(timing, Timing::Spent { .. }) {
        let w = counts(&service).await;
        assert_eq!((w.selected, w.published, w.dropped), (1, 0, 0));
        assert_eq!(w.detected, 1 + u64::from(timing == Timing::AfterClaim));
        allow.send(()).unwrap();
        if timing == Timing::BeforeClaim {
            ids.push(checked_receipt(stream.next().await.unwrap().unwrap()));
        } else {
            // No endpoint or second submission yet. The open claim invalidates
            // the generation of the proof before any receipt can be issued.
            superseded.notified().await;
            let w = counts(&service).await;
            assert_eq!(
                (w.detected, w.selected, w.dropped, w.published),
                (2, 1, 1, 0)
            );
        }
    }
    for &x in &levels[fence..] {
        frames(&tx, 1, x).await;
    }
    let primary = stream.next().await.unwrap().unwrap();
    let width = primary.pcm_f32le.len() / (4 * FRAME_SAMPLES) - (END - W0);
    assert!(matches!(width, 15 | 18));
    check_primary(&primary, &levels[W0 - width..], width - 15);
    ids.push(primary.utterance_id);
    let w = counts(&service).await;
    let total = 2 + u64::from(matches!(timing, Timing::Spent { .. }));
    assert_eq!((w.detected, w.selected), (total, total));
    assert_eq!(w.dropped, u64::from(timing == Timing::AfterClaim));
    assert_eq!(w.published, total - w.dropped);
    assert_eq!(w.yielded + w.recovered + w.incomplete + w.no_speech, 0);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    ids.sort_unstable();
    ids.dedup();
    assert!(ids.iter().all(|id| !id.is_empty()));
    assert_eq!(ids.len() as u64, w.published);
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(stream.next().now_or_never().is_none());
    width
}

#[tokio::test]
async fn lp179_the_open_primary_supersedes_the_verifier_before_it_can_issue_a_receipt() {
    tokio::time::timeout(Duration::from_secs(10), async {
        assert_eq!(near(Timing::BeforeClaim, 59).await, 15);
        assert_eq!(near(Timing::BeforeClaim, 60).await, 18);
        assert_eq!(near(Timing::AfterClaim, 59).await, 18);
    })
    .await
    .unwrap();
}

#[tokio::test(start_paused = true)]
async fn lp179_spending_a_receipt_does_not_clear_the_horizon_for_the_next_primary() {
    tokio::time::timeout(Duration::from_secs(90), async {
        for gap in 0..=12 {
            for (age, width) in [(59, 15), (60, 18)] {
                assert_eq!(
                    near(Timing::Spent { gap }, age).await,
                    width,
                    "gap={gap} age={age}"
                );
            }
        }
    })
    .await
    .unwrap();
}
