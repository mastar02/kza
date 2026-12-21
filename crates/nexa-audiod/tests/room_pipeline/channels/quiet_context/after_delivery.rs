//! LP177. Independent primaries have an entire fresh lookback after the
//! earlier secondary has been verified and published.
use super::*;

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
