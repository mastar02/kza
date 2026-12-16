//! Exercise the primary wake crop through the ring, arbiter and RPC publisher.
//! All levels are synthetic. Even the first and last samples must survive.

use super::discontinuity::{CountReset, clean_command};
use super::*;
use nexa_audiod::dsp::{NOISE_FLOOR_DEFAULT, frame_rms};
use nexa_proto::v1::AudioUtterance;

const BODY: [f32; 15] = [0.04; 15];
const QUIET: f32 = 0.0017;
const BYTES: usize = FRAME_SAMPLES * 4;

fn pcm(levels: &[f32]) -> Vec<f32> {
    levels
        .iter()
        .flat_map(|&level| std::iter::repeat_n(level, FRAME_SAMPLES))
        .collect()
}

struct Blocks {
    reads: mpsc::Receiver<Option<Vec<f32>>>,
    opened: watch::Sender<u64>,
}

impl CaptureSource for Blocks {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        // The clock predates run(). Write the entire prefix in one push, so
        // every sample in it shares that conservative bound. Separate the
        // next read's earliest possible timestamp by several clock ticks.
        self.opened.send_replace(test_clock_ms());
        tokio::time::sleep(Duration::from_millis(10)).await;
        while let Some(read) = self.reads.recv().await {
            let samples = read.unwrap_or_else(|| {
                producer.mark_discontinuity();
                vec![0.; FRAME_SAMPLES]
            });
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

async fn capture(prefix: &[f32], body: [f32; 15], retained: usize, gap: bool) -> AudioUtterance {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (tx, reads) = mpsc::channel(3);
        let (opened, clock) = watch::channel(0);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let resets = Arc::new(AtomicUsize::new(0));
        let worker = tokio::spawn(
            RoomPipeline::new(
                &room("living"),
                Blocks { reads, opened },
                Detector,
                CountReset(resets.clone()),
                0.4,
            )
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(Shadow)),
                shutdown,
            ),
        );

        tx.send(Some(pcm(prefix))).await.unwrap();
        wait_for_frames(&service, prefix.len() as u64).await;
        if gap {
            let prior = resets.load(Ordering::Relaxed);
            tx.send(None).await.unwrap();
            while resets.load(Ordering::Relaxed) == prior {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        }
        tx.send(Some(pcm(&body))).await.unwrap();
        tx.send(Some(clean_command())).await.unwrap();
        let clip = stream.next().await.unwrap().unwrap();
        stop.send_replace(true);
        worker.await.unwrap().unwrap();

        // Four post-wake frames and nine quiet frames reach the 1 s
        // endpoint. The tenth quiet frame must remain outside the clip.
        let extra = retained - body.len();
        let mut expected = prefix[prefix.len() - extra..].to_vec();
        expected.extend(body);
        expected.push(0.8);
        expected.extend([0.2; 4]);
        expected.extend([0.; 9]);
        assert_eq!(
            clip.pcm_f32le.len(),
            expected.len() * BYTES,
            "prefix={prefix:?}"
        );
        for (i, (&level, frame)) in expected
            .iter()
            .zip(clip.pcm_f32le.as_chunks::<BYTES>().0)
            .enumerate()
        {
            assert!(
                frame
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|s| *s == level.to_le_bytes()),
                "frame {i}, prefix={prefix:?}"
            );
        }
        assert_eq!(clip.rms, frame_rms(&pcm(&expected[extra..])));
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert_eq!(clip.wake_score, 0.9);
        assert_eq!(clip.room_id, "living");
        assert_eq!(clip.parakeet_shadow_text, "living");
        assert!(clip.uncontested_wake && !clip.ambiguous_source);
        assert!(clip.follow_up_of.is_empty() && !clip.continues_segment);

        let opened_at = *clock.borrow();
        assert!(opened_at > 0 && clip.captured_at_unix_ms > opened_at);
        assert!((1..=clip.captured_at_unix_ms).contains(&clip.audio_start_bound_unix_ms));
        assert_eq!(clip.audio_start_bound_unix_ms <= opened_at, extra != 0);
        clip
    })
    .await
    .unwrap()
}

fn onset(edge: f32) -> [f32; 9] {
    let mut prefix = [QUIET; 9];
    prefix[8] = edge;
    prefix
}

#[tokio::test]
async fn adds_only_one_frame_before_vad_and_keeps_the_original_decision() {
    let base = capture(&onset(0.004), BODY, 15, false).await;
    let extended = capture(&onset(0.005), BODY, 16, false).await;
    assert!(&extended.pcm_f32le[BYTES..] == base.pcm_f32le.as_slice());
    assert_eq!(extended.rms, base.rms);
    assert_eq!(extended.capture_epoch, base.capture_epoch);
    assert!(!base.leading_speech_cut && !extended.leading_speech_cut);
}

#[tokio::test]
async fn requires_a_full_history_four_voiced_frames_and_strict_energy_bounds() {
    let edge = onset(0.005);
    capture(&edge[1..], BODY, 15, false).await;
    let mut broken = BODY;
    broken[3] = QUIET;
    capture(&edge, broken, 15, false).await;
    capture(&onset(0.02), BODY, 15, false).await;

    let ceiling = 1.8 * NOISE_FLOOR_DEFAULT;
    for (level, retained) in [
        (0., 15),
        (ceiling, 15),
        (0.02, 15),
        (ceiling.next_down(), 16),
    ] {
        let mut prefix = edge;
        prefix[4] = level;
        capture(&prefix, BODY, retained, false).await;
    }
    capture(
        &onset((2. * NOISE_FLOOR_DEFAULT).next_up()),
        BODY,
        16,
        false,
    )
    .await;
    // With enough idle history the measured floor drops to 0.001.
    for (level, retained) in [(0.003, 15), (0.003_f32.next_up(), 16)] {
        let mut prefix = [0.001; 14];
        prefix[13] = level;
        capture(&prefix, BODY, retained, false).await;
    }
}

#[tokio::test]
async fn preserves_an_older_clause_veto_and_the_longer_existing_onset() {
    let mut quoted = vec![0.11; 4];
    quoted.extend(onset(0.005));
    let clip = capture(&quoted, BODY, 15, false).await;
    assert!(clip.leading_speech_cut);

    // Two earlier voiced frames already earn four more quiet frames.
    let mut longer = [QUIET; 9];
    longer[7..].fill(0.03);
    capture(&longer, BODY, 21, false).await;
}

#[tokio::test]
async fn cannot_splice_the_rising_frame_across_a_capture_loss() {
    let clip = capture(&onset(0.005), BODY, 15, true).await;
    assert!(!clip.leading_speech_cut);
}
