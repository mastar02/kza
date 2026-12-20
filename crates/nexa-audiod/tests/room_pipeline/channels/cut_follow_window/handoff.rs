//! HF76. The LP3 debt is already tied to an open primary before the handoff.
//! Only the polling order of the same two overlapping listeners changes.

use super::*;
use tokio::sync::oneshot;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Handoff {
    Stable,
    Between,
    During,
    Renew,
    RenewDuring,
    NoReview,
    BriefBetween,
    BriefDuring,
}

struct Source(mpsc::UnboundedSender<CaptureProducer>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        writer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        self.0.send(writer).unwrap();
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Paused {
    scores: Scores,
    gate: Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>,
}

impl WakeEngine for Paused {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        // First post-trigger frame (#58). Only block the inference worker.
        if samples[0] == 1536. / 32768.
            && let Some((entered, resume)) = self.gate.take()
        {
            entered.send(()).unwrap();
            resume.blocking_recv().unwrap();
        }
        self.scores.wake_score(samples)
    }

    fn additional_score(&self) -> Option<f32> {
        self.scores.additional_score()
    }
}

type Outcome = (bool, UtteranceKind, usize);
const INDEPENDENT: Outcome = (true, MultiRateWake, 1);
const LINKED: Outcome = (false, FollowUp, 0);

async fn trial(handoff: Handoff, lost: bool) -> Outcome {
    // Same HF31 LateCut/LateIntact, gap=8. Only #52 is lost to NoSpeech.
    let mut input = [QUIET; 116];
    input[20] = PULSE;
    if lost {
        input[52] = 1024;
    }
    input[53..57].fill(2048);
    input[57] = FIRST;
    input[58..64].fill(1536);
    input[80..90].fill(2048);
    input[90] = SECOND;
    input[91..99].fill(2560);

    let (_, service) = services();
    let mut commands = subscribe(&service, false).await;
    let paired = !matches!(
        handoff,
        Handoff::NoReview | Handoff::BriefBetween | Handoff::BriefDuring
    );
    let mut review = subscribe(&service, paired).await;
    let (writers, mut sessions) = mpsc::unbounded_channel();
    let (entered, mut paused) = oneshot::channel();
    let (resume, release) = oneshot::channel();
    let mut resume = Some(resume);
    let wake = Paused {
        scores: Scores(Hit::Secondary, 0.),
        gate: Some((entered, release)),
    };
    let (stop, shutdown) = watch::channel(false);
    let calls = Arc::new(AtomicUsize::new(0));
    let worker = tokio::spawn(
        RoomPipeline::new(&room("escritorio"), Source(writers), Detector, wake, 0.4).run(
            service.clone(),
            Arc::new(SharedShadow::new(Verifier(calls.clone()))),
            shutdown,
        ),
    );
    let mut writer = sessions.recv().await.unwrap();
    let generation = writer.comparison_generation();
    assert_eq!(generation.is_some(), paired);
    let renewed_at = match handoff {
        Handoff::Renew => Some(58),
        Handoff::RenewDuring => Some(59),
        _ => None,
    };
    let mut tick = tokio::time::interval(Duration::from_millis(80));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    for (i, level) in input.iter().copied().enumerate() {
        tick.tick().await;
        if i == 58 {
            // Single-thread executor. No await between Detected and opened.
            // No later audio is queued. With voice on #52, this is Cut, not Missing.
            loop {
                let status = service
                    .get_microphones(Request::new(Empty {}))
                    .await
                    .unwrap()
                    .into_inner();
                let mic = &status.microphones[0];
                let counters = mic.wake.as_ref().unwrap();
                if counters.detected == 2 {
                    assert_eq!(
                        (mic.frames_captured, counters.no_speech, counters.selected),
                        (58, 1, 0)
                    );
                    break;
                }
                tokio::task::yield_now().await;
            }
            match handoff {
                Handoff::Between => {
                    let next = subscribe(&service, true).await;
                    drop(review);
                    review = next;
                }
                Handoff::Renew => {
                    drop(review);
                    review = subscribe(&service, true).await;
                }
                Handoff::BriefBetween => drop(subscribe(&service, true).await),
                _ => (),
            }
        }
        if renewed_at == Some(i) {
            while writer
                .comparison_generation()
                .is_none_or(|g| Some(g) == generation)
            {
                tokio::task::yield_now().await;
            }
        }
        let before = writer.comparison_generation();
        assert_eq!(before.is_some(), paired);
        assert_eq!(before != generation, renewed_at.is_some_and(|at| i >= at));
        writer
            .try_push_stereo(
                &[f32::from(level) / 32768.; FRAME_SAMPLES],
                &[level, 64].repeat(FRAME_SAMPLES),
                0,
                before,
            )
            .unwrap();
        if i == 58 {
            (&mut paused).await.unwrap();
            match handoff {
                Handoff::During => {
                    let next = subscribe(&service, true).await;
                    drop(review);
                    review = next;
                }
                Handoff::RenewDuring => {
                    drop(review);
                    review = subscribe(&service, true).await;
                }
                Handoff::BriefDuring => drop(subscribe(&service, true).await),
                _ => (),
            }
            resume.take().unwrap().send(()).unwrap();
        }
    }
    wait_for_frames(&service, input.len() as u64).await;
    let mut first = review.next().await.unwrap().unwrap();
    assert_eq!(first.kind(), Command);
    assert!(first.uncontested_wake && !first.ambiguous_source && first.follow_up_of.is_empty());
    assert_eq!(first.wake_score, 0.55);
    check_pcm(
        &mut first,
        (paired && renewed_at.is_none()).then_some(0),
        &input[53..72],
    );
    assert!(commands.next().await.unwrap().unwrap() == first);

    let mut next = review.next().await.unwrap().unwrap();
    assert!(!next.leading_speech_cut && !next.ambiguous_source);
    assert_ne!(first.utterance_id, next.utterance_id);
    let range = match next.kind() {
        MultiRateWake => {
            assert!(next.follow_up_of.is_empty() && next.uncontested_wake);
            assert_eq!(next.wake_score, 0.95);
            74..114
        }
        FollowUp => {
            assert!(next.follow_up_of == first.utterance_id && !next.uncontested_wake);
            assert_eq!(next.wake_score, 0.);
            76..99
        }
        _ => panic!("unexpected next kind"),
    };
    check_pcm(&mut next, paired.then_some(0), &input[range]);
    assert!(commands.next().await.unwrap().unwrap() == next);
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(commands.next().now_or_never().is_none());
    assert!(review.next().now_or_never().is_none());
    let result = (
        first.leading_speech_cut,
        next.kind(),
        calls.load(Ordering::Relaxed),
    );
    println!(
        "HF76 {handoff:?} lost={lost} changed={} (cut,next,verified)={result:?}",
        renewed_at.is_some()
    );
    result
}

#[tokio::test]
async fn hf76_controls_keep_an_intact_prefix_and_retire_a_real_grant() {
    tokio::time::timeout(Duration::from_secs(16), async {
        let (steady, intact, renewed) = tokio::join!(
            trial(Handoff::Stable, true),
            trial(Handoff::During, false),
            trial(Handoff::Renew, true),
        );
        assert_eq!(steady, INDEPENDENT);
        assert_eq!(intact, LINKED);
        // LP3 discards the evidence on an actual generation change.
        assert_eq!(renewed, LINKED);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn hf76_same_grant_handoff_cannot_erase_an_already_detected_cut() {
    tokio::time::timeout(Duration::from_secs(16), async {
        let (between, during) =
            tokio::join!(trial(Handoff::Between, true), trial(Handoff::During, true),);
        assert_eq!(between, INDEPENDENT);
        assert_eq!(during, between);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn hf76_a_real_or_unverifiable_change_still_clears_onset_evidence() {
    tokio::time::timeout(Duration::from_secs(16), async {
        let (no_review, renewed, between, during) = tokio::join!(
            trial(Handoff::NoReview, true),
            trial(Handoff::RenewDuring, true),
            trial(Handoff::BriefBetween, true),
            trial(Handoff::BriefDuring, true),
        );
        assert_eq!(no_review, INDEPENDENT);
        assert_eq!(renewed, LINKED);
        // None at both ends cannot prove uninterrupted demand if an ambient
        // subscription opened and closed before the processor could poll.
        assert_eq!(during, LINKED);
        assert_eq!(between, LINKED);
    })
    .await
    .unwrap();
}
