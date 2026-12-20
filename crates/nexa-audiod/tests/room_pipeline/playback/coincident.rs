//! Same microphone samples, moving just the tagged primary crossing by 80 ms.
//! A 40 ms offset makes the first partial syllable distinguishable from padding.
//! No recognition or action is implied by a publication.

use super::*;

const SEED: usize = 89;
const THIRD: f32 = 0.018;
const NEXT: f32 = 0.019;

struct Pulse {
    level: f32,
    // Inference runs on the blocking pool. Hold only the tagged fourth
    // block until the test has checked the first three playback decisions.
    fence: Option<(
        tokio::sync::oneshot::Sender<()>,
        std::sync::mpsc::Receiver<()>,
    )>,
}

impl WakeEngine for Pulse {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if samples[0] == THIRD
            && let Some((ready, resume)) = self.fence.take()
        {
            ready.send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(2)).unwrap();
        }
        // A leaked reflection would also fire this detector.
        Ok(if samples[0] == self.level || samples[0] > 0.5 {
            0.75
        } else {
            0.
        })
    }
}

struct OffsetVad;

impl VadEngine for OffsetVad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        // Use the last sample to tag the half-filled onset, too.
        TaggedVad.speech_probability(&samples[FRAME_SAMPLES - 1..])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Ordinary,
    Playback,
    Reflection,
}

async fn counters(lab: &Lab) -> (u64, u64, u64, u64) {
    let status = lab
        .service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let w = status.microphones[0].wake.unwrap();
    (w.detected, w.selected, w.published, w.dropped)
}

// Return leading frames lost and the independent speech-cut bit. Require
// byte equality of the entire retained suffix, including endpoint silence.
async fn capture(mode: Mode, context: bool, gap: usize, pulse: f32) -> (usize, bool) {
    let mut lab = Lab::new().await;
    let (mic, rx) = mpsc::channel(4);
    let (ready, before_fourth) = tokio::sync::oneshot::channel();
    let (proceed, resume) = std::sync::mpsc::channel();
    let detector = Pulse {
        level: pulse,
        fence: (mode != Mode::Ordinary).then_some((ready, resume)),
    };
    let worker = RoomPipeline::new(&room("living"), Source(rx), OffsetVad, detector, 0.4)
        .with_arbiter(lab.arbiter.clone());
    let worker = if context {
        worker.with_quiet_context()
    } else {
        worker
    };
    lab.workers.push(tokio::spawn(worker.run(
        lab.service.clone(),
        Arc::new(SharedShadow::new(Shadow)),
        lab.stop.subscribe(),
    )));

    // Three moderate voiced blocks in four. Neither two strong blocks nor
    // the sustained-energy path can stop playback before block four.
    let mut lead = blocks(&[0.015, 0.016, 0.017, THIRD]);
    lead[..FRAME_SAMPLES / 2].fill(0.);
    let pause = gap * FRAME_SAMPLES..(gap + 1) * FRAME_SAMPLES;
    lead[pause.clone()].fill(-0.008);
    if mode == Mode::Reflection {
        lead[pause.clone()].copy_from_slice(&echo(SEED, 118, -0.7));
    }
    if mode == Mode::Ordinary {
        mic.send(Some(lead.clone())).await.unwrap();
    } else {
        let receipt = lab.play("living", SEED).await;
        if mode == Mode::Reflection {
            // Pure output at the same four-block cadence cannot substitute
            // for the onset. The fifth block fences the four echo decisions.
            let mut echoes = Vec::new();
            for delay in [1078, 758, 438, 118] {
                echoes.extend(echo(SEED, delay, -0.7));
            }
            echoes.extend(blocks(&[0.]));
            mic.send(Some(echoes)).await.unwrap();
            lab.assert_playing("living", 5).await;
            assert_eq!(counters(&lab).await, (0, 0, 0, 0));
        }
        mic.send(Some(lead.clone())).await.unwrap();
        before_fourth.await.unwrap();
        lab.assert_playing("living", if mode == Mode::Reflection { 9 } else { 4 })
            .await;
        assert!(!receipt.is_finished());
        assert_eq!(counters(&lab).await, (0, 0, 0, 0));
        proceed.send(()).unwrap();
        interrupted(receipt).await;
        // Even when recovered, the pause must be masked, never replayed.
        lead[pause].fill(0.);
    }

    let mut tail = blocks(&[NEXT]);
    tail.extend(blocks(&[0.025; 6]));
    tail.extend(blocks(&[0.; 8]));
    mic.send(Some(tail.clone())).await.unwrap();
    let command = lab.commands.next().await.unwrap().unwrap();
    assert_eq!(command.kind(), UtteranceKind::Command);
    assert!(command.follow_up_of.is_empty());
    assert!(command.audio_start_bound_unix_ms > 0);
    assert_eq!(counters(&lab).await, (1, 1, 1, 0));
    assert_quiet(&mut lab.commands).await;
    lab.close().await;

    let expected: Vec<_> = lead
        .into_iter()
        .chain(tail)
        .flat_map(f32::to_le_bytes)
        .collect();
    let actual = command.pcm_f32le;
    assert!(
        expected.ends_with(&actual),
        "{mode:?} gap={gap} pulse={pulse}"
    );
    let lost = expected.len() - actual.len();
    let block = FRAME_SAMPLES * size_of::<f32>();
    assert_eq!(lost % block, 0);
    assert!(lost <= 3 * block);
    (lost / block, command.leading_speech_cut)
}

#[tokio::test]
async fn ordinary_and_already_stopped_keep_the_offset_onset() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for context in [false, true] {
            for gap in [1, 2] {
                for (mode, pulse) in [
                    (Mode::Ordinary, THIRD),
                    (Mode::Ordinary, NEXT),
                    (Mode::Playback, NEXT),
                ] {
                    assert_eq!(capture(mode, context, gap, pulse).await, (0, false));
                }
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn echo_is_not_a_pause_that_can_bridge_two_runs() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for context in [false, true] {
            for gap in [1, 2] {
                let result = capture(Mode::Reflection, context, gap, THIRD).await;
                assert_eq!(result, (gap + 1, false));
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn wake_on_third_voice_keeps_the_same_masked_onset_as_wake_one_frame_later() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let mut pairs = Vec::new();
        for context in [false, true] {
            for gap in [1, 2] {
                // Only the fake wake's score moves. Either way the speaker
                // must stop on the fourth block, before NEXT reaches the mic.
                let early = capture(Mode::Playback, context, gap, THIRD).await;
                let later = capture(Mode::Playback, context, gap, NEXT).await;
                assert_eq!(later, (0, false));
                pairs.push((early, later));
            }
        }
        let (early, later): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        assert_eq!(
            early, later,
            "(missing 80 ms blocks, cut) for context off/on and pause in block 2/3"
        );
    })
    .await
    .unwrap();
}
