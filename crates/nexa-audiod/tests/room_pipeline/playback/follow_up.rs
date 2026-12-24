//! Interruptions at the boundary between a command and its follow-up.
//! All samples, speakers and device controllers here are synthetic.

use super::*;

const QUIET: f32 = 0.001;
const SOFT: f32 = 0.003;

async fn start(mic: &Mic, level: f32) {
    let mut pcm = blocks(&[QUIET; 16]);
    pcm.extend(blocks(&[level; 7]));
    pcm[20 * FRAME_SAMPLES] = 0.8; // only this frame triggers the detector
    mic.send(Some(pcm)).await.unwrap();
}

async fn close_parent(mic: &Mic) {
    let mut pcm = blocks(&[QUIET; 9]);
    for level in [SOFT, 0.0032] {
        // TaggedVad sees the marker while RMS stays below AGC release.
        pcm.push(0.022);
        pcm.extend(std::iter::repeat_n(level, FRAME_SAMPLES - 1));
    }
    mic.send(Some(pcm)).await.unwrap();
}

async fn finish_child(lab: &mut Lab, mic: &Mic, parent: &str, cut: bool) {
    let mut pcm = blocks(&[0.04; 6]);
    pcm.extend(blocks(&[QUIET; 8]));
    mic.send(Some(pcm)).await.unwrap();
    let child = lab.commands.next().await.unwrap().unwrap();
    assert_eq!(child.kind(), UtteranceKind::FollowUp);
    assert_eq!(child.follow_up_of, parent);
    assert_eq!(child.room_id, "living");
    assert_eq!(child.leading_speech_cut, cut);
    assert!(child.pcm_f32le == 0.04f32.to_le_bytes().repeat(6 * FRAME_SAMPLES));
    assert_quiet(&mut lab.commands).await;
}

#[tokio::test]
async fn starting_playback_drops_the_pending_prefix_before_interruption() {
    tokio::time::timeout(Duration::from_secs(7), async {
        let mut lab = Lab::new().await;
        let mic = lab.mic("living");
        start(&mic, 0.045).await;
        wait_for_input(&lab.service, Some("living"), 23).await;
        close_parent(&mic).await;
        let parent = lab.commands.next().await.unwrap().unwrap();
        assert!(parent.uncontested_wake && !parent.leading_speech_cut);
        let task = lab.play("living", 76).await;
        mic.send(Some(blocks(&[0.021, 0.022]))).await.unwrap();
        interrupted(task).await;
        finish_child(&mut lab, &mic, &parent.utterance_id, true).await;
        lab.close().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_disputed_winner_vetoes_instead_of_forwarding_an_onset() {
    tokio::time::timeout(Duration::from_secs(9), async {
        for first in [0, 1] {
            let mut lab = Lab::new().await;
            let rooms = ["living", "hall"];
            let inputs = rooms.map(|id| lab.mic(id));
            for i in [first, 1 - first] {
                start(&inputs[i], [0.06, 0.014][i]).await;
                wait_for_input(&lab.service, Some(rooms[i]), 23).await;
            }
            for i in [1 - first, first] {
                close_parent(&inputs[i]).await;
            }
            let parent = lab.commands.next().await.unwrap().unwrap();
            assert_eq!(parent.room_id, "living");
            assert!(
                !parent.uncontested_wake && !parent.ambiguous_source && !parent.leading_speech_cut
            );
            finish_child(&mut lab, &inputs[0], &parent.utterance_id, true).await;
            lab.close().await;
        }
    })
    .await
    .unwrap();
}

struct HoldFrame {
    arrived: Arc<Notify>,
    release: std::sync::mpsc::Receiver<()>,
}

impl VadEngine for HoldFrame {
    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        if pcm[0] == 0.25 {
            self.arrived.notify_one();
            self.release.recv_timeout(Duration::from_secs(4)).unwrap();
        }
        Ok(if pcm[0] > QUIET { 0.9 } else { 0.02 })
    }
}

#[tokio::test]
async fn mute_during_the_next_inference_closes_the_parent_before_resume() {
    tokio::time::timeout(Duration::from_secs(8), async {
        let (capture, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (tx, rx) = mpsc::channel(40);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let arrived = Arc::new(Notify::new());
        let (resume, release) = std::sync::mpsc::channel();
        let pipeline = RoomPipeline::new(
            &room("living"),
            FrameSource(rx),
            HoldFrame {
                arrived: arrived.clone(),
                release,
            },
            Detector,
            0.4,
        );
        let worker = tokio::spawn(pipeline.run(
            service.clone(),
            Arc::new(SharedShadow::new(Shadow)),
            shutdown.clone(),
        ));
        let coordinator = tokio::spawn(run_capture_control(capture.clone(), shutdown));
        for (n, x) in [
            (16, QUIET),
            (4, 0.03),
            (1, 0.8),
            (2, 0.03),
            (9, QUIET),
            (2, SOFT),
        ] {
            frames(&tx, n, x).await;
        }
        let parent = stream.next().await.unwrap().unwrap();
        assert!(parent.uncontested_wake && parent.capture_epoch == 0);
        assert!(
            parent
                .pcm_f32le
                .ends_with(&SOFT.to_le_bytes().repeat(2 * FRAME_SAMPLES))
        );
        frames(&tx, 1, 0.25).await;
        arrived.notified().await;
        capture.lock().unwrap().set_muted(true, 0).unwrap();
        let sealing = capture.lock().unwrap().status();
        assert!(sealing.ingress_sealed && !sealing.total_mute_confirmed);
        resume.send(()).unwrap();
        while !capture.lock().unwrap().status().total_mute_confirmed {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(capture.lock().unwrap().status().live_capture_owners, 0);
        assert_quiet(&mut stream).await;
        capture.lock().unwrap().set_muted(false, 1).unwrap();
        // New speech without a wake cannot use the retired window.
        for (n, x) in [(6, 0.05), (12, QUIET), (1, 0.8), (4, 0.2), (11, QUIET)] {
            frames(&tx, n, x).await;
        }
        let next = stream.next().await.unwrap().unwrap();
        assert_eq!(next.kind(), UtteranceKind::Command);
        assert_eq!(next.capture_epoch, 2);
        assert!(next.follow_up_of.is_empty());
        assert!(
            next.pcm_f32le
                .as_chunks::<4>()
                .0
                .iter()
                .all(|v| *v != SOFT.to_le_bytes() && *v != 0.25_f32.to_le_bytes())
        );
        assert_quiet(&mut stream).await;
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        coordinator.await.unwrap().unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn an_interruption_can_crop_a_follow_up_even_after_a_quiet_parent() {
    tokio::time::timeout(Duration::from_secs(12), async {
        for (gap, cut) in [(0, true), (1, true), (10, true), (11, false)] {
            let mut lab = Lab::new().await;
            let mic = lab.mic("living");
            start(&mic, 0.045).await;
            wait_for_input(&lab.service, Some("living"), 23).await;
            mic.send(Some(blocks(&[QUIET; 11]))).await.unwrap();
            let parent = lab.commands.next().await.unwrap().unwrap();
            assert!(parent.uncontested_wake && !parent.leading_speech_cut);
            assert!(
                parent
                    .pcm_f32le
                    .ends_with(&QUIET.to_le_bytes().repeat(11 * FRAME_SAMPLES))
            );
            let task = lab.play("living", 78).await;
            mic.send(Some(blocks(&[0.021, 0.022]))).await.unwrap();
            interrupted(task).await;
            if gap > 0 {
                mic.send(Some(blocks(&vec![QUIET; gap]))).await.unwrap();
                wait_for_input(&lab.service, Some("living"), 36 + gap as u64).await;
            }
            // Only the ordinary, post-playback pre-roll may be present.
            // The two frames that stopped the speaker are wake-only.
            let mut pcm = blocks(&[0.04; 6]);
            pcm.extend(blocks(&[QUIET; 8]));
            mic.send(Some(pcm)).await.unwrap();
            let child = lab.commands.next().await.unwrap().unwrap();
            assert_eq!(child.kind(), UtteranceKind::FollowUp);
            assert_eq!(child.follow_up_of, parent.utterance_id);
            assert_eq!(child.leading_speech_cut, cut, "gap={gap}");
            let mut expected = QUIET.to_le_bytes().repeat(gap.min(4) * FRAME_SAMPLES);
            expected.extend(0.04_f32.to_le_bytes().repeat(6 * FRAME_SAMPLES));
            assert!(child.pcm_f32le == expected, "gap={gap}");
            assert_quiet(&mut lab.commands).await;
            lab.close().await;
        }
    })
    .await
    .unwrap();
}

// A phrase may already be audible as playback drains, even when its
// first 80 ms are insufficient to operate the interruption detector.
async fn last_syllable(cancel: bool, initial: f32, repeat: bool, cut: bool) {
    let mut lab = Lab::new().await;
    let mic = lab.mic("living");
    start(&mic, 0.045).await;
    wait_for_input(&lab.service, Some("living"), 23).await;
    mic.send(Some(blocks(&[QUIET; 11]))).await.unwrap();
    let parent = lab.commands.next().await.unwrap().unwrap();
    assert!(parent.uncontested_wake && !parent.leading_speech_cut);
    for n in 0..=usize::from(repeat) {
        let task = lab.play("living", 90 + n).await;
        // The second block fences the first. Neither has to interrupt.
        let level = if n == 0 { initial } else { QUIET };
        mic.send(Some(blocks(&[level, QUIET]))).await.unwrap();
        lab.assert_playing("living", 36 + n as u64 * 2).await;
        if cancel {
            lab.service
                .cancel_playback(Request::new(nexa_proto::v1::CancelPlaybackRequest {
                    zone_id: "zone_living".into(),
                    barge_in_token: "token-living".into(),
                }))
                .await
                .unwrap();
        } else {
            lab.drain.notify_one();
        }
        let receipt = task.await.unwrap();
        assert_eq!(receipt.completed, !cancel);
        assert!(!receipt.interrupted_by_barge_in);
    }
    finish_child(&mut lab, &mic, &parent.utterance_id, cut).await;
    lab.close().await;
}

#[tokio::test]
async fn speech_at_normal_drain_is_a_cut_and_silence_is_not() {
    tokio::time::timeout(Duration::from_secs(8), async {
        last_syllable(false, QUIET, false, false).await;
        last_syllable(false, 0.021, false, true).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn cancellation_cannot_restore_the_missing_start() {
    tokio::time::timeout(Duration::from_secs(8), async {
        last_syllable(true, QUIET, false, false).await;
        last_syllable(true, 0.015, false, true).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn the_same_parent_keeps_a_cut_across_two_players_without_audio_transfer() {
    tokio::time::timeout(Duration::from_secs(8), async {
        last_syllable(false, 0.021, true, true).await;
        last_syllable(true, 0.021, true, true).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_player_starting_after_voice_cannot_erase_a_cut() {
    tokio::time::timeout(Duration::from_secs(12), async {
        for gap in [0_usize, 2, 5, 6, 7] {
            let mut lab = Lab::new().await;
            let mic = lab.mic("living");
            start(&mic, 0.045).await;
            wait_for_input(&lab.service, Some("living"), 23).await;
            mic.send(Some(blocks(&[QUIET; 11]))).await.unwrap();
            let parent = lab.commands.next().await.unwrap().unwrap();
            assert!(parent.uncontested_wake && !parent.leading_speech_cut);
            let mut first = blocks(&[0.04; 2]);
            first.extend(blocks(&vec![QUIET; gap]));
            mic.send(Some(first)).await.unwrap();
            // The last block fences at least one ordinary voiced frame.
            wait_for_input(&lab.service, Some("living"), 36 + gap as u64).await;
            let task = lab.play("living", 91).await;
            mic.send(Some(blocks(&[QUIET; 2]))).await.unwrap();
            lab.assert_playing("living", 38 + gap as u64).await;
            lab.drain.notify_one();
            assert!(task.await.unwrap().completed);
            finish_child(&mut lab, &mic, &parent.utterance_id, gap + 2 < 8).await;
            lab.close().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn playback_cannot_clear_a_borderline_onset_from_the_ordinary_history() {
    tokio::time::timeout(Duration::from_secs(12), async {
        for (level, wait, cut) in [
            (0.0035, 0, true),
            (0.0035, 4, true),
            (0.0035, 5, false),
            (QUIET, 0, false),
        ] {
            let mut lab = Lab::new().await;
            let mic = lab.mic("living");
            start(&mic, 0.045).await;
            wait_for_input(&lab.service, Some("living"), 23).await;
            mic.send(Some(blocks(&[QUIET; 11]))).await.unwrap();
            let parent = lab.commands.next().await.unwrap().unwrap();
            // VAD marks the first frame at 0.40. This is pre-roll
            // evidence, never one of the three new speech votes.
            let mut initial = vec![level, QUIET];
            initial.extend(vec![QUIET; wait]);
            mic.send(Some(blocks(&initial))).await.unwrap();
            wait_for_input(&lab.service, Some("living"), 36 + wait as u64).await;
            let task = lab.play("living", 123).await;
            mic.send(Some(blocks(&[QUIET; 2]))).await.unwrap();
            lab.assert_playing("living", 38 + wait as u64).await;
            lab.drain.notify_one();
            assert!(task.await.unwrap().completed);
            finish_child(&mut lab, &mic, &parent.utterance_id, cut).await;
            lab.close().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn playback_during_parent_closure_distinguishes_voice_from_quiet() {
    tokio::time::timeout(Duration::from_secs(12), async {
        for (level, cut) in [(0.0035, true), (QUIET, false)] {
            let mut lab = Lab::new().await;
            let mic = lab.mic("living");
            start(&mic, 0.045).await;
            wait_for_input(&lab.service, Some("living"), 23).await;
            mic.send(Some(blocks(&[QUIET; 8]))).await.unwrap();
            wait_for_input(&lab.service, Some("living"), 31).await;
            let task = lab.play("living", 133).await;
            mic.send(Some(blocks(&[QUIET, level, QUIET])))
                .await
                .unwrap();
            let parent = lab.commands.next().await.unwrap().unwrap();
            assert_eq!(parent.kind(), UtteranceKind::Command);
            lab.assert_playing("living", 34).await;
            lab.drain.notify_one();
            assert!(task.await.unwrap().completed);
            finish_child(&mut lab, &mic, &parent.utterance_id, cut).await;
            lab.close().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_retained_rise_cannot_hide_an_onset_lost_to_playback() {
    tokio::time::timeout(Duration::from_secs(12), async {
        for gap in [5, 7, 8, 9] {
            let mut lab = Lab::new().await;
            let mic = lab.mic("living");
            start(&mic, 0.045).await;
            wait_for_input(&lab.service, Some("living"), 23).await;
            mic.send(Some(blocks(&[QUIET; 11]))).await.unwrap();
            let parent = lab.commands.next().await.unwrap().unwrap();
            let task = lab.play("living", 201).await;
            let mut initial = vec![0.04];
            initial.extend(vec![QUIET; gap]);
            mic.send(Some(blocks(&initial))).await.unwrap();
            lab.assert_playing("living", 35 + gap as u64).await;
            lab.drain.notify_one();
            assert!(task.await.unwrap().completed);
            let mut retained = blocks(&[0.0035, QUIET, QUIET, QUIET]);
            retained.extend(blocks(&[0.04; 6]));
            let mut pcm = retained.clone();
            pcm.extend(blocks(&[QUIET; 8]));
            mic.send(Some(pcm)).await.unwrap();
            let child = lab.commands.next().await.unwrap().unwrap();
            assert_eq!(child.kind(), UtteranceKind::FollowUp);
            assert_eq!(child.follow_up_of, parent.utterance_id);
            assert_eq!(child.leading_speech_cut, gap < 8, "pause {gap}");
            assert_eq!(
                child.pcm_f32le,
                retained
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>()
            );
            assert_quiet(&mut lab.commands).await;
            lab.close().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_reflection_is_neither_a_pause_nor_a_new_missing_syllable() {
    tokio::time::timeout(Duration::from_secs(12), async {
        for (initial, pause, cut) in [(0.0035, 7, true), (0.0035, 8, false), (QUIET, 7, false)] {
            let mut lab = Lab::new().await;
            let mic = lab.mic("living");
            start(&mic, 0.045).await;
            wait_for_input(&lab.service, Some("living"), 23).await;
            mic.send(Some(blocks(&[QUIET; 11]))).await.unwrap();
            let parent = lab.commands.next().await.unwrap().unwrap();
            let task = lab.play("living", 244).await;
            let mut frames = blocks(&[initial, QUIET, QUIET, QUIET, QUIET]);
            for d in [0, 105, 210] {
                frames.extend(echo(244, d, -0.4));
            }
            frames.extend(blocks(&vec![QUIET; pause - 4]));
            mic.send(Some(frames)).await.unwrap();
            lab.assert_playing("living", 38 + pause as u64).await;
            lab.drain.notify_one();
            assert!(task.await.unwrap().completed);
            finish_child(&mut lab, &mic, &parent.utterance_id, cut).await;
            lab.close().await;
        }
    })
    .await
    .unwrap();
}
