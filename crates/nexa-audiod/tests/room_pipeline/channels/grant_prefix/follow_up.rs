//! The final frames admitted as quiet by the endpoint can already be the
//! start of the next phrase. Only capture and its veto are exercised here.
use super::*;

const QUIET: i16 = 32;
const SPEECH: i16 = 1280;
const TRIGGER: i16 = 24576;
const SOFT: [i16; 2] = [96, 104];

struct SoftVad;

impl VadEngine for SoftVad {
    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        Ok(match (pcm[0] * 32768.) as i16 {
            0..=QUIET | 64 => 0.02,
            82 | 300 => 0.4,
            83 => 0.3,
            84 => 0.35,
            _ => 0.9,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    Immediate,
    AtCap(usize),
    WeakHistory(usize),
    TwoRises(usize, usize),
    AfterLoss(usize),
    HalfFrame,
    WeakPause,
    Pause(usize),
    QuietRoom,
    WeakChild,
    RenewAfterFirst,
    NewWake,
    Gap,
    RenewDuring,
    RenewAfter,
}

async fn feed(
    writer: &mut CaptureProducer,
    seen: &mut mpsc::UnboundedReceiver<Option<i16>>,
    level: i16,
) {
    push(writer, level, FRAME_SAMPLES);
    assert_eq!(seen.recv().await, Some(Some(level)));
}

fn levels(u: &AudioUtterance) -> Vec<i16> {
    let (frames, remainder) = u.pcm_f32le.as_chunks::<{ FRAME_SAMPLES * 4 }>();
    assert!(remainder.is_empty());
    frames
        .iter()
        .map(|f| {
            let value = f32::from_le_bytes(f[..4].try_into().unwrap());
            assert!(
                f.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|s| *s == value.to_le_bytes())
            );
            (value * 32768.) as i16
        })
        .collect()
}

async fn replay(boundary: &[i16], next: Next, fresh: usize, prefix: &[i16], cut: bool) {
    let (_, service) = services();
    let mut commands = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (writers, mut sessions) = mpsc::unbounded_channel();
    let (_fail, lost) = mpsc::unbounded_channel();
    let (progress, mut seen) = mpsc::unbounded_channel();
    let (stop, shutdown) = watch::channel(false);
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("escritorio"),
            Source(writers, lost),
            SoftVad,
            Wake(progress),
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ),
    );
    let mut writer = sessions.recv().await.unwrap();
    assert_eq!(seen.recv().await, Some(None));

    // 16 idle frames establish the floor. Four before the trigger prime
    // the pre-roll. The initial peak raises the release threshold, so
    // the 13th frame after the wake still closes the original command.
    let floor = if matches!(next, Next::QuietRoom | Next::WeakChild) {
        16
    } else {
        QUIET
    };
    let (voiced, trailing) = if next == Next::HalfFrame {
        (54, 9)
    } else {
        (2, 11)
    };
    let pause = if next == Next::WeakPause { 83 } else { QUIET };
    for level in [floor; 16]
        .into_iter()
        .chain([1024; 4])
        .chain([TRIGGER])
        .chain(std::iter::repeat_n(1024, voiced))
        // On an all-quiet ending AGC could close at frame 62.
        // A single low VAD-positive marker at 55 (below the onset
        // threshold) fixes the final 40 ms even for the negative control.
        .chain((0..trailing - boundary.len()).map(|i| {
            if next == Next::HalfFrame && i == 0 {
                34
            } else {
                pause
            }
        }))
    {
        feed(&mut writer, &mut seen, level).await;
    }
    for (i, &level) in boundary.iter().enumerate() {
        if i == 1 && next == Next::RenewDuring {
            review = renew(&service, &writer, review).await;
        }
        feed(&mut writer, &mut seen, level).await;
    }
    let parent = commands.next().await.unwrap().unwrap();
    let rich = review.next().await.unwrap().unwrap();
    assert_eq!(rich.utterance_id, parent.utterance_id);
    assert_eq!(parent.kind(), UtteranceKind::Command);
    assert!(parent.uncontested_wake && !parent.leading_speech_cut);
    if next == Next::HalfFrame {
        // The trigger itself is excluded from the 5 second capture cap.
        let end = parent.pcm_f32le.len();
        let at = end - (5 * 16000 + FRAME_SAMPLES) * 4;
        assert_eq!(
            &parent.pcm_f32le[at..at + 4],
            &(f32::from(TRIGGER) / 32768.).to_le_bytes()
        );
        assert_eq!(end % (4 * FRAME_SAMPLES), FRAME_SAMPLES * 2);
        assert!(
            parent.pcm_f32le.ends_with(
                &(f32::from(*boundary.last().unwrap()) / 32768.)
                    .to_le_bytes()
                    .repeat(FRAME_SAMPLES / 2)
            )
        );
    } else {
        let original = levels(&parent);
        assert_eq!(original.iter().rev().position(|&x| x == TRIGGER), Some(13));
        assert!(original.ends_with(boundary));
    }
    let closed_at = test_clock_ms();
    match next {
        Next::Gap => {
            writer.mark_discontinuity();
            push(&mut writer, QUIET, FRAME_SAMPLES);
            assert_eq!(seen.recv().await, Some(None));
        }
        Next::NewWake => feed(&mut writer, &mut seen, TRIGGER).await,
        Next::AtCap(gap) => {
            // At most seven trailing quiet frames on an incomplete segment.
            for _ in 0..62 - gap.min(7) {
                feed(&mut writer, &mut seen, SPEECH).await;
            }
            for _ in 0..gap {
                feed(&mut writer, &mut seen, QUIET).await;
            }
        }
        Next::TwoRises(before, _) | Next::AfterLoss(before) => {
            if matches!(next, Next::TwoRises(..)) {
                feed(&mut writer, &mut seen, 82).await;
            }
            for _ in 0..before {
                feed(&mut writer, &mut seen, QUIET).await;
            }
            feed(&mut writer, &mut seen, 82).await;
            let after = if let Next::TwoRises(_, n) = next {
                n
            } else {
                3
            };
            for _ in 0..after {
                feed(&mut writer, &mut seen, QUIET).await;
            }
        }
        Next::Pause(n) | Next::WeakHistory(n) => {
            if matches!(next, Next::WeakHistory(_)) {
                feed(&mut writer, &mut seen, 82).await;
            }
            for _ in 0..n {
                feed(&mut writer, &mut seen, QUIET).await;
            }
        }
        Next::RenewAfter => review = renew(&service, &writer, review).await,
        _ => {}
    }
    let body = if next == Next::WeakChild { 49 } else { SPEECH };
    for n in 0..fresh {
        if n == 2 && next == Next::RenewAfterFirst {
            // Once the second frame is scored, the first has been attached.
            review = renew(&service, &writer, review).await;
        }
        feed(&mut writer, &mut seen, body).await;
    }
    for _ in 0..if next == Next::WeakChild { 24 } else { 10 } {
        feed(&mut writer, &mut seen, QUIET).await;
    }
    if next == Next::Gap || !(3..=54).contains(&fresh) {
        assert_quiet(&mut commands).await;
    } else {
        let child = commands.next().await.unwrap().unwrap();
        let private = review.next().await.unwrap().unwrap();
        assert_eq!(private.utterance_id, child.utterance_id);
        assert!(child.pcm_f32le == private.pcm_f32le && child.channels.is_none());
        assert_eq!(child.capture_epoch, parent.capture_epoch);
        assert_eq!(child.room_id, parent.room_id);
        assert_ne!(child.utterance_id, parent.utterance_id);
        let observed = levels(&child);
        if next == Next::NewWake {
            assert_eq!(child.kind(), UtteranceKind::Command);
            assert_eq!(observed.first(), Some(&TRIGGER));
            assert!(observed.iter().all(|v| !SOFT.contains(v)));
        } else {
            assert_eq!(child.kind(), UtteranceKind::FollowUp);
            assert_eq!(child.follow_up_of, parent.utterance_id);
            assert!(!child.uncontested_wake && !child.ambiguous_source);
            assert_eq!(child.leading_speech_cut, cut, "{boundary:?}, {next:?}");
            assert_eq!(child.wake_score, 0.);
            assert_eq!(observed, [prefix, &vec![body; fresh]].concat(), "{next:?}");
            // Only borrowed audio is excluded from the original decision RMS.
            let ordinary = if matches!(
                next,
                Next::Pause(_)
                    | Next::AtCap(_)
                    | Next::WeakHistory(_)
                    | Next::TwoRises(..)
                    | Next::AfterLoss(_)
            ) {
                prefix
            } else {
                &[]
            };
            let power = f32::from(body).powi(2) * fresh as f32
                + ordinary.iter().map(|&q| f32::from(q).powi(2)).sum::<f32>();
            let expected_rms = (power / (fresh + ordinary.len()) as f32).sqrt() / 32768.;
            assert!((child.rms - expected_rms).abs() < 1e-5);
            if matches!(next, Next::RenewDuring | Next::RenewAfter) {
                assert!(private.channels.is_none());
                assert_eq!(private.audio_start_bound_unix_ms, 0);
            } else if next == Next::RenewAfterFirst {
                assert!(private.channels.is_none());
                assert!(private.audio_start_bound_unix_ms <= closed_at);
            } else {
                let report = private.channels.unwrap();
                // The weak markers have VAD 0.40 and are intentionally
                // excluded from both classified bands on the wire.
                let middle = prefix.iter().filter(|&&sample| sample == 82).count();
                assert_eq!(
                    report.voice_frames as usize + report.background_frames as usize + middle,
                    observed.len()
                );
                assert_eq!(
                    private.audio_start_bound_unix_ms,
                    child.audio_start_bound_unix_ms
                );
                assert!(child.audio_start_bound_unix_ms > 0);
                if next == Next::Immediate && !prefix.is_empty() {
                    assert!(child.audio_start_bound_unix_ms <= closed_at);
                }
            }
        }
    }
    if next != Next::Gap {
        // Insufficient new speech can veto the parent even without a child.
        let tail = service
            .wait_for_command_tail(Request::new(WaitForCommandTailRequest {
                utterance_id: parent.utterance_id,
                room_id: parent.room_id,
                capture_epoch: parent.capture_epoch,
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(
            tail.state(),
            if next == Next::WeakChild {
                CommandTailState::Quiet
            } else {
                CommandTailState::Continued
            }
        );
    }
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(commands.next().now_or_never().is_none());
}

#[tokio::test]
async fn soft_onset_is_kept_once_and_only_after_a_pause() {
    tokio::time::timeout(Duration::from_secs(6), async {
        for n in 1..=4 {
            let run = &[96, 104, 91, 108][..n];
            replay(run, Next::Immediate, 6, run, false).await;
        }
        replay(&[96; 5], Next::Immediate, 6, &[], true).await;
        replay(&[QUIET; 2], Next::Immediate, 6, &[], false).await;
        replay(&[54; 2], Next::Immediate, 6, &[], false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn an_onset_cannot_supply_votes_or_move_the_cap() {
    tokio::time::timeout(Duration::from_secs(6), async {
        for frames in [2, 3, 54, 55] {
            replay(&SOFT, Next::Immediate, frames, &SOFT, false).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn no_prefix_after_a_gap_pause_or_another_wake() {
    tokio::time::timeout(Duration::from_secs(6), async {
        for next in [Next::Gap, Next::NewWake] {
            replay(&SOFT, next, 6, &[], false).await;
        }
        for n in [1, 2, 4, 5, 7, 8, 9] {
            // A lost syllable is relevant until a complete phrase boundary.
            // Its samples must never cross the gap.
            replay(&SOFT, Next::Pause(n), 6, &[QUIET; 4][..n.min(4)], n < 8).await;
        }
        replay(&[96; 5], Next::Pause(1), 6, &[QUIET], true).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn changing_review_retires_metadata_without_cropping_the_words() {
    tokio::time::timeout(Duration::from_secs(6), async {
        for next in [Next::RenewDuring, Next::RenewAfter, Next::RenewAfterFirst] {
            replay(&SOFT, next, 6, &SOFT, false).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn an_ambiguous_onset_before_release_is_a_veto_not_a_splice() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for boundary in [
            &[96, QUIET][..],
            &[96, 82],
            &[84, 96, 104], // pause or VAD ramp
            &[64, 64, 96, 104],
            &[0, 0, 96, 104], // raised background or digital blank
        ] {
            replay(boundary, Next::Immediate, 6, &[], true).await;
        }
        replay(&[49; 2], Next::QuietRoom, 6, &[], true).await;
        // Neither raised room tone nor a digital pause alone is a vote.
        replay(&[64; 2], Next::Immediate, 6, &[], false).await;
        replay(&[0; 2], Next::Immediate, 6, &[], false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn an_unbroken_vad_ramp_expires_with_the_first_real_pause() {
    tokio::time::timeout(Duration::from_secs(8), async {
        // Borderline speech on the last two frames can still hide an
        // onset. No PCM is lent and the fresh votes remain mandatory.
        replay(&[84, 82, 96], Next::Immediate, 6, &[], true).await;
        replay(&[82; 2], Next::Immediate, 6, &[], true).await;
        replay(&[82; 2], Next::Immediate, 2, &[], true).await;
        // A provisional ramp alone must not keep the full veto window.
        replay(&[82, 82, QUIET], Next::Immediate, 6, &[], false).await;
        replay(&[82; 2], Next::Pause(1), 6, &[QUIET], false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn weak_rises_after_a_pause_are_never_lent_as_complete_words() {
    tokio::time::timeout(Duration::from_secs(8), async {
        // The first frame is below the idle threshold or VAD release.
        for start in [54, 83] {
            replay(&[start, 96, 104], Next::Immediate, 6, &[], true).await;
            replay(&[start; 3], Next::Immediate, 6, &[], false).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn the_agc_quiet_path_can_close_with_a_rising_level() {
    tokio::time::timeout(Duration::from_secs(6), async {
        // Above level release but below the peak-based AGC bound.
        replay(&[300], Next::Immediate, 6, &[], true).await;
        replay(&[300, QUIET], Next::Immediate, 6, &[], false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_fresh_frame_below_the_parent_tail_floor_cannot_borrow_speech() {
    tokio::time::timeout(Duration::from_secs(6), async {
        replay(&[96], Next::WeakChild, 6, &[], true).await;
    })
    .await
    .unwrap();
}

struct HoldOpening {
    waiting: Arc<Notify>,
    proceed: std::sync::mpsc::Receiver<()>,
}

impl VadEngine for HoldOpening {
    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        if pcm[0] == 0.25 {
            self.waiting.notify_one();
            self.proceed.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        SoftVad.speech_probability(pcm)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReviewSwitch {
    Stable,
    Renew,
    Start,
    End,
}

async fn during_inference(change: ReviewSwitch) {
    let (_, service) = services();
    let mut commands = subscribe(&service, false).await;
    let mut review = match change {
        ReviewSwitch::Start => None,
        _ => Some(subscribe(&service, true).await),
    };
    let (writers, mut sessions) = mpsc::unbounded_channel();
    let (_fail, lost) = mpsc::unbounded_channel();
    let (progress, mut seen) = mpsc::unbounded_channel();
    let (stop, shutdown) = watch::channel(false);
    let (resume, proceed) = std::sync::mpsc::channel();
    let waiting = Arc::new(Notify::new());
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("escritorio"),
            Source(writers, lost),
            HoldOpening {
                waiting: waiting.clone(),
                proceed,
            },
            Wake(progress),
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ),
    );
    let mut writer = sessions.recv().await.unwrap();
    assert_eq!(seen.recv().await, Some(None));
    for level in [QUIET; 16]
        .into_iter()
        .chain([1024; 4])
        .chain([TRIGGER, 1024, 1024])
        .chain([QUIET; 9])
        .chain(SOFT)
    {
        feed(&mut writer, &mut seen, level).await;
    }
    let parent = commands.next().await.unwrap().unwrap();
    if let Some(reader) = review.as_mut() {
        let prior = reader.next().await.unwrap().unwrap();
        assert_eq!(prior.utterance_id, parent.utterance_id);
        assert!(prior.channels.is_some());
    }
    // The opening frame has already been dequeued. Do not wait for
    // the changes branch in the worker while inference is held.
    let before = writer.comparison_generation();
    assert_eq!(before.is_some(), change != ReviewSwitch::Start);
    push(&mut writer, 8192, FRAME_SAMPLES);
    waiting.notified().await;
    if change != ReviewSwitch::Stable {
        drop(review.take());
        if change != ReviewSwitch::End {
            review = Some(subscribe(&service, true).await);
        }
    }
    assert_eq!(writer.comparison_generation(), before);
    resume.send(()).unwrap();
    assert_eq!(seen.recv().await, Some(Some(8192)));
    if change != ReviewSwitch::Stable {
        while writer.comparison_generation() == before {
            tokio::task::yield_now().await;
        }
    }
    for level in [SPEECH; 5].into_iter().chain([QUIET; 10]) {
        feed(&mut writer, &mut seen, level).await;
    }
    let child = commands.next().await.unwrap().unwrap();
    assert_eq!(child.kind(), UtteranceKind::FollowUp);
    assert_eq!(child.follow_up_of, parent.utterance_id);
    assert!(!child.leading_speech_cut && child.channels.is_none());
    assert_eq!(levels(&child), [&SOFT[..], &[8192], &[SPEECH; 5]].concat());
    assert_eq!(
        child.audio_start_bound_unix_ms > 0,
        change == ReviewSwitch::Stable,
        "{change:?}"
    );
    if let Some(mut reader) = review {
        let private = reader.next().await.unwrap().unwrap();
        assert_eq!(private.utterance_id, child.utterance_id);
        assert_eq!(
            private.audio_start_bound_unix_ms,
            child.audio_start_bound_unix_ms
        );
        assert_eq!(
            private.channels.is_some(),
            change == ReviewSwitch::Stable,
            "{change:?}"
        );
    }
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(commands.next().now_or_never().is_none());
}

#[tokio::test]
async fn only_an_unbroken_review_can_receive_bounds_during_opening_inference() {
    for change in [
        ReviewSwitch::Stable,
        ReviewSwitch::Renew,
        ReviewSwitch::Start,
        ReviewSwitch::End,
    ] {
        tokio::time::timeout(Duration::from_secs(10), during_inference(change))
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn an_incomplete_follow_up_cannot_dispatch_its_tail_as_an_intact_turn() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for gap in [0, 1, 4, 6, 7, 8, 9] {
            let mut prior = [SPEECH; 4];
            prior[4 - gap.min(4)..].fill(QUIET);
            replay(&[], Next::AtCap(gap), 8, &prior, gap < 8).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_partial_final_frame_keeps_only_the_veto() {
    tokio::time::timeout(Duration::from_secs(8), async {
        replay(&SOFT, Next::HalfFrame, 6, &[], true).await;
        replay(&[96, QUIET], Next::HalfFrame, 6, &[], true).await;
        replay(&[QUIET, 104], Next::HalfFrame, 6, &[], true).await;
        replay(&[QUIET; 2], Next::HalfFrame, 6, &[], false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn ambiguous_silence_can_only_veto_an_audible_rise() {
    tokio::time::timeout(Duration::from_secs(8), async {
        replay(&SOFT, Next::WeakPause, 6, &[], true).await;
        replay(&[], Next::WeakPause, 6, &[], false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn continuous_soft_voice_is_not_a_turn_boundary() {
    tokio::time::timeout(Duration::from_secs(10), async {
        // Level may mark the parent complete despite VAD-positive
        // speech all the way to the very last frame, without a pause.
        replay(&[96; 11], Next::Immediate, 6, &[], true).await;
        for n in [1, 4, 7, 8] {
            replay(&[96; 11], Next::Pause(n), 6, &[QUIET; 4][..n.min(4)], n < 8).await;
        }
        // A real pause lets the parent end naturally.
        replay(
            &[
                96, 96, 96, QUIET, QUIET, QUIET, QUIET, QUIET, QUIET, QUIET, QUIET,
            ],
            Next::Immediate,
            6,
            &[],
            false,
        )
        .await;
        // VAD and RMS must corroborate the suspicious continuation.
        replay(&[49; 11], Next::Immediate, 6, &[], false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recent_weak_speech_is_kept_or_vetoes_a_shorter_pre_roll() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for gap in [4, 0, 1, 2, 3, 5, 6, 7, 8, 9] {
            let mut speech = vec![82];
            speech.extend(vec![QUIET; gap]);
            let kept = &speech[speech.len().saturating_sub(4)..];
            replay(&[], Next::WeakHistory(gap), 6, kept, (4..8).contains(&gap)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_retained_rise_cannot_hide_an_earlier_missing_syllable() {
    tokio::time::timeout(Duration::from_secs(12), async {
        // The last four frames are retained verbatim. A pause must be
        // complete before the first audible one of those four, not just
        // before the later frame that passes the opening threshold.
        for (before, after) in [
            (5, 3),
            (7, 0),
            (7, 3),
            (8, 3),
            (8, 0),
            (9, 3),
            (0, 2),
            (0, 3),
            (4, 4),
            (8, 7),
            (7, 8),
        ] {
            let mut recent = vec![82];
            recent.extend(vec![QUIET; before]);
            recent.push(82);
            recent.extend(vec![QUIET; after]);
            let start = recent.len().saturating_sub(4);
            let cut = if after >= 4 {
                after < 8
            } else {
                start > 0 && before < 8
            };
            replay(&[], Next::TwoRises(before, after), 6, &recent[start..], cut).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_new_rise_needs_a_real_pause_after_a_lost_parent_tail() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for gap in [5, 7, 8, 9] {
            replay(
                &SOFT,
                Next::AfterLoss(gap),
                6,
                &[82, QUIET, QUIET, QUIET],
                gap < 8,
            )
            .await;
        }
        // At level release an earlier audible run can be part of the
        // previous phrase. Lend no audio until a complete pause is seen.
        replay(
            &[
                96, 96, QUIET, QUIET, QUIET, QUIET, QUIET, QUIET, QUIET, 96, 104,
            ],
            Next::Immediate,
            6,
            &[],
            true,
        )
        .await;
        replay(
            &[
                96, QUIET, QUIET, QUIET, QUIET, QUIET, QUIET, QUIET, QUIET, 96, 104,
            ],
            Next::Immediate,
            6,
            &SOFT,
            false,
        )
        .await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_rise_inside_the_closing_tail_extends_an_existing_cut_only() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for n in [5, 7, 8] {
            let mut trace = vec![96];
            trace.extend(vec![QUIET; n]);
            trace.extend([82, QUIET]);
            replay(&trace, Next::Immediate, 6, &[], n < 8).await;
            trace[0] = 82;
            // Two borderline frames separated by quiet are not a
            // confirmed loss. A single such rise lasts only one frame.
            replay(&trace, Next::Immediate, 6, &[], false).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn two_rises_straddling_the_endpoint_do_not_hide_the_lost_first_frame() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for gap in [0, 1, 2, 3, 4, 7, 8] {
            let mut prior = vec![82];
            prior.extend(vec![QUIET; gap]);
            let kept = &prior[prior.len().saturating_sub(4)..];
            replay(&[82], Next::WeakHistory(gap), 6, kept, gap < 8).await;
        }
    })
    .await
    .unwrap();
}

#[cfg(feature = "voice-lab")]
#[tokio::test]
#[ignore = "30 s of real monotonic guard time with a synthetic microphone"]
async fn a_blocked_voice_cannot_erase_a_lost_onset_as_cooldown_expires() {
    async fn replay_cooldown(gap: usize) -> bool {
        let (_, service) = services();
        let mut commands = subscribe(&service, false).await;
        let (writers, mut sessions) = mpsc::unbounded_channel();
        let (_fail, lost) = mpsc::unbounded_channel();
        let (progress, mut seen) = mpsc::unbounded_channel();
        let (stop, shutdown) = watch::channel(false);
        let pipeline = RoomPipeline::new(
            &room("escritorio"),
            Source(writers, lost),
            SoftVad,
            Wake(progress),
            0.4,
        )
        .with_lab_guard_rejections(9);
        let worker = tokio::spawn(pipeline.run(
            service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ));
        let mut writer = sessions.recv().await.unwrap();
        assert_eq!(seen.recv().await, Some(None));
        let began = tokio::time::Instant::now();
        for tick in 0..=350 {
            tokio::time::sleep_until(began + Duration::from_millis(tick * 80)).await;
            feed(&mut writer, &mut seen, QUIET - ((tick % 2) as i16)).await;
        }
        for level in [QUIET; 16]
            .into_iter()
            .chain([1024; 4])
            .chain([TRIGGER, 1024, 1024])
            .chain([QUIET; 9])
            .chain(SOFT)
        {
            feed(&mut writer, &mut seen, level).await;
        }
        let parent = commands.next().await.unwrap().unwrap();
        assert!(parent.uncontested_wake && !parent.leading_speech_cut);
        assert!(levels(&parent).ends_with(&SOFT));
        for _ in 0..gap {
            feed(&mut writer, &mut seen, QUIET).await;
        }
        let snapshot = || async {
            let m = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            assert_eq!(m.microphones[0].recoveries, 0);
            m.microphones[0].wake.unwrap()
        };
        let prior = snapshot().await;
        tokio::time::sleep_until(began + Duration::from_millis(29100)).await;
        // A strong frame arrives before the guard reopens. It is
        // retained, but cannot start its own segment yet.
        for level in [SPEECH, QUIET, QUIET, QUIET] {
            feed(&mut writer, &mut seen, level).await;
        }
        let blocked = snapshot().await;
        assert_eq!(
            blocked.guard_cooldown_voice_frames,
            prior.guard_cooldown_voice_frames + 1
        );
        assert_eq!(blocked.guard_strict_frames, 0);
        tokio::time::sleep_until(began + Duration::from_millis(30200)).await;
        for level in [SPEECH; 6].into_iter().chain([QUIET; 10]) {
            feed(&mut writer, &mut seen, level).await;
        }
        let child = commands.next().await.unwrap().unwrap();
        let final_counts = snapshot().await;
        assert_eq!(final_counts.guard_strict_voice_frames, 6);
        assert_eq!(child.kind(), UtteranceKind::FollowUp);
        assert_eq!(child.follow_up_of, parent.utterance_id);
        assert_eq!(
            levels(&child),
            [&[SPEECH, QUIET, QUIET, QUIET][..], &[SPEECH; 6]].concat()
        );
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        assert!(commands.next().now_or_never().is_none());
        child.leading_speech_cut
    }
    let got = tokio::time::timeout(Duration::from_secs(42), async {
        tokio::join!(replay_cooldown(5), replay_cooldown(7), replay_cooldown(8))
    })
    .await
    .unwrap();
    assert_eq!(got, (true, true, false));
}
