//! Terminal signal text can be unavailable even after a valid replay.
//! Affect only the old conversations, never the two fresh clips.
use super::*;

tokio::task_local! { pub(super) static TRIAL: Arc<Review>; }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    Empty,
    Quality(u8),
    TooLong,
    LongFiltered,
    ControlFiltered,
    BomFiltered,
    ModelText,
    ModelFiltered,
    LastFrame,
    LatePrimary,
    LateProbe,
    Blank,
    Mixed,
    MissingReplay,
    BadFrame,
    WrongModel,
    Operation,
}

impl Fault {
    pub(super) fn inject(self, reply: &mut TranscribeResponse) -> Option<Status> {
        match self {
            Self::Empty => {
                // Whisper's empty segment list.
                reply.text.clear();
                reply.no_speech_prob = 1.0;
                reply.avg_logprob = 0.0;
                reply.compression_ratio = 0.0;
            }
            Self::Quality(mask) => {
                assert!((1..=7).contains(&mask));
                if mask & 1 != 0 {
                    reply.no_speech_prob = 0.9;
                }
                if mask & 2 != 0 {
                    reply.avg_logprob = -1.2;
                }
                if mask & 4 != 0 {
                    reply.compression_ratio = 2.5;
                }
            }
            // This passes the transport limit. The trial rejects it *after*
            // validating replay, so a replay alone cannot clear RC1 code 8.
            Self::TooLong => reply.text = "a".repeat(513),
            Self::LongFiltered => {
                reply.text = "a".repeat(513);
                reply.no_speech_prob = 0.9;
            }
            Self::ControlFiltered | Self::BomFiltered => {
                reply.text.push(if self == Self::ControlFiltered {
                    '\n'
                } else {
                    '\u{feff}'
                });
                reply.avg_logprob = -1.2;
            }
            Self::ModelText | Self::ModelFiltered => {
                assert!(!reply.text.is_empty());
                reply.model_id = "wrong-model".into();
                if self == Self::ModelFiltered {
                    reply.compression_ratio = 2.5;
                }
            }
            Self::LastFrame | Self::LatePrimary | Self::LateProbe => {
                // 1,600 ms includes 20 original frames. Replay allows 10 more.
                assert_eq!(OLD.ms, 1600);
                let replay = reply.wake_replay.as_mut().unwrap();
                replay.primary_frame = 30 + u32::from(self == Self::LatePrimary);
                replay.probe_frame = 30 + u32::from(self == Self::LateProbe);
                reply.no_speech_prob = 0.9;
                reply.text = "á".repeat(256); // Exactly 512 UTF-8 bytes.
            }
            Self::Blank => {
                reply.text = " \u{feff}".into();
                reply.avg_logprob = -1.2;
            }
            Self::Mixed => {
                let (id, profile) = TRIAL.with(|review| {
                    let state = review.lock();
                    let archive = state.window.as_ref().unwrap().archive.as_ref().unwrap();
                    archive.running_synthetic_trial()
                });
                assert!((1..=HISTORY as u64).contains(&id));
                reply.no_speech_prob = 0.9;
                match profile {
                    "hp100" => reply.text = "a".repeat(513),
                    "neutral" | "peak" => (),
                    _ => panic!("unexpected trial on an old conversation"),
                }
            }
            Self::MissingReplay => {
                reply.no_speech_prob = 0.9;
                reply.wake_replay = None;
            }
            Self::BadFrame => {
                reply.no_speech_prob = 0.9;
                reply.wake_replay.as_mut().unwrap().primary_frame = 0;
            }
            Self::WrongModel => {
                reply.text.clear();
                reply.model_id = "wrong-model".into();
            }
            Self::Operation => return Some(Status::unavailable("synthetic trial failure")),
        }
        None
    }

    pub(super) fn verify(self, brain: &Brain) {
        let query = json!({
            "view":"private_review", "room_id":ROOMS[OLD.room], "before":0,
            "revision":brain.review.lock().generation, "quality_reasons":true,
        });
        let page = brain
            .review
            .transcript_page(&query.to_string(), brain.now())
            .unwrap();
        let page: Value = serde_json::from_str(&page).unwrap();
        let rows = page["rows"].as_array().unwrap();
        assert_eq!(rows.len(), HISTORY);
        let (cause, code, replay) = match self {
            Self::Empty | Self::Blank => ("empty", None, true),
            Self::Quality(mask) => ("quality", Some(mask), true),
            Self::TooLong | Self::LongFiltered | Self::ControlFiltered | Self::BomFiltered => {
                ("quality", Some(8), true)
            }
            Self::ModelText | Self::ModelFiltered | Self::WrongModel => ("quality", Some(8), false),
            Self::LastFrame | Self::Mixed => ("quality", Some(1), true),
            Self::LatePrimary | Self::LateProbe | Self::MissingReplay | Self::BadFrame => {
                ("quality", Some(1), false)
            }
            Self::Operation => ("operation", None, false),
        };
        for row in rows {
            assert_eq!(row["kind"], "conversation");
            assert_eq!(row["check"], "done");
            assert_eq!(row["evaluation"]["status"], "done");
            let views = &row["signal_trials"];
            assert_eq!(views.as_object().unwrap().len(), 3);
            for name in ["neutral", "peak", "hp100"] {
                let view = &views[name];
                assert_eq!(view["status"], "unavailable");
                assert_eq!(view.get("text"), Some(&Value::Null));
                assert_eq!(view["failure"], cause);
                assert_eq!(view["replay"].is_object(), replay);
                let expected = if self == Self::Mixed && name == "hp100" {
                    Some(8)
                } else {
                    code
                };
                assert_eq!(
                    view.get("quality"),
                    expected.map(Value::from).as_ref(),
                    "{self:?} {name}"
                );
                if self == Self::LastFrame {
                    assert_eq!(view["replay"]["primary_ms"], 2400);
                    assert_eq!(view["replay"]["probe_ms"], 2400);
                }
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rw188_empty_trial_with_replay_does_not_block_other_rooms() -> Result<(), BrainError> {
    let calls = observe_history(History::Trial(Fault::Empty), 14_000, false).await?;
    assert_eq!(calls, [2, 2, 7], "second, CPU and signal calls at 45 s");
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw188_filtered_trial_with_replay_allows_progress_before_eviction() -> Result<(), BrainError>
{
    let history = History::Trial(Fault::Quality(1));
    let calls = [
        observe_history(history, 18_000, false).await?,
        observe_history(history, 18_000, true).await?,
    ];
    assert_eq!(calls, [[2, 2, 7]; 2], "at 45 s without and with pressure");
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw188_all_filter_combinations_remain_failed_but_settled() -> Result<(), BrainError> {
    for mask in 2..=7 {
        let calls = observe_history(History::Trial(Fault::Quality(mask)), 14_000, false).await?;
        assert_eq!(calls, [2, 2, 7], "mask {mask}");
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw188_invalid_or_unverified_trials_keep_the_full_reservation() -> Result<(), BrainError> {
    for fault in [
        Fault::TooLong,
        Fault::MissingReplay,
        Fault::BadFrame,
        Fault::WrongModel,
        Fault::Operation,
    ] {
        let calls = observe_history(History::Trial(fault), 14_000, false).await?;
        assert_eq!(calls, [2, 0, 0], "{fault:?}");
    }
    Ok(())
}

async fn strict(fault: Fault) -> Result<(), BrainError> {
    let calls = observe_history(History::Trial(fault), 14_000, false).await?;
    assert_eq!(calls, [2, 0, 0], "{fault:?}");
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw190_oversized_trial_keeps_rc1_8_even_with_bad_speech() -> Result<(), BrainError> {
    strict(Fault::TooLong).await?;
    strict(Fault::LongFiltered).await
}

#[tokio::test(start_paused = true)]
async fn rw190_controls_override_bad_logprob_but_blanks_stay_empty() -> Result<(), BrainError> {
    let calls = observe_history(History::Trial(Fault::Blank), 14_000, false).await?;
    assert_eq!(calls, [2, 2, 7]);
    strict(Fault::ControlFiltered).await?;
    strict(Fault::BomFiltered).await
}

#[tokio::test(start_paused = true)]
async fn rw190_wrong_model_with_nonempty_text_never_credits_replay() -> Result<(), BrainError> {
    strict(Fault::ModelText).await?;
    strict(Fault::ModelFiltered).await
}

#[tokio::test(start_paused = true)]
async fn rw190_replay_bound_is_independent_of_quality_code() -> Result<(), BrainError> {
    let calls = observe_history(History::Trial(Fault::LastFrame), 14_000, false).await?;
    assert_eq!(calls, [2, 2, 7]);
    strict(Fault::LatePrimary).await?;
    strict(Fault::LateProbe).await
}

#[tokio::test(start_paused = true)]
async fn rw190_one_malformed_sibling_blocks_the_exception() -> Result<(), BrainError> {
    strict(Fault::Mixed).await
}
