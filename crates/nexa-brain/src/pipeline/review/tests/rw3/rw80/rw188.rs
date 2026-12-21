//! Terminal signal text can be unavailable even after a valid replay.
//! Affect only the old conversations, never the two fresh clips.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    Empty,
    Quality(u8),
    TooLong,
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
            Self::Empty => ("empty", None, true),
            Self::Quality(mask) => ("quality", Some(mask), true),
            Self::TooLong => ("quality", Some(8), true),
            Self::MissingReplay | Self::BadFrame => ("quality", Some(1), false),
            Self::WrongModel => ("empty", None, false),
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
                assert_eq!(view.get("quality"), code.map(Value::from).as_ref());
                assert_eq!(view["replay"].is_object(), replay);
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
