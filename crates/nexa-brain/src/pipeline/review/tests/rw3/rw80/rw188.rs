//! Terminal signal text can be unavailable even after a valid replay.
//! Affect only the old conversations, never the two fresh clips.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    Empty,
    Quality(u8),
}

impl Fault {
    pub(super) fn inject(self, reply: &mut TranscribeResponse) {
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
        }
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
                assert!(view["replay"].is_object());
                match self {
                    Self::Empty => {
                        assert_eq!(view["failure"], "empty");
                        assert!(view.get("quality").is_none());
                    }
                    Self::Quality(mask) => {
                        assert_eq!(view["failure"], "quality");
                        assert_eq!(view["quality"], mask);
                    }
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
