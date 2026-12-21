//! Keep the old conversations' RPC schedule constant. Vary a reading
//! (RW103) or the results of their assigned signal trials (RW188).
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum History {
    Clean,
    EmptySecond,
    NoSpeechThird,
    MalformedThird,
    WrongModel,
    Trial(rw188::Fault),
}

impl History {
    pub(super) fn adjust(self, mode: SttMode, samples: usize, result: &mut TranscribeResponse) {
        match mode {
            SttMode::Ambient if self == Self::EmptySecond && OLD.matches(1, samples) => {
                result.text.clear();
            }
            SttMode::Review if OLD.matches(CPU, samples) => match self {
                Self::NoSpeechThird => result.no_speech_prob = 0.99,
                Self::MalformedThird => result.no_speech_prob = f32::NAN,
                Self::WrongModel => result.model_id = "wrong-model".into(),
                _ => (),
            },
            _ => (),
        }
    }

    // Verify the real classification once, before advancing to the expiry
    // boundaries. No page reader participates in retiring the old rows.
    pub(super) fn verify_rejections(self, brain: &Brain) {
        let (stage, reason, quality) = match self {
            Self::Clean => return,
            Self::Trial(fault) => return fault.verify(brain),
            Self::EmptySecond => ("second", "empty", Value::Null),
            Self::NoSpeechThird => ("third", "quality", json!(1)),
            Self::MalformedThird => ("third", "quality", json!(8)),
            Self::WrongModel => ("third", "operation", Value::Null),
        };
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
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["index"], HISTORY - i);
            let e = &row["evaluation"];
            assert_eq!(e[format!("{stage}_failure")], reason);
            let code = e.get(format!("{stage}_quality"));
            assert_eq!(code, (!quality.is_null()).then_some(&quality));
            let (status, rejected) = if self == Self::EmptySecond {
                (&row["check"], row.get("alternative"))
            } else {
                (&e["status"], e.get("text"))
            };
            assert_eq!(status, "unavailable");
            assert_eq!(rejected, Some(&Value::Null));
        }
    }

    // A rejected text stays failed, including after retirement. Every old
    // row still has all its own signal trials. Count new completions apart.
    pub(super) fn check(self, rows: &v1::ArchiveWorkRows, old: u32, new_done: u32) {
        let rejected = if self == Self::Clean { 0 } else { old };
        let second = if self == Self::EmptySecond { old } else { 0 };
        let trials = if matches!(self, Self::Trial(_)) {
            old
        } else {
            0
        };
        assert_eq!(rows.any_failed, rejected);
        assert_eq!(rows.recheck_failed, second);
        assert_eq!(rows.comparison_failed, rejected - second - trials);
        assert_eq!(rows.trials_failed, trials);
        assert_eq!(rows.trials_completed, old - trials + new_done);
        assert_eq!(rows.completed_with_trials, old - rejected + new_done);
    }
}

#[tokio::test(start_paused = true)]
async fn rw103_malformed_or_wrong_model_keeps_the_reservation() -> Result<(), BrainError> {
    for history in [History::MalformedThird, History::WrongModel] {
        assert_eq!(observe_history(history, 14_000, false).await?, [2, 0, 0]);
        assert_eq!(observe_history(history, 18_000, true).await?, [2, 0, 0]);
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw103_empty_second_allows_new_comparisons_and_trials() -> Result<(), BrainError> {
    let counts = observe_history(History::EmptySecond, 14_000, false).await?;
    assert_eq!(counts, [2, 2, 7], "second, CPU and signal calls at 45 s");
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw103_filtered_third_allows_progress_before_eviction() -> Result<(), BrainError> {
    let counts = [
        observe_history(History::NoSpeechThird, 18_000, false).await?,
        observe_history(History::NoSpeechThird, 18_000, true).await?,
    ];
    assert_eq!(counts, [[2, 2, 7]; 2], "at 45 s without and with pressure");
    Ok(())
}
