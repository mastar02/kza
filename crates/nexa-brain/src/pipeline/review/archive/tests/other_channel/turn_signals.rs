//! Synthetic active-channel trials for a recovered turn or a follow-up.
use super::*;
use crate::pipeline::review::archive::signal_trials::{RESERVATION, Series};
use nexa_proto::v1::TrialVoice;

const TURNS: [(K, &str); 2] = [
    (K::RecoveredCommand, "recovered"),
    (K::FollowUp, "follow_up"),
];

fn projected(a: &mut Archive, detail: Detail) -> Value {
    let mut doc = a.private_page(0, "living", 0, NOW, detail).unwrap();
    Archive::preview(&mut doc, "living").unwrap();
    doc["rows"][0].take()
}

#[tokio::test(start_paused = true)]
async fn turn_signals_only_use_the_active_crop_and_preserve_origin_and_rejections() {
    for (kind, origin) in TURNS {
        let mut a = Archive::new().unwrap();
        let (mut u, opposite) = pair(1, 1, 2);
        u.kind = kind.into();
        if kind == K::FollowUp {
            u.follow_up_of = "parent".into();
        }
        insert(&mut a, &u);
        let original = projected(&mut a, Detail::TrialVoice);
        assert_eq!(original["kind"], origin);
        assert_eq!(original.get("admitted"), Some(&Value::Null));
        assert_eq!(original["evaluation"]["origin"], origin);
        assert!(original.get("signal_trials").is_none());
        let bytes = a.used;
        let mut before = CommandReviewStatus::default();
        a.summarize(&mut before);
        assert!(a.other_request(0, &u, NOW).is_none());
        assert!(!a.attach_other(0, 1, &opposite, NOW));
        for (label, profile) in [
            ("neutral", signal_dsp::Profile::Neutral),
            ("peak", signal_dsp::Profile::Peak),
            ("hp100", signal_dsp::Profile::Hp100),
        ] {
            let (id, mut ticket, mut input) = take(&mut a);
            assert_eq!(input.pcm_f32le, u.pcm_f32le);
            assert!(input.include_trial_voice && ticket.prepare(&mut input));
            assert!(!ticket.pair_candidate());
            assert_eq!(
                input.pcm_f32le,
                signal_dsp::render(&u.pcm_f32le, profile).unwrap()
            );
            let mut reply = with_replay("Nexa, apagá la luz", 1);
            reply.wake_replay.as_mut().unwrap().trial_voice = Some(TrialVoice {
                recipe: "silero80-v1".into(),
                frames: Some(2),
                voiced: Some(2),
                strong: Some(0),
                longest: Some(0),
                bounds: None,
            });
            if label == "hp100" {
                reply.no_speech_prob = 1.0;
            }
            a.finish_signal(id, ticket, Ok(&reply));
            let row = projected(&mut a, Detail::TurnSignals);
            // An AC4 worker returning no bounds leaves the full page intact.
            assert_eq!(projected(&mut a, Detail::VoiceBounds), row);
            let view = &row["signal_trials"][label];
            assert_eq!(view["trial_voice"]["frames"], 2);
            assert_eq!(view["levels"]["samples"], FRAME * 2);
            if label == "hp100" {
                assert_eq!(view["quality"], 1);
                assert!(view["text"].is_null() && view["guess"].is_null());
            } else {
                assert_eq!(view["status"], "done");
                if kind == K::FollowUp {
                    assert_eq!(view["guess"]["target"], "living");
                } else {
                    assert!(view["guess"]["target"].is_null());
                }
            }
        }
        let mut row = projected(&mut a, Detail::TurnSignals);
        let views = row
            .as_object_mut()
            .unwrap()
            .remove("signal_trials")
            .unwrap();
        assert_eq!(views.as_object().unwrap().len(), 3);
        assert!(views.get("other_neutral").is_none());
        assert_eq!(row, original);
        assert!(a.next_work("es", NOW, a.rows[0].deadline).is_none());
        assert_eq!(a.used, bytes);
        let mut after = CommandReviewStatus::default();
        a.summarize(&mut after);
        rw23::expect_finished_trials(&mut before, false);
        assert_eq!(after, before);
        for detail in [
            Detail::Basic,
            Detail::Quality,
            Detail::ChannelTiming,
            Detail::TrialVoice,
        ] {
            assert_eq!(projected(&mut a, detail), original);
        }
    }
}

#[test]
fn turn_signals_require_a_valid_full_pair_and_correct_origin() {
    for (kind, _) in TURNS {
        for (frames, condition) in [
            (1, "ok"),
            (87, "ok"),
            (88, "long"),
            (3, "missing"),
            (3, "invalid"),
            (3, "partial"),
        ] {
            let mut a = Archive::new().unwrap();
            let (mut u, _) = pair(1, 0, frames);
            u.kind = kind.into();
            match condition {
                "missing" => u.channels = None,
                "invalid" => u.channels.as_mut().unwrap().voice_frames += 1,
                // Rounded duration is still a whole frame.
                "partial" => u.pcm_f32le.truncate(u.pcm_f32le.len() - 4),
                _ => {}
            }
            insert(&mut a, &u);
            let row = projected(&mut a, Detail::TurnSignals);
            assert_eq!(row["duration_ms"], frames * 80);
            assert_eq!(
                row["channels"].is_object(),
                matches!(condition, "ok" | "long")
            );
            assert_eq!(row.get("signal_trials").is_some(), condition == "ok");
            assert_eq!(a.rows[0].signals.is_some(), condition == "ok");
            if condition == "ok" {
                a.rows[0].origin = if kind == K::FollowUp {
                    "recovered"
                } else {
                    "follow_up"
                };
                assert!(Series::for_turn(&a.rows[0]).is_none());
                for detail in [Detail::TurnSignals, Detail::VoiceBounds] {
                    assert!(projected(&mut a, detail).get("signal_trials").is_none());
                }
            } else {
                // insert() has already completed both earlier passes.
                assert!(a.next_work("es", NOW, a.rows[0].deadline).is_none());
            }
        }
    }
}

#[test]
fn turn_signals_cost_only_the_space_left_after_ordinary_admission() {
    for (kind, _) in TURNS {
        let (mut u, _) = pair(2, 0, 1);
        u.kind = kind.into();
        let base = u.pcm_f32le.len() + 3 * MAX_TEXT + 1024;
        for spare in [0, RESERVATION - 1, RESERVATION] {
            let mut a = Archive::new().unwrap();
            let old = clip(1, 12_000, K::Command);
            assert!(a.insert(0, 1_000, &old, NOW, None));
            let prior = a.used;
            a.max_bytes = prior + base + spare;
            assert!(a.insert(0, 1_000, &u, NOW, None));
            assert_eq!((a.rows.len(), a.evicted.rows, a.skipped), (2, 0, 0));
            let enabled = spare == RESERVATION;
            assert_eq!(a.rows[1].signals.is_some(), enabled);
            let bytes = base + if enabled { RESERVATION } else { 0 };
            assert_eq!((a.rows[1].bytes, a.used), (bytes, prior + bytes));
            a.forget(&u.utterance_id);
            assert_eq!((a.rows.len(), a.used), (1, prior));
        }
    }
}

#[test]
fn turn_signals_expire_with_the_original_even_during_a_trial() {
    for (kind, _) in TURNS {
        let mut a = Archive::new().unwrap();
        let (mut u, _) = pair(1, 0, 1);
        u.kind = kind.into();
        insert(&mut a, &u);
        let (id, ticket, _) = take(&mut a);
        let expiry = a.rows[0].until;
        assert!(a.purge(expiry));
        assert!(!a.signal_current(id, ticket, NOW));
        a.finish_signal(id, ticket, Ok(&result("tardía")));
        assert!(a.rows.is_empty());
        assert_eq!(a.used, 0);
    }
}
