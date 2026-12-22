//! The only inputs to this module are synthetic. Check admission order,
//! immutable originals, domain separation, expiry, retry and page shape.
#![allow(clippy::unwrap_used)]
use super::*;
use crate::pipeline::review::{ACTIVE_RPC, Purpose, Work};
use nexa_proto::v1::ChannelComparison;

pub(super) fn paired(id: u64, kind: K) -> AudioUtterance {
    let mut u = clip(id, 12_000, kind);
    u.pcm_f32le = 0.0625_f32.to_le_bytes().repeat(32_000);
    let energy = 2048_u64.pow(2) * 1280;
    u.channels = Some(ChannelComparison {
        live_channel: Some(0),
        voice_frames: 15,
        background_frames: 10,
        energy: vec![energy * 25; 2],
        voice_energy: vec![energy * 15; 2],
        background_energy: vec![energy * 10; 2],
        clipped_samples: vec![0; 2],
        zero_frames: vec![0; 2],
    });
    u
}

pub(super) fn insert(a: &mut Archive, u: &AudioUtterance) {
    assert!(a.insert(
        0,
        1_000,
        u,
        14_000,
        (u.kind() == K::Ambient).then_some(speech(&[]))
    ));
    let expiry = a.rows.back().unwrap().deadline;
    let Work { purpose, id, .. } = a.next_work("es", 14_000, expiry).unwrap();
    assert!(matches!(purpose, Purpose::Transcript));
    a.finish(id, Err(Failure::Operation));
    let next = a.next_work("es", 14_000, expiry).unwrap();
    assert_eq!(next.id, id);
    assert!(matches!(next.purpose, Purpose::Comparison));
    a.finish_comparison(id, Err(Failure::Operation));
}

pub(super) fn take(a: &mut Archive) -> (u64, SignalTicket, TranscribeRequest) {
    let expiry = a.rows.front().unwrap().deadline;
    let Work { id, purpose, input } = a.next_work("es", 14_000, expiry).unwrap();
    let Purpose::Signal(t) = purpose else {
        panic!("signal trial expected");
    };
    assert!(a.signal_current(id, t, 14_000));
    (id, t, input)
}

pub(super) fn result(text: &str) -> TranscribeResponse {
    TranscribeResponse {
        model_id: "whisper-v3-turbo".into(),
        ..response(text)
    }
}

pub(super) fn page(a: &mut Archive) -> Value {
    let mut p = a.page(0, "living", 0, 14_000).unwrap();
    Archive::preview(&mut p, "living").unwrap();
    p
}

#[test]
fn pending_signal_trials_progress_during_a_conversation_backlog() {
    let mut a = Archive::new().unwrap();
    insert(&mut a, &paired(1, K::Command));
    // insert() completed both primary review jobs through next_work().
    assert_eq!(a.order.passes_since_signal, 2);
    let expiry = a.rows[0].deadline;
    for n in 2..=18 {
        let u = clip(n, 13_000, K::Ambient);
        assert!(a.insert(0, 1_000, &u, 14_000, Some(speech(&[]))));
        let (id, _) = a.next("es").unwrap();
        a.finish(id, Err(Failure::Quality));
    }
    let mut slots = Vec::new();
    let mut seen = Vec::new();
    for pos in 0..20 {
        let Work { id, purpose, .. } = a.next_work("es", 14_000, expiry).unwrap();
        match purpose {
            Purpose::Signal(t) => {
                assert_eq!(id, 1);
                slots.push(pos);
                a.finish_signal(id, t, Ok(&result("Nexa")));
            }
            Purpose::Comparison => {
                seen.push(id);
                a.finish_comparison(id, Err(Failure::Quality));
            }
            _ => panic!("already checked"),
        }
    }
    assert_eq!(seen, (2..=18).collect::<Vec<_>>());
    assert_eq!(slots, [0, 3, 6]);
}

#[test]
fn pending_signal_trials_open_at_most_one_sealed_slot_per_pass() {
    let mut a = Archive::new().unwrap();
    insert(&mut a, &paired(1, K::Command));
    let expiry = a.rows[0].deadline;
    // Simulate a blob that cannot be authenticated without keeping or
    // inspecting the previous key. No other profile was attempted.
    a.cipher = Cipher::new().unwrap();
    assert!(a.next_work("es", 14_000, expiry).is_none());
    let card = &page(&mut a)["rows"][0]["signal_trials"];
    assert_eq!(card["neutral"], unavailable("storage"));
    assert_eq!(card["peak"]["status"], "pending");
    assert_eq!(card["hp100"]["status"], "pending");
}

fn unavailable(failure: &str) -> Value {
    json!({"status":"unavailable","failure":failure,"text":null,"guess":null})
}

#[test]
fn failures_stay_on_the_affected_profile_without_exposing_rejected_text() {
    let mut a = Archive::new().unwrap();
    insert(&mut a, &paired(1, K::Command));
    let (id, ticket, _) = take(&mut a);
    a.finish_signal(id, ticket, Err(Failure::Operation));
    let (_, ticket, _) = take(&mut a);
    a.finish_signal(id, ticket, Err(Failure::Timeout));
    let (_, ticket, _) = take(&mut a);
    a.finish_signal(id, ticket, Ok(&response("Modelo ajeno")));
    assert_eq!(
        page(&mut a)["rows"][0]["signal_trials"],
        json!({"neutral":unavailable("operation"),"peak":unavailable("timeout"),"hp100":unavailable("quality")})
    );
}

#[test]
fn an_unreadable_result_never_discloses_text_or_guess_or_changes_the_original() {
    let mut a = Archive::new().unwrap();
    insert(&mut a, &paired(1, K::Command));
    let (id, ticket, _) = take(&mut a);
    a.finish_signal(id, ticket, Ok(&result("Nexa, apagá la luz")));
    let before = page(&mut a)["rows"][0]["signal_trials"].clone();
    assert_eq!(before["neutral"]["status"], "done");
    let key = std::mem::replace(&mut a.cipher, Cipher::new().unwrap());
    let trials = &page(&mut a)["rows"][0]["signal_trials"];
    assert_eq!(trials["neutral"], unavailable("storage"));
    assert_eq!(trials["peak"], before["peak"]);
    a.cipher = key;
    assert_eq!(page(&mut a)["rows"][0]["signal_trials"], before);
}

#[test]
fn pending_signal_trials_need_not_wait_for_ineligible_comparisons() {
    for limit in ["window", "wall", "monotonic"] {
        let mut a = Archive::new().unwrap();
        insert(&mut a, &paired(1, K::Command));
        let mut expiry = a.rows[0].deadline;
        assert!(a.insert(0, 1_000, &paired(2, K::Command), 14_000, None));
        let work = a.next_work("es", 14_000, expiry).unwrap();
        assert_eq!(work.id, 2);
        assert!(matches!(work.purpose, Purpose::Transcript));
        a.finish(work.id, Err(Failure::Quality));
        // A comparison needs 18 s. A signal trial needs only two.
        let short = Instant::now() + Duration::from_secs(9);
        match limit {
            "window" => expiry = short,
            "wall" => a.rows[1].until = 23_000,
            _ => a.rows[1].deadline = short,
        }
        let ambient = clip(3, 13_000, K::Ambient);
        assert!(a.insert(0, 1_000, &ambient, 14_000, Some(speech(&[]))));
        let work = a.next_work("es", 14_000, expiry).unwrap();
        assert_eq!(work.id, 1, "{limit}");
        assert!(matches!(work.purpose, Purpose::Signal(_)));
        assert!(a.rows[1].comparison.check == Check::Ready);
        assert!(a.rows[2].check == Check::Ready);
    }
}

#[test]
fn pending_signal_trials_give_way_to_fresh_requests_but_share_ambient_slots() {
    let mut a = Archive::new().unwrap();
    insert(&mut a, &paired(1, K::Command));
    let expiry = a.rows[0].deadline;
    for n in 2..=8 {
        let u = clip(n, 13_000, K::Ambient);
        assert!(a.insert(0, 1_000, &u, 14_000, Some(speech(&[]))));
    }
    // A new request still receives both existing passes before the optional views.
    insert(&mut a, &paired(9, K::MultiRateWake));
    let (id, t, _) = take(&mut a);
    assert_eq!(id, 1);
    a.finish_signal(id, t, Err(Failure::Interrupted));
    for n in [2, 3] {
        let work = a.next_work("es", 14_000, expiry).unwrap();
        assert_eq!(work.id, n);
        assert!(matches!(work.purpose, Purpose::Transcript));
        a.finish(n, Err(Failure::Operation));
    }
    // Retries yield to never-attempted profiles, including other commands.
    let (id, _, _) = take(&mut a);
    assert_eq!(id, 9);
}

// Compare the entire projection at one instant, including the remaining TTL.
#[tokio::test(start_paused = true)]
async fn views_are_of_one_original_and_cannot_change_the_live_record() {
    let mut a = Archive::new().unwrap();
    let u = paired(1, K::Command);
    insert(&mut a, &u);
    let size = a.used;
    assert!(size >= u.pcm_f32le.len() + 3 * MAX_TEXT + super::super::signal_trials::RESERVATION);
    let p = page(&mut a);
    let mut reference = p["rows"][0].clone();
    reference.as_object_mut().unwrap().remove("signal_trials");
    let items = [
        (
            "neutral",
            signal_dsp::Profile::Neutral,
            "Nexa, apagá la luz",
            "light_off",
        ),
        (
            "peak",
            signal_dsp::Profile::Peak,
            "Nexa, prendé la luz",
            "light_on",
        ),
        (
            "hp100",
            signal_dsp::Profile::Hp100,
            "Nexa, ¿qué hora es?",
            "time",
        ),
    ];
    for (name, profile, text, intent) in items {
        let (id, mut token, mut input) = take(&mut a);
        assert!(a.next_signal(14_000, a.rows[0].deadline).is_none());
        assert_eq!(input.pcm_f32le, u.pcm_f32le);
        assert!(token.prepare(&mut input));
        assert_eq!(
            input,
            TranscribeRequest {
                pcm_f32le: signal_dsp::render(&u.pcm_f32le, profile).unwrap(),
                mode: SttMode::SignalTrial.into(),
                include_trial_voice: true,
                sample_rate: 16_000,
                beam_size: 5,
                language: "es".into(),
                ..Default::default()
            }
        );
        let views = page(&mut a)["rows"][0]["signal_trials"].clone();
        assert_eq!(
            views[name],
            json!({"text":null,"guess":null,"status":"pending"})
        );
        a.finish_signal(id, token, Ok(&result(text)));
        let p = page(&mut a);
        let view = &p["rows"][0]["signal_trials"][name];
        assert_eq!(view["status"], "done");
        assert!(view.get("failure").is_none());
        assert_eq!(view["text"], text);
        assert_eq!(view["guess"]["intent"], intent);
        if name != "hp100" {
            assert_eq!(view["guess"]["target"], "living");
        }
        let mut row = p["rows"][0].clone();
        row.as_object_mut().unwrap().remove("signal_trials");
        assert_eq!(row, reference);
        assert_eq!(a.used, size);
    }
    assert!(a.next_work("es", 14_000, a.rows[0].deadline).is_none());
    let p = page(&mut a);
    a.forget(&u.utterance_id);
    assert!(a.rows.is_empty() && a.used == 0 && !a.visible(&p));
}

#[test]
fn both_expiries_apply_and_a_retry_cannot_complete_an_older_slot() {
    let mut a = Archive::new().unwrap();
    insert(&mut a, &paired(1, K::MultiRateWake));
    let deadline = a.rows[0].deadline;
    let end = a.rows[0].until;
    assert!(a.next_signal(end - 2_000, deadline).is_none());
    assert!(a.next_signal(14_000, Instant::now() + ACTIVE_RPC).is_none());
    let (id, old, _) = take(&mut a);
    assert!(!a.signal_current(id, old, end - 2_000));
    a.finish_signal(id, old, Err(Failure::Interrupted));
    assert_eq!(
        page(&mut a)["rows"][0]["signal_trials"]["neutral"],
        json!({"text":null,"guess":null,"status":"pending"})
    );
    let (_, current, _) = take(&mut a);
    assert!(!a.signal_current(id, old, 14_000));
    a.finish_signal(id, old, Ok(&result("stale")));
    assert!(a.signal_current(id, current, 14_000));
    a.finish_signal(id, current, Err(Failure::Busy));
    let (_, last, _) = take(&mut a);
    a.finish_signal(id, last, Err(Failure::Interrupted));
    let p = page(&mut a);
    assert_eq!(
        p["rows"][0]["signal_trials"]["neutral"],
        unavailable("interrupted")
    );
    let (_, next, _) = take(&mut a);
    assert!(a.purge(end));
    a.finish_signal(id, next, Ok(&result("late")));
    assert!(!a.visible(&p) && a.used == 0 && a.rows.is_empty());
}

#[test]
fn reject_ineligible_sources_missing_pairs_malformed_views_and_unexpected_models() {
    let mut a = Archive::new().unwrap();
    for (i, kind) in [K::Ambient, K::FollowUp, K::RecoveredCommand, K::Command]
        .into_iter()
        .enumerate()
    {
        let mut u = paired(i as u64, kind);
        u.leading_speech_cut = kind == K::Ambient;
        if kind == K::Command {
            u.channels = None;
        }
        insert(&mut a, &u);
        // These two turns now get active-only work. Even completed
        // attempts must stay invisible on the original page below.
        if matches!(kind, K::FollowUp | K::RecoveredCommand) {
            for _ in 0..3 {
                let (id, ticket, _) = take(&mut a);
                assert_eq!(id, i as u64 + 1);
                a.finish_signal(id, ticket, Err(Failure::Operation));
            }
        }
    }
    assert!(
        page(&mut a)["rows"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row.get("signal_trials").is_none())
    );
    assert!(a.next_work("es", 14_000, a.rows[0].deadline).is_none());
    for (index, (reply, failure)) in [
        (result(" \u{feff}"), "empty"),
        (result("\u{feff}palabra"), "quality"),
        (result("fin\ninicio"), "quality"),
        (result(&"á".repeat(257)), "quality"),
        (response("wrong model"), "quality"),
        (
            TranscribeResponse {
                avg_logprob: f32::NAN,
                ..result("test")
            },
            "quality",
        ),
    ]
    .iter()
    .enumerate()
    {
        let mut a = Archive::new().unwrap();
        let mut u = paired(index as u64, K::Command);
        u.ambiguous_source = true;
        insert(&mut a, &u);
        let (id, mut token, mut input) = take(&mut a);
        input.pcm_f32le[0] = 1;
        assert!(!token.prepare(&mut input) && input.pcm_f32le.is_empty());
        a.finish_signal(id, token, Err(Failure::Quality));
        let (_, token, _) = take(&mut a);
        a.finish_signal(id, token, Ok(reply));
        let (_, token, _) = take(&mut a);
        a.finish_signal(id, token, Ok(&result("Nexa, apagá la luz")));
        let views = page(&mut a)["rows"][0]["signal_trials"].clone();
        assert_eq!(views["neutral"], unavailable("quality"));
        assert_eq!(views["peak"], unavailable(failure));
        assert_eq!(views["hp100"]["status"], "done");
        assert!(views["hp100"]["guess"]["target"].is_null());
    }
}

#[test]
fn rw191_model_identity_applies_even_to_blank_signal_trials() {
    for text in ["", " \u{feff} "] {
        let mut archive = Archive::new().unwrap();
        insert(&mut archive, &paired(1, K::Command));
        for model in ["whisper-v3-turbo", "", "different"] {
            let (id, ticket, _) = take(&mut archive);
            let reply = TranscribeResponse {
                model_id: model.into(),
                text: text.into(),
                no_speech_prob: 1.0,
                ..Default::default()
            };
            archive.finish_signal(id, ticket, Ok(&reply));
        }
        let page = archive
            .private_page(0, "living", 0, 14_000, Detail::Quality)
            .unwrap();
        let views = &page["rows"][0]["signal_trials"];
        assert_eq!(views["neutral"], unavailable("empty"));
        let mut invalid = unavailable("quality");
        invalid["quality"] = json!(8);
        for name in ["peak", "hp100"] {
            assert_eq!(views[name], invalid);
        }
    }
}

#[test]
fn rw191_trial_size_scores_and_replay_bounds_are_independent() {
    let full = "á".repeat(256);
    let too_long = format!("{full}x");
    assert_eq!((full.len(), too_long.len()), (512, 513));
    let excess_spaces = " ".repeat(513);
    for (text, score, code) in [
        (full.as_str(), -0.3, None),
        (full.as_str(), -1.2, Some(2)),
        (too_long.as_str(), -0.3, Some(8)),
        (excess_spaces.as_str(), -0.3, Some(8)),
        (too_long.as_str(), -1.2, Some(8)),
        ("a\0b", -0.3, Some(8)),
        ("a\0b", -1.2, Some(8)),
    ] {
        // The 2 s fixture has 25 frames and the detector has a 10-frame tail.
        for (edge, outside) in [(1, 0), (35, 36)] {
            let mut archive = Archive::new().unwrap();
            insert(&mut archive, &paired(1, K::Command));
            for (primary_frame, probe_frame) in [(edge, edge), (outside, edge), (edge, outside)] {
                let (id, mut ticket, mut input) = take(&mut archive);
                assert!(ticket.prepare(&mut input));
                let reply = TranscribeResponse {
                    avg_logprob: score,
                    wake_replay: Some(nexa_proto::v1::WakeReplay {
                        recipe: "oww-p12-v1".into(),
                        primary_frame,
                        probe_frame,
                        primary_peak: Some(0.0),
                        probe_peak: Some(0.0),
                        ..Default::default()
                    }),
                    ..result(text)
                };
                archive.finish_signal(id, ticket, Ok(&reply));
            }
            let page = archive
                .private_page(0, "living", 0, 14_000, Detail::Quality)
                .unwrap();
            for name in ["neutral", "peak", "hp100"] {
                let view = &page["rows"][0]["signal_trials"][name];
                if name == "neutral" {
                    assert_eq!(
                        view["replay"],
                        serde_json::json!({
                            "primary_peak": 0.0, "probe_peak": 0.0,
                            "primary_ms": edge * 80, "probe_ms": edge * 80
                        })
                    );
                } else {
                    assert!(view.get("replay").is_none());
                }
                if let Some(mask) = code {
                    assert_eq!(view["status"], "unavailable");
                    assert_eq!(view["failure"], "quality");
                    assert_eq!(view["quality"], mask);
                    assert_eq!(view.get("text"), Some(&Value::Null));
                } else {
                    assert_eq!(view["status"], "done");
                    assert_eq!(view["text"].as_str(), Some(text));
                    assert!(view.get("failure").is_none() && view.get("quality").is_none());
                }
            }
        }
    }
}
