//! TS48. Synthetic turns through the same private page decoder as the route.
use super::{
    Value,
    ambient::ambient,
    json,
    levels::{constant, measured},
    paired_windows, replay,
};
use crate::routes::voices::private::{Panel, page_for_panel};

const KINDS: [&str; 2] = ["recovered", "follow_up"];
const PRIOR: [Panel; 8] = [
    Panel::Legacy,
    Panel::Ambient,
    Panel::Windows,
    Panel::Paired,
    Panel::Rates,
    Panel::Quality,
    Panel::Timing,
    Panel::TrialVoice,
];

pub(super) fn turn(kind: &str, frames: u32) -> Value {
    let mut row = ambient(frames);
    row["kind"] = json!(kind);
    row["evaluation"]["origin"] = json!(kind);
    row["session"] = Value::Null;
    row["admitted"] = json!(false);
    row
}

fn project(row: &Value, panel: Panel) -> Option<Value> {
    page_for_panel(json!({"rows":[row]}), "fixture", 0, 80, panel).ok()
}

fn reject(row: &Value) {
    assert!(project(row, Panel::TurnSignals).is_none());
}

fn omit(row: &mut Value, field: &str) {
    row.as_object_mut().unwrap().remove(field).unwrap();
}

#[test]
fn only_the_new_panel_can_receive_turn_trials_and_older_brains_can_omit_them() {
    for kind in KINDS {
        let mut row = turn(kind, 25);
        for panel in PRIOR {
            assert!(project(&row, panel).is_none(), "{panel:?} {kind}");
        }
        omit(&mut row, "signal_trials");
        let mut older = row.clone();
        omit(&mut older, "channels");
        let mut legacy = older.clone();
        omit(&mut legacy["evaluation"], "origin");
        for row in [row, older, legacy] {
            for panel in PRIOR.into_iter().chain([Panel::TurnSignals]) {
                assert_eq!(project(&row, panel), Some(json!({"rows":[row]})));
            }
        }
    }
}

#[test]
fn turns_require_a_matching_origin_and_one_to_eighty_seven_whole_frames() {
    for kind in KINDS {
        for frames in 1..=87 {
            let mut row = turn(kind, frames);
            row["channels"]["live_channel"] = json!(frames % 2);
            row["admitted"] = json!(frames % 3 == 0);
            assert_eq!(
                project(&row, Panel::TurnSignals),
                Some(json!({"rows":[row]}))
            );
            row["duration_ms"] = json!(frames * 80 + 1);
            reject(&row);
        }
        for frames in [0, 88, 150] {
            reject(&turn(kind, frames));
        }
        let row = turn(kind, 25);
        // An ordinary segment can be viewed before Brain annotates it.
        // A rehearsal explicitly starts with false, never an implicit grant.
        let mut pending = row.clone();
        pending["admitted"] = Value::Null;
        assert_eq!(
            project(&pending, Panel::TurnSignals),
            Some(json!({"rows":[pending]}))
        );
        pending["evaluation"]["primary_status"] = json!("pending");
        reject(&pending);
        for origin in [
            "recovered",
            "follow_up",
            "ambient",
            "incomplete",
            "direct",
            "ambiguous",
            "cut",
            "secondary",
        ] {
            if origin != kind {
                let mut bad = row.clone();
                bad["evaluation"]["origin"] = json!(origin);
                reject(&bad);
            }
        }
        let mut missing = row.clone();
        omit(&mut missing["evaluation"], "origin");
        reject(&missing);
        for key in [
            "channels",
            "voice",
            "session",
            "text",
            "alternative",
            "admitted",
        ] {
            let mut bad = row.clone();
            omit(&mut bad, key);
            reject(&bad);
        }
        for (path, value) in [
            ("/evaluation/origin", json!({(kind):null})),
            ("/channels", Value::Null),
            ("/channels", json!([])),
            ("/channels/live_channel", json!(2)),
            ("/channels/frames", json!(24)),
            ("/channels/voice_frames", json!(26)),
            ("/channels/zero_frames", json!([0, 26])),
            ("/admitted", json!(1)),
            ("/admitted", json!("false")),
            ("/continues", json!(true)),
            ("/interrupted", json!(true)),
            ("/evaluation/first", json!([false, "unknown", null, null])),
        ] {
            let mut bad = row.clone();
            *bad.pointer_mut(path).unwrap() = value;
            reject(&bad);
        }
    }
}

#[test]
fn each_turn_binds_exactly_three_live_readings_to_their_own_evidence() {
    for kind in KINDS {
        let mut row = measured(turn(kind, 25), 2000, constant(32000, 197));
        let mut reading = row["signal_trials"]["neutral"].clone();
        reading["trial_voice"] = json!({"frames":25,"voiced":10,"strong":8,"longest":5});
        for profile in ["neutral", "peak", "hp100"] {
            row["signal_trials"][profile] = reading.clone();
        }
        assert_eq!(
            project(&row, Panel::TurnSignals),
            Some(json!({"rows":[row]}))
        );
        for profile in ["neutral", "peak", "hp100"] {
            let mut missing = row.clone();
            omit(&mut missing["signal_trials"], profile);
            reject(&missing);
            for field in ["replay", "levels", "guess"] {
                let mut bad = row.clone();
                omit(&mut bad["signal_trials"][profile], field);
                reject(&bad);
            }
            for (path, value) in [
                ("/levels/samples", json!(31999)),
                ("/trial_voice/frames", json!(24)),
                ("/replay/primary_ms", json!(79)),
                ("/guess", json!([true, "brightness", "hall", 40])),
            ] {
                let mut bad = row.clone();
                *bad["signal_trials"][profile].pointer_mut(path).unwrap() = value;
                reject(&bad);
            }
        }
        for extra in ["other_neutral", "unknown"] {
            for value in [reading.clone(), Value::Null] {
                let mut bad = row.clone();
                bad["signal_trials"][extra] = value;
                reject(&bad);
            }
        }
        for path in [
            "",
            "/evaluation",
            "/signal_trials",
            "/signal_trials/neutral",
            "/signal_trials/peak/guess",
        ] {
            let mut bad = row.clone();
            bad.pointer_mut(path).unwrap()["turn_signals"] = json!(true);
            reject(&bad);
        }
        let mut bad = row.clone();
        bad["signal_trials"]["neutral"]["guess"]["execute"] = json!(true);
        reject(&bad);
        bad = row;
        bad["signal_trials"]["hp100"]["channel_timing"] =
            json!({"strong_at_zero":0,"confident_halves":0,"contrast":null});
        reject(&bad);
    }
}

#[test]
fn mixed_private_page_keeps_previous_diagnostics_and_rejects_any_malformed_turn() {
    let mut command = paired_windows::row(30);
    command["index"] = json!(3);
    command["signal_trials"]["other_neutral"]["channel_timing"] =
        json!({"strong_at_zero":0,"confident_halves":0,"contrast":null});
    let mut recovered = turn("recovered", 25);
    recovered["evaluation"]["status"] = json!("unavailable");
    recovered["evaluation"]["third_failure"] = json!("quality");
    recovered["evaluation"]["third_quality"] = json!(4);
    recovered["evaluation"]["replay"] = replay();
    recovered["evaluation"]["rate_replay"] =
        json!({"peak_11":0.4,"frame_11":38,"peak_12":0.7,"frame_12":42});
    let mut follow = turn("follow_up", 1);
    follow["index"] = json!(1);
    follow["text"] = Value::Null;
    follow["evaluation"]["first"] = Value::Null;
    follow["evaluation"]["primary_status"] = json!("empty");
    let full = json!({"rows":[command,recovered,follow]});
    let decode = |doc| page_for_panel(doc, "fixture", 0, 80, Panel::TurnSignals);
    assert_eq!(decode(full.clone()).ok(), Some(full.clone()));
    for field in ["turn_signals", "signal_trials"] {
        let mut bad = full.clone();
        bad["meta"] = json!([{"hidden":{(field):null}}]);
        assert!(decode(bad).is_err());
    }
    let mut bad = full.clone();
    bad["rows"][1]["evaluation"]["replay"] = json!([0.4, 0.9, 80, 2800]);
    assert!(decode(bad).is_err());
    let mut bad = full.clone();
    bad["rows"][2]["evaluation"]["primary_status"] = json!({"empty":null});
    assert!(decode(bad).is_err());
    let mut expired = full;
    expired["rows"][2]["expires_at"] = json!(80);
    assert!(decode(expired).is_err());
}

#[test]
fn ts48_wire_brain_response_round_trips_only_through_the_negotiated_private_route() {
    use crate::routes::voices::{
        ActorContext, CommandReviewStatus, non_private_voice_projection,
        private::{READ, authorize_query, confirm, take_panel},
        projection,
    };

    // Brain asserts exact equality against Review::transcript_page, and
    // privateTurnWire.test.ts checks this same response with the panel decoder.
    let wire: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateTurnSignalsWire.json"
    )))
    .unwrap();
    let actor = ActorContext {
        subject: "fixture".into(),
        permissions: READ.iter().map(|p| *p as i32).collect(),
        lease_epoch: 4,
        ..Default::default()
    };
    for requested in [Panel::TrialVoice, Panel::TurnSignals] {
        let mut rpc = wire["request"].clone();
        let mut expected = wire["response"].clone();
        if requested == Panel::TrialVoice {
            omit(&mut rpc, "turn_signals");
            for row in expected["rows"].as_array_mut().unwrap() {
                omit(row, "signal_trials");
            }
        }
        let mut posted = rpc.clone();
        for flag in [
            "ambient_signals",
            "signal_windows",
            "paired_windows",
            "rate_replay",
        ] {
            posted[flag] = json!(true);
        }
        let panel = take_panel(&mut posted).ok().unwrap();
        assert_eq!(panel, requested);
        let (room, revision, before) = authorize_query(&actor, false, &posted).ok().unwrap();
        assert_eq!(projection(panel.rpc(&posted)).ok(), Some(rpc));
        let mut active = CommandReviewStatus {
            enabled: true,
            private_mode: true,
            revision: revision.into(),
            ..Default::default()
        };
        assert!(confirm(&actor, &actor, revision, &active).is_ok());
        let parsed = projection(expected.to_string()).ok().unwrap();
        assert_eq!(
            page_for_panel(parsed, room, before, 14, panel).ok(),
            Some(expected)
        );
        active.enabled = false;
        assert!(confirm(&actor, &actor, revision, &active).is_err());
    }

    let full = &wire["response"];
    assert!(non_private_voice_projection(full.to_string()).is_err());
    assert!(page_for_panel(full.clone(), "living", 0, 14, Panel::TrialVoice).is_err());
    let mut budget = full.clone();
    budget["rows"][0]["index"] = json!(3);
    omit(&mut budget["rows"][0], "signal_trials");
    assert_eq!(
        page_for_panel(budget.clone(), "living", 0, 14, Panel::TurnSignals).ok(),
        Some(budget)
    );
    // Each row is valid in isolation. One expired or cross-wired row vetoes the entire page.
    assert!(page_for_panel(full.clone(), "living", 0, 86_350, Panel::TurnSignals).is_err());
    let mut mixed = full.clone();
    mixed["rows"][1]["evaluation"]["origin"] = full["rows"][0]["kind"].clone();
    assert!(page_for_panel(mixed, "living", 0, 14, Panel::TurnSignals).is_err());
}
