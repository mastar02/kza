//! AC6. Private endpoints belong only to the VAD of their own replay.
use super::super::{Levels, TrialVoice, TrialVoiceBounds};
use super::{
    Value,
    ambient::ambient,
    json,
    levels::{constant, incomplete, measured},
    paired, sample,
    turn_signals::turn,
};
use crate::routes::voices::{
    BAD_UPSTREAM,
    private::{Panel, page_for_panel},
    projection,
};
use std::collections::HashSet;

fn bounds([first, last, first_strong, last_strong]: [u32; 4]) -> Value {
    json!({"first":first, "last":last, "first_strong":first_strong, "last_strong":last_strong})
}

fn project(row: &Value, panel: Panel) -> Option<Value> {
    page_for_panel(json!({"rows":[row]}), "fixture", 0, 80, panel).ok()
}

fn reject_page(doc: Value) {
    let result = page_for_panel(doc, "fixture", 0, 80, Panel::VoiceBounds);
    assert_eq!(
        result.err().map(|error| (error.0, error.1)),
        Some((BAD_UPSTREAM.0, BAD_UPSTREAM.1)),
    );
}

fn reject(row: &Value) {
    reject_page(json!({"rows":[row]}));
}

#[test]
fn optional_for_every_eligible_origin_and_profile_but_never_sent_to_an_old_panel() {
    let mut ambiguous = paired();
    ambiguous["evaluation"]["origin"] = json!("ambiguous");
    let mut cut = sample();
    cut["evaluation"]["origin"] = json!("cut");
    let mut secondary = sample();
    secondary["evaluation"]["origin"] = json!("secondary");
    for (origin, base) in [
        ("direct", paired()),
        ("ambiguous", ambiguous),
        ("cut", cut),
        ("secondary", secondary),
        ("incomplete", incomplete()),
        ("ambient", ambient(20)),
        ("recovered", turn("recovered", 1)),
        ("follow_up", turn("follow_up", 87)),
    ] {
        assert_eq!(base["evaluation"]["origin"], origin);
        let has_other = matches!(origin, "direct" | "ambiguous");
        let trials = base["signal_trials"].as_object().unwrap();
        assert_eq!(trials.len(), if has_other { 4 } else { 3 });
        assert_eq!(trials.contains_key("other_neutral"), has_other);
        let ms = u32::try_from(base["duration_ms"].as_u64().unwrap()).unwrap();
        let frames = ms / 80;
        let mut row = measured(base, ms, constant(ms * 16, 197));
        let mut done = row["signal_trials"]["neutral"].clone();
        done["trial_voice"] = json!({"frames":frames,"voiced":1,"strong":1,"longest":1});
        for trial in row["signal_trials"].as_object_mut().unwrap().values_mut() {
            *trial = done.clone();
        }
        // Omitting the block still gives the exact previous representation.
        for panel in [Panel::TurnSignals, Panel::VoiceBounds] {
            assert_eq!(project(&row, panel), Some(json!({"rows":[row]})));
        }
        // TrialVoice already rejects recovered and follow-up trials without
        // bounds. Use TurnSignals as the discriminating control for those rows.
        let is_turn = matches!(origin, "recovered" | "follow_up");
        assert_eq!(project(&row, Panel::TrialVoice).is_some(), !is_turn);
        for key in row["signal_trials"].as_object().unwrap().keys() {
            let mut detailed = row.clone();
            detailed["signal_trials"][key]["trial_voice"]["bounds"] = bounds([frames; 4]);
            assert_eq!(
                project(&detailed, Panel::VoiceBounds),
                Some(json!({"rows":[detailed]}))
            );
            for old in [Panel::TrialVoice, Panel::TurnSignals] {
                assert!(project(&detailed, old).is_none(), "{old:?} {origin} {key}");
            }
            for required in ["levels", "replay"] {
                let mut bad = detailed.clone();
                bad["signal_trials"][key]
                    .as_object_mut()
                    .unwrap()
                    .remove(required);
                reject(&bad);
            }
            detailed["signal_trials"][key]["trial_voice"]["bounds"]["last_strong"] = json!(0);
            reject(&detailed);
        }
    }
}

#[test]
fn zero_is_observed_absence_and_endpoints_ignore_any_partial_frame() {
    for ms in [80, 159, 6960, 7000] {
        let n = ms / 80;
        for (voiced, strong, endpoints) in [
            (0, 0, [0; 4]),
            (1, 0, [n, n, 0, 0]),
            (1, 1, [n; 4]),
            (n, n, [1, n, 1, n]),
        ] {
            let mut row = measured(sample(), ms, constant(ms * 16, 197));
            row["signal_trials"]["neutral"]["trial_voice"] = json!({
                "frames":n,"voiced":voiced,"strong":strong,"longest":strong,"bounds":bounds(endpoints)
            });
            assert_eq!(
                project(&row, Panel::VoiceBounds),
                Some(json!({"rows":[row]}))
            );
            assert!(project(&row, Panel::TurnSignals).is_none());
            let mut quiet = row.clone();
            quiet["signal_trials"]["neutral"]["levels"] = constant(ms * 16, 0);
            assert_eq!(project(&quiet, Panel::VoiceBounds).is_some(), strong == 0);
            row["signal_trials"]["neutral"]["trial_voice"]["bounds"]["last"] = json!(n + 1);
            reject(&row);
        }
    }
}

#[test]
fn filtered_text_can_leave_valid_bounds_but_a_bad_second_row_rejects_the_entire_page() {
    let mut row = measured(turn("follow_up", 5), 400, constant(6400, 197));
    row["index"] = json!(1);
    let reading = &mut row["signal_trials"]["neutral"];
    reading["status"] = json!("unavailable");
    reading["text"] = Value::Null;
    reading["guess"] = Value::Null;
    reading["failure"] = json!("quality");
    reading["quality"] = json!(4);
    reading["trial_voice"] = json!({
        "frames":5,"voiced":3,"strong":1,"longest":1,"bounds":bounds([1, 5, 2, 2])
    });
    let mut page = json!({"rows":[sample(),row]});
    assert_eq!(
        page_for_panel(page.clone(), "fixture", 0, 80, Panel::VoiceBounds).ok(),
        Some(page.clone())
    );
    let mut expired = page.clone();
    expired["rows"][1]["expires_at"] = json!(80);
    reject_page(expired);
    page["rows"][1]["signal_trials"]["neutral"]["trial_voice"]["bounds"]["first"] =
        json!("synthetic-invalid-field");
    reject_page(page);
}

#[test]
fn only_complete_named_endpoints_on_the_correct_object_are_accepted() {
    let mut row = measured(paired(), 2000, constant(32000, 197));
    let edges = bounds([1, 8, 2, 4]);
    row["signal_trials"]["neutral"]["trial_voice"] = json!({
        "frames":25,"voiced":4,"strong":2,"longest":1,"bounds":edges
    });
    assert_eq!(
        project(&row, Panel::VoiceBounds),
        Some(json!({"rows":[row]}))
    );
    for path in [
        "",
        "/evaluation",
        "/channels",
        "/signal_trials",
        "/signal_trials/other_neutral",
        "/signal_trials/neutral",
        "/signal_trials/neutral/levels",
        "/signal_trials/neutral/guess",
        "/signal_trials/neutral/replay",
    ] {
        let mut bad = row.clone();
        let object = bad.pointer_mut(path).unwrap().as_object_mut().unwrap();
        assert!(object.insert("bounds".to_owned(), edges.clone()).is_none());
        reject(&bad);
    }
    let path = "/signal_trials/neutral/trial_voice/bounds";
    for bad in [
        Value::Null,
        json!(true),
        json!("1"),
        json!({}),
        json!([1, 8, 2, 4]),
    ] {
        let mut changed = row.clone();
        *changed.pointer_mut(path).unwrap() = bad;
        reject(&changed);
    }
    let mut extra = row.clone();
    extra.pointer_mut(path).unwrap()["series"] = json!([1, 2, 0, 2, 1]);
    reject(&extra);
    for (key, n) in edges.as_object().unwrap() {
        let mut missing = row.clone();
        missing
            .pointer_mut(path)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(key);
        reject(&missing);
        for bad in [
            Value::Null,
            json!(false),
            json!("1"),
            json!(-1),
            json!(n.as_f64().unwrap()),
            json!(u32::MAX),
            json!(u64::MAX),
            json!([]),
            json!({}),
        ] {
            let mut changed = row.clone();
            changed.pointer_mut(path).unwrap()[key] = bad;
            reject(&changed);
        }
    }
    let raw = json!({"rows":[row]}).to_string();
    assert!(projection(raw.clone()).is_ok());
    let ordinary = json!({"rows":[row],"nested":[{"other":{"blocks":null}}]});
    assert_eq!(
        page_for_panel(ordinary, "fixture", 0, 80, Panel::VoiceBounds).ok(),
        Some(json!({"rows":[row]}))
    );
    // evaluation also contains a "first". Duplicate only the bounds member
    // or one of its actual keys, regardless of the serializer's key order.
    let section = format!(r#""bounds":{edges}"#);
    let (prefix, suffix) = raw.split_once(&section).unwrap();
    for key in [
        "voice_bounds",
        "bounds",
        "first",
        "last",
        "first_strong",
        "last_strong",
    ] {
        let bad = json!({"rows":[row],"nested":[{"other":{(key):null}}]});
        reject_page(bad);
        if key != "voice_bounds" {
            let field = format!("\"{key}\":");
            let duplicate = section.replacen(&field, &format!("{field}null,{field}"), 1);
            assert_ne!(duplicate, section);
            assert!(projection(format!("{prefix}{duplicate}{suffix}")).is_err());
        }
    }
}

// Independent observation of every ternary stream. 0 = absent, 1 = voice,
// 2 = strong voice. No interval arithmetic from the validator is used here.
fn observe(mut stream: u32, frames: u32) -> [u32; 7] {
    let (mut voiced, mut strong, mut longest, mut run) = (0, 0, 0, 0);
    let (mut first, mut last, mut first_strong, mut last_strong) = (0, 0, 0, 0);
    for frame in 1..=frames {
        let symbol = stream % 3;
        stream /= 3;
        if symbol != 0 {
            if voiced == 0 {
                first = frame;
            }
            voiced += 1;
            last = frame;
        }
        if symbol == 2 {
            if strong == 0 {
                first_strong = frame;
            }
            strong += 1;
            last_strong = frame;
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    [
        voiced,
        strong,
        longest,
        first,
        last,
        first_strong,
        last_strong,
    ]
}

#[test]
fn bounds_and_counts_are_exactly_the_possible_short_ternary_observations() {
    for frames in 1_u32..=6 {
        let levels: Levels = serde_json::from_value(constant(frames * 1280, 197)).unwrap();
        let mut possible: HashSet<_> = (0..3_u32.pow(frames))
            .map(|stream| observe(stream, frames))
            .collect();
        let radix = frames + 1;
        for mut code in 0..radix.pow(7) {
            let candidate: [u32; 7] = std::array::from_fn(|_| {
                let digit = code % radix;
                code /= radix;
                digit
            });
            let [
                voiced,
                strong,
                longest,
                first,
                last,
                first_strong,
                last_strong,
            ] = candidate;
            let trial = TrialVoice {
                frames,
                voiced,
                strong,
                longest,
                bounds: Some(TrialVoiceBounds {
                    first,
                    last,
                    first_strong,
                    last_strong,
                }),
            };
            if trial.valid(&levels) {
                assert!(possible.remove(&candidate), "frames={frames} {candidate:?}");
            }
        }
        assert!(possible.is_empty(), "frames={frames} {possible:?}");
    }
}
