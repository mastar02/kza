//! One label per leading edge, independent of trailing-edge availability.
use super::*;
use crate::routes::contracts::parse_object;

fn page(doc: Value) -> Result<Value> {
    page_for_panel(doc, "fixture", 0, 80, Panel::OnsetContrast)
}

fn contrasted() -> Value {
    let mut r = row();
    r["command_origin"] = json!("direct");
    r["trial_coverage"][3] = trial("unavailable", "sustained", "four");
    r["onset_contrast"] = json!(["both_floor", "outer_floor", "under_two", "eight_up"]);
    r
}

#[test]
fn projection_adds_only_ordered_onsets_to_command_origin() {
    assert_eq!(page(json!({"rows":[]})).unwrap(), json!({"rows":[]}));
    let mut r = contrasted();
    let labels = r.as_object_mut().unwrap().remove("onset_contrast").unwrap();
    let mut expected = origin_page(json!({"rows":[r]})).unwrap();
    for mask in 0..16 {
        let mut cells = labels.clone();
        for i in 0..4 {
            if mask & (1 << i) == 0 {
                cells[i] = Value::Null;
            }
        }
        r["onset_contrast"] = cells.clone();
        expected["rows"][0]["onset_contrast"] = cells;
        let raw = json!({"rows":[r]}).to_string();
        let output = page(projection(raw).unwrap());
        if mask == 0 || mask & 1 != 0 {
            assert_eq!(output.unwrap(), expected);
        } else {
            assert_bad_upstream(output);
        }
    }
}

#[test]
fn each_onset_requires_its_own_signal_and_a_sustained_anchor() {
    for i in 0..4 {
        for (state, signal) in ["done", "unavailable"]
            .into_iter()
            .flat_map(|state| {
                ["quiet", "brief", "sustained", "levels", "detector", "none"]
                    .map(|signal| (state, signal))
            })
            .chain([("pending", "none")])
        {
            let mut r = contrasted();
            let margin = if matches!(signal, "detector" | "none") {
                "unknown"
            } else {
                "four"
            };
            r["pair_available"] = json!(false);
            r["trial_coverage"][i] = trial(state, signal, margin);
            let accepted = signal == "sustained" || i != 0 && matches!(signal, "quiet" | "brief");
            assert_eq!(
                page(json!({"rows":[r]})).is_ok(),
                accepted,
                "{i} {state} {signal}"
            );
            if i == 0 {
                r["onset_contrast"] = json!([null, null, null, null]);
            } else {
                r["onset_contrast"][i] = Value::Null;
            }
            assert!(page(json!({"rows":[r]})).is_ok());
        }
    }
    let mut r = contrasted();
    r["pair_available"] = json!(false);
    r["command_origin"] = json!("secondary");
    r["trial_coverage"][1] = trial("absent", "none", "unknown");
    assert_bad_upstream(page(json!({"rows":[r]})));
    r["onset_contrast"][1] = Value::Null;
    assert!(page(json!({"rows":[r]})).is_ok());
}

#[test]
fn an_isolated_neutral_label_still_needs_a_sustained_observation() {
    for paired in [false, true] {
        let mut r = contrasted();
        r["pair_available"] = json!(paired);
        r["onset_contrast"] = json!(["outer_floor", null, null, null]);
        assert!(page(json!({"rows":[r]})).is_ok());
        for observation in [
            trial("absent", "none", "unknown"),
            trial("done", "quiet", "four"),
            trial("done", "brief", "four"),
        ] {
            r["trial_coverage"][0] = observation;
            assert_bad_upstream(page(json!({"rows":[r]})));
        }
    }
}

#[test]
fn malformed_last_row_rejects_the_whole_page_without_echoing_input() {
    let first = contrasted();
    let mut last = first.clone();
    last["index"] = json!(40);
    let read = |r: &Value| page(json!({"rows":[first,r]}));
    assert!(read(&last).is_ok());
    for field in ["command_origin", "onset_contrast", "trial_coverage"] {
        let mut r = last.clone();
        r.as_object_mut().unwrap().remove(field).unwrap();
        assert_bad_upstream(read(&r));
    }
    for (key, value) in [
        ("room_id", json!("other")),
        ("index", json!(41)),
        ("expires_at", json!(80)),
        ("text", json!("synthetic-canary")),
        ("command_origin", Value::Null),
        ("phase_contrast", Value::Null),
        (
            "phase_contrast",
            json!([["below", "below"], null, null, null]),
        ),
        ("read_coverage", Value::Null),
        ("read_coverage", json!({"second":"done","third":"pending"})),
        ("onset_contrast", Value::Null),
        ("onset_contrast", json!({})),
        ("onset_contrast", json!([null, null, null])),
        ("onset_contrast", json!([null, null, null, null, null])),
    ] {
        let mut r = last.clone();
        r[key] = value;
        assert_bad_upstream(read(&r));
    }
    for i in 0..4 {
        let mut r = last.clone();
        for label in [
            "both_floor",
            "inner_floor",
            "outer_floor",
            "below",
            "under_two",
            "under_four",
            "under_eight",
            "eight_up",
        ] {
            r["onset_contrast"][i] = json!(label);
            assert_eq!(read(&r).unwrap()["rows"][1]["onset_contrast"][i], label);
        }
        for value in [
            json!(""),
            json!("below "),
            json!("Eight_up"),
            json!("four"),
            json!("synthetic-canary"),
            json!(["below"]),
            json!(["below", "below"]),
            json!({"before":"below"}),
            json!(false),
            json!(1),
        ] {
            r["onset_contrast"][i] = value;
            assert_bad_upstream(read(&r));
        }
    }
    let mut positional = last.clone();
    positional["trial_coverage"][3] = json!(["unavailable", "sustained", "four"]);
    assert_bad_upstream(read(&positional));
    assert_bad_upstream(read(&json!([
        "fixture",
        40,
        false,
        80_000,
        100,
        "command",
        "live",
        "indeterminate",
        last["trial_coverage"],
        true,
        "direct",
        null,
        null,
        last["onset_contrast"]
    ])));
    assert_bad_upstream(page(json!({"rows":[first],"extra":null})));
}

#[test]
fn sibling_panels_reject_any_onset_field_even_null() {
    let mut r = contrasted();
    let labels = r.as_object_mut().unwrap().remove("onset_contrast").unwrap();
    let mut coverage = r.clone();
    coverage["read_coverage"] = json!({"second":"done","third":"pending"});
    let mut phase = r.clone();
    phase["phase_contrast"] = json!([["below", "below"], null, null, null]);
    let spanish = json!({"room_id":"fixture","index":41,"older":false,
        "at_ms":80_000,"expires_at":100,"kind":"command","spanish_pair":[]});
    for (panel, mut old) in [
        (Panel::AcousticOnly, unpaired_without_label(&r)),
        (Panel::CommandOrigin, r),
        (Panel::PhaseContrast, phase),
        (Panel::ReadCoverage, coverage),
        (Panel::SpanishPair, spanish),
    ] {
        let read = |r: &Value| page_for_panel(json!({"rows":[r]}), "fixture", 0, 80, panel);
        assert!(
            read(&old).unwrap()["rows"][0]
                .get("onset_contrast")
                .is_none()
        );
        for value in [Value::Null, json!([null, null, null, null]), labels.clone()] {
            old["onset_contrast"] = value;
            assert_bad_upstream(read(&old));
        }
    }
}

#[test]
fn duplicate_keys_are_not_normalized_into_onset() {
    let request = r#"{"onset_contrast":true,"command_origin":true,"acoustic_only":true,
        "signal_bands":true,"voice_bounds":true,"turn_signals":true,"trial_voice":true,
        "channel_timing":true,"quality_reasons":true,"rate_replay":true,
        "paired_windows":true,"signal_windows":true,"ambient_signals":true,
        "view":"private_review","room_id":"fixture","revision":"rev","before":0}"#;
    let mut body = parse_object(request.as_bytes()).unwrap();
    assert_eq!(
        crate::routes::voices::private::take_panel(&mut body).unwrap(),
        Panel::OnsetContrast
    );
    let duplicate = request.replacen('{', r#"{"onset_contr\u0061st":true,"#, 1);
    assert!(parse_object(duplicate.as_bytes()).is_err());
    let doc = json!({"rows":[contrasted()]});
    let repeated = doc.to_string().replacen(
        r#""onset_contrast":"#,
        r#""onset_contr\u0061st":null,"onset_contrast":"#,
        1,
    );
    assert_eq!(serde_json::from_str::<Value>(&repeated).unwrap(), doc);
    assert!(projection(repeated).is_err());
}
