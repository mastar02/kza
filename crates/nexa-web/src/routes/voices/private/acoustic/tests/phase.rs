//! Synthetic observations in neutral, other neutral, peak, HP100 order.
use super::*;
use crate::routes::contracts::parse_object;

fn page(doc: Value) -> Result<Value> {
    page_for_panel(doc, "fixture", 0, 80, Panel::PhaseContrast)
}

fn contrasted() -> Value {
    let mut r = row();
    r["command_origin"] = json!("direct");
    r["trial_coverage"][3] = trial("unavailable", "sustained", "four");
    r["phase_contrast"] = json!([
        ["both_floor", "inner_floor"],
        ["outer_floor", "below"],
        ["under_two", "under_four"],
        ["under_eight", "eight_up"]
    ]);
    r
}

#[test]
fn projection_adds_only_the_four_ordered_pairs_to_command_origin() {
    assert_eq!(page(json!({"rows":[]})).unwrap(), json!({"rows":[]}));
    let mut r = contrasted();
    let pairs = r.as_object_mut().unwrap().remove("phase_contrast").unwrap();
    let mut expected = origin_page(json!({"rows":[r]})).unwrap();
    for mask in 0..16 {
        let mut phase = pairs.clone();
        for i in 0..4 {
            if mask & (1 << i) == 0 {
                phase[i] = Value::Null;
            }
        }
        r["phase_contrast"] = phase.clone();
        expected["rows"][0]["phase_contrast"] = phase;
        let doc = json!({"rows":[r]});
        let output = page(projection(doc.to_string()).unwrap());
        if mask == 0 || mask & 1 != 0 {
            assert_eq!(output.unwrap(), expected);
        } else {
            assert_bad_upstream(output);
        }
    }
}

#[test]
fn shared_inner_rms_constrains_all_ordered_phase_pairs_on_each_trial() {
    // Rows and columns 0..2 share an inner floor. The other six do not.
    let labels = [
        "both_floor",
        "inner_floor",
        "outer_floor",
        "below",
        "under_two",
        "under_four",
        "under_eight",
        "eight_up",
    ];
    for i in 0..4 {
        for (left, before) in labels.iter().enumerate() {
            for (right, after) in labels.iter().enumerate() {
                let mut r = contrasted();
                r["phase_contrast"][i] = json!([before, after]);
                let result = page(json!({"rows":[r]}));
                if (left < 2) == (right < 2) {
                    assert_eq!(
                        result.unwrap()["rows"][0]["phase_contrast"][i],
                        json!([before, after]),
                        "{i} {before} {after}"
                    );
                } else {
                    assert!(
                        result.is_err(),
                        "trial {i} accepted contradictory labels {before} and {after}"
                    );
                    assert_bad_upstream(result);
                }
            }
        }
    }
}

#[test]
fn each_pair_requires_its_own_signal_and_a_sustained_reference() {
    for i in 0..4 {
        for state in ["done", "unavailable"] {
            for signal in ["quiet", "brief", "sustained", "levels", "detector", "none"] {
                let mut r = contrasted();
                r["pair_available"] = json!(false);
                let margin = if matches!(signal, "detector" | "none") {
                    "unknown"
                } else {
                    "four"
                };
                r["trial_coverage"][i] = trial(state, signal, margin);
                let accepted =
                    signal == "sustained" || i != 0 && matches!(signal, "quiet" | "brief");
                assert_eq!(
                    page(json!({"rows":[r]})).is_ok(),
                    accepted,
                    "{i} {state} {signal}"
                );
                if i == 0 {
                    r["phase_contrast"] = json!([null, null, null, null]);
                } else {
                    r["phase_contrast"][i] = Value::Null;
                }
                assert!(page(json!({"rows":[r]})).is_ok());
            }
        }
        let mut r = contrasted();
        r["pair_available"] = json!(false);
        r["trial_coverage"][i] = trial("pending", "none", "unknown");
        assert_bad_upstream(page(json!({"rows":[r]})));
        if i != 0 {
            r["phase_contrast"][i] = Value::Null;
            let result = page(json!({"rows":[r]})).unwrap();
            assert_eq!(result["rows"][0]["phase_contrast"], r["phase_contrast"]);
        }
        r["phase_contrast"] = json!([null, null, null, null]);
        assert!(page(json!({"rows":[r]})).is_ok());
    }
}

#[test]
fn other_neutral_stays_absent_without_a_trial_regardless_of_origin() {
    for (kind, origin) in [
        ("command", "secondary"),
        ("command", "cut"),
        ("conversation", "not_command"),
        ("follow_up", "not_command"),
        ("recovered", "not_command"),
        ("incomplete", "not_command"),
    ] {
        let mut r = contrasted();
        r["kind"] = json!(kind);
        r["command_origin"] = json!(origin);
        if kind == "incomplete" {
            r["channel_contrast"] = json!("missing");
            r["rounding_contrast"] = json!("missing");
        }
        r["pair_available"] = json!(false);
        r["trial_coverage"][1] = trial("absent", "none", "unknown");
        assert_bad_upstream(page(json!({"rows":[r]})));
        r["phase_contrast"][1] = Value::Null;
        assert!(page(json!({"rows":[r]})).is_ok());
    }
}

#[test]
fn wrong_lengths_types_and_unknown_labels_reject_the_entire_page() {
    let first = contrasted();
    let mut last = first.clone();
    last["index"] = json!(40);
    let read = |r: &Value| page(json!({"rows":[first,r]}));
    assert!(read(&last).is_ok());
    for field in ["command_origin", "phase_contrast", "trial_coverage"] {
        let mut r = last.clone();
        r.as_object_mut().unwrap().remove(field).unwrap();
        assert_bad_upstream(read(&r));
    }
    for (key, value) in [
        ("room_id", json!("other")),
        ("index", json!(41)),
        ("expires_at", json!(80)),
        ("text", json!("fixture")),
        ("command_origin", json!("secondary")),
        ("command_origin", Value::Null),
        ("read_coverage", Value::Null),
        ("read_coverage", json!({"second":"done","third":"pending"})),
        ("phase_contrast", Value::Null),
        ("phase_contrast", json!({})),
        ("phase_contrast", json!([null, null, null])),
        ("phase_contrast", json!([null, null, null, null, null])),
    ] {
        let mut r = last.clone();
        r[key] = value;
        assert_bad_upstream(read(&r));
    }
    for i in 0..4 {
        for bad in [
            json!([]),
            json!(["below"]),
            json!(["below", "below", "below"]),
            json!(["unknown", "unknown"]),
            json!({"before":"below","after":"below"}),
            json!("below"),
        ] {
            let mut r = last.clone();
            r["phase_contrast"][i] = bad;
            assert_bad_upstream(read(&r));
        }
        for j in 0..2 {
            for bad in [
                Value::Null,
                json!(""),
                json!("below "),
                json!("four"),
                json!("Eight_up"),
                json!({"below":null}),
                json!(["below"]),
                json!(false),
                json!(1),
            ] {
                let mut r = last.clone();
                r["phase_contrast"][i][j] = bad;
                assert_bad_upstream(read(&r));
            }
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
        last["phase_contrast"]
    ])));
    assert_bad_upstream(page(json!({"rows":[first],"extra":null})));
}

#[test]
fn phase_is_never_a_field_on_older_panels_even_when_null() {
    let mut r = contrasted();
    let pairs = r.as_object_mut().unwrap().remove("phase_contrast").unwrap();
    for panel in [
        Panel::AcousticOnly,
        Panel::CommandOrigin,
        Panel::ReadCoverage,
    ] {
        let mut old = r.clone();
        if panel == Panel::AcousticOnly {
            old = unpaired_without_label(&old);
        } else if panel == Panel::ReadCoverage {
            old["read_coverage"] = json!({"second":"done","third":"pending"});
        }
        let read = |r: &Value| page_for_panel(json!({"rows":[r]}), "fixture", 0, 80, panel);
        let original = read(&old).unwrap();
        assert!(original["rows"][0].get("phase_contrast").is_none());
        for value in [Value::Null, pairs.clone()] {
            old["phase_contrast"] = value;
            assert_bad_upstream(read(&old));
        }
    }
    for panel in
        PANELS
            .into_iter()
            .chain([Panel::LiteralProbe, Panel::CapLevels, Panel::SpanishPair])
    {
        assert_bad_upstream(page_for_panel(
            json!({"rows":[contrasted()]}),
            "fixture",
            0,
            80,
            panel,
        ));
    }
}

#[test]
fn duplicate_request_and_response_keys_cannot_normalize_into_phase() {
    let request = r#"{"phase_contrast":true,"command_origin":true,"acoustic_only":true,
        "signal_bands":true,"voice_bounds":true,"turn_signals":true,"trial_voice":true,
        "channel_timing":true,"quality_reasons":true,"rate_replay":true,
        "paired_windows":true,"signal_windows":true,"ambient_signals":true,
        "view":"private_review","room_id":"fixture","revision":"rev","before":0}"#;
    let mut body = parse_object(request.as_bytes()).unwrap();
    assert_eq!(
        crate::routes::voices::private::take_panel(&mut body).unwrap(),
        Panel::PhaseContrast
    );
    let duplicate = request.replacen('{', r#"{"phase_contr\u0061st":true,"#, 1);
    assert!(parse_object(duplicate.as_bytes()).is_err());
    let doc = json!({"rows":[contrasted()]});
    let repeated = doc.to_string().replacen(
        r#""phase_contrast":"#,
        r#""phase_contr\u0061st":null,"phase_contrast":"#,
        1,
    );
    assert_eq!(serde_json::from_str::<Value>(&repeated).unwrap(), doc);
    assert!(projection(repeated).is_err());
}
