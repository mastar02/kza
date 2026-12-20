//! Stored read states are independent of signal trials and channel pairing.
use super::*;
use crate::routes::{contracts::parse_object, voices::private::take_panel};

fn page(doc: Value) -> Result<Value> {
    page_for_panel(doc, "fixture", 0, 80, Panel::ReadCoverage)
}

fn covered() -> Value {
    let mut r = row();
    r["command_origin"] = json!("direct");
    r["read_coverage"] = json!({"second":"done","third":"unavailable"});
    r
}

#[test]
fn flags_are_dependencies_not_wire_order_and_duplicates_never_normalize() {
    let request = r#"{"read_coverage":true,"command_origin":true,"acoustic_only":true,
        "signal_bands":true,"voice_bounds":true,"turn_signals":true,"trial_voice":true,
        "channel_timing":true,"quality_reasons":true,"rate_replay":true,
        "paired_windows":true,"signal_windows":true,"ambient_signals":true,
        "view":"private_review","room_id":"fixture","revision":"rev","before":0}"#;
    let mut posted = parse_object(request.as_bytes()).unwrap();
    assert_eq!(take_panel(&mut posted).unwrap(), Panel::ReadCoverage);
    assert_eq!(
        posted,
        json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0})
    );
    let duplicate = request.replacen('{', r#"{"read_cov\u0065rage":false,"#, 1);
    assert!(parse_object(duplicate.as_bytes()).is_err());

    let doc = json!({"rows":[covered()]});
    for (key, alias) in [
        ("read_coverage", r"read_coverag\u0065"),
        ("second", r"s\u0065cond"),
        ("third", r"th\u0069rd"),
    ] {
        let field = format!(r#""{key}":"#);
        let duplicate = doc
            .to_string()
            .replacen(&field, &format!(r#""{alias}":null,{field}"#), 1);
        assert_eq!(serde_json::from_str::<Value>(&duplicate).unwrap(), doc);
        assert!(projection(duplicate).is_err());
    }
}

#[test]
fn coverage_reports_the_two_closed_states_without_text_or_identity() {
    let states = ["pending", "done", "unavailable"];
    let mut old = row();
    old["command_origin"] = json!("direct");
    let original = origin_page(json!({"rows":[old]})).unwrap();
    assert_eq!(page(json!({"rows":[]})).unwrap(), json!({"rows":[]}));
    for second in states {
        for third in states {
            let mut r = old.clone();
            r["read_coverage"] = json!({"second":second,"third":third});
            let mut expected = original.clone();
            expected["rows"][0]["read_coverage"] = r["read_coverage"].clone();
            let doc = json!({"rows":[r]});
            assert_eq!(
                page(projection(doc.to_string()).unwrap()).unwrap(),
                expected
            );
            for panel in PANELS.into_iter().chain([
                Panel::LiteralProbe,
                Panel::CapLevels,
                Panel::SpanishPair,
                Panel::AcousticOnly,
                Panel::CommandOrigin,
            ]) {
                assert!(page_for_panel(doc.clone(), "fixture", 0, 80, panel).is_err());
            }
        }
    }
    // Explicit null is not absence on either older acoustic wire.
    old["read_coverage"] = Value::Null;
    assert!(origin_page(json!({"rows":[old]})).is_err());
    reject(json!({"rows":[unpaired_without_label(&old)]}));
}

#[test]
fn coverage_requires_the_whole_original_contract_even_on_the_last_row() {
    let first = covered();
    let mut last = first.clone();
    last["index"] = json!(40);
    let valid = |row: &Value| page(json!({"rows":[first,row]})).is_ok();
    assert!(valid(&last));
    for key in [
        "read_coverage",
        "command_origin",
        "pair_available",
        "trial_coverage",
    ] {
        let mut bad = last.clone();
        bad.as_object_mut().unwrap().remove(key).unwrap();
        assert!(!valid(&bad));
    }
    for (field, value) in [
        ("room_id", json!("other")),
        ("index", json!(41)),
        ("expires_at", json!(80)),
        ("command_origin", Value::Null),
        ("command_origin", json!("cut")),
        ("command_origin", json!("secondary")),
        ("command_origin", json!("not_command")),
        ("text", json!("fixture")),
        ("second", json!("done")),
        ("third", json!("pending")),
        ("read_coverage", Value::Null),
        ("read_coverage", json!([])),
        ("read_coverage", json!(["done", "unavailable"])),
        (
            "read_coverage",
            json!({"second":"done","third":"done","text":null}),
        ),
    ] {
        let mut bad = last.clone();
        bad[field] = value;
        assert!(!valid(&bad), "{field}");
    }
    for key in ["second", "third"] {
        let mut bad = last.clone();
        bad["read_coverage"]
            .as_object_mut()
            .unwrap()
            .remove(key)
            .unwrap();
        assert!(!valid(&bad));
        for value in [
            Value::Null,
            json!(true),
            json!(0),
            json!("absent"),
            json!("done "),
            json!("DONE"),
            json!(["done"]),
            json!({"done":null}),
        ] {
            bad["read_coverage"][key] = value;
            assert!(!valid(&bad));
        }
    }
    assert!(page(json!({"rows":[first],"extra":null})).is_err());
}

#[test]
fn two_failed_reads_neither_require_nor_create_an_acoustic_pair() {
    let mut r = covered();
    r["read_coverage"] = json!({"second":"unavailable", "third":"unavailable"});
    for origin in ["direct", "ambiguous", "cut", "secondary"] {
        r["command_origin"] = json!(origin);
        assert_eq!(
            page(json!({"rows":[r]})).is_ok(),
            matches!(origin, "direct" | "ambiguous")
        );
    }
    r["pair_available"] = json!(false);
    r["trial_coverage"][1] = trial("absent", "none", "unknown");
    for (kind, origin) in [
        ("command", "cut"),
        ("command", "secondary"),
        ("conversation", "not_command"),
        ("follow_up", "not_command"),
        ("recovered", "not_command"),
        ("incomplete", "not_command"),
    ] {
        let mut unpaired = r.clone();
        unpaired["kind"] = json!(kind);
        unpaired["command_origin"] = json!(origin);
        if kind == "incomplete" {
            unpaired["channel_contrast"] = json!("missing");
            unpaired["rounding_contrast"] = json!("missing");
        }
        let result = page(json!({"rows":[unpaired]})).unwrap();
        assert_eq!(result["rows"][0]["read_coverage"], r["read_coverage"]);
        assert_eq!(result["rows"][0]["pair_available"], json!(false));
        unpaired["trial_coverage"][1] = trial("pending", "none", "unknown");
        assert!(page(json!({"rows":[unpaired]})).is_err());
    }
}
