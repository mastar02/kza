//! Private clips discarded before live transcription at the duration limit.
#![allow(clippy::unwrap_used)]

mod cap_levels;

use super::{Value, json, page};

fn sample() -> Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateIncomplete.json"
    )))
    .unwrap()
}

fn accepts(row: &Value) {
    let doc = json!({"rows":[row]});
    assert!(page(doc.clone(), "fixture", 0, 80).ok() == Some(doc));
}

fn rejects(row: &Value) {
    assert!(page(json!({"rows":[row]}), "fixture", 0, 80).is_err());
}

#[test]
fn incomplete_keeps_only_private_reads_and_requires_the_cap_geometry() {
    for duration in (5080..=7000).step_by(80) {
        for vad in [240, 5000] {
            let mut row = sample();
            row["duration_ms"] = json!(duration);
            row["evaluation"]["vad_voice_ms"] = json!(vad);
            accepts(&row);
        }
    }
    let mut row = sample();
    row["check"] = json!("unavailable");
    row["alternative"] = Value::Null;
    row["evaluation"]["second"] = Value::Null;
    row["evaluation"]["second_failure"] = json!("timeout");
    row["evaluation"]["status"] = json!("pending");
    row["evaluation"]["text"] = Value::Null;
    row["evaluation"]["third"] = Value::Null;
    accepts(&row);
    row["evaluation"]["third_failure"] = json!("operation");
    rejects(&row);
    row["evaluation"]["status"] = json!("unavailable");
    accepts(&row);
    for bad in [
        json!(5000),
        json!(5080.5),
        json!(5120),
        json!(7001),
        json!(7080),
    ] {
        row["duration_ms"] = bad;
        rejects(&row);
    }
    let mut row = sample();
    for bad in [
        Value::Null,
        json!(true),
        json!("240"),
        json!(200),
        json!(241),
        json!(240.5),
        json!(5040),
    ] {
        row["evaluation"]["vad_voice_ms"] = bad;
        rejects(&row);
    }
}

#[test]
fn incomplete_never_claims_a_live_read_decision_or_paired_channel() {
    let row = sample();
    for (field, bad) in [
        ("admitted", json!(true)),
        ("admitted", Value::Null),
        ("admitted", json!(0)),
        ("session", json!(1)),
        ("voice", json!(1)),
        ("changed", json!(true)),
        ("continues", json!(true)),
        ("interrupted", json!(true)),
        ("channels", Value::Null),
        ("signal_trials", Value::Null),
        ("vad_voice_ms", json!(240)),
        ("kind", json!("command")),
    ] {
        let mut invalid = row.clone();
        invalid[field] = bad;
        rejects(&invalid);
    }
    for (field, bad) in [
        ("first", row["evaluation"]["second"].clone()),
        ("origin", json!("direct")),
        ("origin", json!("cut")),
        ("origin", Value::Null),
        ("primary_status", json!("skipped")),
        ("primary_status", Value::Null),
        ("changed", json!(true)),
        ("possible_miss", json!(true)),
    ] {
        let mut invalid = row.clone();
        invalid["evaluation"][field] = bad;
        rejects(&invalid);
    }
    let mut read = row.clone();
    read["text"] = row["alternative"].clone();
    read["evaluation"]["first"] = row["evaluation"]["second"].clone();
    rejects(&read);
    for other in [Value::Null, row["signal_trials"]["neutral"].clone()] {
        let mut invalid = row.clone();
        invalid["signal_trials"]["other_neutral"] = other;
        rejects(&invalid);
    }
    let mut command = row;
    command["kind"] = json!("command");
    command["evaluation"]["origin"] = json!("direct");
    rejects(&command);
    command["evaluation"]["vad_voice_ms"] = Value::Null;
    rejects(&command);
    command["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("vad_voice_ms");
    accepts(&command);
    command["evaluation"]["origin"] = json!("incomplete");
    rejects(&command);
}

#[test]
fn incomplete_fails_the_whole_page_on_a_missing_field_or_false_evidence() {
    for (path, field) in [
        ("", "session"),
        ("", "voice"),
        ("", "text"),
        ("", "admitted"),
        ("", "signal_trials"),
        ("/evaluation", "origin"),
        ("/evaluation", "first"),
        ("/evaluation", "vad_voice_ms"),
        ("/signal_trials", "neutral"),
        ("/signal_trials", "peak"),
        ("/signal_trials", "hp100"),
    ] {
        let mut invalid = sample();
        invalid
            .pointer_mut(path)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(field)
            .unwrap();
        invalid["index"] = json!(1);
        assert!(page(json!({"rows":[sample(), invalid]}), "fixture", 0, 80).is_err());
    }
    let mut row = sample();
    row["evaluation"]["second"] = json!([true, "light_off", "hall", null]);
    rejects(&row);
    let mut row = sample();
    row["evaluation"]["replay"] = json!([0.2, 0.1, 80, 80]);
    rejects(&row);
}

#[test]
fn incomplete_keeps_the_missing_destination_on_a_mixed_page() {
    let mut partial = sample();
    partial["room_id"] = json!("escritorio");
    partial["alternative"] = json!("Nexa, apagá la luz");
    partial["evaluation"]["second"]["intent"] = json!("clarify");
    partial["evaluation"]["second"]["target"] = Value::Null;
    let mut command = sample();
    command["room_id"] = json!("escritorio");
    command["index"] = json!(3);
    command["kind"] = json!("command");
    command["duration_ms"] = json!(2400);
    command["evaluation"]["origin"] = json!("direct");
    command["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("vad_voice_ms");
    let doc = json!({"rows":[command, partial]});
    assert!(page(doc.clone(), "escritorio", 0, 80).ok() == Some(doc));
}

#[test]
fn incomplete_replay_and_private_page_limits_include_partial_last_frame() {
    let mut row = sample();
    row["evaluation"]["replay"] = json!({
        "primary_peak":1.0, "probe_peak":0.0, "primary_ms":80, "probe_ms":7840
    });
    rejects(&row);
    row["duration_ms"] = json!(7000);
    accepts(&row);
    row["evaluation"]["replay"]["probe_ms"] = json!(7920);
    rejects(&row);
    row["evaluation"]["replay"]["probe_ms"] = json!(7840);
    row["alternative"] = json!("\u{1}".repeat(4096));
    row["evaluation"]["text"] = row["alternative"].clone();
    let mut trial = row["signal_trials"]["neutral"].clone();
    trial["text"] = json!("\"".repeat(512));
    trial["replay"] = row["evaluation"]["replay"].clone();
    for key in ["neutral", "peak", "hp100"] {
        row["signal_trials"][key] = trial.clone();
    }
    let rows: Vec<_> = (1..=24)
        .rev()
        .map(|index| {
            row["index"] = json!(index);
            row.clone()
        })
        .collect();
    let doc = json!({"rows":rows});
    let projected = page(doc.clone(), "fixture", 0, 80).ok().unwrap();
    assert!(doc == projected);
    assert!((24 * 2 * 4096 * 6..2 * 1024 * 1024).contains(&projected.to_string().len()));
    assert!(page(doc.clone(), "fixture", 0, 100).is_err());

    let mut capped = doc;
    for row in capped["rows"].as_array_mut().unwrap() {
        row["evaluation"]["rate_replay"] =
            json!({"peak_11":1.0,"frame_11":1,"peak_12":1.0,"frame_12":1});
        row["evaluation"]["literal_probe"] = json!({"label":4,"band":3});
        row["evaluation"]["cap_levels"] = json!({"live":0,"ch0_dbfs":-141,"ch1_dbfs":-141});
    }
    let projection =
        super::page_for_panel(capped.clone(), "fixture", 0, 80, super::Panel::CapLevels).ok();
    assert!(projection == Some(capped.clone()));
    assert!(capped.to_string().len() < 2 * 1024 * 1024);
}
