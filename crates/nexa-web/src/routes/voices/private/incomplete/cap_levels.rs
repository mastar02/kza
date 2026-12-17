//! HF25. Capture-time evidence on a private incomplete row only.
use super::super::{Panel, page_for_panel, quality::PANELS, query, take_panel};
use super::{Value, json, sample};
use crate::routes::voices::{
    filter_capture_query, non_private_voice_projection, parse_object, projection,
};

fn levels() -> Value {
    json!({"live":1, "ch0_dbfs":null, "ch1_dbfs":-36})
}

fn project(row: &Value, panel: Panel) -> Option<Value> {
    page_for_panel(json!({"rows":[row]}), "fixture", 0, 80, panel).ok()
}

fn accepts(row: &Value) {
    assert_eq!(project(row, Panel::CapLevels), Some(json!({"rows":[row]})));
}

fn rejects(row: &Value) {
    assert!(project(row, Panel::CapLevels).is_none());
}

#[test]
fn only_the_negotiated_reader_accepts_both_explicit_channels() {
    let mut row = sample();
    let mut capped = row.clone();
    capped["evaluation"]["cap_levels"] = levels();
    for panel in PANELS.into_iter().chain([Panel::LiteralProbe]) {
        assert!(project(&row, panel).is_some());
        assert!(project(&capped, panel).is_none(), "{panel:?}");
    }
    for duration in [5080, 7000] {
        row["duration_ms"] = json!(duration);
        for live in [0, 1] {
            for a in [None, Some(-141), Some(-1), Some(0)] {
                for b in [None, Some(-141), Some(0)] {
                    row["evaluation"]["cap_levels"] =
                        json!({"live":live,"ch0_dbfs":a,"ch1_dbfs":b});
                    accepts(&row);
                }
            }
        }
    }
}

#[test]
fn no_analysis_or_literal_measurement_is_needed_but_their_rules_still_apply() {
    let mut row = sample();
    row["check"] = json!("pending");
    row["alternative"] = Value::Null;
    let evaluation = &mut row["evaluation"];
    for key in ["second", "third", "text"] {
        evaluation[key] = Value::Null;
    }
    for status in ["pending", "unavailable"] {
        row["evaluation"]["status"] = json!(status);
        if status == "unavailable" {
            row["evaluation"]["third_failure"] = json!("timeout");
        }
        let old = project(&row, Panel::LiteralProbe).unwrap();
        assert_eq!(
            project(&row, Panel::CapLevels).unwrap().to_string(),
            old.to_string()
        );
        let mut with_levels = row.clone();
        with_levels["evaluation"]["cap_levels"] = levels();
        accepts(&with_levels);
        with_levels["evaluation"]["literal_probe"] = json!({"label":1,"band":2});
        rejects(&with_levels);
    }
    let mut row = sample();
    row["evaluation"]["replay"] =
        json!({"primary_peak":0.1,"primary_ms":80,"probe_peak":0.2,"probe_ms":160});
    row["evaluation"]["rate_replay"] =
        json!({"peak_11":0.3,"frame_11":1,"peak_12":0.4,"frame_12":2});
    row["evaluation"]["literal_probe"] = json!({"label":0,"band":0});
    assert_eq!(
        project(&row, Panel::CapLevels),
        project(&row, Panel::LiteralProbe)
    );
    accepts(&row);
    row["evaluation"]["cap_levels"] = levels();
    accepts(&row);
    row["evaluation"]["literal_probe"]["band"] = json!(1);
    rejects(&row);
}

#[test]
fn levels_are_a_closed_object_of_integers_with_no_implicit_silence() {
    let mut row = sample();
    row["evaluation"]["cap_levels"] = levels();
    accepts(&row);
    for bad in [
        Value::Null,
        json!({}),
        json!([1, null, -36]),
        json!(true),
        json!("levels"),
    ] {
        let mut edited = row.clone();
        edited["evaluation"]["cap_levels"] = bad;
        rejects(&edited);
    }
    for key in ["live", "ch0_dbfs", "ch1_dbfs"] {
        let mut edited = row.clone();
        let fields = edited["evaluation"]["cap_levels"].as_object_mut().unwrap();
        let value = fields.remove(key).unwrap();
        rejects(&edited);
        edited["evaluation"]["cap_levels"][format!("{key} ")] = value;
        rejects(&edited);
        for bad in [
            json!(false),
            json!(true),
            json!("0"),
            json!(0.0),
            json!(-1.5),
            json!([0]),
            json!({}),
            json!(65536),
        ] {
            let mut changed = row.clone();
            changed["evaluation"]["cap_levels"][key] = bad;
            rejects(&changed);
        }
        let outside = if key == "live" {
            [Value::Null, json!(-1), json!(2)]
        } else {
            [json!(1), json!(-142), json!(-65536)]
        };
        for bad in outside {
            let mut changed = row.clone();
            changed["evaluation"]["cap_levels"][key] = bad;
            rejects(&changed);
        }
    }
    row["evaluation"]["cap_levels"]["other"] = Value::Null;
    rejects(&row);
}

#[test]
fn no_other_valid_origin_can_claim_cap_levels() {
    for (kind, origin) in [
        ("command", "direct"),
        ("command", "secondary"),
        ("command", "ambiguous"),
        ("command", "cut"),
        ("recovered", "recovered"),
        ("follow_up", "follow_up"),
        ("conversation", "ambient"),
    ] {
        let mut row = sample();
        row["kind"] = json!(kind);
        row["evaluation"]["origin"] = json!(origin);
        row["evaluation"]
            .as_object_mut()
            .unwrap()
            .remove("vad_voice_ms");
        row.as_object_mut().unwrap().remove("signal_trials");
        if kind == "conversation" {
            row["session"] = json!(1);
            row["admitted"] = Value::Null;
            row["text"] = row["alternative"].clone();
            row["evaluation"]["first"] = row["evaluation"]["second"].clone();
        }
        accepts(&row);
        row["evaluation"]["cap_levels"] = levels();
        rejects(&row);
    }
}

#[test]
fn no_second_track_and_no_extension_of_the_page_lifetime() {
    let mut row = sample();
    row["evaluation"]["cap_levels"] = levels();
    accepts(&row);
    let doc = json!({"rows":[row]});
    assert_eq!(
        page_for_panel(doc.clone(), "fixture", 0, 99, Panel::CapLevels).ok(),
        Some(doc.clone())
    );
    assert!(page_for_panel(doc, "fixture", 0, 100, Panel::CapLevels).is_err());
    // This card fits an ordinary 64-frame command. A capped interval
    // ends halfway through a frame and cannot carry a channel card.
    let card = json!({
        "live_channel":1, "frames":64, "voice_frames":0, "background_frames":64,
        "power_ratio_db":[null,null],"clipped_samples":[0,0],"zero_frames":[64,64]
    });
    let mut command = sample();
    command["kind"] = json!("command");
    command["evaluation"]["origin"] = json!("direct");
    command["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("vad_voice_ms");
    command["duration_ms"] = json!(5120);
    command["channels"] = card.clone();
    accepts(&command);
    command["evaluation"]["cap_levels"] = levels();
    rejects(&command);
    for (path, key, value) in [
        ("", "channels", card),
        ("", "channels", Value::Null),
        ("", "admitted", json!(true)),
        ("", "duration_ms", json!(5120)),
        ("/evaluation", "origin", json!("direct")),
        ("/evaluation", "vad_voice_ms", json!(0)),
        (
            "/signal_trials",
            "other_neutral",
            row["signal_trials"]["neutral"].clone(),
        ),
    ] {
        let mut edited = row.clone();
        edited.pointer_mut(path).unwrap()[key] = value;
        rejects(&edited);
    }
    let mut older = row.clone();
    older["index"] = json!(1);
    for valid in [true, false] {
        if !valid {
            older["evaluation"]["cap_levels"]["ch0_dbfs"] = json!(-142);
        }
        assert_eq!(
            page_for_panel(
                json!({"rows":[row,older]}),
                "fixture",
                0,
                80,
                Panel::CapLevels
            )
            .is_ok(),
            valid
        );
    }
}

#[test]
fn no_field_migration_to_other_objects_or_public_projections() {
    let row = sample();
    accepts(&row);
    for path in [
        "",
        "/evaluation/second",
        "/signal_trials",
        "/signal_trials/neutral",
        "/signal_trials/neutral/guess",
    ] {
        let mut leak = row.clone();
        leak.pointer_mut(path).unwrap()["cap_levels"] = levels();
        rejects(&leak);
    }
    let plain = json!({"rows":[row], "metadata":[{"live":0}]});
    assert!(page_for_panel(plain.clone(), "fixture", 0, 80, Panel::CapLevels).is_ok());
    for (key, value) in [
        ("cap_levels", levels()),
        ("cap_levels", json!(true)),
        ("ch0_dbfs", json!(-27)),
        ("ch1_dbfs", Value::Null),
    ] {
        let mut private = plain.clone();
        private["metadata"][0][key] = value.clone();
        assert!(page_for_panel(private, "fixture", 0, 80, Panel::CapLevels).is_err());
        let mut public = json!({"room_id":"fixture", "rows":[{"metadata":[{"live":0}]}]});
        assert!(filter_capture_query(&public).is_ok());
        assert!(non_private_voice_projection(public.to_string()).is_ok());
        public["rows"][0]["metadata"][0][key] = value;
        assert!(filter_capture_query(&public).is_err());
        assert!(non_private_voice_projection(public.to_string()).is_err());
    }
}

#[test]
fn reject_aliased_and_duplicate_fields_at_the_wire_boundary() {
    let mut row = sample();
    row["evaluation"]["capLevels"] = levels();
    rejects(&row);
    row["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("capLevels");
    row["evaluation"]["cap_levels"] = levels();
    let wire = json!({"rows":[row]}).to_string();
    assert!(projection(wire.clone()).is_ok());
    for (key, alias) in [
        ("cap_levels", r"cap_\u006cevels"),
        ("live", r"l\u0069ve"),
        ("ch0_dbfs", r"ch\u0030_dbfs"),
        ("ch1_dbfs", r"ch\u0031_dbfs"),
    ] {
        let duplicate = wire.replacen(
            &format!("\"{key}\":"),
            &format!("\"{alias}\":0,\"{key}\":"),
            1,
        );
        assert_eq!(
            serde_json::from_str::<Value>(&duplicate)
                .unwrap()
                .to_string(),
            wire
        );
        assert!(projection(duplicate).is_err());
    }
    assert!(parse_object(br#"{"cap_levels":false,"cap_\u006cevels":true}"#).is_err());
    let mut body = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0,"capLevels":true});
    assert_eq!(take_panel(&mut body).ok(), Some(Panel::Legacy));
    assert!(query(&body).is_err());
}
