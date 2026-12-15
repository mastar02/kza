//! Validate the same fixed synthetic projection as brain and the UI.
#![allow(clippy::unwrap_used)]

use super::*;

fn wire() -> Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateReviewWire.json"
    )))
    .unwrap()
}

fn row() -> Value {
    json!({"room_id":"fixture","index":2,"kind":"conversation","at_ms":50_000,
        "duration_ms":2000,"session":1,"voice":null,"continues":false,"interrupted":false,
        "admitted":null,"text":"Prueba","alternative":null,"check":"unavailable","changed":false,
        "expires_at":100,"older":false,"evaluation":{"origin":"ambient","status":"unavailable",
        "text":null,"changed":false,"possible_miss":false,"first":{"named":false,
        "intent":"unknown","target":null,"percent":null},"second":null,"third":null}})
}

fn project(row: &Value) -> Result<Value> {
    page(json!({"rows":[row]}), "fixture", 0, 80)
}

#[test]
fn old_rows_keep_their_shape_and_closed_failures_reject_contradictory_text() {
    let mut r = row();
    assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
    let wire = wire();
    r["channels"] = wire["channels"].clone();
    for cause in wire["failures"].as_array().unwrap() {
        r["evaluation"]["second_failure"] = cause.clone();
        r["evaluation"]["third_failure"] = cause.clone();
        assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
        let mut bad = r.clone();
        bad["alternative"] = json!("texto");
        bad["evaluation"]["second"] = r["evaluation"]["first"].clone();
        assert!(project(&bad).is_err());
        let mut bad = r.clone();
        bad["evaluation"]["text"] = json!("texto");
        bad["evaluation"]["third"] = r["evaluation"]["first"].clone();
        assert!(project(&bad).is_err());
    }
    assert!(page(json!({"rows":[r]}), "fixture", 0, 100).is_err());
    assert!(page(json!({"rows":[r]}), "other", 0, 80).is_err());
}

#[test]
fn valid_missing_measurements_require_an_explanation_in_the_counts() {
    let mut r = row();
    r["channels"] = wire()["channels"].clone();
    r["channels"]["power_ratio_db"] = json!([null, null]);
    assert!(project(&r).is_err());
    r["channels"]["background_frames"] = json!(0);
    assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
    r["channels"]["live_channel"] = json!(0);
    r["channels"]["background_frames"] = json!(8);
    r["channels"]["power_ratio_db"] = json!([null, -2.2]);
    r["channels"]["zero_frames"] = json!([25, 1]);
    r["channels"]["clipped_samples"] = json!([0, 1]);
    assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
    r["duration_ms"] = json!(12000);
    r["channels"] = json!({"live_channel":0, "frames":150, "voice_frames":1, "background_frames":149,
        "clipped_samples":[1280,0], "zero_frames":[148,150], "power_ratio_db":[143.1,null]});
    assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
    r["channels"]["power_ratio_db"] = json!([143.2, null]);
    assert!(project(&r).is_err());
}

#[test]
fn channels_are_optional_but_present_data_must_be_exact_and_physically_possible() {
    let mut r = row();
    let channels = wire()["channels"].clone();
    for invalid in [
        Value::Null,
        json!("bad"),
        json!(true),
        json!([]),
        json!([1, 25, 12, 8, [23.8, -2.2], [2, 1], [0, 1]]),
    ] {
        r["channels"] = invalid;
        assert!(project(&r).is_err());
    }
    for key in channels.as_object().unwrap().keys() {
        r["channels"] = channels.clone();
        r["channels"].as_object_mut().unwrap().remove(key);
        assert!(project(&r).is_err());
    }
    for (key, value) in [
        ("live_channel", Value::Null),
        ("live_channel", json!(2)),
        ("live_channel", json!(false)),
        ("frames", json!(0)),
        ("frames", json!(26)),
        ("voice_frames", json!(18)),
        ("background_frames", json!(14)),
        ("voice_frames", json!(-1)),
        ("zero_frames", json!([25, 0])),
        ("zero_frames", json!([24, 0])),
        ("zero_frames", json!([26, 0])),
        ("clipped_samples", json!([0, 30721])),
        ("clipped_samples", json!([32000, 1])),
        ("clipped_samples", json!([32001, 0])),
        ("clipped_samples", json!([0, null])),
        ("clipped_samples", json!([0, 0, 0])),
        ("clipped_samples", json!([0])),
        ("power_ratio_db", json!([144.0, 1])),
        ("power_ratio_db", json!([-144.0, 1])),
        ("power_ratio_db", json!([1.25, 0])),
        ("power_ratio_db", json!([1])),
        ("power_ratio_db", json!([null, 0])),
        ("power_ratio_db", json!([1, "2"])),
        ("background_frames", json!(0)),
        ("voice_frames", json!(0)),
        ("pcm", json!("raw")),
        ("energy", json!([10, 20])),
    ] {
        r["channels"] = channels.clone();
        r["channels"][key] = value;
        assert!(project(&r).is_err(), "{key}");
    }
    r["channels"] = channels;
    r["duration_ms"] = json!(1999);
    assert!(project(&r).is_err());
}
