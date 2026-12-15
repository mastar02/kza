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

fn measured() -> Value {
    let mut r = row();
    let wire = wire();
    r["channels"] = wire["channels"].clone();
    r["channels"]["levels_dbfs"] = wire["levels_dbfs"].clone();
    r
}

#[test]
fn levels_round_trip_only_in_a_current_private_row_with_consistent_ratios() {
    let mut r = measured();
    assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
    assert!(page(json!({"rows":[r]}), "fixture", 0, 100).is_err());
    assert!(page(json!({"rows":[r]}), "other", 0, 80).is_err());
    for db in [23.7, 23.8, 23.9] {
        r["channels"]["power_ratio_db"][0] = json!(db);
        assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
    }
    for db in [Value::Null, json!(23.6), json!(24.0)] {
        r["channels"]["power_ratio_db"][0] = db;
        assert!(project(&r).is_err());
    }
    r["channels"]["power_ratio_db"][0] = Value::Null;
    r["channels"]["zero_frames"][0] = json!(12);
    assert!(project(&r).is_err());
    r["channels"]["levels_dbfs"]["voice"][0] = Value::Null;
    assert!(project(&r).is_ok());
    r["channels"]["power_ratio_db"][0] = json!(23.8);
    assert!(project(&r).is_err());
}

#[test]
fn levels_reject_extra_partial_and_positional_objects() {
    let valid = wire()["levels_dbfs"].clone();
    for bad in [
        Value::Null,
        json!(false),
        json!(1),
        json!({}),
        json!([]),
        json!([valid["voice"], valid["background"]]),
        json!({"voice":valid["voice"]}),
        json!({"background":valid["background"]}),
        json!({"voice":valid["voice"], "background":valid["background"], "energy":[1,2]}),
        json!({"voice":[0], "background":valid["background"]}),
        json!({"voice":valid["voice"], "background":[1,2,3]}),
    ] {
        let mut r = measured();
        r["channels"]["levels_dbfs"] = bad;
        assert!(project(&r).is_err());
    }
    for bad in [
        Value::Null,
        json!(true),
        json!("0"),
        json!(-27.61),
        json!(0.1),
        json!(-143.2),
    ] {
        let mut r = measured();
        r["channels"]["levels_dbfs"]["voice"][0] = bad;
        assert!(project(&r).is_err());
    }
    let mut r = row();
    r["levels_dbfs"] = valid;
    assert!(project(&r).is_err());
}

#[test]
fn every_display_tenth_survives_json_and_integer_s16_levels_are_admitted() {
    // Same quantizer as Paired::card, then through the actual page parser.
    for n in -1431..=1431 {
        let value = f64::from(n) / 10.;
        let round_trip: f64 = serde_json::from_str(&json!(value).to_string()).unwrap();
        assert_eq!(round_trip * 10., f64::from(n));
    }
    // Sweep uniform samples, including the near-limit transition.
    // A half-scale background also exercises independent ratio rounding.
    let mut r = row();
    r["duration_ms"] = json!(160);
    let tenth = |x: f64| (200. * x.log10()).round() / 10.;
    for n in (1..=32768).step_by(37).chain([32440, 32441, 32767, 32768]) {
        let level = f64::from(n) / 32768.;
        let near = if n >= 32441 { 1280 } else { 0 };
        let db = tenth(level);
        let background = tenth(0.5);
        let ratio = tenth(level / 0.5);
        r["channels"] = json!({
            "live_channel":0,"frames":2,"voice_frames":1,"background_frames":1,
            "clipped_samples":[near,near],"zero_frames":[0,0],"power_ratio_db":[ratio,-ratio],
            "levels_dbfs":{"voice":[db,background],"background":[background,db]}
        });
        let decoded: Value = serde_json::from_str(&r.to_string()).unwrap();
        assert!(project(&decoded).is_ok(), "amplitude {n}");
    }
}

#[test]
fn levels_share_zero_frames_and_near_limit_samples_across_both_classes() {
    let mut r = measured();
    r["channels"]["levels_dbfs"] = json!({"voice":[null,-33.6],"background":[null,-31.4]});
    r["channels"]["zero_frames"][0] = json!(20);
    r["channels"]["clipped_samples"][0] = json!(0);
    r["channels"]["power_ratio_db"][0] = Value::Null;
    assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
    r["channels"]["zero_frames"][0] = json!(19);
    assert!(project(&r).is_err());
    r["duration_ms"] = json!(12000);
    r["channels"] = json!({
        "live_channel":0,"frames":150,"voice_frames":1,"background_frames":149,
        "clipped_samples":[1280,0],"zero_frames":[148,150],"power_ratio_db":[143.1,null],
        "levels_dbfs":{"voice":[0.0,null],"background":[-143.1,null]}
    });
    assert_eq!(project(&r).ok(), Some(json!({"rows":[r]})));
    r["channels"]["clipped_samples"][0] = json!(1);
    assert!(project(&r).is_err());
    r["channels"]["clipped_samples"][0] = json!(1280);
    r["channels"]["levels_dbfs"]["background"][0] = json!(-143.2);
    assert!(project(&r).is_err());
    r["channels"]["levels_dbfs"]["background"][0] = json!(-10.0);
    r["channels"]["power_ratio_db"][0] = json!(10.0);
    assert!(project(&r).is_err());

    for (db, near, valid) in [
        (-60.0, 0, true),
        (-60.0, 1, false),
        (0.0, 1280, true),
        (0.0, 850, false),
    ] {
        r["duration_ms"] = json!(160);
        r["channels"] = json!({
            "live_channel":0,"frames":2,"voice_frames":1,"background_frames":1,
            "clipped_samples":[near,0],"zero_frames":[0,2],"power_ratio_db":[0,null],
            "levels_dbfs":{"voice":[db,null],"background":[db,null]}
        });
        assert_eq!(project(&r).is_ok(), valid);
    }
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
