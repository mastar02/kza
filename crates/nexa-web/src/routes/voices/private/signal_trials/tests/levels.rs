//! Scalar-only fixtures. Exercise the same private page decoder as the route.
use super::{Value, json, page, paired, reject, replay, sample, valid};

pub(super) fn incomplete() -> Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateIncomplete.json"
    )))
    .unwrap()
}

// Constant nonpositive signal. In particular, -32767 never touches a rail.
pub(super) fn constant(n: u32, magnitude: u32) -> Value {
    let count = |yes| if yes { n } else { 0 };
    json!({
        "samples":n,"peak_abs":magnitude,"rms_floor":magnitude,"bias_abs":magnitude,
        "zeros":count(magnitude == 0),"zero_run":count(magnitude == 0),
        "repeat_frames":(count(magnitude != 0) / 1280).saturating_sub(1),
        "near_full":count(magnitude >= 32_441),"rails":count(magnitude >= 32_768),
        "x2_limit":count(magnitude >= 16_384),"x4_limit":count(magnitude >= 8192),
    })
}

pub(super) fn measured(mut row: Value, ms: u32, levels: Value) -> Value {
    row["duration_ms"] = json!(ms);
    let trial = &mut row["signal_trials"]["neutral"];
    trial["replay"] = replay();
    trial["replay"]["probe_ms"] = json!(80);
    trial["levels"] = levels;
    row
}

fn reject_field(row: &Value, field: &str, value: Value) {
    let mut bad = row.clone();
    bad["signal_trials"]["neutral"]["levels"][field] = value;
    reject(&bad);
}

#[test]
fn levels_follow_their_own_response_on_each_view_and_expire_with_it() {
    for mut row in [paired(), incomplete()] {
        assert!(valid(&row));
        let ms = u32::try_from(row["duration_ms"].as_u64().unwrap()).unwrap();
        row = measured(row, ms, constant(ms * 16, 1));
        let done = row["signal_trials"]["neutral"].clone();
        let keys: Vec<_> = row["signal_trials"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        for key in &keys {
            row["signal_trials"][key] = done.clone();
        }
        assert!(valid(&row));
        assert!(page(json!({"rows":[row]}), "fixture", 0, 100).is_err());
        for key in &keys {
            let mut invalid = row.clone();
            invalid["signal_trials"][key]
                .as_object_mut()
                .unwrap()
                .remove("replay");
            reject(&invalid);
            invalid["signal_trials"][key]["replay"] = replay();
            invalid["signal_trials"][key]["replay"]["primary_ms"] = json!(79);
            reject(&invalid);
            invalid["signal_trials"][key] = json!({
                "status":"pending","text":null,"guess":null,
                "replay":replay(),"levels":done["levels"]
            });
            reject(&invalid);
            invalid["signal_trials"][key]["status"] = json!("unavailable");
            reject(&invalid);
            for reason in [
                "empty",
                "quality",
                "storage",
                "busy",
                "timeout",
                "interrupted",
                "operation",
            ] {
                invalid["signal_trials"][key]["failure"] = json!(reason);
                assert_eq!(
                    valid(&invalid),
                    matches!(reason, "empty" | "quality" | "storage")
                );
            }
        }
    }
}

#[test]
fn levels_require_exactly_eleven_named_unsigned_integers() {
    for (base, ms) in [(sample(), 2000), (incomplete(), 5080)] {
        let n = ms * 16;
        let values = constant(n, 0);
        let row = measured(base, ms, values.clone());
        assert!(valid(&row));
        for bad in [
            Value::Null,
            json!(false),
            json!(0),
            json!(""),
            json!({}),
            json!([n, 0, 0, 0, n, n, 0, 0, 0, 0, 0]),
        ] {
            let mut invalid = row.clone();
            invalid["signal_trials"]["neutral"]["levels"] = bad;
            reject(&invalid);
        }
        reject_field(&row, "extra", json!(0));
        for (key, v) in values.as_object().unwrap() {
            let mut invalid = row.clone();
            invalid["signal_trials"]["neutral"]["levels"]
                .as_object_mut()
                .unwrap()
                .remove(key);
            reject(&invalid);
            for bad in [
                Value::Null,
                json!(-1),
                json!(false),
                json!(v.to_string()),
                json!(v.as_f64().unwrap()),
                json!(0.25),
                json!(u64::MAX),
            ] {
                reject_field(&row, key, bad);
            }
        }
        for path in [
            "",
            "/evaluation",
            "/signal_trials",
            "/signal_trials/neutral/replay",
            "/signal_trials/neutral/guess",
        ] {
            let mut invalid = row.clone();
            invalid.pointer_mut(path).unwrap()["levels"] = values.clone();
            reject(&invalid);
        }
    }
}

#[test]
fn clip_length_counts_complete_frames_without_detector_padding() {
    for ms in [1, 79, 80, 81, 159, 160, 239, 240, 5080, 7000] {
        let n = ms * 16;
        let levels = constant(n, 1);
        let max = levels["repeat_frames"].as_u64().unwrap();
        let row = measured(sample(), ms, levels);
        assert!(valid(&row));
        reject_field(&row, "repeat_frames", json!(max + 1));
        reject_field(&row, "samples", json!(n + 1));
        reject_field(&row, "samples", json!(0));
    }
    let row = measured(incomplete(), 7000, constant(112_000, 32_768));
    assert!(valid(&row));
    reject_field(&row, "samples", json!(112_001));

    // Three identical complete frames with one nonzero sample each.
    let mut sparse = constant(3840, 1);
    sparse["zeros"] = json!(3837);
    sparse["zero_run"] = json!(1279);
    sparse["bias_abs"] = json!(0);
    sparse["rms_floor"] = json!(0);
    let row = measured(sample(), 240, sparse);
    assert!(valid(&row));
    reject_field(&row, "zeros", json!(3838));
}

#[test]
fn silence_peak_and_zero_runs_must_agree() {
    let silent = measured(sample(), 1, constant(16, 0));
    assert!(valid(&silent));
    for (key, n) in [
        ("zeros", 17),
        ("zero_run", 15),
        ("zero_run", 0),
        ("peak_abs", 1),
    ] {
        reject_field(&silent, key, json!(n));
    }
    let live = measured(sample(), 1, constant(16, 8));
    assert!(valid(&live));
    for (key, n) in [
        ("zeros", 1),
        ("zero_run", 1),
        ("bias_abs", 9),
        ("rms_floor", 9),
    ] {
        reject_field(&live, key, json!(n));
    }
    let mut partial = constant(16, 0);
    partial["zeros"] = json!(15);
    partial["zero_run"] = json!(15);
    reject(&measured(sample(), 1, partial));
}

#[test]
fn every_threshold_binds_in_both_directions_and_s16_rails_are_asymmetric() {
    for (key, threshold) in [
        ("x4_limit", 8192),
        ("x2_limit", 16_384),
        ("near_full", 32_441),
    ] {
        let below = measured(sample(), 1, constant(16, threshold - 1));
        let at = measured(sample(), 1, constant(16, threshold));
        assert!(valid(&below) && valid(&at));
        reject_field(&below, key, json!(1));
        reject_field(&at, key, json!(0));
    }
    reject_field(
        &measured(sample(), 1, constant(16, 32_766)),
        "rails",
        json!(1),
    );
    let mut rail = measured(sample(), 1, constant(16, 32_767));
    assert!(valid(&rail));
    rail["signal_trials"]["neutral"]["levels"]["rails"] = json!(16);
    assert!(valid(&rail));
    let min = measured(sample(), 1, constant(16, 32_768));
    assert!(valid(&min));
    reject_field(&min, "rails", json!(0));
    reject_field(&min, "peak_abs", json!(32_769));

    let row = measured(
        sample(),
        1,
        json!({
            "samples":16,"peak_abs":32767,"bias_abs":0,"rms_floor":18698,
            "zeros":4,"zero_run":4,"repeat_frames":0,
            "rails":2,"near_full":4,"x2_limit":8,"x4_limit":12,
        }),
    );
    assert!(valid(&row));
    for (key, n) in [
        ("rails", 5),
        ("near_full", 9),
        ("x2_limit", 13),
        ("x4_limit", 13),
        ("zero_run", 5),
    ] {
        reject_field(&row, key, json!(n));
    }
}
