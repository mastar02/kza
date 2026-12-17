//! SB1. Only the negotiated private page may expose aggregate energy.
use super::{
    Value,
    ambient::ambient,
    json,
    levels::{constant, incomplete, measured},
    paired, sample,
    turn_signals::turn,
};
use crate::routes::voices::{
    BAD_UPSTREAM, non_private_voice_projection,
    private::{Panel, page_for_panel},
    projection,
};

fn round_trip(row: &Value, panel: Panel) -> bool {
    let doc = json!({"rows":[row]});
    page_for_panel(doc.clone(), "fixture", 0, 80, panel).ok() == Some(doc)
}

fn reject(doc: Value, panel: Panel) {
    let error = page_for_panel(doc, "fixture", 0, 80, panel).err();
    assert_eq!(
        error.map(|e| (e.0, e.1)),
        Some((BAD_UPSTREAM.0, BAD_UPSTREAM.1))
    );
}

#[test]
fn every_eligible_reading_may_include_bands_without_vad_but_only_on_request() {
    let mut ambiguous = paired();
    ambiguous["evaluation"]["origin"] = json!("ambiguous");
    let mut cut = sample();
    cut["evaluation"]["origin"] = json!("cut");
    let mut secondary = sample();
    secondary["evaluation"]["origin"] = json!("secondary");
    for base in [
        paired(),
        ambiguous,
        cut,
        secondary,
        incomplete(),
        ambient(10),
        turn("recovered", 1),
        turn("follow_up", 87),
    ] {
        let ms = u32::try_from(base["duration_ms"].as_u64().unwrap()).unwrap();
        let mut row = measured(base, ms, constant(ms * 16, 1));
        let done = row["signal_trials"]["neutral"].clone();
        for reading in row["signal_trials"].as_object_mut().unwrap().values_mut() {
            *reading = done.clone();
        }
        for panel in [Panel::VoiceBounds, Panel::SignalBands] {
            assert!(round_trip(&row, panel));
        }
        for key in row["signal_trials"].as_object().unwrap().keys() {
            let mut detail = row.clone();
            detail["signal_trials"][key]["levels"]["bands"] = json!([100, 0, 0, 0]);
            assert!(round_trip(&detail, Panel::SignalBands));
            for older in [Panel::Legacy, Panel::Rates, Panel::VoiceBounds] {
                reject(json!({"rows":[detail]}), older);
            }
            detail["signal_trials"][key]
                .as_object_mut()
                .unwrap()
                .remove("replay");
            reject(json!({"rows":[detail]}), Panel::SignalBands);
        }
    }
}

#[test]
fn digital_silence_has_no_bands_but_a_single_nonzero_sample_can_have_them() {
    for ms in [1, 80, 7000] {
        let n = ms * 16;
        let mut row = measured(sample(), ms, constant(n, 0));
        assert!(round_trip(&row, Panel::SignalBands));
        row["signal_trials"]["neutral"]["levels"]["bands"] = json!([1, 11, 38, 50]);
        reject(json!({"rows":[row]}), Panel::SignalBands);
        let levels = &mut row["signal_trials"]["neutral"]["levels"];
        levels["peak_abs"] = json!(1);
        levels["zeros"] = json!(n - 1);
        levels["zero_run"] = json!(n - 1);
        assert_eq!(levels["rms_floor"], 0);
        assert!(round_trip(&row, Panel::SignalBands));
        row["signal_trials"]["neutral"]["levels"]["samples"] = json!(n - 1);
        reject(json!({"rows":[row]}), Panel::SignalBands);
    }
}

#[test]
fn a_bad_array_in_the_last_row_invalidates_the_whole_page() {
    let mut row = measured(sample(), 2000, constant(32_000, 512));
    row["index"] = json!(1);
    row["signal_trials"]["neutral"]["levels"]["bands"] = json!([25, 25, 25, 25]);
    let mut doc = json!({"rows":[sample(),row]});
    assert_eq!(
        page_for_panel(doc.clone(), "fixture", 0, 80, Panel::SignalBands).ok(),
        Some(doc.clone())
    );
    for bad in [
        Value::Null,
        json!({}),
        json!(false),
        json!("25,25,25,25"),
        json!([]),
        json!([100, 0, 0]),
        json!([100, 0, 0, 0, 0]),
        json!([25, 25, 25, 24]),
        json!([25, 25, 25, 26]),
        json!([89, 89, 89, 89]), // 356 wraps to 100 in u8
        json!([0, 0, -1, 101]),
        json!([0, 0, 0, u64::MAX]),
        json!([25.5, 24.5, 25, 25]),
        json!([25, 25, 25, 25.0]),
        json!([25, 25, "25", 25]),
        json!([0, 99, true, 0]),
        json!([100, null, 0, 0]),
        json!([100, 0, 0, [0]]),
    ] {
        doc["rows"][1]["signal_trials"]["neutral"]["levels"]["bands"] = bad;
        reject(doc.clone(), Panel::SignalBands);
    }
}

#[test]
fn bands_need_a_valid_replay_and_keep_the_original_expiry_and_room() {
    let mut row = measured(sample(), 2000, constant(32_000, 197));
    row["signal_trials"]["neutral"]["levels"]["bands"] = json!([0, 100, 0, 0]);
    let doc = json!({"rows":[row]});
    let read = |room: &str, before, now| {
        page_for_panel(doc.clone(), room, before, now, Panel::SignalBands)
    };
    assert!(read("fixture", 0, 99).is_ok());
    assert!(read("fixture", 0, 100).is_err());
    assert!(read("fixture", 2, 99).is_err());
    assert!(read("other", 0, 99).is_err());
    let reading = &mut row["signal_trials"]["neutral"];
    reading["status"] = json!("pending");
    reading["text"] = Value::Null;
    reading["guess"] = Value::Null;
    reject(json!({"rows":[row]}), Panel::SignalBands);
    row["signal_trials"]["neutral"]["status"] = json!("unavailable");
    reject(json!({"rows":[row]}), Panel::SignalBands);
    for reason in [
        "empty",
        "quality",
        "storage",
        "busy",
        "operation",
        "timeout",
        "interrupted",
    ] {
        row["signal_trials"]["neutral"]["failure"] = json!(reason);
        if matches!(reason, "empty" | "quality" | "storage") {
            assert!(round_trip(&row, Panel::SignalBands));
        } else {
            reject(json!({"rows":[row]}), Panel::SignalBands);
        }
    }
    let mut bad = doc;
    bad["rows"][0]["signal_trials"]["neutral"]["replay"]["primary_ms"] = json!(81);
    reject(bad, Panel::SignalBands);
}

#[test]
fn no_other_location_or_projection_can_expose_bands() {
    let row = measured(paired(), 2000, constant(32_000, 1));
    let bands = json!([0, 0, 0, 100]);
    let mut detail = row.clone();
    detail["signal_trials"]["neutral"]["levels"]["bands"] = bands.clone();
    assert!(round_trip(&detail, Panel::SignalBands));
    let raw = json!({"rows":[detail]}).to_string();
    assert!(projection(raw.clone()).is_ok());
    assert!(non_private_voice_projection(raw.clone()).is_err());
    let duplicate = raw.replacen("\"bands\":", "\"bands\":null,\"bands\":", 1);
    assert_ne!(duplicate, raw);
    assert!(projection(duplicate).is_err());
    for (key, value) in [("bands", bands), ("signal_bands", json!(true))] {
        let nested = json!({"nested":[{"other":{(key):value}}]});
        assert!(non_private_voice_projection(nested.to_string()).is_err());
        reject(json!({"rows":[row],"meta":nested}), Panel::SignalBands);
        for path in [
            "",
            "/channels",
            "/evaluation",
            "/signal_trials",
            "/signal_trials/neutral",
            "/signal_trials/neutral/guess",
            "/signal_trials/neutral/replay",
        ] {
            let mut bad = row.clone();
            bad.pointer_mut(path).unwrap()[key] = value.clone();
            reject(json!({"rows":[bad]}), Panel::SignalBands);
        }
    }
    detail["signal_trials"]["neutral"]["levels"]["signal_bands"] = json!(true);
    reject(json!({"rows":[detail]}), Panel::SignalBands);
}
