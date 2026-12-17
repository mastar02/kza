//! SB1. Exercise band negotiation at the private voice page boundary.
use super::{
    Value,
    ambient::ambient,
    json,
    levels::{constant, incomplete, measured},
    paired, paired_windows, sample,
    turn_signals::turn,
    windows::counts,
};
use crate::routes::voices::{
    BAD_UPSTREAM, non_private_voice_projection,
    private::{Panel, page_for_panel, quality::PANELS},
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
    for (origin, base) in [
        ("direct", paired()),
        ("ambiguous", ambiguous),
        ("cut", cut),
        ("secondary", secondary),
        ("incomplete", incomplete()),
        ("ambient", ambient(10)),
        ("recovered", turn("recovered", 1)),
        ("follow_up", turn("follow_up", 87)),
    ] {
        assert_eq!(base["evaluation"]["origin"], origin);
        let ms = u32::try_from(base["duration_ms"].as_u64().unwrap()).unwrap();
        let trials = base["signal_trials"].as_object().unwrap();
        let has_other = matches!(origin, "direct" | "ambiguous");
        assert_eq!(trials.len(), if has_other { 4 } else { 3 });
        assert_eq!(trials.contains_key("other_neutral"), has_other);
        let done = measured(base.clone(), ms, constant(ms * 16, 1));
        for key in trials.keys() {
            // Complete only this profile. Keep the other readings (including
            // pending and unavailable results) exactly as supplied.
            let mut row = base.clone();
            row["signal_trials"][key] = done["signal_trials"]["neutral"].clone();
            assert!(row["signal_trials"][key].get("trial_voice").is_none());
            assert!(round_trip(&row, Panel::SignalBands));
            let mut detail = row.clone();
            detail["signal_trials"][key]["levels"]["bands"] = json!([100, 0, 0, 0]);
            assert!(round_trip(&detail, Panel::SignalBands));
            for older in PANELS {
                if older == Panel::SignalBands {
                    continue;
                }
                let doc = json!({"rows":[row]});
                if matches!(origin, "recovered" | "follow_up")
                    && !matches!(older, Panel::TurnSignals | Panel::VoiceBounds)
                {
                    // These panels already reject the turn without bands.
                    reject(doc, older);
                    reject(json!({"rows":[detail]}), older);
                    continue;
                }
                let mut expected = doc.clone();
                if origin == "ambient" && older == Panel::Legacy {
                    // Legacy validates conversation trials before omitting them.
                    expected["rows"][0]
                        .as_object_mut()
                        .unwrap()
                        .remove("signal_trials")
                        .unwrap();
                }
                assert_eq!(
                    page_for_panel(doc, "fixture", 0, 80, older).ok(),
                    Some(expected),
                    "{older:?} {origin} {key}"
                );
                reject(json!({"rows":[detail]}), older);
            }
            detail["signal_trials"][key]
                .as_object_mut()
                .unwrap()
                .remove("replay")
                .unwrap();
            reject(json!({"rows":[detail]}), Panel::SignalBands);
        }
    }
}

#[test]
fn digital_silence_has_no_bands_but_a_single_nonzero_sample_can_have_them() {
    for ms in [1, 80, 7000] {
        let n = ms * 16;
        let mut row = measured(sample(), ms, constant(n, 0));
        // Complete 20 ms blocks stay quiet in both cases, even at 1 ms
        // where there are no complete blocks and RMS rounds down to zero.
        row["signal_trials"]["neutral"]["levels"]["windows"] =
            counts(ms / 20, ms / 20, 0, 0, [0; 3]);
        assert!(round_trip(&row, Panel::SignalBands));
        row["signal_trials"]["neutral"]["levels"]["bands"] = json!([1, 11, 38, 50]);
        reject(json!({"rows":[row]}), Panel::SignalBands);
        // Peak and nonzero count must agree even before the bands check.
        // Move them together across the silence boundary at the same length.
        let levels = &mut row["signal_trials"]["neutral"]["levels"];
        levels["peak_abs"] = json!(1);
        levels["zeros"] = json!(n - 1);
        levels["zero_run"] = json!(n - 1);
        assert_eq!(levels["samples"], n);
        assert_eq!(levels["rms_floor"], 0);
        assert!(round_trip(&row, Panel::SignalBands));
    }
}

#[test]
fn a_bad_array_in_the_last_row_invalidates_the_whole_page() {
    let mut row = measured(sample(), 2000, constant(32_000, 512));
    row["index"] = json!(1);
    let absent = json!({"rows":[sample(), row]});
    let mut null = absent.clone();
    null["rows"][1]["signal_trials"]["neutral"]["levels"]["bands"] = Value::Null;
    for panel in PANELS {
        assert_eq!(
            page_for_panel(absent.clone(), "fixture", 0, 80, panel).ok(),
            Some(absent.clone()),
            "{panel:?}"
        );
        // An explicit null must never deserialize like an omitted Option.
        reject(null.clone(), panel);
    }
    row["signal_trials"]["neutral"]["levels"]["bands"] = json!([25, 25, 25, 25]);
    let mut doc = json!({"rows":[sample(),row]});
    assert_eq!(
        page_for_panel(doc.clone(), "fixture", 0, 80, Panel::SignalBands).ok(),
        Some(doc.clone())
    );
    for bad in [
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
    let mut row = paired_windows::row(30);
    row["signal_trials"]["neutral"]["trial_voice"] = json!({
        "frames":30,"voiced":1,"strong":1,"longest":1,
        "bounds":{"first":1,"last":1,"first_strong":1,"last_strong":1}
    });
    // Contrast belongs to the other channel's timing record. Adding an
    // entire contrast object to neutral would already be invalid on its own.
    row["signal_trials"]["other_neutral"]["channel_timing"] = json!({
        "strong_at_zero":2,"confident_halves":2,
        "contrast":{"ticks_10ms":0,"live_zero":0,"other_zero":0,
                    "live_corrected":0,"other_corrected":0}
    });
    assert!(round_trip(&row, Panel::VoiceBounds));
    assert!(round_trip(&row, Panel::SignalBands));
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
        // A full private row is already forbidden in an ordinary projection.
        // Isolate the two key names inside otherwise harmless metadata.
        let mut nested = json!({"nested":[{"other":{"diagnostic":value}}]});
        assert_eq!(
            non_private_voice_projection(nested.to_string()).ok(),
            Some(nested.clone())
        );
        assert_eq!(
            page_for_panel(
                json!({"rows":[row],"meta":nested}),
                "fixture",
                0,
                80,
                Panel::SignalBands
            )
            .ok(),
            Some(json!({"rows":[row]}))
        );
        nested["nested"][0]["other"] = json!({(key):value});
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
            "/signal_trials/neutral/levels/windows",
            "/signal_trials/neutral/trial_voice",
            "/signal_trials/neutral/trial_voice/bounds",
            "/signal_trials/other_neutral/paired_windows",
            "/signal_trials/other_neutral/paired_windows/aligned",
            "/signal_trials/other_neutral/paired_windows/shifted",
            "/signal_trials/other_neutral/channel_timing",
            "/signal_trials/other_neutral/channel_timing/contrast",
        ] {
            let mut bad = row.clone();
            let parent = bad.pointer_mut(path).unwrap().as_object_mut().unwrap();
            assert!(parent.insert(key.into(), value.clone()).is_none());
            reject(json!({"rows":[bad]}), Panel::SignalBands);
        }
    }
    detail["signal_trials"]["neutral"]["levels"]["signal_bands"] = json!(true);
    reject(json!({"rows":[detail]}), Panel::SignalBands);
}
