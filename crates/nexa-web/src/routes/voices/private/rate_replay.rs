//! RW2. Synthetic third-pass measurements, independent of the signal trials.
mod literal_probe;

use super::{Panel, RateReplay, Value, json, page_for_panel, query, take_panel};

const PANELS: [Panel; 5] = [
    Panel::Legacy,
    Panel::Ambient,
    Panel::Windows,
    Panel::Paired,
    Panel::Rates,
];

fn measured(duration_ms: u32) -> Value {
    json!({
        "room_id":"fixture","index":2,"kind":"conversation","at_ms":50_000,
        "duration_ms":duration_ms,"session":1,"voice":null,"continues":false,"interrupted":false,
        "admitted":null,"text":"Prueba","alternative":null,"check":"unavailable","changed":false,
        "expires_at":100,"older":false,"evaluation":{
            "origin":"ambient","status":"unavailable","third_failure":"quality",
            "text":null,"changed":false,"possible_miss":false,
            "first":{"named":false,"intent":"unknown","target":null,"percent":null},
            "second":null,"third":null,
            "replay":{"primary_peak":0.4,"primary_ms":80,"probe_peak":0.9,"probe_ms":160},
            "rate_replay":{"peak_11":0.0,"frame_11":1,"peak_12":1.0,"frame_12":1}
        }
    })
}

fn project(row: &Value, panel: Panel) -> Option<Value> {
    page_for_panel(json!({"rows":[row]}), "fixture", 0, 80, panel).ok()
}

fn reject(row: &Value) {
    for panel in PANELS {
        assert!(project(row, panel).is_none(), "{panel:?}");
    }
}

#[test]
fn rate_capability_stays_in_web_and_older_clients_keep_the_base() {
    let bare = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
    let mut full = bare.clone();
    let keys = [
        "ambient_signals",
        "signal_windows",
        "paired_windows",
        "rate_replay",
    ];
    for key in keys {
        full[key] = json!(true);
    }
    assert!(query(&full).is_err());
    for key in keys {
        for bad in [
            Value::Null,
            json!(false),
            json!(1),
            json!("true"),
            json!({}),
            json!([true]),
        ] {
            let mut invalid = full.clone();
            invalid[key] = bad;
            assert!(take_panel(&mut invalid).is_err());
        }
        if key != "rate_replay" {
            let mut invalid = full.clone();
            invalid.as_object_mut().unwrap().remove(key);
            assert!(take_panel(&mut invalid).is_err());
        }
    }
    assert_eq!(take_panel(&mut full).ok(), Some(Panel::Rates));
    assert_eq!(full, bare);
    assert!(query(&full).is_ok());

    let row = measured(2000);
    let mut old = row.clone();
    old["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("rate_replay");
    for panel in PANELS {
        let expected = if panel == Panel::Rates { &row } else { &old };
        assert_eq!(project(&row, panel), Some(json!({"rows":[expected]})));
        assert_eq!(project(&old, panel), Some(json!({"rows":[old]})));
    }
}

#[test]
fn named_pair_requires_both_complete_rates_and_a_valid_base_before_projection() {
    let row = measured(2000);
    for field in ["peak_11", "frame_11", "peak_12", "frame_12"] {
        let mut missing = row.clone();
        missing["evaluation"]["rate_replay"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        reject(&missing);
        for bad in [Value::Null, json!(true), json!(-1), json!("1")] {
            let mut invalid = row.clone();
            invalid["evaluation"]["rate_replay"][field] = bad;
            reject(&invalid);
        }
    }
    for bad in [
        Value::Null,
        json!([0.1, 1, 0.2, 2]),
        json!({}),
        json!(false),
    ] {
        let mut invalid = row.clone();
        invalid["evaluation"]["rate_replay"] = bad;
        reject(&invalid);
    }
    for (key, bad) in [
        ("peak_11", json!(1.001)),
        ("peak_12", json!(1.001)),
        ("frame_11", json!(1.5)),
        ("frame_12", json!(1.5)),
        ("frame_11", json!(0)),
        ("frame_12", json!(0)),
        ("audio", json!("synthetic")),
    ] {
        let mut invalid = row.clone();
        invalid["evaluation"]["rate_replay"][key] = bad;
        reject(&invalid);
    }
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = RateReplay {
            peak_11: p,
            frame_11: 1,
            peak_12: 0.,
            frame_12: 1,
        };
        assert!(!bad.valid(2000));
        bad.peak_11 = 0.;
        bad.peak_12 = p;
        assert!(!bad.valid(2000));
    }
    let mut missing = row.clone();
    missing["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("replay");
    reject(&missing);
    for bad in [
        Value::Null,
        json!([0.4, 0.9, 80, 160]),
        json!({"primary_peak":1}),
    ] {
        let mut invalid = row.clone();
        invalid["evaluation"]["replay"] = bad;
        reject(&invalid);
    }
    let mut invalid = row.clone();
    invalid["evaluation"]["replay"]["probe_ms"] = json!(2880);
    reject(&invalid);
    for reason in [
        "empty",
        "quality",
        "storage",
        "busy",
        "timeout",
        "operation",
        "interrupted",
    ] {
        let mut tested = row.clone();
        tested["evaluation"]["third_failure"] = json!(reason);
        if matches!(reason, "empty" | "quality" | "storage") {
            assert_eq!(
                project(&tested, Panel::Rates),
                Some(json!({"rows":[tested]}))
            );
        } else {
            reject(&tested);
        }
    }
    let mut pending = row;
    pending["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("third_failure");
    pending["evaluation"]["status"] = json!("pending");
    reject(&pending);
}

#[test]
fn round_up_the_source_before_rounding_down_emitted_frames() {
    for (duration, end_11, end_12) in [
        (1, 12, 13),
        (80, 12, 13),
        (81, 13, 14),
        (2000, 38, 42),
        (2001, 39, 43),
        (5080, 81, 88),
        (12000, 176, 192),
    ] {
        let mut row = measured(duration);
        row["evaluation"]["rate_replay"]["frame_11"] = json!(end_11);
        row["evaluation"]["rate_replay"]["frame_12"] = json!(end_12);
        assert_eq!(project(&row, Panel::Rates), Some(json!({"rows":[row]})));
        for (key, end) in [("frame_11", end_11), ("frame_12", end_12)] {
            let mut bad = row.clone();
            bad["evaluation"]["rate_replay"][key] = json!(end + 1);
            reject(&bad);
        }
    }
    reject(&measured(0));
    reject(&measured(12001));
}

fn incomplete() -> Value {
    let mut row: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateIncomplete.json"
    )))
    .unwrap();
    let base = measured(5080);
    let evaluation = &base["evaluation"];
    row["evaluation"]["replay"] = evaluation["replay"].clone();
    row["evaluation"]["rate_replay"] = evaluation["rate_replay"].clone();
    row["signal_trials"]["neutral"]["replay"] = evaluation["replay"].clone();
    row
}

#[test]
fn only_third_comparisons_can_carry_rate_replays() {
    let row = incomplete();
    let evaluation = &row["evaluation"];
    assert_eq!(project(&row, Panel::Rates), Some(json!({"rows":[row]})));
    for path in [
        "",
        "/evaluation/replay",
        "/signal_trials",
        "/signal_trials/neutral",
        "/signal_trials/neutral/replay",
        "/signal_trials/hp100",
        "/signal_trials/peak",
    ] {
        let mut bad = row.clone();
        bad.pointer_mut(path).unwrap()["rate_replay"] = evaluation["rate_replay"].clone();
        reject(&bad);
    }
    for key in ["rate_replay", "peak_11", "frame_11", "peak_12", "frame_12"] {
        let doc = json!({"rows":[row],"metadata":[{(key):0}]});
        assert!(page_for_panel(doc, "fixture", 0, 80, Panel::Rates).is_err());
    }
}
