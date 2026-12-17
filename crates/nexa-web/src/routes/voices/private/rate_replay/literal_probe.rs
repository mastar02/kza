//! WN10. A negotiated, optional measurement of the third reading only.
use super::super::quality::PANELS;
use super::{
    Panel, Panel::LiteralProbe, Value, incomplete, json, measured, page_for_panel, project,
};
use crate::routes::voices::projection;

fn probed(ms: u32) -> Value {
    let mut row = measured(ms);
    row["evaluation"]["literal_probe"] = json!({"label":4,"band":3});
    row
}

fn accepted(row: &Value) -> bool {
    project(row, LiteralProbe) == Some(json!({"rows":[row]}))
}

#[test]
fn negotiated_only_and_omission_preserves_the_previous_wire() {
    for ms in [319, 320, 321, 6999, 7000, 7001] {
        let previous = measured(ms);
        let expected = project(&previous, Panel::SignalBands).unwrap().to_string();
        assert_eq!(
            project(&previous, LiteralProbe).unwrap().to_string(),
            expected
        );
        let row = probed(ms);
        for panel in PANELS {
            assert!(project(&previous, panel).is_some());
            assert!(project(&row, panel).is_none(), "{panel:?}");
        }
        if matches!(ms, 319 | 7001) {
            assert!(project(&row, LiteralProbe).is_none());
        } else {
            assert!(accepted(&row));
        }
    }
}

#[test]
fn a_new_reader_can_still_receive_an_old_or_pending_comparison() {
    let mut row = measured(640);
    row["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("rate_replay");
    assert!(accepted(&row));
    row["evaluation"].as_object_mut().unwrap().remove("replay");
    assert!(accepted(&row));
    row["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("third_failure");
    row["evaluation"]["status"] = json!("pending");
    assert!(accepted(&row));
    row["evaluation"]["literal_probe"] = Value::Null;
    assert!(project(&row, LiteralProbe).is_none());
}

#[test]
fn label_and_band_are_closed_integers_with_a_shared_zero() {
    let mut row = probed(640);
    for label in 0..=5 {
        for band in 0..=4 {
            row["evaluation"]["literal_probe"] = json!({ "label":label, "band":band });
            if label <= 4 && band <= 3 && (label == 0) == (band == 0) {
                assert!(accepted(&row));
            } else {
                assert!(project(&row, LiteralProbe).is_none());
            }
        }
    }
    for bad in [
        Value::Null,
        json!({}),
        json!([1, 2]),
        json!({"label":1}),
        json!({"band":2}),
        json!({"label":1,"band":2,"extra":0}),
    ] {
        row["evaluation"]["literal_probe"] = bad;
        assert!(project(&row, LiteralProbe).is_none());
    }
    for key in ["label", "band"] {
        for bad in [
            Value::Null,
            json!(true),
            json!(1.0),
            json!(-1),
            json!(256),
            json!("1"),
            json!([1]),
        ] {
            let mut bad_row = probed(640);
            bad_row["evaluation"]["literal_probe"][key] = bad;
            assert!(project(&bad_row, LiteralProbe).is_none());
        }
    }
    let wire = json!({"rows":[probed(640)]}).to_string();
    assert!(projection(wire.clone()).is_ok());
    let duplicate = wire.replacen(r#""label":"#, r#""labe\u006c":1,"label":"#, 1);
    assert!(projection(duplicate).is_err());
}

#[test]
fn a_third_response_with_both_valid_replays_is_required_even_for_abstention() {
    let mut row = probed(640);
    row["evaluation"]["literal_probe"] = json!({"label":0,"band":0});
    for reason in [
        "empty",
        "quality",
        "storage",
        "interrupted",
        "busy",
        "operation",
        "timeout",
    ] {
        row["evaluation"]["third_failure"] = json!(reason);
        if matches!(reason, "empty" | "quality" | "storage") {
            assert!(accepted(&row));
        } else {
            assert!(project(&row, LiteralProbe).is_none());
        }
    }
    row["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("third_failure");
    assert!(accepted(&row));
    row["evaluation"]["status"] = json!("pending");
    assert!(project(&row, LiteralProbe).is_none());
    row["evaluation"]["status"] = json!("done");
    row["evaluation"]["text"] = row["text"].clone();
    row["evaluation"]["third"] = row["evaluation"]["first"].clone();
    assert!(accepted(&row));
    for (key, field) in [("replay", "primary_ms"), ("rate_replay", "frame_11")] {
        let mut bad = row.clone();
        bad["evaluation"].as_object_mut().unwrap().remove(key);
        assert!(project(&bad, LiteralProbe).is_none());
        bad["evaluation"][key] = Value::Null;
        assert!(project(&bad, LiteralProbe).is_none());
        bad["evaluation"][key] = row["evaluation"][key].clone();
        bad["evaluation"][key][field] = json!(0);
        assert!(project(&bad, LiteralProbe).is_none());
    }
}

#[test]
fn a_valid_result_cannot_migrate_to_a_guess_profile_or_page() {
    let row = incomplete();
    assert!(accepted(&row));
    let probe = json!({"label":1,"band":2});
    let mut valid = row.clone();
    valid["evaluation"]["literal_probe"] = probe.clone();
    assert!(accepted(&valid));
    for path in [
        "",
        "/evaluation/replay",
        "/evaluation/rate_replay",
        "/signal_trials",
        "/signal_trials/neutral",
        "/signal_trials/neutral/replay",
    ] {
        let mut bad = row.clone();
        bad.pointer_mut(path).unwrap()["literal_probe"] = probe.clone();
        assert!(project(&bad, LiteralProbe).is_none(), "{path}");
    }
    let mut bad = probed(640);
    bad["evaluation"]["first"]["literal_probe"] = probe.clone();
    assert!(project(&bad, LiteralProbe).is_none());
    for doc in [
        json!({"rows":[row],"literal_probe":probe}),
        json!({"rows":[row],"metadata":[{"literal_probe":probe}]}),
    ] {
        assert!(page_for_panel(doc, "fixture", 0, 80, LiteralProbe).is_err());
    }
}
