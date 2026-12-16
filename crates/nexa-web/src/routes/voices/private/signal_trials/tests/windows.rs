//! W20 checks at the private page boundary. All measurements are synthetic.
use super::{
    Value,
    ambient::ambient,
    json,
    levels::{constant, incomplete, measured},
    paired, reject, sample, valid,
};
use crate::routes::voices::{
    private::{Panel, page_for_panel},
    projection,
};

const WINDOWS: &str = "/signal_trials/neutral/levels/windows";

pub(super) fn counts(
    blocks: u32,
    quiet: u32,
    strong: u32,
    near_full: u32,
    gaps: [u32; 3],
) -> Value {
    json!({
        "blocks":blocks, "quiet":quiet, "strong":strong, "near_full":near_full,
        "gap_runs":gaps[0], "gap_blocks":gaps[1], "max_gap":gaps[2],
    })
}

fn with_counts(ms: u32, mut levels: Value, windows: Value) -> Value {
    levels["windows"] = windows;
    measured(sample(), ms, levels)
}

fn reject_count(row: &Value, field: &str, value: Value) {
    let mut invalid = row.clone();
    invalid.pointer_mut(WINDOWS).unwrap()[field] = value;
    reject(&invalid);
}

#[test]
fn windows_are_exactly_seven_named_unsigned_integers_or_absent() {
    let row = with_counts(80, constant(1280, 512), counts(4, 0, 4, 0, [0; 3]));
    assert!(valid(&row));
    let fields = row.pointer(WINDOWS).unwrap().as_object().unwrap();
    for key in fields.keys() {
        let mut partial = row.clone();
        partial
            .pointer_mut(WINDOWS)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(key);
        reject(&partial);
        for bad in [
            Value::Null,
            json!(-1),
            json!(false),
            json!(true),
            json!("0"),
            json!(0.25),
            json!(fields[key].as_f64().unwrap()),
            json!([]),
            json!({}),
            json!(u32::MAX),
            json!(u64::from(u32::MAX) + 1),
            json!(u64::MAX),
        ] {
            reject_count(&row, key, bad);
        }
    }
    reject_count(&row, "positions", json!([]));
    for bad in [
        Value::Null,
        json!([4, 0, 4, 0, 0, 0, 0]),
        json!({}),
        json!(false),
    ] {
        let mut invalid = row.clone();
        *invalid.pointer_mut(WINDOWS).unwrap() = bad;
        reject(&invalid);
    }
    let mut misplaced = sample();
    misplaced["signal_trials"]["neutral"]["windows"] = json!(fields);
    reject(&misplaced);
    let encoded = json!({"rows":[row]}).to_string();
    let duplicate = encoded.replacen("\"blocks\":4", "\"blocks\":4,\"blocks\":4", 1);
    assert!(projection(encoded).is_ok());
    assert!(projection(duplicate).is_err());
}

#[test]
fn only_complete_blocks_count_even_at_the_peak_and_duration_limits() {
    for ms in [1, 19, 20, 21, 79, 80, 81, 6999, 7000] {
        let blocks = ms / 20;
        for peak in [0, 32, 33, 511, 512, 32_440, 32_441, 32_768] {
            let n = |yes| if yes { blocks } else { 0 };
            let windows = counts(
                blocks,
                n(peak <= 32),
                n(peak >= 512),
                n(peak >= 32_441),
                [0; 3],
            );
            let row = with_counts(ms, constant(ms * 16, peak), windows);
            assert!(valid(&row));
            reject_count(&row, "blocks", json!(blocks + 1));
            reject_count(&row, "quiet", json!(blocks + 1));
            reject_count(&row, "strong", json!(blocks + 1));
            if blocks > 0 {
                reject_count(&row, "blocks", json!(blocks - 1));
                if peak <= 32 {
                    reject_count(&row, "quiet", json!(blocks - 1));
                }
                if peak == 511 {
                    reject_count(&row, "strong", json!(1));
                }
                if peak == 512 {
                    reject_count(&row, "quiet", json!(1));
                }
                if peak >= 32_441 {
                    reject_count(&row, "near_full", json!(blocks - 1));
                    reject_count(&row, "strong", json!(blocks - 1));
                }
            }
        }
    }
}

#[test]
fn near_full_blocks_are_bounded_by_samples_including_the_unmeasured_tail() {
    // All sixteen near-limit samples are in the last millisecond.
    let mut tail = constant(336, 32_768);
    for field in ["near_full", "rails", "x2_limit", "x4_limit"] {
        tail[field] = json!(16);
    }
    tail["zeros"] = json!(320);
    tail["zero_run"] = json!(320);
    tail["rms_floor"] = json!(7150);
    tail["bias_abs"] = json!(1560);
    let windows = counts(1, 1, 0, 0, [0; 3]);
    assert!(valid(&with_counts(21, tail.clone(), windows.clone())));
    tail["zeros"] = json!(319);
    tail["zero_run"] = json!(319);
    tail["rms_floor"] = json!(7370);
    tail["bias_abs"] = json!(1657);
    for field in ["near_full", "rails", "x2_limit", "x4_limit"] {
        tail[field] = json!(17);
    }
    reject(&with_counts(21, tail, windows));
    // A single nonzero sample cannot occur in two different blocks.
    let sparse = json!({
        "samples":640,"peak_abs":32_768,"rms_floor":1295,"bias_abs":51,
        "zeros":639,"zero_run":639,"repeat_frames":0,
        "near_full":1,"rails":1,"x2_limit":1,"x4_limit":1,
    });
    let row = with_counts(40, sparse.clone(), counts(2, 1, 1, 1, [0; 3]));
    assert!(valid(&row));
    reject(&with_counts(40, sparse, counts(2, 0, 2, 1, [0; 3])));
    let mut both = constant(640, 512);
    both["peak_abs"] = json!(32_441);
    both["rms_floor"] = json!(1380);
    both["bias_abs"] = json!(561);
    for field in ["near_full", "x2_limit", "x4_limit"] {
        both[field] = json!(1);
    }
    reject(&with_counts(40, both, counts(2, 0, 2, 2, [0; 3])));
}

#[test]
fn gap_runs_can_share_a_strong_endpoint_and_must_fit_the_quiet_blocks() {
    let levels = json!({
        "samples":3520,"peak_abs":512,"rms_floor":267,"bias_abs":139,
        "zeros":2560,"zero_run":960,"repeat_frames":0,
        "near_full":0,"rails":0,"x2_limit":0,"x4_limit":0,
    });
    let crop = |gaps| with_counts(220, levels.clone(), counts(11, 8, 3, 0, gaps));
    for gaps in [[1, 2, 2], [2, 2, 1], [2, 4, 3], [2, 5, 3], [2, 6, 3]] {
        assert!(valid(&crop(gaps)));
    }
    for gaps in [
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
        [2, 1, 1],
        [1, 1, 0],
        [1, 1, 2],
        [2, 3, 3],
        [2, 7, 3],
        [2, 9, 5],
        [3, 5, 3],
        [2, 6, u32::MAX],
    ] {
        reject(&crop(gaps));
    }
}

fn all_views(mut row: Value, with_windows: bool) -> Value {
    let ms = u32::try_from(row["duration_ms"].as_u64().unwrap()).unwrap();
    let mut levels = constant(ms * 16, 32_768);
    if with_windows {
        levels["windows"] = counts(ms / 20, 0, ms / 20, ms / 20, [0; 3]);
    }
    row = measured(row, ms, levels);
    let done = row["signal_trials"]["neutral"].clone();
    for trial in row["signal_trials"].as_object_mut().unwrap().values_mut() {
        *trial = done.clone();
    }
    row
}

#[test]
fn panel_negotiation_keeps_only_verified_fields_in_each_kind_and_view() {
    for base in [paired(), incomplete(), ambient(87)] {
        let full = all_views(base.clone(), true);
        let old = all_views(base, false);
        let mut legacy = old.clone();
        if legacy["kind"] == "conversation" {
            legacy.as_object_mut().unwrap().remove("signal_trials");
        }
        let project = |row: &Value, panel| {
            let data = projection(json!({"rows":[row]}).to_string()).unwrap();
            page_for_panel(data, "fixture", 0, 80, panel).unwrap()
        };
        assert_eq!(project(&full, Panel::Windows), json!({"rows":[full]}));
        assert_eq!(project(&old, Panel::Windows), json!({"rows":[old]}));
        assert_eq!(project(&full, Panel::Ambient), json!({"rows":[old]}));
        assert_eq!(project(&full, Panel::Legacy), json!({"rows":[legacy]}));
        for view in full["signal_trials"].as_object().unwrap().keys() {
            let mut malformed = full.clone();
            malformed["signal_trials"][view]["levels"]["windows"]["near_full"] = json!(0);
            for panel in [Panel::Legacy, Panel::Ambient, Panel::Windows] {
                assert!(
                    page_for_panel(json!({"rows":[malformed]}), "fixture", 0, 80, panel).is_err()
                );
            }
            let mut no_replay = full.clone();
            no_replay["signal_trials"][view]
                .as_object_mut()
                .unwrap()
                .remove("replay");
            reject(&no_replay);
        }
    }
}

#[test]
fn measured_failures_and_older_views_can_coexist_without_changing_replay_rules() {
    let mut row = all_views(paired(), true);
    row["signal_trials"]["hp100"] = sample()["signal_trials"]["hp100"].clone();
    row["signal_trials"]["peak"] = all_views(paired(), false)["signal_trials"]["peak"].clone();
    let other = &mut row["signal_trials"]["other_neutral"];
    other["status"] = json!("unavailable");
    other["text"] = Value::Null;
    other["guess"] = Value::Null;
    other["failure"] = json!("quality");
    assert!(valid(&row));
    let mut bad = row.clone();
    bad["signal_trials"]["other_neutral"]["failure"] = json!("timeout");
    reject(&bad);
    row["signal_trials"]["neutral"]["replay"]["primary_ms"] = json!(79);
    reject(&row);
}

#[test]
fn all_panels_validate_the_last_row_before_hiding_any_fields() {
    let mut rows = Vec::new();
    for index in (1..=24).rev() {
        let mut row = match index {
            1 => all_views(ambient(10), true),
            2 => all_views(incomplete(), true),
            3 => all_views(paired(), false),
            _ => all_views(paired(), true),
        };
        row["index"] = json!(index);
        rows.push(row);
    }
    let doc = json!({"rows":rows});
    let mut bad = doc.clone();
    bad["rows"][23]["signal_trials"]["hp100"]["levels"]["windows"]["quiet"] = json!(1);
    let mut extra = rows[0].clone();
    extra["index"] = json!(25);
    rows.insert(0, extra);
    for panel in [Panel::Legacy, Panel::Ambient, Panel::Windows] {
        let project = |page, now| page_for_panel(page, "fixture", 0, now, panel);
        assert!(project(doc.clone(), 80).is_ok());
        assert!(project(doc.clone(), 100).is_err());
        assert!(project(bad.clone(), 80).is_err());
        assert!(project(json!({"rows":rows}), 80).is_err());
    }
}
