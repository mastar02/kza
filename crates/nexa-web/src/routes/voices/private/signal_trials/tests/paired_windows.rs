//! Exercise PW1 at the private page boundary with synthetic counts only.
use super::{
    Value,
    ambient::ambient,
    json,
    levels::{constant, measured},
    paired, reject, valid,
    windows::counts,
};
use crate::routes::voices::{
    private::{Panel, page_for_panel},
    projection,
};

const PAIR: &str = "/signal_trials/other_neutral/paired_windows";
const PANELS: [Panel; 5] = [
    Panel::Legacy,
    Panel::Ambient,
    Panel::Windows,
    Panel::Paired,
    Panel::Rates,
];

fn phase(blocks: u32, [qq, qs, sq, a, b]: [u32; 5]) -> Value {
    json!({
        "blocks":blocks, "both_quiet":qq,
        "live_quiet_other_strong":qs, "other_quiet_live_strong":sq,
        "live_gap":a, "other_gap":b,
    })
}

pub(super) fn empty(n: u32) -> Value {
    json!({"aligned":phase(n, [0; 5]), "shifted":phase(n - 1, [0; 5])})
}

pub(super) fn row(frames: u32) -> Value {
    let n = 4 * frames;
    let mut levels = constant(1280 * frames, 1024);
    levels["windows"] = counts(n, 0, n, 0, [0; 3]);
    let mut row = measured(paired(), frames * 80, levels);
    row["channels"] = ambient(frames)["channels"].clone();
    row["signal_trials"]["other_neutral"] = row["signal_trials"]["neutral"].clone();
    row["signal_trials"]["other_neutral"]["paired_windows"] = empty(n);
    row
}

#[test]
fn only_the_other_neutral_reading_can_carry_named_pairs_and_phases() {
    let full = row(2);
    assert!(valid(&full));
    for view in ["neutral", "peak", "hp100"] {
        let mut bad = full.clone();
        bad["signal_trials"][view] = full["signal_trials"]["other_neutral"].clone();
        reject(&bad);
    }
    for path in [
        "",
        "/evaluation",
        "/channels",
        "/signal_trials",
        "/signal_trials/other_neutral/replay",
        "/signal_trials/other_neutral/levels",
        "/signal_trials/other_neutral/levels/windows",
    ] {
        let mut bad = full.clone();
        bad.pointer_mut(path).unwrap()["paired_windows"] = empty(8);
        reject(&bad);
    }
    let positional = json!([8, 0, 0, 0, 0, 0]);
    for path in [
        PAIR.to_owned(),
        format!("{PAIR}/aligned"),
        format!("{PAIR}/shifted"),
    ] {
        let fields = full.pointer(&path).unwrap().as_object().unwrap();
        for field in fields.keys() {
            let mut bad = full.clone();
            bad.pointer_mut(&path)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(field);
            reject(&bad);
            if path == PAIR {
                continue;
            }
            for value in [
                Value::Null,
                json!(-1),
                json!(false),
                json!("0"),
                json!(0.0),
                json!(0.5),
                json!(u16::MAX),
                json!(65536),
                json!(u64::MAX),
            ] {
                let mut bad = full.clone();
                bad.pointer_mut(&path).unwrap()[field] = value;
                reject(&bad);
            }
        }
        for invalid in [
            Value::Null,
            json!({}),
            json!(true),
            positional.clone(),
            json!([phase(8, [0; 5]), phase(7, [0; 5])]),
        ] {
            let mut bad = full.clone();
            *bad.pointer_mut(&path).unwrap() = invalid;
            reject(&bad);
        }
        for key in ["series", "pcm_f32le", "positions"] {
            let mut bad = full.clone();
            bad.pointer_mut(&path).unwrap()[key] = json!([1, 2]);
            reject(&bad);
        }
    }
    let raw = json!({"rows":[full]}).to_string();
    assert!(projection(raw.clone()).is_ok());
    for key in ["paired_windows", "aligned", "live_gap"] {
        let key = format!("\"{key}\":");
        let duplicate = raw.replacen(&key, &format!("{key}null,{key}"), 1);
        assert!(projection(duplicate).is_err());
    }
}

#[test]
fn requires_a_paired_primary_with_two_measured_neutral_replays() {
    for origin in ["direct", "ambiguous"] {
        let mut full = row(25);
        full["evaluation"]["origin"] = json!(origin);
        assert!(valid(&full));
        for name in ["neutral", "other_neutral"] {
            for field in ["replay", "levels", "levels/windows"] {
                let mut bad = full.clone();
                let (parent, key) = field.rsplit_once('/').unwrap_or(("", field));
                let reading = &mut bad["signal_trials"][name];
                let holder = if parent.is_empty() {
                    reading
                } else {
                    &mut reading[parent]
                };
                holder.as_object_mut().unwrap().remove(key).unwrap();
                reject(&bad);
            }
            let mut failed = full.clone();
            let reading = &mut failed["signal_trials"][name];
            reading["status"] = json!("unavailable");
            reading["text"] = Value::Null;
            reading["guess"] = Value::Null;
            reading["failure"] = json!("empty");
            assert!(valid(&failed));
            failed["signal_trials"][name]["failure"] = json!("timeout");
            reject(&failed);
        }
    }
    let mut no_card = row(25);
    no_card.as_object_mut().unwrap().remove("channels");
    reject(&no_card);
    for origin in ["secondary", "cut"] {
        let mut bad = row(25);
        bad["evaluation"]["origin"] = json!(origin);
        reject(&bad);
    }
    let mut chat = ambient(25);
    chat["signal_trials"] = row(25)["signal_trials"].clone();
    reject(&chat);
}

#[test]
fn denominators_are_distinct_and_shifted_counts_have_their_own_support() {
    for frames in [1, 2, 87] {
        let full = row(frames);
        assert!(valid(&full));
        for name in ["aligned", "shifted"] {
            let mut bad = full.clone();
            bad.pointer_mut(PAIR).unwrap()[name]["blocks"] =
                json!(frames * 4 - u32::from(name == "aligned"));
            reject(&bad);
        }
    }
    let mut short = row(1);
    short.pointer_mut(PAIR).unwrap()["shifted"] = phase(3, [0, 1, 0, 1, 0]);
    reject(&short);
    // A short dip can straddle two strong aligned blocks. The shifted
    // phase has no W20 marginals of its own.
    let mut shifted = row(2);
    // Seven eighths at -1024. The missing eighth occupies the last
    // half of one aligned block and the first half of the following one.
    let levels = &mut shifted["signal_trials"]["neutral"]["levels"];
    levels["rms_floor"] = json!(957);
    levels["bias_abs"] = json!(896);
    levels["zeros"] = json!(320);
    levels["zero_run"] = json!(320);
    levels["repeat_frames"] = json!(0);
    shifted.pointer_mut(PAIR).unwrap()["shifted"] = phase(7, [0, 1, 0, 1, 0]);
    assert!(valid(&shifted));
    for invalid in [
        [2, 3, 3, 0, 0], // disjoint counts exceed seven
        [0, 0, 1, 1, 0],
        [0, 1, 0, 0, 1], // wrong direction
        [0, 2, 2, 2, 2], // four supported blocks with only three interior positions
    ] {
        shifted.pointer_mut(PAIR).unwrap()["shifted"] = phase(7, invalid);
        reject(&shifted);
    }
}

#[test]
fn aligned_intersections_fit_both_marginals_and_five_block_support_in_either_direction() {
    let views = ["neutral", "other_neutral"];
    for reverse in [false, true] {
        let check = |a: [u32; 3], b: [u32; 3], [qq, qs, sq, ga, gb]: [u32; 5], expected: bool| {
            let mut r = row(2);
            let margins = if reverse { [b, a] } else { [a, b] };
            for (name, [quiet, strong, gap]) in views.into_iter().zip(margins) {
                let gaps = [u32::from(gap > 0), gap, gap];
                r["signal_trials"][name]["levels"]["windows"] = counts(8, quiet, strong, 0, gaps);
            }
            let aligned = if reverse {
                [qq, sq, qs, gb, ga]
            } else {
                [qq, qs, sq, ga, gb]
            };
            r.pointer_mut(PAIR).unwrap()["aligned"] = phase(8, aligned);
            assert_eq!(valid(&r), expected, "{margins:?} {aligned:?}");
            if !expected {
                reject(&r);
            }
        };
        check([3, 5, 2], [2, 6, 0], [1, 2, 1, 2, 0], true);
        check([3, 5, 2], [2, 6, 0], [1, 3, 1, 2, 0], false); // quiet total
        check([4, 4, 0], [1, 2, 0], [0, 3, 0, 0, 0], false); // opposite strong
        check([3, 5, 1], [2, 6, 0], [1, 2, 1, 2, 0], false); // own gap blocks
        check([3, 5, 2], [2, 5, 0], [1, 2, 1, 2, 0], false); // only five strong for two gaps
        check([5, 2, 0], [5, 2, 0], [2, 2, 2, 0, 0], true);
        check([5, 2, 0], [5, 2, 0], [1, 2, 2, 0, 0], false); // quiet intersection
        check([4, 4, 0], [0, 6, 0], [0, 2, 0, 0, 0], true);
        check([4, 4, 0], [0, 6, 0], [0, 1, 0, 0, 0], false); // quiet/strong intersection
    }
}

#[test]
fn every_panel_validates_the_last_pair_before_any_projection() {
    let mut rows = Vec::new();
    for index in (1..=24).rev() {
        let mut r = match index {
            2 => ambient(10),
            3 => paired(), // legacy paired row without levels
            _ => row(87),
        };
        r["index"] = json!(index);
        rows.push(r);
    }
    let full = json!({"rows":rows});
    let mut windows = full.clone();
    for r in windows["rows"].as_array_mut().unwrap() {
        if let Some(other) = r["signal_trials"].get_mut("other_neutral") {
            other.as_object_mut().unwrap().remove("paired_windows");
        }
    }
    let mut old = windows.clone();
    for r in old["rows"].as_array_mut().unwrap() {
        for reading in r["signal_trials"].as_object_mut().unwrap().values_mut() {
            if let Some(levels) = reading.get_mut("levels") {
                levels.as_object_mut().unwrap().remove("windows");
            }
        }
    }
    let mut legacy = old.clone();
    legacy["rows"][22]
        .as_object_mut()
        .unwrap()
        .remove("signal_trials");
    let project = |doc: &Value, panel| {
        page_for_panel(
            projection(doc.to_string()).unwrap(),
            "fixture",
            0,
            80,
            panel,
        )
    };
    for (panel, expected) in [
        (Panel::Rates, &full),
        (Panel::Paired, &full),
        (Panel::Windows, &windows),
        (Panel::Ambient, &old),
        (Panel::Legacy, &legacy),
    ] {
        assert_eq!(&project(&full, panel).unwrap(), expected);
    }
    assert_eq!(project(&windows, Panel::Paired).unwrap(), windows);
    let mut bad = full.clone();
    bad["rows"][23].pointer_mut(PAIR).unwrap()["aligned"]["both_quiet"] = json!(1);
    let mut extra = rows[0].clone();
    extra["index"] = json!(25);
    rows.insert(0, extra);
    for panel in PANELS {
        assert!(project(&bad, panel).is_err());
        assert!(project(&json!({"rows":rows}), panel).is_err());
        assert!(project(&json!({"rows":[],"paired_windows":null}), panel).is_err());
        assert!(project(&json!({"rows":[],"other":[{"paired_windows":true}]}), panel).is_err());
        assert!(page_for_panel(full.clone(), "fixture", 0, 100, panel).is_err());
        assert!(page_for_panel(full.clone(), "other", 0, 80, panel).is_err());
    }
}
