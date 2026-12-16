//! AC2. Synthetic counts only, validated at the private page boundary.
use super::{Value, json, paired_windows::row, windows::counts};
use crate::routes::voices::{
    private::{Panel, page_for_panel},
    projection,
};

const TIMING: &str = "/signal_trials/other_neutral/channel_timing";
const CONTRAST: &str = "/signal_trials/other_neutral/channel_timing/contrast";

fn abstention() -> Value {
    json!({"strong_at_zero":0, "confident_halves":0, "contrast":null})
}

fn measured(ticks: i8, live: u32, other: u32) -> Value {
    json!({
        "strong_at_zero":2,"confident_halves":2,
        "contrast":{"ticks_10ms":ticks,"live_zero":live,"other_zero":other,
                    "live_corrected":live,"other_corrected":other}
    })
}

fn with(frames: u32, timing: Value) -> Value {
    let mut r = row(frames);
    r["signal_trials"]["other_neutral"]["channel_timing"] = timing;
    r
}

fn valid(r: &Value) -> bool {
    let doc = json!({"rows":[r]});
    page_for_panel(doc.clone(), "fixture", 0, 80, Panel::Timing).ok() == Some(doc)
}

fn reject(r: &Value) {
    assert!(page_for_panel(json!({"rows":[r]}), "fixture", 0, 80, Panel::Timing).is_err());
}

#[test]
fn timing_is_optional_but_cannot_be_unsolicited_or_orphaned() {
    assert!(valid(&row(30)));
    let full = with(30, measured(-12, 0, 0));
    assert!(valid(&full));
    for panel in [
        Panel::Legacy,
        Panel::Ambient,
        Panel::Windows,
        Panel::Paired,
        Panel::Rates,
        Panel::Quality,
    ] {
        assert!(page_for_panel(json!({"rows":[full]}), "fixture", 0, 80, panel).is_err());
    }
    for bad_parent in ["paired_windows", "levels", "replay"] {
        let mut r = full.clone();
        r["signal_trials"]["other_neutral"]
            .as_object_mut()
            .unwrap()
            .remove(bad_parent);
        reject(&r);
    }
    let mut bad = full.clone();
    bad["signal_trials"]["other_neutral"]["paired_windows"]["aligned"]["blocks"] = json!(119);
    reject(&bad);
    let mut ambiguous = full.clone();
    ambiguous["evaluation"]["origin"] = json!("ambiguous");
    assert!(valid(&ambiguous));
    for parent in [
        "",
        "/evaluation",
        "/channels",
        "/signal_trials",
        "/signal_trials/neutral",
        "/signal_trials/peak",
        "/signal_trials/hp100",
        "/signal_trials/other_neutral/levels",
        "/signal_trials/other_neutral/paired_windows",
    ] {
        let mut r = row(30);
        r.pointer_mut(parent).unwrap()["channel_timing"] = abstention();
        reject(&r);
    }
    for name in ["channel_timing", "contrast", "other_corrected"] {
        let doc = json!({"rows":[],"unrelated":[{(name):null}]});
        assert!(page_for_panel(doc, "fixture", 0, 80, Panel::Timing).is_err());
    }
}

#[test]
fn timing_keeps_quality_receipts_and_private_page_limits() {
    let mut sample = with(87, measured(0, 0, 0));
    let other = &mut sample["signal_trials"]["other_neutral"];
    other["status"] = json!("unavailable");
    other["failure"] = json!("quality");
    other["quality"] = json!(3);
    other["guess"] = Value::Null;
    other["text"] = Value::Null;
    let mut rows = Vec::new();
    for index in (1..=24).rev() {
        sample["index"] = json!(index);
        rows.push(sample.clone());
    }
    let page = json!({"rows":rows});
    let read =
        |room: &str, before, now| page_for_panel(page.clone(), room, before, now, Panel::Timing);
    assert_eq!(read("fixture", 0, 80).unwrap(), page);
    assert!(read("fixture", 0, 100).is_err());
    assert!(read("other", 0, 80).is_err());
    assert!(read("fixture", 24, 80).is_err());
    sample["index"] = json!(25);
    rows.insert(0, sample);
    assert!(page_for_panel(json!({"rows": rows}), "fixture", 0, 80, Panel::Timing).is_err());
}

#[test]
fn closed_objects_require_every_field_and_integer_counts() {
    let full = with(30, measured(0, 0, 0));
    for path in [TIMING, CONTRAST] {
        let fields = full.pointer(path).unwrap().as_object().unwrap();
        for key in fields.keys() {
            let mut missing = full.clone();
            missing
                .pointer_mut(path)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(key);
            reject(&missing);
            if key == "contrast" {
                continue;
            }
            for val in [
                Value::Null,
                json!("0"),
                json!(false),
                json!(0.0),
                json!(1.5),
                json!(u64::MAX),
            ] {
                let mut r = full.clone();
                r.pointer_mut(path).unwrap()[key] = val;
                reject(&r);
            }
        }
        let mut extra = full.clone();
        extra.pointer_mut(path).unwrap()["samples"] = json!([]);
        reject(&extra);
        for wrong in [
            json!(false),
            json!({}),
            json!([2, 2, null]),
            json!([0, 0, 0, 0, 0]),
        ] {
            let mut r = full.clone();
            *r.pointer_mut(path).unwrap() = wrong;
            reject(&r);
        }
    }
    reject(&with(30, Value::Null));
    let raw = json!({"rows":[full]}).to_string();
    for key in ["channel_timing", "contrast", "ticks_10ms"] {
        let name = format!("\"{key}\":");
        assert!(projection(raw.replacen(&name, &format!("{name}null,{name}"), 1)).is_err());
    }
}

#[test]
fn short_or_near_full_requires_complete_abstention_on_either_side() {
    for frames in [1, 29] {
        assert!(valid(&with(frames, abstention())));
        reject(&with(frames, measured(1, 0, 0)));
        for key in ["strong_at_zero", "confident_halves"] {
            let mut bad = abstention();
            bad[key] = json!(1);
            reject(&with(frames, bad));
        }
    }
    for (i, side) in ["neutral", "other_neutral"].into_iter().enumerate() {
        let mut r = with(30, abstention());
        let levels = &mut r["signal_trials"][side]["levels"];
        levels["peak_abs"] = json!(32_441);
        levels["repeat_frames"] = json!(0);
        for key in ["near_full", "x2_limit", "x4_limit"] {
            levels[key] = json!(1);
        }
        levels["windows"]["near_full"] = json!(1);
        r["channels"]["clipped_samples"][i] = json!(1);
        assert!(valid(&r));
        r.pointer_mut(TIMING).unwrap()["confident_halves"] = json!(1);
        reject(&r);
        *r.pointer_mut(TIMING).unwrap() = measured(1, 0, 0);
        reject(&r);
    }
}

#[test]
fn two_votes_can_disagree_and_a_measured_zero_is_strict() {
    for votes in 0..=2 {
        for strong in 0..=2 {
            let timing = json!({"confident_halves":votes,"strong_at_zero":strong,"contrast":null});
            assert!(valid(&with(30, timing)));
        }
    }
    for key in ["strong_at_zero", "confident_halves"] {
        for bad in [-1, 3, 256] {
            let mut t = abstention();
            t[key] = json!(bad);
            reject(&with(30, t));
        }
        let mut invalid = measured(0, 0, 0);
        invalid[key] = json!(1);
        reject(&with(30, invalid));
    }
    for key in ["live_corrected", "other_corrected"] {
        let mut t = measured(0, 0, 0);
        t["contrast"][key] = json!(1);
        reject(&with(30, t));
    }
    for ticks in [-13, 13, i8::MIN, i8::MAX] {
        reject(&with(30, measured(ticks, 0, 0)));
    }
    let mut t = measured(12, 0, 0);
    t["strong_at_zero"] = json!(0);
    assert!(valid(&with(30, t.clone())));
    t["confident_halves"] = json!(1);
    reject(&with(30, t));
}

#[test]
fn zero_counts_fit_each_direction_and_share_the_discarded_margin() {
    // PW1 totals 19 and 22. Equal pooled counts cannot authorize a swap.
    let mut r = with(30, measured(-12, 19, 22));
    let pair = &mut r["signal_trials"]["other_neutral"]["paired_windows"];
    pair["aligned"]["live_quiet_other_strong"] = json!(5);
    pair["aligned"]["other_quiet_live_strong"] = json!(7);
    pair["shifted"]["live_quiet_other_strong"] = json!(14);
    pair["shifted"]["other_quiet_live_strong"] = json!(15);
    for (side, q, s) in [("neutral", 5, 7), ("other_neutral", 7, 5)] {
        r["signal_trials"][side]["levels"]["windows"] = counts(120, q, s, 0, [0; 3]);
    }
    assert!(valid(&r));
    for (live, other, expected) in [
        (20, 21, false),
        (18, 23, false),
        (8, 9, true),
        (8, 8, false),
    ] {
        *r.pointer_mut(TIMING).unwrap() = measured(1, live, other);
        assert_eq!(valid(&r), expected);
    }
}

#[test]
fn both_count_pairs_fit_the_trimmed_support_without_wraparound() {
    for frames in [30, 87] {
        let half = 2 * frames;
        let mut r = with(frames, measured(12, 4 * frames - 13, 4 * frames - 12));
        for side in ["neutral", "other_neutral"] {
            r["signal_trials"][side]["levels"]["windows"] =
                counts(4 * frames, half, half, 0, [0; 3]);
        }
        let pair = &mut r["signal_trials"]["other_neutral"]["paired_windows"];
        for name in ["aligned", "shifted"] {
            pair[name]["live_quiet_other_strong"] = json!(half);
            pair[name]["other_quiet_live_strong"] = json!(half);
        }
        pair["shifted"]["live_quiet_other_strong"] = json!(half - 1);
        assert!(valid(&r));
        for key in [
            "live_zero",
            "other_zero",
            "live_corrected",
            "other_corrected",
        ] {
            let mut bad = r.clone();
            let n = bad.pointer(CONTRAST).unwrap()[key].as_u64().unwrap();
            for val in [json!(-1), json!(n + 1), json!(u16::MAX), json!(65536)] {
                bad.pointer_mut(CONTRAST).unwrap()[key] = val;
                reject(&bad);
            }
        }
    }
}
