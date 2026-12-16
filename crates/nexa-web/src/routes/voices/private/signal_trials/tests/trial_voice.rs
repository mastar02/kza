//! AC4. Only aggregate VAD evidence on a complete, authorized replay.
use super::{
    Value,
    ambient::ambient,
    json,
    levels::{constant, incomplete, measured},
    paired, sample,
};
use crate::routes::voices::{
    private::{Panel, page_for_panel},
    projection,
};

fn counts(frames: u32, voiced: u32, strong: u32, longest: u32) -> Value {
    json!({"frames":frames, "voiced":voiced, "strong":strong, "longest":longest})
}

fn project(row: &Value, panel: Panel) -> Option<Value> {
    page_for_panel(json!({"rows":[row]}), "fixture", 0, 80, panel).ok()
}

fn valid(row: &Value) -> bool {
    project(row, Panel::TrialVoice) == Some(json!({"rows":[row]}))
}

fn reject(row: &Value) {
    assert!(project(row, Panel::TrialVoice).is_none());
}

#[test]
fn each_profile_requires_opt_in_and_its_own_levels_and_replay() {
    for base in [sample(), paired(), incomplete(), ambient(20)] {
        let ms = u32::try_from(base["duration_ms"].as_u64().unwrap()).unwrap();
        let mut full = measured(base, ms, constant(ms * 16, 197));
        let done = full["signal_trials"]["neutral"].clone();
        for trial in full["signal_trials"].as_object_mut().unwrap().values_mut() {
            *trial = done.clone();
        }
        assert!(valid(&full));
        assert_eq!(
            project(&full, Panel::Timing),
            project(&full, Panel::TrialVoice)
        );
        for key in full["signal_trials"].as_object().unwrap().keys() {
            let mut row = full.clone();
            row["signal_trials"][key]["trial_voice"] = counts(ms / 80, 1, 1, 1);
            assert!(valid(&row), "{key}");
            for panel in [
                Panel::Legacy,
                Panel::Ambient,
                Panel::Windows,
                Panel::Paired,
                Panel::Rates,
                Panel::Quality,
                Panel::Timing,
            ] {
                // Even a field that an older panel would strip must be rejected.
                assert!(project(&row, panel).is_none(), "{panel:?} {key}");
            }
            for field in ["replay", "levels"] {
                let mut bad = row.clone();
                bad["signal_trials"][key]
                    .as_object_mut()
                    .unwrap()
                    .remove(field);
                reject(&bad);
            }
            let mut bad = row.clone();
            bad["signal_trials"][key]["replay"]["probe_ms"] = json!(79);
            reject(&bad);
            let mut bad = row.clone();
            bad["signal_trials"][key]["levels"]["zeros"] = json!(u32::MAX);
            reject(&bad);

            let mut unavailable = row;
            let trial = &mut unavailable["signal_trials"][key];
            trial["status"] = json!("pending");
            trial["text"] = Value::Null;
            trial["guess"] = Value::Null;
            reject(&unavailable);
            unavailable["signal_trials"][key]["status"] = json!("unavailable");
            reject(&unavailable);
            for reason in [
                "quality",
                "empty",
                "storage",
                "operation",
                "interrupted",
                "busy",
                "timeout",
            ] {
                unavailable["signal_trials"][key]["failure"] = json!(reason);
                assert_eq!(
                    valid(&unavailable),
                    matches!(reason, "empty" | "quality" | "storage")
                );
            }
        }
    }
}

#[test]
fn strict_named_counts_only_in_the_reading_never_in_adjacent_objects() {
    let mut row = measured(sample(), 160, constant(2560, 197));
    let stats = counts(2, 2, 1, 1);
    for parent in [
        "",
        "/evaluation",
        "/signal_trials",
        "/signal_trials/neutral/levels",
        "/signal_trials/neutral/replay",
        "/signal_trials/neutral/guess",
    ] {
        let mut bad = row.clone();
        bad.pointer_mut(parent).unwrap()["trial_voice"] = stats.clone();
        reject(&bad);
    }
    for key in ["trial_voice", "frames", "voiced", "strong", "longest"] {
        let page = json!({"rows":[],"other":[{(key):null}]});
        assert!(page_for_panel(page, "fixture", 0, 80, Panel::TrialVoice).is_err());
    }
    for malformed in [
        Value::Null,
        json!(true),
        json!("0"),
        json!({}),
        json!([2, 2, 1, 1]),
        json!({"frames":2,"voiced":2,"strong":1,"longest":1,"extra":null}),
    ] {
        row["signal_trials"]["neutral"]["trial_voice"] = malformed;
        reject(&row);
    }
    row["signal_trials"]["neutral"]["trial_voice"] = stats.clone();
    assert!(valid(&row));
    for (key, n) in stats.as_object().unwrap() {
        let mut missing = row.clone();
        missing["signal_trials"]["neutral"]["trial_voice"]
            .as_object_mut()
            .unwrap()
            .remove(key);
        reject(&missing);
        for malformed in [
            Value::Null,
            json!(false),
            json!("1"),
            json!(-1),
            json!(1.25),
            json!(n.as_f64().unwrap()),
            json!(u64::MAX),
            json!([]),
            json!({}),
        ] {
            let mut bad = row.clone();
            bad["signal_trials"]["neutral"]["trial_voice"][key] = malformed;
            reject(&bad);
        }
    }
    let raw = json!({"rows":[row]}).to_string();
    for key in ["trial_voice", "frames", "voiced", "strong", "longest"] {
        let field = format!("\"{key}\":");
        assert!(projection(raw.replacen(&field, &format!("{field}null,{field}"), 1)).is_err());
    }
}

#[test]
fn frame_count_ignores_partial_frames_and_detector_padding() {
    for ms in [1, 79, 80, 81, 159, 160, 5080, 6960, 7000] {
        let mut row = measured(sample(), ms, constant(ms * 16, 0));
        assert!(valid(&row));
        let frames = ms / 80;
        // Silence can carry a recurrent voice vote but never a strong frame.
        row["signal_trials"]["neutral"]["trial_voice"] = counts(frames, frames, 0, 0);
        assert_eq!(valid(&row), frames > 0);
        for invalid in [
            counts(frames + 1, 0, 0, 0),
            counts(frames + 10, 0, 0, 0),
            counts(frames, frames + 1, 0, 0),
            counts(frames, 1, 1, 1),
        ] {
            row["signal_trials"]["neutral"]["trial_voice"] = invalid;
            reject(&row);
        }
    }
}

#[test]
fn strong_needs_a_compatible_peak_and_enough_nonzero_samples() {
    for peak in [196, 197] {
        let mut row = measured(sample(), 80, constant(1280, peak));
        row["signal_trials"]["neutral"]["trial_voice"] = counts(1, 1, 1, 1);
        assert_eq!(valid(&row), peak == 197);
    }
    let mut sparse = constant(3840, 8191);
    sparse["zeros"] = json!(3838);
    sparse["zero_run"] = json!(1280);
    sparse["repeat_frames"] = json!(0);
    sparse["rms_floor"] = json!(186);
    sparse["bias_abs"] = json!(0);
    let mut row = measured(sample(), 240, sparse);
    row["signal_trials"]["neutral"]["trial_voice"] = counts(3, 3, 2, 2);
    assert!(valid(&row));
    for bad in [counts(3, 3, 3, 3), counts(3, 1, 2, 2), counts(3, 2, 0, 1)] {
        row["signal_trials"]["neutral"]["trial_voice"] = bad;
        reject(&row);
    }
}

#[test]
fn longest_matches_all_short_runs_including_non_strong_voice_between_runs() {
    for frames in 1..=8 {
        let mut possible = std::collections::HashSet::new();
        for mask in 0_u32..(1 << frames) {
            let mut run = 0;
            let mut longest = 0;
            for i in 0..frames {
                run = if mask & (1 << i) == 0 { 0 } else { run + 1 };
                longest = longest.max(run);
            }
            possible.insert((mask.count_ones(), longest));
        }
        let mut row = measured(sample(), frames * 80, constant(frames * 1280, 197));
        for strong in 0..=frames {
            for longest in 0..=frames {
                row["signal_trials"]["neutral"]["trial_voice"] =
                    counts(frames, frames, strong, longest);
                assert_eq!(
                    valid(&row),
                    possible.contains(&(strong, longest)),
                    "frames={frames} strong={strong} longest={longest}"
                );
            }
        }
    }
}
