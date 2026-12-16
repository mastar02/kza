//! Synthetic private conversation rows. Exercise the route's page decoder.
use super::{Value, json, levels::constant, page, paired, reject, replay, sample, valid};
use crate::routes::voices::non_private_voice_projection;

pub(super) fn ambient(frames: u32) -> Value {
    let mut row = sample();
    row["kind"] = json!("conversation");
    row["evaluation"]["origin"] = json!("ambient");
    row["session"] = json!(1);
    row["admitted"] = Value::Null;
    row["duration_ms"] = json!(frames * 80);
    row["channels"] = json!({
        "live_channel":0, "frames":frames, "voice_frames":1, "background_frames":0,
        "clipped_samples":[0,0], "zero_frames":[0,0], "power_ratio_db":[null,null]
    });
    row
}

fn omit(row: &mut Value, field: &str) {
    row.as_object_mut().unwrap().remove(field).unwrap();
}

#[test]
fn legacy_panel_only_omits_verified_conversation_trials() {
    use crate::routes::voices::private::{Panel, page_for_panel};
    let mut chat = ambient(20);
    chat["index"] = json!(1);
    let doc = json!({"rows":[sample(), chat]});
    let project = |input: Value, panel| page_for_panel(input, "fixture", 0, 80, panel);
    assert_eq!(project(doc.clone(), Panel::Ambient).unwrap(), doc);
    let mut older = doc.clone();
    omit(&mut older["rows"][1], "signal_trials");
    assert_eq!(project(doc.clone(), Panel::Legacy).unwrap(), older);
    assert_eq!(project(older.clone(), Panel::Ambient).unwrap(), older);
    let mut malformed = doc;
    malformed["rows"][1]["signal_trials"]["extra"] = json!(true);
    for panel in [Panel::Ambient, Panel::Legacy, Panel::Windows] {
        assert!(project(malformed.clone(), panel).is_err());
    }
}

#[test]
fn only_whole_single_intervals_with_a_channel_card_can_carry_trials() {
    for frames in 10..=87 {
        let mut row = ambient(frames);
        assert!(valid(&row));
        row["voice"] = json!(8);
        row["channels"]["live_channel"] = json!(1);
        assert!(valid(&row));
        row["duration_ms"] = json!(frames * 80 + 1);
        reject(&row);
    }
    for frames in [9, 88] {
        let mut row = ambient(frames);
        reject(&row);
        omit(&mut row, "signal_trials");
        assert!(valid(&row));
    }
    for (key, bad) in [
        ("continues", json!(true)),
        ("interrupted", json!(true)),
        ("duration_ms", json!(21 * 80)),
        ("channels", Value::Null),
        ("channels", json!([])),
        ("channels", json!({})),
    ] {
        let mut row = ambient(20);
        row[key] = bad;
        reject(&row);
    }
    for (key, bad) in [
        ("frames", json!(19)),
        ("voice_frames", json!(21)),
        ("live_channel", json!(2)),
        ("zero_frames", json!([0, 21])),
        ("levels_dbfs", Value::Null),
        ("pcm", json!([])),
    ] {
        let mut row = ambient(20);
        row["channels"][key] = bad;
        reject(&row);
    }
    let mut legacy = ambient(20);
    omit(&mut legacy, "channels");
    reject(&legacy);
    omit(&mut legacy, "signal_trials");
    omit(&mut legacy["evaluation"], "origin");
    legacy["continues"] = json!(true);
    legacy["interrupted"] = json!(true);
    assert!(valid(&legacy));
}

#[test]
fn ambient_origin_admission_and_original_text_must_be_explicit() {
    let base = ambient(25);
    assert!(valid(&base));
    for origin in [
        Value::Null,
        json!({"ambient":null}),
        json!("ambiguous"),
        json!("direct"),
        json!("secondary"),
        json!("cut"),
        json!("recovered"),
        json!("follow_up"),
        json!("incomplete"),
    ] {
        let mut row = base.clone();
        row["evaluation"]["origin"] = origin;
        reject(&row);
    }
    let mut missing = base.clone();
    omit(&mut missing["evaluation"], "origin");
    reject(&missing);
    for key in [
        "admitted",
        "session",
        "text",
        "voice",
        "alternative",
        "continues",
        "interrupted",
    ] {
        let mut row = base.clone();
        omit(&mut row, key);
        reject(&row);
    }
    for (key, bad) in [
        ("admitted", json!(false)),
        ("admitted", json!(true)),
        ("session", Value::Null),
        ("session", json!(0)),
        ("session", json!(3)),
        ("voice", json!(9)),
        ("text", Value::Null),
        ("text", json!(" \u{feff}")),
        ("text", json!("ñ".repeat(2049))),
        ("permission", json!(true)),
        ("action", json!("light_off")),
        ("simulation", json!({})),
    ] {
        let mut row = base.clone();
        row[key] = bad;
        reject(&row);
    }
    for (key, bad) in [
        ("first", Value::Null),
        ("primary_status", json!("ok")),
        ("vad_voice_ms", Value::Null),
        ("possible_miss", json!(true)),
    ] {
        let mut row = base.clone();
        row["evaluation"][key] = bad;
        reject(&row);
    }
}

#[test]
fn ambient_comparisons_require_named_fields_and_normalize_upstream_null_replay() {
    let mut row = ambient(25);
    let projected = json!({"rows":[row]});
    // Brain includes a null replay before a response. Web already omits it.
    row["evaluation"]["replay"] = Value::Null;
    assert!(page(json!({"rows":[row]}), "fixture", 0, 80).ok() == Some(projected));
    let guess = row["evaluation"]["first"].clone();
    row["check"] = json!("done");
    row["alternative"] = row["text"].clone();
    row["evaluation"]["second"] = guess.clone();
    row["evaluation"]["third"] = guess;
    row["evaluation"]["status"] = json!("done");
    row["evaluation"]["text"] = row["text"].clone();
    row["evaluation"]["replay"] = replay();
    assert!(valid(&row));
    for key in ["first", "second", "third"] {
        let mut invalid = row.clone();
        invalid["evaluation"][key] = json!([false, "unknown", null, null]);
        reject(&invalid);
    }
    row["evaluation"]["replay"] = json!([0.4, 0.9, 80, 2800]);
    reject(&row);
}

#[test]
fn each_ambient_view_binds_its_own_replay_levels_guess_and_text() {
    let mut row = ambient(25);
    let mut done = row["signal_trials"]["neutral"].clone();
    done["replay"] = replay();
    done["levels"] = constant(32_000, 32);
    for key in ["neutral", "peak", "hp100"] {
        row["signal_trials"][key] = done.clone();
    }
    assert!(valid(&row));
    for key in ["neutral", "peak", "hp100"] {
        let mut invalid = row.clone();
        omit(&mut invalid["signal_trials"], key);
        reject(&invalid);
        for (field, bad) in [
            ("text", Value::Null),
            ("guess", Value::Null),
            ("guess", json!([true, "brightness", "hall", 40])),
            ("levels", constant(31_999, 32)),
            ("replay", Value::Null),
            ("status", json!("pending")),
            ("failure", json!("empty")),
            ("audio", json!([])),
            ("action", json!({})),
        ] {
            let mut invalid = row.clone();
            invalid["signal_trials"][key][field] = bad;
            reject(&invalid);
        }
    }
    for key in ["other_neutral", "permission", "control", "simulation"] {
        let mut invalid = row.clone();
        invalid["signal_trials"][key] = done.clone();
        reject(&invalid);
    }
    for bad in [Value::Null, json!([]), json!({}), json!([done, done, done])] {
        let mut invalid = row.clone();
        invalid["signal_trials"] = bad;
        reject(&invalid);
    }
}

#[test]
fn private_conversations_do_not_cross_room_time_cursor_or_public_boundaries() {
    let mut command = paired();
    command["index"] = json!(3);
    let mut row = ambient(25);
    let doc = json!({"rows":[command,row]});
    assert!(page(doc.clone(), "fixture", 0, 80).ok() == Some(doc.clone()));
    assert!(page(doc.clone(), "other", 0, 80).is_err());
    assert!(page(doc.clone(), "fixture", 3, 80).is_err());
    assert!(page(doc, "fixture", 0, 100).is_err());
    assert!(non_private_voice_projection(json!({"rows":[row]}).to_string()).is_err());
    assert!(
        non_private_voice_projection(json!({"captures":[{"details":[row]}]}).to_string()).is_err()
    );
    // An invalid second row must fail the entire page, including the valid command.
    row["signal_trials"]["other_neutral"] = row["signal_trials"]["neutral"].clone();
    assert!(page(json!({"rows":[command,row]}), "fixture", 0, 80).is_err());
}
