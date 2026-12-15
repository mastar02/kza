//! Private comparisons of one interval. No audio playback or action.
use super::{Failure, Guess, Origin, Row, string_variant};
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trials {
    neutral: Reading,
    peak: Reading,
    hp100: Reading,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    other_neutral: Option<Reading>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Reading {
    status: String,
    #[serde(
        default,
        deserialize_with = "string_variant",
        skip_serializing_if = "Failure::missing"
    )]
    failure: Failure,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    text: Option<String>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    guess: Option<Guess>,
}

// Only omission is backward compatible. Serde would otherwise also decode
// positional arrays as structs, including the nested reading and guess.
pub(super) fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Trials>, D::Error> {
    let fields = serde_json::Map::deserialize(d)?;
    if fields.values().any(|reading| {
        !reading.is_object()
            || !reading
                .get("guess")
                .is_some_and(|g| g.is_null() || g.is_object())
    }) {
        return Err(serde::de::Error::custom("invalid private signal reading"));
    }
    Trials::deserialize(serde_json::Value::Object(fields))
        .map(Some)
        .map_err(|_| serde::de::Error::custom("invalid private signal trials"))
}

impl Trials {
    pub(super) fn valid(&self, row: &Row) -> bool {
        row.kind == "command"
            && (1..=7000).contains(&row.duration_ms)
            && self.other_neutral.as_ref().is_none_or(|other| {
                // The winning microphone can supply both channels even when
                // the room is uncertain. The channel card binds both sides
                // to the same whole 80 ms frames (1280 samples each at 16 kHz).
                matches!(row.evaluation.origin, Origin::Direct | Origin::Ambiguous)
                    && row.channels.is_some()
                    && row.duration_ms <= 87 * 80
                    && other.valid()
            })
            && [&self.neutral, &self.peak, &self.hp100]
                .into_iter()
                .all(Reading::valid)
    }
}

impl Reading {
    fn valid(&self) -> bool {
        if !self.failure.valid(&self.status) {
            return false;
        }
        match (self.status.as_str(), &self.text, &self.guess) {
            ("pending" | "unavailable", None, None) => true,
            ("done", Some(text), Some(guess)) => {
                text.len() <= 512
                    && !text.trim().is_empty()
                    && !text.chars().any(|c| c.is_control() || c == '\u{feff}')
                    && guess.valid()
            }
            _ => false,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::{Value, json, page};

    fn sample() -> Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../frontend/tests/privateSignalTrials.json"
        )))
        .unwrap()
    }

    fn paired() -> Value {
        let wire: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../frontend/tests/privateReviewWire.json"
        )))
        .unwrap();
        let mut row = sample();
        row["channels"] = wire["channels"].clone();
        row["signal_trials"]["other_neutral"] = row["signal_trials"]["neutral"].clone();
        row
    }

    fn valid(row: &Value) -> bool {
        let doc = json!({"rows":[row]});
        page(doc.clone(), "fixture", 0, 80).ok() == Some(doc)
    }

    fn reject(row: &Value) {
        assert!(page(json!({"rows":[row]}), "fixture", 0, 80).is_err());
    }

    #[test]
    fn private_signal_failures_are_optional_and_closed_on_each_reading() {
        for mut row in [sample(), paired()] {
            let original = row["signal_trials"].clone();
            for key in original.as_object().unwrap().keys() {
                row["signal_trials"] = original.clone();
                row["signal_trials"][key] = original["hp100"].clone();
                assert!(valid(&row));
                for cause in [
                    "empty",
                    "quality",
                    "timeout",
                    "interrupted",
                    "busy",
                    "operation",
                    "storage",
                ] {
                    row["signal_trials"][key]["failure"] = json!(cause);
                    assert!(valid(&row), "{key} {cause}");
                }
                for cause in [
                    Value::Null,
                    json!("missing"),
                    json!("constructor"),
                    json!("__proto__"),
                    json!("raw message"),
                    json!(0),
                    json!(true),
                    json!(["busy"]),
                    json!({"busy":null}),
                ] {
                    row["signal_trials"][key]["failure"] = cause;
                    reject(&row);
                }
                for template in ["neutral", "peak"] {
                    row["signal_trials"][key] = original[template].clone();
                    row["signal_trials"][key]["failure"] = json!("quality");
                    reject(&row);
                }
                for (property, value) in [
                    ("text", json!("rejected")),
                    ("guess", original["neutral"]["guess"].clone()),
                    ("error", json!("raw message")),
                ] {
                    row["signal_trials"][key] = original["hp100"].clone();
                    row["signal_trials"][key]["failure"] = json!("empty");
                    row["signal_trials"][key][property] = value;
                    reject(&row);
                }
            }
        }
    }

    #[test]
    fn private_other_neutral_accepts_a_paired_direct_command_with_complete_frames() {
        check_pair("direct");
    }

    #[test]
    fn private_other_neutral_accepts_a_paired_command_when_the_room_is_uncertain() {
        check_pair("ambiguous");
    }

    #[test]
    fn private_other_neutral_rejects_other_origins_and_non_commands() {
        let row = paired();
        for (kind, origin) in [
            ("command", json!("cut")),
            ("command", json!("secondary")),
            ("command", json!({"direct":null})),
            ("command", json!({"ambiguous":null})),
            ("recovered", json!("ambiguous")),
            ("follow_up", json!("ambiguous")),
            ("follow_up", json!("follow_up")),
            ("recovered", json!("recovered")),
            ("conversation", json!("ambient")),
        ] {
            let mut r = row.clone();
            r["kind"] = json!(kind);
            r["evaluation"]["origin"] = origin;
            if kind == "conversation" {
                r["admitted"] = Value::Null;
                r["session"] = json!(1);
            }
            reject(&r);
        }
        let mut r = row.clone();
        r["evaluation"].as_object_mut().unwrap().remove("origin");
        reject(&r);
    }

    fn check_pair(origin: &str) {
        let mut row = paired();
        row["evaluation"]["origin"] = json!(origin);
        assert!(valid(&row));
        assert!(page(json!({"rows":[row]}), "fixture", 0, 100).is_err());
        assert!(page(json!({"rows":[row]}), "other", 0, 80).is_err());
        let mut legacy = row.clone();
        legacy.as_object_mut().unwrap().remove("channels");
        reject(&legacy);
        legacy["signal_trials"]
            .as_object_mut()
            .unwrap()
            .remove("other_neutral");
        assert!(valid(&legacy));
        for key in ["peak", "hp100"] {
            let mut r = row.clone();
            r["signal_trials"]["other_neutral"] = row["signal_trials"][key].clone();
            assert!(valid(&r));
        }
        for (field, bad) in [
            ("frames", json!(24)),
            ("live_channel", json!(2)),
            ("sample_rate", json!(16000)),
            ("zero_frames", json!([25, 0])),
            ("levels_dbfs", Value::Null),
        ] {
            let mut r = row.clone();
            r["channels"][field] = bad;
            reject(&r);
        }
        for frames in [1, 87] {
            let mut r = row.clone();
            r["channels"] = json!({"live_channel":0,"frames":frames,"voice_frames":1,
                "background_frames":0,"clipped_samples":[0,0],"zero_frames":[0,0],
                "power_ratio_db":[null,null]});
            r["duration_ms"] = json!(frames * 80);
            assert!(valid(&r));
            r["duration_ms"] = json!(frames * 80 + 1);
            reject(&r);
        }
        let mut r = row;
        r["channels"]["frames"] = json!(88);
        r["duration_ms"] = json!(88 * 80);
        reject(&r);
    }

    #[test]
    fn private_other_neutral_is_one_closed_reading_or_absent() {
        let row = paired();
        let done = &row["signal_trials"]["neutral"];
        let mut r = row.clone();
        for bad in [
            Value::Null,
            json!({}),
            json!(false),
            json!([done]),
            json!(["done", done["text"], done["guess"]]),
            json!({"status":"pending","text":"texto","guess":null}),
            json!({"status":"unavailable","text":null}),
        ] {
            r["signal_trials"]["other_neutral"] = bad;
            reject(&r);
        }
        for (key, bad) in [
            ("status", json!("unavailable")),
            ("status", json!("other")),
            ("text", Value::Null),
            ("text", json!(" ")),
            ("text", json!("x\n")),
            ("text", json!("ñ".repeat(257))),
            ("guess", Value::Null),
            ("guess", json!([true, "brightness", "hall", 40])),
            (
                "guess",
                json!({"named":true,"intent":"brightness","target":"hall","percent":101}),
            ),
            ("audio", json!("unexpected")),
        ] {
            r["signal_trials"]["other_neutral"] = done.clone();
            r["signal_trials"]["other_neutral"][key] = bad;
            reject(&r);
        }
        r["signal_trials"]["other_neutral"] = done.clone();
        r["signal_trials"]["other_neutral"]["text"] = json!("ñ".repeat(256));
        assert!(valid(&r));
        r["signal_trials"]["other_neutral"]["guess"]["private"] = json!(false);
        reject(&r);
        let mut rows = Vec::new();
        for index in (1..=24).rev() {
            let mut example = row.clone();
            example["index"] = json!(index);
            for key in ["neutral", "peak", "hp100", "other_neutral"] {
                example["signal_trials"][key] = done.clone();
                example["signal_trials"][key]["text"] = json!("x".repeat(512));
            }
            rows.push(example);
        }
        let full = json!({"rows":rows});
        assert!(page(full.clone(), "fixture", 0, 80).ok() == Some(full));
        let mut extra = row;
        extra["index"] = json!(25);
        rows.insert(0, extra);
        assert!(page(json!({"rows":rows}), "fixture", 0, 80).is_err());
    }

    #[test]
    fn private_signal_trials_round_trip_only_with_a_current_command() {
        let mut row = sample();
        assert!(valid(&row));
        assert!(page(json!({"rows":[row]}), "fixture", 0, 100).is_err());
        assert!(page(json!({"rows":[row]}), "other", 0, 80).is_err());
        for n in [1, 7000] {
            row["duration_ms"] = json!(n);
            assert!(valid(&row));
        }
        for n in [0, 7001, 12000] {
            row["duration_ms"] = json!(n);
            reject(&row);
        }
        for (kind, origin) in [
            ("recovered", "recovered"),
            ("follow_up", "follow_up"),
            ("conversation", "ambient"),
        ] {
            let mut r = sample();
            r["kind"] = json!(kind);
            r["evaluation"]["origin"] = json!(origin);
            if kind == "conversation" {
                r["admitted"] = Value::Null;
                r["session"] = json!(1);
            }
            reject(&r);
            r.as_object_mut().unwrap().remove("signal_trials");
            assert!(valid(&r));
        }
        row.as_object_mut().unwrap().remove("signal_trials");
        assert!(valid(&row));
    }

    #[test]
    fn private_signal_trials_reject_unknown_fields_partial_objects_and_positional_arrays() {
        let mut row = sample();
        let trials = row["signal_trials"].clone();
        let t = &trials["neutral"];
        for bad in [
            Value::Null,
            json!(false),
            json!({}),
            json!([t, trials["peak"], trials["hp100"]]),
        ] {
            row["signal_trials"] = bad;
            reject(&row);
        }
        for (path, extra) in [
            ("/signal_trials", "audio"),
            ("/signal_trials/neutral", "profile"),
            ("/signal_trials/neutral/guess", "raw"),
        ] {
            let mut r = sample();
            r.pointer_mut(path).unwrap()[extra] = json!("unexpected");
            reject(&r);
            let original = sample();
            for key in original.pointer(path).unwrap().as_object().unwrap().keys() {
                let mut r = sample();
                r.pointer_mut(path)
                    .unwrap()
                    .as_object_mut()
                    .unwrap()
                    .remove(key);
                reject(&r);
            }
        }
        for key in ["neutral", "peak", "hp100"] {
            let mut r = sample();
            for bad in [
                Value::Null,
                json!(false),
                json!({}),
                json!(["done", t["text"], t["guess"]]),
            ] {
                r["signal_trials"][key] = bad;
                reject(&r);
            }
            r["signal_trials"][key] = t.clone();
            assert!(valid(&r));
            for bad in [
                Value::Null,
                json!([true, "brightness", "hall", 40]),
                json!({"named":true}),
                json!({"named":true,"intent":"time","target":"hall","percent":40}),
            ] {
                r["signal_trials"][key]["guess"] = bad;
                reject(&r);
            }
        }
    }

    #[test]
    fn private_signal_trials_bind_text_and_guess_to_done_and_count_utf8_bytes() {
        let mut row = sample();
        for ok in ["x".to_string(), "ñ".repeat(256), "🌙".repeat(128)] {
            row["signal_trials"]["neutral"]["text"] = json!(ok);
            assert!(valid(&row));
        }
        for bad in [
            "",
            " ",
            "\u{a0}\u{3000}",
            "\u{feff}",
            "a\u{feff}b",
            "x\n",
            "a\0b",
            "a\u{7f}",
            "a\u{85}",
            "a\u{9f}",
            &"x".repeat(513),
            &"á".repeat(257),
        ] {
            row["signal_trials"]["neutral"]["text"] = json!(bad);
            reject(&row);
        }
        for (key, prop, bad) in [
            ("neutral", "status", json!("ok")),
            ("neutral", "status", json!({"done": null})),
            ("neutral", "text", Value::Null),
            ("neutral", "guess", Value::Null),
            ("peak", "status", json!("done")),
            ("peak", "text", json!("texto")),
            ("peak", "guess", sample()["evaluation"]["first"].clone()),
            ("hp100", "text", json!("texto")),
            ("hp100", "guess", sample()["evaluation"]["first"].clone()),
        ] {
            let mut r = sample();
            r["signal_trials"][key][prop] = bad;
            reject(&r);
        }
    }
}
