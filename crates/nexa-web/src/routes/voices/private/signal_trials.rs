//! Private, independent readings of the active channel. No action or replay.
use super::Guess;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trials {
    neutral: Reading,
    peak: Reading,
    hp100: Reading,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Reading {
    status: String,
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
    pub(super) fn valid(&self, kind: &str, duration_ms: u32) -> bool {
        kind == "command"
            && (1..=7000).contains(&duration_ms)
            && [&self.neutral, &self.peak, &self.hp100]
                .into_iter()
                .all(Reading::valid)
    }
}

impl Reading {
    fn valid(&self) -> bool {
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

    fn valid(row: &Value) -> bool {
        let doc = json!({"rows":[row]});
        page(doc.clone(), "fixture", 0, 80).ok() == Some(doc)
    }

    fn reject(row: &Value) {
        assert!(page(json!({"rows":[row]}), "fixture", 0, 80).is_err());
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
