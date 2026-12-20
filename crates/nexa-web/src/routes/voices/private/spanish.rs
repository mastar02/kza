//! Independent projection of a closed pair. No recognition strings or audio.
use super::{BAD_UPSTREAM, PageCursor, Result, Value, json};

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Row<'a> {
    #[serde(skip_serializing)]
    room_id: &'a str,
    #[serde(skip_serializing)]
    at_ms: u64,
    index: u64,
    older: bool,
    expires_at: u64,
    kind: &'a str,
    // An empty array is unavailable. Eight zeroes are an observed pair.
    spanish_pair: Vec<u8>,
}

impl Row<'_> {
    fn valid(&self) -> bool {
        if self.spanish_pair.is_empty() {
            return true;
        }
        matches!(self.kind, "command" | "follow_up" | "recovered")
            && self
                .spanish_pair
                .as_slice()
                .try_into()
                .is_ok_and(nexa_proto::valid_spanish_pair)
    }
}

pub(super) fn page(raw: &Value, mut cursor: PageCursor<'_>) -> Result<Value> {
    let rows: Vec<Row<'_>> = serde::Deserialize::deserialize(raw).map_err(|_| BAD_UPSTREAM)?;
    for (fields, row) in raw.as_array().ok_or(BAD_UPSTREAM)?.iter().zip(&rows) {
        if !fields.is_object()
            || !row.valid()
            || !cursor.accept(
                row.room_id,
                row.index,
                row.kind,
                row.at_ms,
                row.expires_at,
                row.older,
            )
        {
            return Err(BAD_UPSTREAM);
        }
    }
    Ok(json!({"rows": rows}))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::super::{Panel, page_for_panel, quality::PANELS, take_panel};
    use super::*;

    fn fixture() -> Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests-v2/voice_lab/spanish_pair_wire.json"
        )))
        .unwrap()
    }

    fn project(doc: Value) -> Result<Value> {
        page_for_panel(doc, "living", 0, 14, Panel::SpanishPair)
    }

    #[test]
    fn exact_wire_never_returns_room_clock_or_text() {
        let sample = fixture();
        let mut request = sample["request"].clone();
        for key in [
            "ambient_signals",
            "signal_windows",
            "paired_windows",
            "rate_replay",
        ] {
            request[key] = json!(true);
        }
        let which = take_panel(&mut request).unwrap();
        assert_eq!(which, Panel::SpanishPair);
        assert_eq!(
            serde_json::from_str::<Value>(&which.rpc(&request)).unwrap(),
            sample["request"]
        );
        let doc = &sample["response"];
        let exposed = project(doc.clone()).unwrap();
        assert_eq!(
            exposed,
            json!({"rows":[
                {"index":2,"kind":"follow_up","expires_at":86351,"older":false,"spanish_pair":[2,0,2,4,1,4,3,0]},
                {"index":1,"kind":"recovered","expires_at":doc["rows"][1]["expires_at"],"older":false,"spanish_pair":[]}
            ]})
        );
        for panel in PANELS.into_iter().chain([
            Panel::AcousticOnly,
            Panel::CommandOrigin,
            Panel::LiteralProbe,
            Panel::CapLevels,
        ]) {
            assert!(page_for_panel(doc.clone(), "living", 0, 14, panel).is_err());
        }
        assert!(page_for_panel(doc.clone(), "hall", 0, 14, which).is_err());
        assert!(page_for_panel(doc.clone(), "living", 2, 14, which).is_err());
        assert!(page_for_panel(doc.clone(), "living", 0, 86351, which).is_err());
        let mut mixed = doc.clone();
        mixed["other"] = Value::Null;
        assert!(project(mixed).is_err());
    }

    #[test]
    fn no_partial_absent_invalid_or_stale_measurement_becomes_a_vote() {
        let r = &fixture()["response"]["rows"][0];
        let accepts = |row: &Value| project(json!({"rows":[row]})).is_ok();
        let mut zero = r.clone();
        zero["spanish_pair"] = json!(vec![0; 8]);
        assert!(accepts(&zero));
        for bad in [
            Value::Null,
            json!(""),
            json!(true),
            json!(vec![0; 7]),
            json!(vec![0; 9]),
            json!([0, 0, 0, 0, 0, 0, 0, 1]),
            json!([2, 1, 1, 1, 0, 0, 0, 0]),
            json!([1, 0, 0, 0, 2, 0, 0, 2]),
            json!([1, 0, 3, 0, 1, 0, 3, 2]),
            json!([2, 0, 1, 2, 2, 0, 4, 0]),
            json!([3, 0, 1, 2, 2, 0, 1, 2]),
            json!([2, 5, 1, 0, 0, 0, 0, 0]),
            json!([2, 0, 1, 5, 0, 0, 0, 0]),
            json!([2, 0.0, 1, 2, 0, 0, 0, 0]),
            json!([2, 0, 1, -1, 0, 0, 0, 0]),
            json!([2, 0, 1, 2, 2, 0, 3, 256]),
            json!([[2, 0, 1, 2], [1, 0, 3, 0]]),
        ] {
            let mut invalid = r.clone();
            invalid["spanish_pair"] = bad;
            assert!(!accepts(&invalid));
        }
        for k in ["conversation", "incomplete"] {
            let mut row = zero.clone();
            row["kind"] = json!(k);
            assert!(!accepts(&row));
            row["spanish_pair"] = json!([]);
            assert!(accepts(&row));
        }
        for key in [
            "text",
            "voice",
            "admitted",
            "command_origin",
            "pcm",
            "trial_coverage",
        ] {
            let mut leaked = r.clone();
            leaked[key] = Value::Null;
            assert!(!accepts(&leaked));
        }
        let mut older = r.clone();
        older.as_object_mut().unwrap().remove("spanish_pair");
        assert!(!accepts(&older));
        assert!(!accepts(&json!([
            "living",
            13000,
            2,
            false,
            86351,
            "command",
            []
        ])));
        assert!(project(json!({"rows":[r,r]})).is_err());
    }
}
