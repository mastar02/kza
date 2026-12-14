//! The operator's opt-in, single-room projection. The regular review API
//! also carries profile metadata, which is never needed by this view.
use super::{
    BAD_UPSTREAM, INVALID, Result, Value, exact_fields, json, request_id, string, unsigned,
};
use std::collections::HashSet;

pub(super) fn query(body: &Value) -> Result<(&str, u64)> {
    let limit = if body.get("limit").is_some() {
        exact_fields(body, &["view", "room_id", "limit"])?;
        unsigned(body, "limit")?
    } else {
        exact_fields(body, &["view", "room_id"])?;
        50
    };
    if body["view"] != "analysis" || !(1..=50).contains(&limit) {
        return Err(INVALID);
    }
    Ok((request_id(string(body, "room_id")?)?, limit))
}

fn valid_capture(id: &str) -> bool {
    let (hex, size) = id
        .strip_prefix("vf_")
        .map_or((id, 32), |digits| (digits, 64));
    hex.len() == size
        && hex
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

pub(super) fn list(doc: &Value, room: &str, limit: u64) -> Result<Value> {
    let captures = doc
        .get("captures")
        .and_then(Value::as_array)
        .ok_or(BAD_UPSTREAM)?;
    if captures.len() as u64 > limit
        || doc.get("limit").and_then(Value::as_u64) != Some(limit)
        || doc.get("next") != Some(&Value::Null)
    {
        return Err(BAD_UPSTREAM);
    }
    let mut seen = HashSet::with_capacity(captures.len());
    let mut rows = Vec::with_capacity(captures.len());
    let ordinal = |v: &Value| {
        v.as_u64()
            .is_some_and(|n| (1..=captures.len() as u64).contains(&n))
    };
    for row in captures {
        let id = row
            .get("capture_id")
            .and_then(Value::as_str)
            .ok_or(BAD_UPSTREAM)?;
        let pattern = row.get("pattern_index").ok_or(BAD_UPSTREAM)?;
        if !valid_capture(id)
            || !seen.insert(id)
            || row["room_id"] != room
            || !row["captured_at_unix_ms"]
                .as_u64()
                .is_some_and(|n| (1..=8_640_000_000_000_000).contains(&n))
            || !ordinal(&row["conversation_index"])
            || !(pattern.is_null() || ordinal(pattern))
        {
            return Err(BAD_UPSTREAM);
        }
        rows.push(json!({
            "id": id, "room_id": room, "captured_at_unix_ms": row["captured_at_unix_ms"],
            "conversation_index": row["conversation_index"], "pattern_index": pattern
        }));
    }
    Ok(json!({"rows": rows}))
}

pub(super) fn preview(doc: &Value, id: &str, room: &str) -> Result<Value> {
    let text = doc
        .get("transcript_preview")
        .and_then(Value::as_str)
        .ok_or(BAD_UPSTREAM)?;
    if !valid_capture(id)
        || doc["capture_id"] != id
        || doc["room_id"] != room
        || !matches!(doc["review_status"].as_str(), Some("pending" | "accepted"))
        || text.len() > 4096
    {
        return Err(BAD_UPSTREAM);
    }
    Ok(json!({"rows":[{"id":id, "transcript":text, "transcript_scope":"preview"}]}))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "aaaa0000aaaa0000aaaa0000aaaa0000";

    #[test]
    fn requires_one_room_and_a_bounded_request() {
        let valid = json!({"view":"analysis","room_id":"office"});
        assert_eq!(query(&valid).unwrap(), ("office", 50));
        for (key, value) in [
            ("room_id", json!(" ")),
            ("room_id", Value::Null),
            ("view", json!("unknown")),
            ("limit", json!(0)),
            ("limit", json!(51)),
            ("limit", json!("50")),
            ("room", Value::Null),
            ("cursor", json!("abcd")),
            ("text", json!("phrase")),
        ] {
            let mut body = valid.clone();
            body[key] = value;
            assert!(query(&body).is_err());
        }
    }

    #[test]
    fn only_anonymous_room_metadata_leaves_the_server() {
        let capture = json!({"capture_id":ID,"room_id":"office","profile_id":"hidden",
            "captured_at_unix_ms":91,"conversation_index":1,"pattern_index":null,
            "transcript_preview":"hidden","embedding":[0.1]});
        let page = json!({"captures":[capture],"limit":50,"next":null});
        assert_eq!(
            list(&page, "office", 50).unwrap(),
            json!({"rows":[{
                "id":ID,"room_id":"office","captured_at_unix_ms":91,"conversation_index":1,"pattern_index":null
            }]})
        );
        assert!(list(&page, "hall", 50).is_err());
        for (key, value) in [
            ("capture_id", json!("bad")),
            ("pattern_index", json!(2)),
            ("conversation_index", json!(0)),
            ("captured_at_unix_ms", Value::Null),
            ("captured_at_unix_ms", json!(-1)),
        ] {
            let mut invalid = page.clone();
            invalid["captures"][0][key] = value;
            assert!(list(&invalid, "office", 50).is_err());
        }
        let twice = json!({"captures":[capture,capture],"limit":50,"next":null});
        assert!(list(&twice, "office", 50).is_err());
    }

    #[test]
    fn preview_rechecks_room_and_review_decision_and_strips_profile_data() {
        let mut sample = json!({"capture_id":ID,"room_id":"office","review_status":"pending",
            "profile_id":"private","transcript_preview":"preview","encoder_model_key":"hidden"});
        assert_eq!(
            preview(&sample, ID, "office").unwrap(),
            json!({"rows":[{"id":ID,
            "transcript":"preview","transcript_scope":"preview"}]})
        );
        assert!(preview(&sample, ID, "hall").is_err());
        assert!(preview(&sample, &"f".repeat(32), "office").is_err());
        sample["review_status"] = json!("rejected");
        assert!(preview(&sample, ID, "office").is_err());
    }
}
