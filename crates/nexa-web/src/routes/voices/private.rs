//! Private text needs all four permissions and a live receipt. The inventory
//! registers a POST with no query parameters. No profile IDs are exposed.
use super::{
    BAD_UPSTREAM, INVALID, Result, Value, exact_fields, json, request_id, string, unsigned,
};

use super::{ActorContext, AuthError, CommandReviewStatus, Permission};

pub(super) const READ: &[Permission] = &[
    Permission::AdminManage,
    Permission::ConversationsRead,
    Permission::VoicesRead,
    Permission::VoicesReview,
];

/// No search text, room or revision may go in a URL. Check the actual RPC
/// actor, then revalidate the lease and consent revision after both reads.
pub(super) fn authorize_query<'a>(
    actor: &ActorContext,
    from_url: bool,
    body: &'a Value,
) -> Result<(&'a str, &'a str, u64)> {
    if !READ
        .iter()
        .all(|p| actor.permissions.contains(&(*p as i32)))
    {
        return Err(AuthError::Forbidden.into());
    }
    if from_url {
        return Err(INVALID);
    }
    query(body)
}

pub(super) fn confirm(
    actor: &ActorContext,
    current: &ActorContext,
    revision: &str,
    active: &CommandReviewStatus,
) -> Result<()> {
    if current != actor
        || !active.enabled
        || !active.private_mode
        || active.persistence_failed
        || active.revision != revision
    {
        return Err(AuthError::Forbidden.into());
    }
    Ok(())
}

const PAGE: usize = 24;
const SAFE_INTEGER: u64 = 9_007_199_254_740_991;

fn query(body: &Value) -> Result<(&str, &str, u64)> {
    exact_fields(body, &["view", "room_id", "revision", "before"])?;
    let before = unsigned(body, "before")?;
    let revision = request_id(string(body, "revision")?)?;
    if before > SAFE_INTEGER || body["view"] != "private_review" || revision.len() > 64 {
        return Err(INVALID);
    }
    Ok((request_id(string(body, "room_id")?)?, revision, before))
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Row {
    room_id: String,
    index: u64,
    kind: String,
    at_ms: u64,
    duration_ms: u32,
    session: Option<u64>,
    voice: Option<u8>,
    continues: bool,
    interrupted: bool,
    admitted: Option<bool>,
    text: Option<String>,
    alternative: Option<String>,
    check: String,
    changed: bool,
    expires_at: u64,
    older: bool,
}

pub(super) fn page(doc: Value, room: &str, before: u64, now: u64) -> Result<Value> {
    let rows: Vec<Row> = serde_json::from_value(doc.get("rows").cloned().ok_or(BAD_UPSTREAM)?)
        .map_err(|_| BAD_UPSTREAM)?;
    if rows.len() > PAGE {
        return Err(BAD_UPSTREAM);
    }
    let mut cursor = if before == 0 { SAFE_INTEGER } else { before };
    for (i, row) in rows.iter().enumerate() {
        let ambient = row.kind == "conversation";
        if row.room_id != room
            || row.index == 0
            || row.index >= cursor
            || !matches!(
                row.kind.as_str(),
                "conversation" | "command" | "follow_up" | "recovered"
            )
            || row.at_ms == 0
            || row.at_ms / 1000 > now
            || now.saturating_sub(row.at_ms / 1000) >= 86_400
            || row.expires_at <= now
            || row.expires_at > row.at_ms / 1000 + 86_400
            || !(1..=12_000).contains(&row.duration_ms)
            || ambient != row.session.is_some()
            || row.session.is_some_and(|n| n == 0 || n > row.index)
            || row.voice.is_some_and(|n| !ambient || !(1..=8).contains(&n))
            || (ambient && (row.admitted.is_some() || row.text.is_none()))
            || (!ambient && (row.continues || row.interrupted))
            || !matches!(row.check.as_str(), "pending" | "unavailable" | "done")
            || (row.check == "done") != row.alternative.is_some()
            || (row.changed && (row.text.is_none() || row.alternative.is_none()))
            || (row.older && i + 1 != PAGE)
            || row
                .text
                .iter()
                .chain(row.alternative.iter())
                .any(|s| s.len() > 4096 || s.chars().all(|c| c.is_whitespace() || c == '\u{feff}'))
        {
            return Err(BAD_UPSTREAM);
        }
        cursor = row.index;
    }
    Ok(json!({"rows":rows}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn private_read_requires_every_grant_post_data_and_same_current_session() {
        use super::super::StatusCode;
        use Permission::{AdminManage, ConversationsRead, VoicesRead, VoicesReview};
        let actor = ActorContext {
            subject: "fixture".into(),
            permissions: vec![
                AdminManage as i32,
                ConversationsRead as i32,
                VoicesRead as i32,
                VoicesReview as i32,
            ],
            lease_epoch: 4,
            ..Default::default()
        };
        let req = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
        assert!(authorize_query(&actor, false, &req).is_ok());
        assert_eq!(
            authorize_query(&actor, true, &req).err().map(|e| e.0),
            Some(INVALID.0)
        );
        for i in 0..actor.permissions.len() {
            let mut limited = actor.clone();
            limited.permissions.remove(i);
            assert_eq!(
                authorize_query(&limited, false, &req).err().map(|e| e.0),
                Some(StatusCode::FORBIDDEN)
            );
        }
        let active = CommandReviewStatus {
            enabled: true,
            private_mode: true,
            revision: "rev".into(),
            ..Default::default()
        };
        assert!(confirm(&actor, &actor, "rev", &active).is_ok());
        for changed in [
            CommandReviewStatus {
                enabled: false,
                ..active.clone()
            },
            CommandReviewStatus {
                private_mode: false,
                ..active.clone()
            },
            CommandReviewStatus {
                persistence_failed: true,
                ..active.clone()
            },
            CommandReviewStatus {
                revision: "new".into(),
                ..active.clone()
            },
        ] {
            assert_eq!(
                confirm(&actor, &actor, "rev", &changed).err().map(|e| e.0),
                Some(StatusCode::FORBIDDEN)
            );
        }
        for changed in [
            ActorContext {
                subject: "other".into(),
                ..actor.clone()
            },
            ActorContext {
                lease_epoch: 5,
                ..actor.clone()
            },
            ActorContext {
                permissions: vec![],
                ..actor.clone()
            },
        ] {
            assert_eq!(
                confirm(&actor, &changed, "rev", &active).err().map(|e| e.0),
                Some(StatusCode::FORBIDDEN)
            );
        }
    }

    #[test]
    fn strict_single_room_review_has_no_identifier_vector_audio_or_expired_text() {
        let req = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
        assert!(query(&req).is_ok());
        for (key, value) in [
            ("before", json!(SAFE_INTEGER + 1)),
            ("revision", json!("x".repeat(65))),
        ] {
            let mut invalid = req.clone();
            invalid[key] = value;
            assert!(query(&invalid).is_err());
        }
        let mut extra = req;
        extra["text"] = json!("search");
        assert!(query(&extra).is_err());
        let row = json!({"room_id":"fixture","index":2,"kind":"conversation","at_ms":50_000,
            "duration_ms":1200,"session":1,"voice":1,"continues":false,"interrupted":false,"admitted":null,
            "text":"fixture","alternative":null,"check":"pending","changed":false,"expires_at":100,"older":false});
        let doc = json!({"rows":[row]});
        assert!(page(doc.clone(), "fixture", 0, 80).is_ok());
        assert!(page(doc.clone(), "fixture", 0, 86_450).is_err());
        let mut batch: Vec<_> = (1..=25)
            .rev()
            .map(|i| {
                let mut r = row.clone();
                r["index"] = json!(i);
                r
            })
            .collect();
        assert!(page(json!({"rows":batch}), "fixture", 0, 80).is_err());
        batch.pop();
        assert!(page(json!({"rows":batch}), "fixture", 26, 80).is_ok());
        batch.swap(0, 1);
        assert!(page(json!({"rows":batch}), "fixture", 0, 80).is_err());
        assert!(page(doc.clone(), "fixture", 0, 100).is_err());
        assert!(page(doc.clone(), "fixture", 2, 80).is_err());
        assert!(page(doc.clone(), "other", 0, 80).is_err());
        for (field, value) in [
            ("audio", json!("bytes")),
            ("id", json!(42)),
            ("profile", json!("name")),
            ("embedding", json!([0.0, 0.1])),
            ("voice", json!(11)),
            ("session", json!(3)),
            ("expires_at", json!(90_000_000)),
            ("kind", json!("command")),
            ("check", json!("done")),
            ("changed", json!(true)),
            ("text", json!(" ")),
            ("text", json!(" \u{feff}")),
        ] {
            let mut invalid = doc.clone();
            invalid["rows"][0][field] = value;
            assert!(page(invalid, "fixture", 0, 80).is_err(), "{field}");
        }
    }
}
