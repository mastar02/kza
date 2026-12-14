use std::collections::HashMap;

use rusqlite::{Connection, OptionalExtension, Row, params};
use serde_json::{Map, Value, json};

use crate::db::{
    Error, Result, Store, conversation_is_live, id, optional_id, page_limit, person_is_live,
};
use crate::erasure::{Kind, is_erased};

use super::query_string;

const CAPTURE_FIELDS: &str =
    "f.capture_id, f.utterance_id, f.encoder_model_key, f.profile_id, f.captured_at_unix_ms,
     u.room_id, u.conversation_id, COALESCE(c.owner_user_id, ''), COALESCE(p.person_id, ''),
     COALESCE(r.decision, 'pending')";
const CAPTURE_JOINS: &str = "FROM voice_fingerprints f
     JOIN ambient.utterances u ON u.utterance_id=f.utterance_id
     JOIN ambient.capture_conversations c ON c.conversation_id=u.conversation_id
     LEFT JOIN voice_profile_people p ON p.profile_id=f.profile_id
     LEFT JOIN voice_capture_reviews r ON r.capture_id=f.capture_id";

pub(super) struct Capture {
    fingerprint_id: String,
    utterance_id: String,
    model: String,
    pub(super) profile_id: Option<String>,
    captured_at: u64,
    room: String,
    conversation: String,
    owner: String,
    linked_person: String,
    pub(super) review: String,
}

impl Capture {
    fn from_row(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            fingerprint_id: row.get(0)?,
            utterance_id: row.get(1)?,
            model: row.get(2)?,
            profile_id: row.get(3)?,
            captured_at: row.get(4)?,
            room: row.get(5)?,
            conversation: row.get(6)?,
            owner: row.get(7)?,
            linked_person: row.get(8)?,
            review: row.get(9)?,
        })
    }

    fn is_live(&self, conn: &Connection) -> Result<bool> {
        if !conversation_is_live(conn, &self.conversation)?
            || is_erased(conn, Kind::Utterance, &self.utterance_id)?
            || !person_is_live(conn, &self.owner)?
            || !person_is_live(conn, &self.linked_person)?
        {
            return Ok(false);
        }
        let mut stmt = conn.prepare_cached(
            "SELECT s.conversation_id, COALESCE(c.owner_user_id, '')
             FROM voice_fingerprint_sources s
             LEFT JOIN ambient.capture_conversations c USING (conversation_id)
             WHERE s.capture_id=?1",
        )?;
        let mut rows = stmt.query([&self.fingerprint_id])?;
        while let Some(row) = rows.next()? {
            if !conversation_is_live(conn, &row.get::<_, String>(0)?)?
                || !person_is_live(conn, &row.get::<_, String>(1)?)?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn review_json(&self) -> Value {
        json!({
            "fingerprint_id": self.fingerprint_id,
            "capture_id": self.fingerprint_id,
            "utterance_id": self.utterance_id,
            "encoder_model_key": self.model,
            "profile_id": self.profile_id,
            "captured_at_unix_ms": self.captured_at,
            "room_id": self.room,
            "review_status": match self.review.as_str() {
                "accept" => "accepted",
                "reject" => "rejected",
                _ => "pending",
            },
        })
    }
}

pub(super) fn live_capture(conn: &Connection, fingerprint: &str) -> Result<Capture> {
    id(fingerprint)?;
    let sql = format!("SELECT {CAPTURE_FIELDS} {CAPTURE_JOINS} WHERE f.capture_id=?1");
    let capture = conn
        .query_row(&sql, [fingerprint], Capture::from_row)
        .optional()?;
    match capture {
        Some(capture) if capture.is_live(conn)? => Ok(capture),
        _ => Err(Error::NotFound("voice capture unavailable")),
    }
}

impl Store {
    pub(crate) fn voice_capture_review(
        &self,
        fingerprint: &str,
        include_transcript: bool,
    ) -> Result<Value> {
        let conn = self.read()?;
        let capture = live_capture(conn, fingerprint)?;
        let mut review = capture.review_json();
        if include_transcript {
            let preview: String = conn.query_row(
                "SELECT transcript_preview FROM ambient.utterances WHERE utterance_id=?1",
                [&capture.utterance_id],
                |row| row.get(0),
            )?;
            review["transcript_preview"] = json!(preview);
        }
        Ok(review)
    }

    pub(crate) fn evaluation_sample(&self, fingerprint: &str) -> Result<Value> {
        let sample = live_capture(self.read()?, fingerprint)?;
        // The RPC carries no modality or source grant. Expose sample metadata only.
        Ok(json!({
            "fingerprint_id": sample.fingerprint_id,
            "encoder_model_key": sample.model,
            "captured_at_unix_ms": sample.captured_at,
        }))
    }

    pub(crate) fn query_voice_captures(&self, query: &Map<String, Value>) -> Result<Value> {
        if query.contains_key("view") {
            return self.capture_analysis(query);
        }
        for key in query.keys() {
            if !matches!(
                key.as_str(),
                "room" | "room_id" | "cursor" | "limit" | "review_status"
            ) {
                return Err(Error::Invalid("unsupported capture filter"));
            }
        }
        if query.contains_key("room") && query.contains_key("room_id") {
            return Err(Error::Invalid("ambiguous room filter"));
        }
        let room = match query.get("room").or_else(|| query.get("room_id")) {
            None | Some(Value::Null) => "",
            Some(Value::Object(room))
                if room.len() == 2 && room.get("kind").and_then(Value::as_str) == Some("room") =>
            {
                room.get("id")
                    .and_then(Value::as_str)
                    .ok_or(Error::Invalid("invalid room filter"))?
            }
            Some(value) => value
                .as_str()
                .ok_or(Error::Invalid("invalid room filter"))?,
        };
        optional_id(room)?;
        let cursor = query_string(query, "cursor")?;
        optional_id(cursor)?;
        let review = match query_string(query, "review_status")? {
            "" => "",
            "pending" => "pending",
            "accept" | "accepted" => "accept",
            "reject" | "rejected" => "reject",
            _ => return Err(Error::Invalid("invalid capture review status")),
        };
        let limit = match query.get("limit") {
            None | Some(Value::Null) => 0,
            Some(Value::String(value)) => value
                .parse::<u32>()
                .map_err(|_| Error::Invalid("invalid capture limit"))?,
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or(Error::Invalid("invalid capture limit"))?,
        };
        let limit = page_limit(limit);
        let conn = self.read()?;
        let sql = format!(
            "SELECT {CAPTURE_FIELDS} {CAPTURE_JOINS}
             WHERE f.capture_id>?1 AND (?2='' OR u.room_id=?2)
             AND (?3='' OR COALESCE(r.decision, 'pending')=?3)
             ORDER BY f.capture_id"
        );
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(params![cursor, room, review])?;
        let mut captures = Vec::with_capacity(limit);
        let mut last_id = None;
        let mut next = None;
        while let Some(row) = rows.next()? {
            let capture = Capture::from_row(row)?;
            if !capture.is_live(conn)? {
                continue;
            }
            if captures.len() == limit {
                next = last_id;
                break;
            }
            captures.push(capture.review_json());
            last_id = Some(capture.fingerprint_id);
        }
        Ok(json!({"captures": captures, "next": next, "limit": limit}))
    }

    fn capture_analysis(&self, query: &Map<String, Value>) -> Result<Value> {
        if query.get("view").and_then(Value::as_str) != Some("analysis")
            || query
                .keys()
                .any(|key| !matches!(key.as_str(), "view" | "room_id" | "limit"))
        {
            return Err(Error::Invalid("invalid capture analysis view"));
        }
        let room = query
            .get("room_id")
            .and_then(Value::as_str)
            .ok_or(Error::Invalid("analysis room required"))?;
        id(room)?;
        let limit = match query.get("limit") {
            None => 50,
            Some(value) => value
                .as_u64()
                .filter(|n| (1..=50).contains(n))
                .ok_or(Error::Invalid("invalid analysis limit"))?
                as usize,
        };

        // CROSS JOIN keeps the reverse rowid scan outermost in SQLite so a
        // recent page needs no sort of the whole room. Stop after the ledger
        // check, since older live rows can follow a tombstoned capture.
        let conn = self.read()?;
        let sql = format!(
            "SELECT {CAPTURE_FIELDS} FROM voice_fingerprints f
             CROSS JOIN ambient.utterances u ON u.utterance_id=f.utterance_id
             CROSS JOIN ambient.capture_conversations c ON c.conversation_id=u.conversation_id
             LEFT JOIN voice_profile_people p ON p.profile_id=f.profile_id
             LEFT JOIN voice_capture_reviews r ON r.capture_id=f.capture_id
             WHERE u.room_id=?1 AND c.room_id=u.room_id
               AND f.captured_at_unix_ms=u.captured_at_unix_ms
               AND c.started_at_unix_ms>0 AND u.captured_at_unix_ms>=c.started_at_unix_ms
               AND COALESCE(r.decision,'pending')<>'reject'
               AND EXISTS (
                   SELECT 1 FROM voice_fingerprint_sources fs
                   WHERE fs.capture_id=f.capture_id AND fs.conversation_id=u.conversation_id
               )
             ORDER BY f.rowid DESC"
        );
        let mut stmt = conn.prepare_cached(&sql)?;
        let mut rows = stmt.query([room])?;
        let mut captures = Vec::with_capacity(limit);
        let mut conversations = HashMap::new();
        while captures.len() < limit {
            let Some(row) = rows.next()? else { break };
            let capture = Capture::from_row(row)?;
            if !capture.is_live(conn)? {
                continue;
            }
            let next = conversations.len() + 1;
            let conversation = conversations
                .entry(capture.conversation.clone())
                .or_insert_with(|| AnalysisConversation {
                    index: next,
                    ..Default::default()
                });
            let pattern = conversation.pattern_index(conn, &capture)?;
            captures.push(json!({
                "capture_id": capture.fingerprint_id,
                "room_id": capture.room,
                "captured_at_unix_ms": capture.captured_at,
                "conversation_index": conversation.index,
                "pattern_index": pattern,
            }));
        }
        Ok(json!({"captures":captures, "limit":limit, "next":null}))
    }
}

#[derive(Default)]
struct AnalysisConversation {
    index: usize,
    pattern_count: usize,
    patterns: HashMap<String, Option<usize>>,
}

impl AnalysisConversation {
    fn pattern_index(&mut self, conn: &Connection, capture: &Capture) -> Result<Option<usize>> {
        let Some(profile) = capture
            .profile_id
            .as_ref()
            .filter(|_| capture.review == "pending")
        else {
            return Ok(None);
        };
        if let Some(index) = self.patterns.get(profile) {
            return Ok(*index);
        }
        // Use only current membership. Every member must be a pending source
        // of this conversation, and every source must still be a member.
        let mut stmt = conn.prepare_cached(
            "SELECT EXISTS (
                SELECT 1 FROM voice_fingerprints f
                JOIN voice_profile_sources ps ON ps.profile_id=f.profile_id AND ps.capture_id=f.capture_id
                JOIN voice_fingerprint_sources fs ON fs.capture_id=f.capture_id
                JOIN ambient.utterances u ON u.utterance_id=f.utterance_id
                JOIN ambient.capture_conversations c ON c.conversation_id=u.conversation_id
                LEFT JOIN voice_capture_reviews r ON r.capture_id=f.capture_id
                LEFT JOIN voice_profile_people l ON l.profile_id=f.profile_id
                LEFT JOIN voice_attribution_suspensions s ON s.profile_id=f.profile_id
                WHERE f.profile_id=?1 AND fs.conversation_id=?2 AND u.conversation_id=?2
                  AND u.room_id=c.room_id AND f.captured_at_unix_ms=u.captured_at_unix_ms
                  AND u.captured_at_unix_ms>=c.started_at_unix_ms
                  AND r.capture_id IS NULL AND l.profile_id IS NULL AND s.profile_id IS NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM voice_fingerprint_sources other
                      WHERE other.capture_id=f.capture_id AND other.conversation_id<>?2
                  )
                GROUP BY f.profile_id
                HAVING count(*)=(SELECT count(*) FROM voice_profile_sources WHERE profile_id=?1)
                   AND count(*)=(SELECT count(*) FROM voice_fingerprints WHERE profile_id=?1)
             )",
        )?;
        let eligible: bool =
            stmt.query_row(params![profile, capture.conversation], |row| row.get(0))?;
        let index = eligible.then(|| {
            self.pattern_count += 1;
            self.pattern_count
        });
        self.patterns.insert(profile.clone(), index);
        Ok(index)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod analysis_tests {
    use super::*;

    fn seed(store: &Store, capture: &str, conversation: &str, profile: &str, room: &str, at: u64) {
        let conn = store.read().expect("store");
        conn.execute(
            "INSERT OR IGNORE INTO ambient.capture_conversations VALUES (?1,?2,NULL,1)",
            params![conversation, room],
        )
        .expect("conversation");
        conn.execute(
            "INSERT INTO ambient.utterances VALUES ('utterance-'||?1,?2,?3,'private transcript',?4,NULL)",
            params![capture, conversation, room, at],
        ).expect("utterance");
        conn.execute(
            "INSERT OR IGNORE INTO voice_profiles VALUES (?1,?2,1)",
            params![profile, crate::db::VOICE_MODEL],
        )
        .expect("profile");
        conn.execute(
            "INSERT INTO voice_fingerprints VALUES (?1,'utterance-'||?1,?2,?3,zeroblob(768),?4)",
            params![capture, crate::db::VOICE_MODEL, profile, at],
        )
        .expect("metadata");
        conn.execute(
            "INSERT INTO voice_fingerprint_sources VALUES (?1,?2)",
            params![capture, conversation],
        )
        .expect("capture source");
        conn.execute(
            "INSERT INTO voice_profile_sources VALUES (?1,?2)",
            params![profile, capture],
        )
        .expect("profile source");
    }

    fn page(store: &Store, limit: u32) -> Value {
        let query = json!({"view":"analysis","room_id":"room","limit":limit});
        store
            .query_voice_captures(query.as_object().expect("query"))
            .expect("page")
    }

    #[test]
    fn analysis_projects_only_recent_live_room_rows_and_local_pattern_numbers() {
        let mut store = Store::in_memory().expect("store");
        seed(&store, "old", "conv-a", "profile-x", "room", 999);
        seed(&store, "second", "conv-a", "profile-y", "room", 777);
        seed(&store, "middle", "conv-b", "profile-z", "room", 600);
        seed(&store, "new", "conv-a", "profile-x", "room", 500);
        seed(
            &store,
            "away",
            "conv-away",
            "profile-away",
            "elsewhere",
            800,
        );
        seed(&store, "deleted", "gone", "profile-gone", "room", 900);
        store.erase_conversation("gone").expect("erase");
        seed(
            &store,
            "fenced",
            "tombstoned",
            "profile-fenced",
            "room",
            901,
        );
        store
            .read()
            .expect("store")
            .execute(
                "INSERT INTO conversation_tombstones VALUES ('tombstoned',1)",
                [],
            )
            .expect("fence");
        let expected = json!([
            {"capture_id":"new","room_id":"room","captured_at_unix_ms":500,"conversation_index":1,"pattern_index":1},
            {"capture_id":"middle","room_id":"room","captured_at_unix_ms":600,"conversation_index":2,"pattern_index":1},
            {"capture_id":"second","room_id":"room","captured_at_unix_ms":777,"conversation_index":1,"pattern_index":2},
            {"capture_id":"old","room_id":"room","captured_at_unix_ms":999,"conversation_index":1,"pattern_index":1}
        ]);
        assert_eq!(
            page(&store, 50),
            json!({"captures":expected, "limit":50, "next":null})
        );
        assert_eq!(
            page(&store, 1),
            json!({"captures":[expected[0]], "limit":1, "next":null})
        );
        store
            .erase_conversation("conv-a")
            .expect("erase former first");
        assert_eq!(page(&store, 50)["captures"][0]["conversation_index"], 1);
    }

    #[test]
    fn analysis_bounds_both_indices_and_omits_older_rows() {
        let store = Store::in_memory().expect("store");
        for i in 0..51 {
            let key = format!("item-{i}");
            seed(&store, &key, &key, &key, "room", 100);
        }
        let result = page(&store, 50);
        let rows = result["captures"].as_array().expect("captures");
        assert_eq!(rows.len(), 50);
        assert_eq!(rows[0]["capture_id"], "item-50");
        assert_eq!(rows[49]["capture_id"], "item-1");
        assert_eq!(rows[49]["conversation_index"], 50);
        assert!(rows.iter().all(|row| row["pattern_index"] == 1));

        for i in 0..51 {
            let key = format!("pattern-{i}");
            seed(&store, &key, "same", &key, "room", 100);
        }
        let result = page(&store, 50);
        let rows = result["captures"].as_array().expect("captures");
        assert_eq!(rows.len(), 50);
        assert!(rows.iter().all(|row| row["conversation_index"] == 1));
        assert_eq!(rows[49]["pattern_index"], 50);
    }

    #[test]
    fn analysis_excludes_rejections_and_bad_rows_and_redacts_unsafe_groups() {
        let store = Store::in_memory().expect("store");
        for id in [
            "pending",
            "linked",
            "suspended",
            "reviewed",
            "moved",
            "extra",
            "cross",
            "reject",
            "wrong-time",
            "wrong-room",
            "wrong-source",
        ] {
            seed(&store, id, "session", id, "room", 100);
        }
        seed(
            &store,
            "different-session",
            "session-2",
            "cross",
            "elsewhere",
            101,
        );
        store.read().expect("store").execute_batch(
            "INSERT INTO voice_profile_people VALUES ('linked','private-user',1,1);
             INSERT INTO voice_attribution_suspensions VALUES ('suspended',1,1);
             INSERT INTO voice_capture_reviews VALUES ('reviewed','accept',1), ('reject','reject',1);
             INSERT INTO voice_profile_sources VALUES ('moved','reviewed');
             INSERT INTO voice_fingerprint_sources VALUES ('extra','session-2');
             UPDATE voice_fingerprints SET captured_at_unix_ms=99 WHERE capture_id='wrong-time';
             UPDATE ambient.utterances SET room_id='elsewhere' WHERE utterance_id='utterance-wrong-room';
             UPDATE voice_fingerprint_sources SET conversation_id='session-2' WHERE capture_id='wrong-source';"
        ).expect("edge cases");
        let result = page(&store, 50);
        let captures = result["captures"].as_array().expect("captures");
        assert_eq!(
            captures
                .iter()
                .map(|c| c["capture_id"].as_str().expect("id"))
                .collect::<Vec<_>>(),
            [
                "cross",
                "extra",
                "moved",
                "reviewed",
                "suspended",
                "linked",
                "pending"
            ]
        );
        assert!(captures[..6].iter().all(|c| c["pattern_index"].is_null()));
        assert_eq!(captures[6]["pattern_index"], 1);
        assert!(!result.to_string().contains("private"));
    }
}
