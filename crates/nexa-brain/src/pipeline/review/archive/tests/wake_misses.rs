//! Possible wake misses count retained ambient leads, not distinct requests.
#![allow(clippy::unwrap_used)]
use super::*;

const ROOMS: [&str; 3] = ["living", "cocina", "hall"];
const NOW: u64 = 20_000;
const NAMED: &str = "Nexa, apagá la luz";
const MENTION: &str = "Dijo Nexa en la prueba";

fn heard(text: &str) -> Speech<'_> {
    Speech {
        text,
        ..speech(&[])
    }
}

fn snapshot(a: &Archive) -> CommandReviewStatus {
    let mut status = CommandReviewStatus::default();
    a.summarize(&mut status);
    status
}

fn only_row<'a>(page: &'a Value, room: &str, at: u64, first: &str, command: bool) -> &'a Value {
    let [row] = page["rows"].as_array().unwrap().as_slice() else {
        panic!("expected exactly one private row")
    };
    assert_eq!(row["older"], false);
    assert_eq!(row["room_id"], room);
    assert_eq!(row["at_ms"], at);
    assert_eq!(row["text"], first);
    if command {
        assert_eq!(row["kind"], "command");
        assert_eq!(row["evaluation"]["origin"], "direct");
        assert_eq!(row["admitted"], false);
    } else {
        assert_eq!(row["kind"], "conversation");
        assert_eq!(row["evaluation"]["origin"], "ambient");
        assert_eq!(row.get("admitted"), Some(&Value::Null));
    }
    row
}

fn check_overlap(ambient: (u64, u64), attempt: (u64, u64), suppressed: bool) {
    let texts = [NAMED, "Nexa, ¿qué hora es?", "Otra frase"];
    for order in [[0, 1, 2], [0, 2, 1], [2, 0, 1]] {
        let mut a = Archive::new().unwrap();
        for room in order {
            let (kind, (start, at)) = if room == 2 {
                (K::Command, attempt)
            } else {
                (K::Ambient, ambient)
            };
            let u = AudioUtterance {
                room_id: ROOMS[room].into(),
                audio_start_bound_unix_ms: start,
                pcm_f32le: [0.01_f32, 0.02, 0.03][room].to_le_bytes().repeat(25_600), // 1,600 ms
                ..clip(room as u64 + 1, at, kind)
            };
            if room == 2 {
                // A published attempt can be rejected and have no name in its text.
                if order[2] == room {
                    assert_eq!(snapshot(&a).possible_wake_misses, 2);
                }
                assert!(a.insert(room, 1_000, &u, NOW, None));
                a.annotate(room, &u, texts[room], false);
            } else {
                assert!(a.insert(room, 1_000, &u, NOW, Some(heard(texts[room]))));
            }
        }
        let s = snapshot(&a);
        assert_eq!((s.saved_segments, s.saved_requests), (2, 1));
        assert_eq!(
            s.possible_wake_misses,
            if suppressed { 0 } else { 2 },
            "ambient={ambient:?}, attempt={attempt:?}, order={order:?}"
        );
        let work = s.archive_work.unwrap().retained.unwrap();
        assert_eq!(
            (work.rows, work.recheck_pending, work.comparison_pending),
            (3, 3, 3)
        );
        let mut indices = HashSet::new();
        let mut leads = [false; 3];
        for (room, name) in ROOMS.iter().enumerate() {
            let page = a.page(room, name, 0, NOW).unwrap();
            let at = if room == 2 { attempt.1 } else { ambient.1 };
            let row = only_row(&page, name, at, texts[room], room == 2);
            assert!(indices.insert(row["index"].as_u64().unwrap()));
            assert_eq!(row["check"], "pending");
            assert_eq!(row["evaluation"]["status"], "pending");
            leads[room] = row["evaluation"]["possible_miss"].as_bool().unwrap();
        }
        assert_eq!(leads, [!suppressed, !suppressed, false]);
    }
}

#[test]
fn one_rejected_attempt_can_mask_two_simultaneous_leads_across_rooms() {
    check_overlap((10_000, 11_600), (10_000, 11_600), true);
    // The first span can extend beyond the capture stamp, or vice versa.
    for (at, end) in [(11_000, 11_600), (12_000, 12_000)] {
        let first = (10_000, at);
        for (gap, suppressed) in [(999, true), (1_000, true), (1_001, false)] {
            let second = (end + gap, end + gap + 1_600);
            check_overlap(first, second, suppressed);
            check_overlap(second, first, suppressed);
        }
    }
}

const SAMPLES: usize = 32_000;

fn after_second_read(initial: &str, alternative: Option<&str>) -> (Archive, AudioUtterance) {
    let mut a = Archive::new().unwrap();
    let u = AudioUtterance {
        room_id: ROOMS[0].into(),
        pcm_f32le: 0.0625_f32.to_le_bytes().repeat(SAMPLES),
        ..clip(1, 12_000, K::Ambient)
    };
    assert!(a.insert(0, 1_000, &u, NOW, Some(heard(initial))));
    assert!(a.comparison(NOW).is_none());
    let (id, second) = a.next("es").unwrap();
    assert_eq!(second.mode(), SttMode::Ambient);
    assert!(second.hotwords.is_empty());
    let result = alternative.map(response);
    a.finish(id, result.as_ref().ok_or(Failure::Operation));
    (a, u)
}

fn independent(a: &mut Archive, u: &AudioUtterance, finish_by: u64) -> u64 {
    let (id, request) = a.comparison(finish_by).unwrap();
    assert_eq!(request.mode(), SttMode::Review);
    assert_eq!((request.language.as_str(), request.beam_size), ("es", 1));
    assert!(request.hotwords.is_empty() && request.initial_prompt.is_empty());
    assert!(request.include_wake_rates && request.include_literal_probe);
    assert!(!request.include_trial_voice);
    assert_eq!(
        request.spanish_pair_recipe,
        nexa_proto::v1::SpanishPairRecipe::Off as i32
    );
    assert_eq!(request.sample_rate, u.sample_rate);
    assert!(request.pcm_f32le == u.pcm_f32le);
    id
}

fn reply(text: &str) -> TranscribeResponse {
    TranscribeResponse {
        text: text.into(),
        ..wake_rates::literal_answer(SAMPLES as u32)
    }
}

fn check_lead(
    a: &mut Archive,
    initial: &str,
    second: Option<&str>,
    (stage, third): (&str, Option<&str>),
    expected: bool,
) -> Value {
    let s = snapshot(a);
    assert_eq!((s.saved_segments, s.saved_requests), (1, 0));
    assert_eq!(s.possible_wake_misses, u32::from(expected));
    let work = s.archive_work.unwrap().retained.unwrap();
    assert_eq!((work.rows, work.recheck_pending), (1, 0));
    assert_eq!(s.rechecked, u32::from(second.is_some()));
    assert_eq!(s.recheck_failed, u32::from(second.is_none()));
    assert_eq!(work.recheck_failed, s.recheck_failed);
    assert_eq!(work.comparison_pending, u32::from(stage == "pending"));
    assert_eq!(s.comparison_failed, u32::from(stage == "unavailable"));
    assert_eq!(work.comparison_failed, s.comparison_failed);
    assert_eq!(s.comparison_completed, u32::from(stage == "done"));
    let page = a
        .private_page(0, ROOMS[0], 0, NOW, Detail::LiteralProbe)
        .unwrap();
    let row = only_row(&page, ROOMS[0], 12_000, initial, false);
    assert_eq!(
        row["check"],
        if second.is_some() {
            "done"
        } else {
            "unavailable"
        }
    );
    assert_eq!(row.get("alternative"), Some(&json!(second)));
    let evaluation = &row["evaluation"];
    assert_eq!(evaluation["status"], stage);
    assert_eq!(evaluation.get("text"), Some(&json!(third)));
    assert_eq!(evaluation["possible_miss"], expected);
    let literal = third.map(|_| json!({"label":4,"band":3}));
    assert_eq!(evaluation.get("literal_probe"), literal.as_ref());
    // The same row can be requested without the optional literal reading.
    let mut basic = page.clone();
    let removed = basic["rows"][0]["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("literal_probe");
    assert_eq!(removed, literal);
    assert_eq!(a.page(0, ROOMS[0], 0, NOW), Some(basic));
    let changed = |text: Option<&str>| text.is_some_and(|t| t != initial);
    assert_eq!(row["changed"], changed(second));
    assert_eq!(evaluation["changed"], changed(third));
    assert_eq!(s.recheck_changed, u32::from(changed(second)));
    assert_eq!(s.comparison_changed, u32::from(changed(third)));
    let coverage = a.read_coverage_page(0, ROOMS[0], 0, NOW).unwrap();
    let [entry] = coverage["rows"].as_array().unwrap().as_slice() else {
        panic!("expected exactly one coverage row")
    };
    // Only closed measurements may cross into the text-free projection.
    let keys: HashSet<_> = entry
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        HashSet::from([
            "room_id",
            "index",
            "kind",
            "at_ms",
            "expires_at",
            "older",
            "channel_contrast",
            "rounding_contrast",
            "trial_coverage",
            "pair_available",
            "command_origin",
            "read_coverage"
        ])
    );
    for field in ["index", "room_id", "kind", "at_ms", "expires_at", "older"] {
        assert_eq!(entry[field], row[field]);
    }
    assert_eq!(
        entry["read_coverage"],
        json!({"second": row["check"], "third": stage})
    );
    assert!(a.visible(&page));
    page
}

#[test]
fn only_the_live_or_independent_read_can_supply_the_initial_name() {
    for (initial, second, third, expected) in [
        (MENTION, Some(NAMED), None, false),
        (MENTION, Some(NAMED), Some(MENTION), false),
        (MENTION, Some(NAMED), Some(NAMED), true),
        (NAMED, Some(NAMED), None, true),
        (NAMED, Some(NAMED), Some(MENTION), true),
        (NAMED, Some(MENTION), Some(MENTION), true),
        (MENTION, None, Some(MENTION), false),
        (MENTION, None, Some(NAMED), true),
        (MENTION, None, None, false),
        (NAMED, None, None, true),
    ] {
        let (mut a, u) = after_second_read(initial, second);
        let pending = ("pending", None);
        check_lead(&mut a, initial, second, pending, initial == NAMED);
        let id = independent(&mut a, &u, NOW);
        let running = check_lead(&mut a, initial, second, pending, initial == NAMED);
        assert_eq!(running["rows"][0]["index"], id);
        let result = third.map(reply);
        a.finish_comparison(id, result.as_ref().ok_or(Failure::Operation));
        let stage = if third.is_some() {
            "done"
        } else {
            "unavailable"
        };
        check_lead(&mut a, initial, second, (stage, third), expected);
    }
}

#[test]
fn recovered_reads_never_lend_the_primary_a_name_or_permission() {
    for (first, named) in [
        (None, None),
        (Some(""), None),
        (Some("Apagá la luz"), Some(false)),
        (Some(MENTION), Some(false)),
        (Some("Alexa, apagá la luz"), Some(false)),
        (Some("Nexa, no apagues la luz"), Some(true)),
        (Some(NAMED), Some(true)),
    ] {
        for late in [false, true] {
            let mut a = Archive::new().unwrap();
            let u = clip(1, 12_000, K::RecoveredCommand);
            assert!(a.insert(0, 1_000, &u, 14_000, None));
            if let Some(text) = first.filter(|_| !late) {
                a.annotate(0, &u, text, false);
            }
            let (id, alternative) = a.next("es").unwrap();
            assert!(alternative.hotwords.contains("Nexa"));
            a.finish(id, Ok(&response(NAMED)));
            let (other, review) = a.comparison(NOW).unwrap();
            assert_eq!(other, id);
            assert_eq!(review.mode(), SttMode::Review);
            assert!(review.hotwords.is_empty() && review.initial_prompt.is_empty());
            assert!(review.pcm_f32le == u.pcm_f32le);
            let mut answer = response(NAMED);
            answer.model_id = comparison::MODEL.to_owned();
            a.finish_comparison(id, Ok(&answer));
            if let Some(text) = first.filter(|_| late) {
                a.annotate(0, &u, text, false);
            }
            if first.is_some() {
                // A repeated annotation cannot promote a rejected or empty read.
                a.annotate(0, &u, NAMED, true);
            }
            let mut page = a.page(0, "living", 0, NOW).unwrap();
            Archive::preview(&mut page, "living").unwrap();
            let row = &page["rows"][0];
            let e = &row["evaluation"];
            assert_eq!(row["kind"], "recovered");
            assert_eq!(e["origin"], "recovered");
            assert_eq!(row["text"], json!(first.filter(|t| !t.is_empty())));
            assert_eq!(row["admitted"], json!(first.map(|_| false)));
            assert!(row["session"].is_null() && row["voice"].is_null());
            let differs = first.is_some_and(|text| !text.is_empty() && text != NAMED);
            assert_eq!(row["changed"], differs);
            assert_eq!(e["changed"], differs);
            assert_eq!(e["first"]["named"], json!(named));
            assert_eq!(e["first"].is_null(), named.is_none());
            if first == Some("Nexa, no apagues la luz") {
                assert_eq!(e["first"]["intent"], "blocked");
            }
            for source in ["second", "third"] {
                assert_eq!(e[source]["named"], true);
                assert!(e[source]["target"].is_null());
            }
            assert_eq!(e["possible_miss"], false);
            assert_eq!(snapshot(&a).possible_wake_misses, 0);
            assert!(a.visible(&page));
            a.forget(&u.utterance_id);
            assert!(!a.visible(&page));
        }
    }
}

fn removed(a: &mut Archive, old: &Value, expired: ArchiveWorkRows) {
    assert!(!a.visible(old));
    assert_eq!(a.used, 0);
    // The old time deliberately still permits the row. A query at expiry alone
    // would hide it behind the page margin even if the purge had failed.
    let empty = Some(json!({"rows":[]}));
    assert_eq!(a.page(0, ROOMS[0], 0, NOW), empty);
    assert_eq!(
        a.private_page(0, ROOMS[0], 0, NOW, Detail::LiteralProbe),
        empty
    );
    assert_eq!(a.read_coverage_page(0, ROOMS[0], 0, NOW), empty);
    assert!(a.next("es").is_none() && a.comparison(NOW).is_none());
    assert_eq!(
        snapshot(a),
        CommandReviewStatus {
            archive_work: Some(ArchiveWork {
                retained: Some(Default::default()),
                evicted: Some(Default::default()),
                expired: Some(expired),
            }),
            ..Default::default()
        }
    );
}

#[test]
fn a_comparison_that_cannot_finish_before_expiry_retires_pending_once() {
    let (mut a, u) = after_second_read(MENTION, Some(NAMED));
    let expiry = u.audio_start_bound_unix_ms + LIFETIME.as_millis() as u64;
    assert!(a.comparison(expiry).is_none());
    let page = check_lead(&mut a, MENTION, Some(NAMED), ("pending", None), false);
    let work = snapshot(&a).archive_work.unwrap().retained.unwrap();
    assert!(!a.purge(expiry - 1));
    assert!(a.purge(expiry));
    assert!(!a.purge(expiry));
    removed(&mut a, &page, work);
}

#[test]
fn expiry_and_forget_discard_in_flight_names_and_probe_results() {
    for expire in [true, false] {
        for initial in [MENTION, NAMED] {
            for late in [Some(NAMED), None] {
                let (mut a, u) = after_second_read(initial, Some(NAMED));
                let expiry = u.audio_start_bound_unix_ms + LIFETIME.as_millis() as u64;
                let id = independent(&mut a, &u, expiry - 1);
                let page = check_lead(
                    &mut a,
                    initial,
                    Some(NAMED),
                    ("pending", None),
                    initial == NAMED,
                );
                assert_eq!(page["rows"][0]["index"], id);
                let work = snapshot(&a).archive_work.unwrap().retained.unwrap();
                let expired = if expire {
                    assert!(a.purge(expiry));
                    work
                } else {
                    a.forget(&u.utterance_id);
                    assert!(!a.insert(0, 1_000, &u, NOW, Some(heard(initial))));
                    Default::default()
                };
                removed(&mut a, &page, expired);
                let value = late.map(reply);
                a.finish_comparison(id, value.as_ref().ok_or(Failure::Operation));
                removed(&mut a, &page, expired);
                assert!(!a.purge(expiry));
                removed(&mut a, &page, expired);
            }
        }
    }
}
