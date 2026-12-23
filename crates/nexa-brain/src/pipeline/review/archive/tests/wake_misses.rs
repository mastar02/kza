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

fn check_overlap(ambient: (u64, u64), attempt: (u64, u64), suppressed: bool) {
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
                a.annotate(room, &u, "Otra frase", false);
            } else {
                let text = [NAMED, "Nexa, ¿qué hora es?"][room];
                assert!(a.insert(room, 1_000, &u, NOW, Some(heard(text))));
            }
        }
        let s = snapshot(&a);
        assert_eq!((s.saved_segments, s.saved_requests), (2, 1));
        assert_eq!(
            s.possible_wake_misses,
            if suppressed { 0 } else { 2 },
            "ambient={ambient:?}, attempt={attempt:?}, order={order:?}"
        );
        for (room, name) in ROOMS.iter().enumerate() {
            let row = &a.page(room, name, 0, NOW).unwrap()["rows"][0];
            assert_eq!(row["evaluation"]["possible_miss"], room != 2 && !suppressed);
            if room == 2 {
                assert_eq!(row["admitted"], false);
            } else {
                assert_eq!(row.get("admitted"), Some(&Value::Null));
            }
        }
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

fn after_second_read(initial: &str) -> (Archive, AudioUtterance) {
    let mut a = Archive::new().unwrap();
    let u = clip(1, 12_000, K::Ambient);
    assert!(a.insert(0, 1_000, &u, NOW, Some(heard(initial))));
    assert!(a.comparison(NOW).is_none());
    let (id, second) = a.next("es").unwrap();
    assert_eq!(second.mode(), SttMode::Ambient);
    assert!(second.hotwords.is_empty());
    a.finish(id, Ok(&response(NAMED)));
    assert_eq!(snapshot(&a).rechecked, 1);
    (a, u)
}

fn check_lead(a: &mut Archive, expected: bool, stage: &str) {
    let s = snapshot(a);
    assert_eq!((s.saved_segments, s.saved_requests), (1, 0));
    assert_eq!(s.possible_wake_misses, u32::from(expected));
    let work = s.archive_work.unwrap().retained.unwrap();
    assert_eq!(work.comparison_pending, u32::from(stage == "pending"));
    assert_eq!(s.comparison_failed, u32::from(stage == "unavailable"));
    assert_eq!(s.comparison_completed, u32::from(stage == "done"));
    let row = &a.page(0, "fixture", 0, NOW).unwrap()["rows"][0];
    assert_eq!(row["evaluation"]["status"], stage);
    assert_eq!(row["evaluation"]["possible_miss"], expected);
    assert_eq!(row.get("admitted"), Some(&Value::Null));
}

#[test]
fn only_the_live_or_independent_read_can_supply_the_initial_name() {
    for (initial, third, expected) in [
        (MENTION, None, false),
        (MENTION, Some(MENTION), false),
        (MENTION, Some(NAMED), true),
        (NAMED, None, true),
        (NAMED, Some(MENTION), true),
    ] {
        let (mut a, _) = after_second_read(initial);
        check_lead(&mut a, initial == NAMED, "pending");
        let (id, _) = a.comparison(NOW).unwrap();
        check_lead(&mut a, initial == NAMED, "pending");
        let result = third.map(|text| TranscribeResponse {
            model_id: comparison::MODEL.into(),
            ..response(text)
        });
        a.finish_comparison(id, result.as_ref().ok_or(Failure::Operation));
        check_lead(
            &mut a,
            expected,
            if third.is_some() {
                "done"
            } else {
                "unavailable"
            },
        );
    }
}

#[test]
fn an_ineligible_comparison_expires_pending_and_forgetting_discards_a_late_name() {
    let (mut a, u) = after_second_read(MENTION);
    let expiry = u.audio_start_bound_unix_ms + LIFETIME.as_millis() as u64;
    assert!(a.comparison(expiry).is_none());
    check_lead(&mut a, false, "pending");
    let _ = a.purge(expiry);
    let expired = snapshot(&a);
    assert_eq!(expired.saved_segments, 0);
    let work = expired.archive_work.unwrap().expired.unwrap();
    assert_eq!((work.rows, work.comparison_pending), (1, 1));

    let (mut a, u) = after_second_read(MENTION);
    let (id, _) = a.comparison(expiry - 1).unwrap();
    a.forget(&u.utterance_id);
    a.finish_comparison(
        id,
        Ok(&TranscribeResponse {
            model_id: comparison::MODEL.into(),
            ..response(NAMED)
        }),
    );
    let forgotten = snapshot(&a);
    assert_eq!(forgotten.saved_segments, 0);
    assert_eq!(forgotten.comparison_completed, 0);
    assert_eq!(forgotten.possible_wake_misses, 0);
}
