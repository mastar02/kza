//! Tests in this module never open a production archive or receive a real clip.
#![allow(clippy::unwrap_used)]
use super::{signal_trials as trials, *};
use nexa_proto::v1::ReviewIncomplete;

const SINCE: u64 = 1_000;
const NOW: u64 = 14_000;

fn meta(id: u64) -> ReviewIncomplete {
    ReviewIncomplete {
        room_id: "fixture".into(),
        utterance_id: format!("5f80a145-b96e-426c-8b5c-b487a17245{id:02}"),
        audio_start_bound_unix_ms: 8_700,
        captured_at_unix_ms: 8_900,
        issued_at_unix_ms: 13_999,
        samples: 5080 * 16,
        vad_voice_ms: 240,
        ..Default::default()
    }
}

fn bytes() -> Vec<u8> {
    0.0625_f32.to_le_bytes().repeat(5080 * 16)
}

#[test]
fn neither_rejected_observations_nor_their_hypotheses_suppress_ambient_misses() {
    for first in [true, false] {
        let mut a = Archive::new().unwrap();
        let talk = clip(1, 12_000, K::Ambient);
        let observation = meta(1);
        if first {
            assert!(a.insert_incomplete(0, SINCE, &observation, &bytes(), NOW));
        }
        assert!(a.insert(
            0,
            SINCE,
            &talk,
            NOW,
            Some(Speech {
                text: "Nexa, apagá la luz",
                ..speech(&[])
            })
        ));
        if !first {
            assert!(a.insert_incomplete(0, SINCE, &observation, &bytes(), NOW));
        }
        let mut status = CommandReviewStatus::default();
        a.summarize(&mut status);
        assert_eq!(
            (
                status.saved_requests,
                status.saved_segments,
                status.possible_wake_misses
            ),
            (1, 1, 1)
        );
        assert_eq!(a.talks.len(), 1);
        let mut fake = clip(5, observation.captured_at_unix_ms, K::Command);
        fake.utterance_id = observation.utterance_id.clone();
        a.annotate(0, &fake, "Nexa, apagá la luz", true);
        let r = a.rows.iter().find(|r| r.incomplete()).unwrap();
        assert!(r.heard.is_none() && r.admitted == Some(false));
        assert!(r.session.is_none() && r.voice.is_none());
        assert!(!a.insert(0, SINCE, &fake, NOW, None));
        assert!(a.other_request(0, &fake, NOW).is_none());
    }
}

#[test]
fn a_published_request_has_priority_and_only_it_uses_command_hints() {
    let mut a = Archive::new().unwrap();
    assert!(a.insert_incomplete(0, SINCE, &meta(1), &bytes(), NOW));
    assert!(a.insert(0, SINCE, &clip(2, 13_000, K::Command), NOW, None));
    let (id, job) = a.next("es").unwrap();
    assert_eq!(id, 2);
    assert!(!job.hotwords.is_empty());
    a.finish(id, Err(Failure::Quality));
    let (id, job) = a.next("es").unwrap();
    assert_eq!(id, 1);
    assert!(job.hotwords.is_empty());
    assert_eq!(job.mode(), SttMode::Ambient);
    assert_eq!(
        &job.pcm_f32le[16_000..job.pcm_f32le.len() - 16_000],
        bytes()
    );
    a.finish(id, Ok(&response("Nexa, apagá la luz")));
    let (id, _) = a.comparison(NOW).unwrap();
    assert_eq!(id, 2);
    a.finish_comparison(id, Err(Failure::Operation));
    let (id, job) = a.comparison(NOW).unwrap();
    assert_eq!(id, 1);
    assert_eq!(job.mode(), SttMode::Review);
    assert_eq!(job.pcm_f32le, bytes());
    a.finish_comparison(id, Err(Failure::Quality));
    let page = trials::page(&mut a);
    let row = &page["rows"][1];
    assert_eq!(row["kind"], "incomplete");
    assert_eq!(row["evaluation"]["second"]["target"], Value::Null);
    assert!(row["evaluation"].get("replay").is_none());
    assert_eq!(row["evaluation"]["third_failure"], "quality");
    assert_eq!(row["admitted"], false);
    for _ in 0..3 {
        let (id, t, mut input) = trials::take(&mut a);
        assert_eq!(id, 1);
        assert_eq!(input.mode(), SttMode::SignalTrial);
        assert!(t.prepare(&mut input));
        assert_eq!(input.pcm_f32le.len(), bytes().len());
        a.finish_signal(id, t, Ok(&trials::result("Nexa, apagá la luz")));
    }
    assert!(a.next_signal(NOW, a.rows[0].deadline).is_none());
    for v in trials::page(&mut a)["rows"][1]["signal_trials"]
        .as_object()
        .unwrap()
        .values()
    {
        assert_eq!(v["status"], "done");
        assert_eq!(v["guess"]["target"], Value::Null);
    }
}

#[test]
fn bounded_storage_drops_rejections_before_other_audio_and_never_evades_forget() {
    let mut a = Archive::new().unwrap();
    assert!(a.insert(0, SINCE, &clip(1, 12_000, K::Command), NOW, None));
    let base = a.used;
    a.max_bytes =
        8 * (bytes().len() + 3 * MAX_TEXT + 1024 + super::super::signal_trials::RESERVATION);
    assert!(a.insert_incomplete(0, SINCE, &meta(1), &bytes(), NOW));
    assert!(!a.insert_incomplete(0, SINCE, &meta(2), &bytes(), NOW));
    assert_eq!(a.evicted, 0);
    assert_eq!(a.skipped, 1);
    a.max_bytes = a.used;
    assert!(a.insert(0, SINCE, &clip(2, 13_000, K::Command), NOW, None));
    assert_eq!(a.evicted, 1);
    assert_eq!(a.used, base * 2);
    assert!(a.rows.iter().all(Segment::request));
    a.max_bytes = LIMIT_MIB as usize * 1024 * 1024;
    a.forget(&meta(2).utterance_id);
    assert!(!a.insert_incomplete(0, SINCE, &meta(2), &bytes(), NOW));
    assert_eq!(a.used, base * 2);
}

#[tokio::test(start_paused = true)]
async fn release_is_bounded_by_the_earliest_sample_and_the_monotonic_deadline() {
    let start = meta(1).audio_start_bound_unix_ms;
    let until = start + LIFETIME.as_millis() as u64;
    for monotonic in [true, false] {
        let mut a = Archive::new().unwrap();
        assert!(!a.insert_incomplete(0, start, &meta(1), &bytes(), NOW));
        assert!(!a.insert_incomplete(0, SINCE, &meta(1), &bytes(), 18_900));
        assert!(!a.insert_incomplete(0, SINCE, &meta(1), &bytes()[..1], NOW));
        assert!(a.insert_incomplete(0, SINCE, &meta(1), &bytes(), NOW));
        assert!(a.used > 0);
        if monotonic {
            tokio::time::advance(Duration::from_millis(until - NOW)).await;
        }
        a.purge(if monotonic { 0 } else { until });
        assert!(a.rows.is_empty() && a.used == 0);
    }
}
