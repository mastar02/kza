//! WN10. Synthetic private CPU comparisons, independent of transcript quality.
#![allow(clippy::unwrap_used)]
use super::*;

fn start(u: AudioUtterance, eligible: bool) -> (Archive, u64) {
    let mut a = Archive::new().unwrap();
    let ambient = (u.kind() == K::Ambient).then_some(speech(&[]));
    assert!(a.insert(0, 1000, &u, 14_000, ambient));
    let (id, second) = a.next("es").unwrap();
    assert!(!second.include_literal_probe && !second.include_wake_rates);
    a.finish(id, Err(Failure::Operation));
    let (third, req) = a.comparison(20_000).unwrap();
    assert_eq!(third, id);
    assert_eq!(req.mode(), SttMode::Review);
    assert!(req.include_wake_rates && !req.include_trial_voice);
    assert_eq!(req.include_literal_probe, eligible);
    assert_eq!(req.pcm_f32le, u.pcm_f32le);
    (a, id)
}

fn evaluation(a: &mut Archive) -> Value {
    let mut prior = a
        .private_page(0, "living", 0, 14_000, Detail::SignalBands)
        .unwrap();
    let mut full = a
        .private_page(0, "living", 0, 14_000, Detail::LiteralProbe)
        .unwrap();
    let capped = a
        .private_page(0, "living", 0, 14_000, Detail::CapLevels)
        .unwrap();
    assert_eq!(full, capped);
    for page in [&mut prior, &mut full] {
        Archive::preview(page, "living").unwrap();
    }
    let result = full["rows"][0]["evaluation"].clone();
    full["rows"][0]["evaluation"]
        .as_object_mut()
        .unwrap()
        .remove("literal_probe");
    assert_eq!(full, prior);
    assert_eq!(result["possible_miss"], false);
    result
}

#[test]
fn exact_length_and_grid_gate_both_request_and_unsolicited_reply() {
    for (n, last, eligible) in [
        (5119, 0.0, false),
        (5120, -1.0, true),
        (5121, 0.0, true),
        (112_000, 32767.0 / 32768.0, true),
        (112_001, 0.0, false),
        (5120, -0.0, false),
        (5120, 1.0, false),
        (5120, f32::NAN, false),
        (5120, 0.5 / 32768.0, false),
    ] {
        let mut u = clip(1, 12_000, K::Command);
        u.pcm_f32le = vec![0; 4 * n];
        u.pcm_f32le[4 * (n - 1)..].copy_from_slice(&last.to_le_bytes());
        let (mut a, id) = start(u, eligible);
        a.finish_comparison(id, Ok(&literal_answer(n as u32)));
        let e = evaluation(&mut a);
        assert_eq!(e.get("literal_probe").is_some(), eligible);
        assert!(e["rate_replay"].is_object());
        assert_eq!(e["text"], "una prueba");
    }
}

fn canonical() -> (Archive, u64) {
    let mut u = clip(1, 12_000, K::Command);
    u.pcm_f32le.fill(0);
    start(u, true)
}

#[test]
fn only_a_complete_in_range_pair_can_report_a_measurement_or_abstention() {
    for label in [0, 1, 2, 3, 4, 5, 257, u32::MAX] {
        for band in [0, 1, 2, 3, 4, 257, u32::MAX] {
            let (mut a, id) = canonical();
            let mut answer = literal_answer(32_000);
            let probe = answer
                .wake_replay
                .as_mut()
                .unwrap()
                .literal_probe
                .as_mut()
                .unwrap();
            probe.label = Some(label);
            probe.band = Some(band);
            a.finish_comparison(id, Ok(&answer));
            let e = evaluation(&mut a);
            match (label, band) {
                (0, 0) | (1..=4, 1..=3) => {
                    assert_eq!(e["literal_probe"], json!({"label":label,"band":band}))
                }
                _ => assert!(e.get("literal_probe").is_none()),
            }
            assert!(e["rate_replay"].is_object());
            assert_eq!(e["text"], "una prueba");
        }
    }
}

#[test]
fn malformed_missing_and_unbound_diagnostics_never_replace_prior_evidence() {
    for case in 0..12 {
        let (mut a, id) = canonical();
        let mut answer = literal_answer(32_000);
        let replay = answer.wake_replay.as_mut().unwrap();
        let p = replay.literal_probe.as_mut().unwrap();
        match case {
            0 => {
                p.label = None;
                p.band = Some(0);
            }
            1 => {
                p.label = Some(0);
                p.band = None;
            }
            2 => p.samples = None,
            3 => p.samples = Some(31_999), // Same rounded duration.
            4 => p.recipe.push('x'),
            5 => replay.literal_probe = None,
            6 => replay.rates = None,
            7 => replay.rates.as_mut().unwrap().frame_12 = 0,
            8 => replay.probe_peak = None,
            9 => answer.wake_replay = None,
            10 => answer.model_id.push('x'),
            _ => (), // Pending pause at completion.
        }
        a.finish_review(id, Ok(&answer), case != 11);
        let e = evaluation(&mut a);
        assert!(e.get("literal_probe").is_none());
        assert_eq!(e["rate_replay"].is_object(), case < 6 || case == 11);
        assert_eq!(e["replay"].is_object(), case < 8 || case == 11);
        assert_eq!(e["text"].is_string(), case != 10);
    }
}

#[test]
fn sealed_pair_is_bound_to_its_room_row_and_window_without_promoting_ambient_speech() {
    let mut u = clip(1, 12_000, K::Ambient);
    u.pcm_f32le.fill(0);
    let (mut a, id) = start(u, true);
    let mut answer = literal_answer(32_000);
    answer.no_speech_prob = 0.99;
    a.finish_comparison(id, Ok(&answer));
    let e = evaluation(&mut a);
    assert_eq!(e["literal_probe"], json!({"label":4,"band":3}));
    assert!(e["text"].is_null());
    assert_eq!(e["third_failure"], "quality");
    let c = &a.rows[0].comparison;
    assert!(c.literal(&a.cipher, id + 1, 0).is_none());
    assert!(c.literal(&a.cipher, id, 1).is_none());
    assert!(c.literal(&Cipher::new().unwrap(), id, 0).is_none());
    assert!(a.purge(a.rows[0].until));
    assert!(a.rows.is_empty());
}

#[tokio::test(start_paused = true)]
async fn tracks_only_the_running_private_attempt_and_never_crosses_expiry() {
    let mut a = Archive::new().unwrap();
    let meta = incomplete::meta(1);
    let pcm = incomplete::bytes();
    assert!(a.insert_incomplete(0, 1000, &meta, &pcm, 14_000));
    let (id, _) = a.next("es").unwrap();
    a.finish(id, Err(Failure::Operation));
    let answer = literal_answer(meta.samples);
    let (ticket, req) = a.comparison(20_000).unwrap();
    assert_eq!(ticket, id);
    assert!(req.include_literal_probe);
    assert_eq!(req.pcm_f32le, pcm);
    a.defer_comparison(id, true);
    a.finish_comparison(id, Ok(&answer));
    assert!(evaluation(&mut a).get("literal_probe").is_none());

    let (_, retry) = a.comparison(20_000).unwrap();
    assert_eq!(retry, req);
    tokio::time::advance(LIFETIME).await;
    // Even if the monotonic deadline falls between purge and sealing,
    // no literal measurement can be added to the expired row.
    a.finish_comparison(id, Ok(&answer));
    assert!(a.rows[0].comparison.literal(&a.cipher, id, 0).is_none());
    assert!(a.purge(14_000));
    a.finish_comparison(id, Ok(&answer));
    assert!(a.rows.is_empty());
}
