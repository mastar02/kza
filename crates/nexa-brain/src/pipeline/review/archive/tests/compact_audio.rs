//! RW27. Synthetic archive contracts for both storage representations.
#![allow(clippy::unwrap_used)]

use super::super::signal_trials::{RESERVATION, other_reservation};
use super::signal_trials::{insert, page, paired, result, take};
use super::*;
use nexa_proto::v1::{SetCommandReviewRequest, WakeReplay};
use std::sync::Arc;
use zeroize::Zeroize;

const NOW: u64 = 14_000;
const SINCE: u64 = 1_000;
const FIXED: usize = ROW_OVERHEAD + 3 * MAX_TEXT;

fn archive(compact: bool) -> Archive {
    let mut a = Archive::new().unwrap();
    if compact {
        a.enable_compact_audio();
    }
    a
}

fn compare_input(a: &mut Archive, pcm: &[u8]) {
    let (id, mut request) = a.next("es").unwrap();
    let padded = &request.pcm_f32le;
    assert_eq!(padded.len(), pcm.len() + 32_000);
    assert!(padded[..16_000].iter().all(|&b| b == 0));
    assert!(padded[16_000..16_000 + pcm.len()] == *pcm);
    assert!(padded[16_000 + pcm.len()..].iter().all(|&b| b == 0));
    request.pcm_f32le.zeroize();
    a.finish(id, Err(Failure::Operation));
    let (same, mut comparison) = a.comparison(NOW + 6000).unwrap();
    assert_eq!(same, id);
    assert!(comparison.pcm_f32le == pcm);
    comparison.pcm_f32le.zeroize();
    a.finish_comparison(same, Err(Failure::Operation));
}

#[test]
fn original_length_and_bits_survive_all_published_kinds_and_fallbacks() {
    for (kind, samples) in [
        (K::Command, 1280),
        (K::MultiRateWake, 64_000),
        (K::FollowUp, 112_000),
        (K::RecoveredCommand, 112_001),
        (K::Ambient, 192_000),
    ] {
        let mut u = clip(1, 12_000, kind);
        u.pcm_f32le = (-1.0_f32).to_le_bytes().repeat(samples);
        let n = u.pcm_f32le.len();
        for last in [32767.0_f32 / 32768.0, -0.0, f32::from_bits(0x7fc0_1234)] {
            u.pcm_f32le[n - 4..].copy_from_slice(&last.to_le_bytes());
            let body = if last > 0.0 { n / 2 } else { n };
            for compact in [false, true] {
                let mut a = archive(compact);
                let charge = if compact { body } else { n };
                a.max_bytes = charge + FIXED;
                assert!(a.insert(
                    0,
                    SINCE,
                    &u,
                    NOW,
                    (kind == K::Ambient).then_some(speech(&[]))
                ));
                let row = &a.rows[0];
                assert_eq!(row.duration_ms, n.div_ceil(64) as u32);
                assert_eq!(
                    row.audio.reserved_bytes(),
                    charge + 16 + usize::from(compact) * PCM_TRAILER
                );
                assert_eq!(a.used, a.max_bytes);
                compare_input(&mut a, &u.pcm_f32le);
                a.forget(&u.utterance_id);
                assert!(a.rows.is_empty() && a.used == 0);
            }
        }
    }
}

#[test]
fn diagnostic_eighth_is_exact_and_cap_levels_have_an_independent_seal() {
    for fallback in [false, true] {
        let meta = incomplete::meta(1);
        let mut pcm = Zeroizing::new(incomplete::bytes());
        if fallback {
            pcm[..4].copy_from_slice(&0.1_f32.to_le_bytes());
        }
        let body = if fallback { pcm.len() } else { pcm.len() / 2 };
        let mut a = archive(true);
        let charge = body + FIXED + RESERVATION;
        a.max_bytes = 8 * charge - 1;
        assert!(!a.insert_incomplete(0, SINCE, &meta, &pcm, NOW));
        assert!(a.rows.is_empty() && a.used == 0);
        a.max_bytes += 1;
        assert!(a.insert_capped(0, SINCE, &meta, &pcm, Some(&[0, 25, 142]), NOW));
        assert!(!a.insert_incomplete(0, SINCE, &incomplete::meta(2), &pcm, NOW));
        assert_eq!((a.used, a.evicted.rows), (charge, 0));
        let row = &a.rows[0];
        assert_eq!(row.audio.reserved_bytes(), body + PCM_TRAILER + 16);
        assert!(row.cap_levels.as_ref().unwrap().reserved_bytes() <= CAP_BYTES);
        assert_eq!(
            row.read_cap_levels(&a.cipher).unwrap(),
            json!({"live":0, "ch0_dbfs":-24, "ch1_dbfs":-141})
        );
        compare_input(&mut a, &pcm);
        a.forget(&meta.utterance_id);
        assert!(a.rows.is_empty() && a.used == 0);
    }
}

fn full_pair(compact: bool) -> (Value, CommandReviewStatus) {
    let mut a = archive(compact);
    let mut u = paired(1, K::Command);
    let other = Zeroizing::new((-2048_i16).to_le_bytes().repeat(32_000));
    insert(&mut a, &u);
    let initial = a.used;
    assert_eq!(
        initial,
        FIXED + RESERVATION + if compact { 64_000 } else { 128_000 }
    );
    let extra = other_reservation(other.len());
    a.max_bytes = initial + extra - 1;
    assert!(a.other_request(0, &u, NOW).is_none());
    a.max_bytes += 1;
    // Same energy and sample count. The authenticated live bytes still differ.
    u.pcm_f32le[..4].copy_from_slice(&(-0.0625_f32).to_le_bytes());
    assert!(a.other_request(0, &u, NOW).is_none());
    u.pcm_f32le[..4].copy_from_slice(&0.0625_f32.to_le_bytes());
    let request = a.other_request(0, &u, NOW).unwrap();
    assert!(request.sha256.as_slice() == digest(&SHA256, &u.pcm_f32le).as_ref());
    assert!(a.attach_other(0, request.index, &other, NOW));
    assert_eq!(a.used, initial + extra);
    let reply = TranscribeResponse {
        wake_replay: Some(WakeReplay {
            primary_peak: Some(0.2),
            probe_peak: Some(0.6),
            primary_frame: 1,
            probe_frame: 1,
            recipe: "oww-p12-v1".into(),
            ..Default::default()
        }),
        ..result("Prueba")
    };
    for i in 0..4 {
        let (id, mut ticket, mut input) = take(&mut a);
        if i == 1 {
            assert!(input.pcm_f32le.as_slice() == expand_s16(&other).unwrap().as_slice());
        } else {
            assert!(input.pcm_f32le == u.pcm_f32le);
        }
        assert!(ticket.prepare(&mut input));
        input.pcm_f32le.zeroize();
        if i == 1 {
            ticket = a
                .open_signal_pair(id, ticket, &reply, NOW)
                .unwrap()
                .measure()
                .unwrap();
        }
        a.finish_signal(id, ticket, Ok(&reply));
    }
    assert_eq!(a.used, initial + extra - other.len() - 16);
    let doc = page(&mut a);
    assert!(doc["rows"][0]["signal_trials"]["other_neutral"]["paired_windows"].is_object());
    let mut status = CommandReviewStatus::default();
    a.summarize(&mut status);
    a.forget(&u.utterance_id);
    assert!(a.rows.is_empty() && a.used == 0);
    (doc, status)
}

#[test]
fn compact_pair_keeps_the_same_other_channel_views_and_public_status() {
    assert_eq!(full_pair(true), full_pair(false));
}

#[test]
fn authenticated_wrong_layout_and_wrong_room_never_downgrade_to_raw() {
    for room in [0, 1] {
        let mut a = archive(true);
        let u = paired(1, K::Command);
        assert!(a.insert(0, SINCE, &u, NOW, None));
        let id = a.rows[0].index;
        a.rows[0].audio = if room == 0 {
            a.cipher.seal(id, room, Part::Audio, &u.pcm_f32le).unwrap()
        } else {
            a.audio_format
                .prepare(&u.pcm_f32le)
                .unwrap()
                .seal(&mut a.cipher, id, room)
                .unwrap()
        };
        assert!(a.other_request(0, &u, NOW).is_none());
        assert!(a.next("es").is_none());
        assert!(matches!(a.rows[0].check, Check::Failed(Failure::Storage)));
        assert!(a.comparison(NOW + 6000).is_none());
        assert!(matches!(
            a.rows[0].comparison.check,
            Check::Failed(Failure::Storage)
        ));
        assert!(a.next_signal(NOW, a.rows[0].deadline).is_none());
        assert_eq!(
            page(&mut a)["rows"][0]["signal_trials"]["neutral"]["failure"],
            "storage"
        );
    }
}

#[test]
#[should_panic(expected = "choose the format before the first row")]
fn empty_after_erasure_does_not_allow_a_mid_window_switch() {
    let mut a = archive(false);
    let u = clip(1, 12_000, K::Command);
    assert!(a.insert(0, SINCE, &u, NOW, None));
    a.forget(&u.utterance_id);
    a.enable_compact_audio();
}

#[tokio::test(start_paused = true)]
async fn either_clock_retires_the_original_and_revokes_an_outstanding_trial() {
    for wall in [true, false] {
        let mut a = archive(true);
        insert(&mut a, &paired(1, K::Command));
        let prior = page(&mut a);
        let (id, ticket, mut input) = take(&mut a);
        input.pcm_f32le.zeroize();
        let row = &a.rows[0];
        let until = row.until;
        let deadline = row.deadline;
        assert_eq!(until, 11_000 + LIFETIME.as_millis() as u64);
        assert_eq!(
            deadline - Instant::now(),
            Duration::from_millis(until - NOW)
        );
        assert!(!a.purge(until - 1));
        if wall {
            assert!(a.purge(until));
        } else {
            tokio::time::advance(deadline - Instant::now()).await;
            assert!(a.purge(NOW));
        }
        assert!(!a.signal_current(id, ticket, NOW));
        a.finish_signal(id, ticket, Ok(&result("Tardía")));
        assert!(!a.visible(&prior));
        assert!(a.rows.is_empty() && a.used == 0);
        assert_eq!((a.expired.rows, a.evicted.rows), (1, 0));
    }
}

#[test]
fn failed_seal_or_oversize_fallback_cannot_evict_a_retained_row() {
    let mut a = archive(true);
    let mut u = clip(1, 12_000, K::Command);
    u.pcm_f32le = 0.25_f32.to_le_bytes().repeat(1280);
    assert!(a.insert(0, SINCE, &u, NOW, None));
    a.cap_at_current_usage();
    let retained = a.used;
    u.utterance_id = "second".into();
    u.pcm_f32le[..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
    assert!(!a.insert(0, SINCE, &u, NOW, None));
    u.pcm_f32le[..4].copy_from_slice(&0.25_f32.to_le_bytes());
    a.cipher.limit_remaining_seals(0);
    assert!(!a.insert(0, SINCE, &u, NOW, None));
    assert_eq!(
        (a.rows.len(), a.rows[0].index, a.used, a.evicted.rows),
        (1, 1, retained, 0)
    );
    compare_input(&mut a, &u.pcm_f32le);
}

#[tokio::test]
async fn pause_drops_the_whole_window_and_resuming_starts_in_raw_mode() {
    use crate::pipeline::review::Review;
    #[derive(Debug)]
    struct Clock;
    impl nexa_household::Clock for Clock {
        fn now(&self) -> i64 {
            10_000
        }
        fn monotonic(&self) -> Duration {
            Duration::from_secs(10)
        }
    }
    let config = |enabled, revision: String| SetCommandReviewRequest {
        enabled: Some(enabled),
        consent_confirmed: enabled,
        conversation_consent_confirmed: enabled,
        expected_revision: revision,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let review = Review::open(dir.path().join("policy"), vec!["fixture".into()], 10_000).await;
    let prior = review.status(10_000).await;
    let active = review
        .configure(config(true, prior.revision), Arc::new(Clock))
        .await
        .unwrap();
    assert!(active.private_mode && active.enabled);
    let lease = review.evaluation_window().unwrap();
    review
        .lock()
        .window
        .as_mut()
        .unwrap()
        .archive
        .as_mut()
        .unwrap()
        .enable_compact_audio();
    let mut u = paired(1, K::Command);
    u.audio_start_bound_unix_ms = 10_000;
    review.attempt(&u, NOW);
    assert_eq!(review.status(NOW).await.saved_requests, 0);
    u.audio_start_bound_unix_ms += 1;
    review.attempt(&u, NOW);
    assert_eq!(review.status(NOW).await.saved_requests, 1);
    {
        let guard = review.lock();
        let a = guard.window.as_ref().unwrap().archive.as_ref().unwrap();
        assert_eq!(
            a.rows[0].audio.reserved_bytes(),
            u.pcm_f32le.len() / 2 + PCM_TRAILER + 16
        );
    }
    let paused = review
        .configure(config(false, String::new()), Arc::new(Clock))
        .await
        .unwrap();
    assert!(lease.is_cancelled() && review.lock().window.is_none());
    assert!(!paused.enabled && paused.saved_requests == 0);
    let resumed = review
        .configure(config(true, paused.revision), Arc::new(Clock))
        .await
        .unwrap();
    assert_ne!(active.revision, resumed.revision);
    let guard = review.lock();
    let a = guard.window.as_ref().unwrap().archive.as_ref().unwrap();
    assert!(matches!(a.audio_format, audio::Format::Raw));
    assert!(a.rows.is_empty() && a.used == 0);
}
