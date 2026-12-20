//! Synthetic audio only, through the authenticated review protocol.
mod cap_levels;
use super::*;
use nexa_proto::{
    pair::incomplete::{enabled, seal},
    v1::{ReviewGrant, ReviewIncomplete},
};
use serde_json::{Value, json};

const ID: &str = "5f80a145-b96e-426c-8b5c-b487a172458b";
const LAST: u64 = 17_001;

fn renewed(r: &Arc<Review>) -> (Session, ReviewGrant) {
    let clear = AmbientControlStatus::default();
    let mut s = r.pair_session(0, 10_001, clear).unwrap();
    let mut grant = s.renew(&clear, 10_001).unwrap();
    for i in 1..=7 {
        grant = s.renew(&clear, 10_001 + i * 1000).unwrap();
        assert!(enabled(&grant));
    }
    (s, grant)
}

fn sample(grant: &ReviewGrant) -> ReviewIncomplete {
    sample_at(grant, 10_100)
}

fn sample_at(grant: &ReviewGrant, start: u64) -> ReviewIncomplete {
    seal(
        grant,
        ReviewIncomplete {
            room_id: "living".into(),
            utterance_id: ID.into(),
            audio_start_bound_unix_ms: start,
            captured_at_unix_ms: start + 1900,
            vad_voice_ms: 240,
            ..Default::default()
        },
        &vec![0.0625; 6280 * 16],
    )
    .unwrap()
}

async fn page(r: &Review) -> String {
    json!({"view":"private_review","room_id":"living","before":0,
        "revision":r.status(LAST+1).await.revision})
    .to_string()
}

#[tokio::test]
async fn only_the_revocable_archive_gets_one_read_only_row() {
    let (_dir, r) = opened(true).await;
    let (mut s, g) = renewed(&r);
    let clear = AmbientControlStatus::default();
    let msg = sample(&g);
    assert!(s.accept_incomplete(msg.clone(), &clear, || LAST + 1));
    assert!(!s.accept_incomplete(msg, &clear, || LAST + 2));
    let next = s.renew(&clear, LAST + 1000).unwrap();
    assert!(!s.accept_incomplete(sample(&next), &clear, || LAST + 1001));
    let q = page(&r).await;
    let body = r.transcript_page(&q, LAST + 1002).unwrap();
    assert!(!body.contains(ID));
    let doc: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(doc["rows"].as_array().unwrap().len(), 1);
    let row = &doc["rows"][0];
    assert_eq!(row["kind"], "incomplete");
    assert_eq!(row["evaluation"]["origin"], "incomplete");
    assert_eq!(row["duration_ms"], 6280);
    assert_eq!(row["evaluation"]["vad_voice_ms"], 240);
    assert_eq!(row["admitted"], false);
    assert_eq!(row["evaluation"]["possible_miss"], false);
    assert!(row["text"].is_null() && row["evaluation"]["first"].is_null());
    assert!(row["voice"].is_null() && row["session"].is_null());
    assert!(row.get("channels").is_none() && row["evaluation"].get("primary_status").is_none());
    assert!(row["signal_trials"].get("other_neutral").is_none());
    let status = r.status(LAST + 1002).await;
    assert_eq!(
        (
            status.saved_requests,
            status.saved_segments,
            status.retained
        ),
        (1, 0, 0)
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), s.next())
            .await
            .is_err()
    );
    r.forget(ID);
    assert_eq!(r.status(LAST + 1004).await.saved_requests, 0);
    assert!(s.cancelled.is_cancelled());
}

#[tokio::test]
async fn last_two_renewals_are_separate_and_a_bad_tag_spends_only_one_slot() {
    let (_dir, r) = opened(true).await;
    let clear = AmbientControlStatus::default();
    let (mut s, g) = renewed(&r);
    let next = s.renew(&clear, LAST + 990).unwrap();
    let mut wrong = sample(&next);
    wrong.vad_voice_ms += 40;
    assert!(!s.accept_incomplete(wrong, &clear, || LAST + 991));
    assert!(!s.accept_incomplete(sample(&next), &clear, || LAST + 992));
    assert!(s.accept_incomplete(sample(&g), &clear, || LAST + 1999));
    let (_dir, r) = opened(true).await;
    let (mut s, g) = renewed(&r);
    s.renew(&clear, LAST + 800).unwrap();
    s.renew(&clear, LAST + 1600).unwrap();
    assert!(!s.accept_incomplete(sample(&g), &clear, || LAST + 1601));
}

#[tokio::test(start_paused = true)]
async fn expiry_checks_both_clocks_after_authentication_and_requires_reconnect_after_gap() {
    use std::cell::Cell;
    let clear = AmbientControlStatus::default();
    for mode in 0..5 {
        let (_dir, r) = opened(true).await;
        let (mut s, g) = renewed(&r);
        let msg = sample(&g);
        match mode {
            0 => {
                tokio::time::advance(Duration::from_secs(2)).await;
                assert!(!s.accept_incomplete(msg, &clear, || LAST + 1));
                assert!(!enabled(&s.renew(&clear, LAST + 1).unwrap()));
            }
            1 => {
                assert!(!s.accept_incomplete(msg, &clear, || LAST + 2000));
                assert!(!enabled(&s.renew(&clear, LAST + 2000).unwrap()));
            }
            2 | 3 => {
                let clock = Cell::new(LAST + 1);
                let after = if mode == 2 { LAST + 2000 } else { LAST };
                assert!(!s.accept_incomplete(msg, &clear, || clock.replace(after)));
            }
            _ => {
                assert!(!s.accept_incomplete(msg, &clear, || LAST - 1));
                assert!(!enabled(&s.renew(&clear, LAST).unwrap()));
            }
        }
        assert_eq!(r.status(LAST + 2000).await.saved_requests, 0);
    }
}

#[tokio::test]
async fn a_late_renewal_disables_only_rejected_endpoints_until_reconnect() {
    let clear = AmbientControlStatus::default();
    let (_dir, r) = opened(true).await;
    let mut s = r.pair_session(0, 10_001, clear).unwrap();
    assert!(enabled(&s.renew(&clear, 10_001).unwrap()));
    let grant = s.renew(&clear, 12_001).unwrap();
    assert!(!enabled(&grant));
    let fetch = offered(&r, &mut s).await;
    assert_eq!(grant.session, fetch.session);
    let sealed = pair::seal(&fetch, payload()).unwrap();
    assert!(s.accept(sealed, &clear, 12_101));
    assert!(!enabled(&s.renew(&clear, 13_001).unwrap()));
    drop(s);
    let mut next = r.pair_session(0, 14_001, clear).unwrap();
    let fresh = next.renew(&clear, 14_001).unwrap();
    assert_ne!(fresh.session, grant.session);
    assert!(enabled(&fresh));
}

#[tokio::test]
async fn shadow_revision_pause_and_session_replacement_do_not_revive_an_observation() {
    let clear = AmbientControlStatus::default();
    let (_dir, r) = opened(true).await;
    let (mut s, g) = renewed(&r);
    for changed in [
        AmbientControlStatus {
            paused: true,
            ..clear
        },
        AmbientControlStatus {
            revision: 2,
            updated_at_unix_ms: LAST,
            ..clear
        },
    ] {
        assert!(!s.accept_incomplete(sample(&g), &changed, || LAST + 1));
    }
    let change = r.register_change().unwrap();
    assert!(!s.accept_incomplete(sample(&g), &clear, || LAST + 2));
    drop(change);
    let (mut new, _) = renewed(&r);
    assert!(!new.accept_incomplete(sample(&g), &clear, || LAST + 4));
    assert_eq!(r.status(LAST + 5).await.saved_requests, 0);
}

#[tokio::test]
async fn guest_pause_deletes_prior_ciphertext_and_rejects_the_old_page_and_keys() {
    let clear = AmbientControlStatus::default();
    let (_dir, r) = opened(true).await;
    let (mut s, g) = renewed(&r);
    let q = page(&r).await;
    assert!(s.accept_incomplete(sample(&g), &clear, || LAST + 1));
    let next = s.renew(&clear, LAST + 1000).unwrap();
    let status = r.status(LAST + 1001).await;
    let paused = r
        .configure(request_state(false, &status.revision), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(!paused.enabled && s.cancelled.is_cancelled());
    assert!(r.transcript_page(&q, LAST + 1002).is_err());
    assert!(!s.accept_incomplete(sample(&next), &clear, || LAST + 1002));
    let fresh = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    assert_eq!(fresh.saved_requests, 0);
    assert!(r.transcript_page(&q, LAST + 1003).is_err());
}

#[tokio::test(start_paused = true)]
async fn rw4_expiry_interrupts_even_if_an_incomplete_row_replaces_the_old_one() {
    use futures_util::FutureExt;
    use nexa_proto::v1::CommandReviewStatus;
    use std::cell::Cell;

    let clear = AmbientControlStatus::default();
    let u = turn();
    let ttl = (u64::from(crate::pipeline::review::vault::MAX_HOURS) * 3600 - 60) * 1000;
    let until = u.audio_start_bound_unix_ms + ttl;
    // Unexpired by 1 ms, elapsed monotonic lifetime, wall clock jump.
    for (elapsed, issued, expired) in [
        (0, until - 2, false),
        (until - 12_100, 25_000, true),
        (0, until - 1, true),
    ] {
        for full in [false, true] {
            let (_dir, r) = opened(true).await;
            r.attempt(&u, 12_100);
            assert_eq!(r.status(12_100).await.saved_requests, 1);
            if full {
                let mut state = r.lock();
                let window = state.window.as_mut().unwrap();
                window.archive.as_mut().unwrap().cap_at_current_usage();
            }
            // Consume the notification of the old command before listening.
            assert!(r.change.notified().now_or_never().is_some());
            tokio::time::advance(Duration::from_millis(elapsed)).await;
            let mut s = r.pair_session(0, issued - 7000, clear).unwrap();
            let grant = s.renew(&clear, issued).unwrap();
            let msg = sample_at(&grant, issued - 6901);
            let clock = Cell::new(issued);
            let interrupted = r.change.notified();
            tokio::pin!(interrupted);
            assert!(interrupted.as_mut().now_or_never().is_none());
            let added = s.accept_incomplete(msg, &clear, || clock.replace(issued + 1));
            assert_eq!(added, !full);
            assert_eq!(interrupted.now_or_never().is_some(), expired);
            assert_eq!(
                r.incomplete_ready.notified().now_or_never().is_some(),
                added && !expired
            );

            // status() purges on its own, so inspect the insertion's result directly.
            let mut out = CommandReviewStatus::default();
            r.lock().window.as_ref().unwrap().summarize(&mut out);
            assert_eq!(out.saved_requests, u32::from(!expired) + u32::from(added));
            assert_eq!(out.archive_evicted, 0);
            assert_eq!(out.archive_skipped, u32::from(full));
        }
    }
}
