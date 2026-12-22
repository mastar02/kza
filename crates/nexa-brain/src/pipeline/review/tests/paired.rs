//! Synthetic fixture only. No speech, capture service, recognition or action.
mod incomplete;
mod paired_windows;
mod quality;
use super::{Review, TestClock, all_present, command, request_state};
use crate::pipeline::review::pair::Session;
use nexa_proto::{
    pair,
    v1::{AmbientControlStatus, AudioUtterance, ChannelComparison, ReviewFetch, UtteranceKind},
};
use std::{sync::Arc, time::Duration};
use zeroize::Zeroizing;

async fn opened(private: bool) -> (tempfile::TempDir, Arc<Review>) {
    open_rooms(private, vec!["living".into(), "other".into()]).await
}

async fn open_rooms(private: bool, rooms: Vec<String>) -> (tempfile::TempDir, Arc<Review>) {
    let dir = tempfile::tempdir().unwrap();
    let r = Review::open(dir.path().join("consent"), rooms, 10_000).await;
    assert!(!r.pair_available());
    let revision = r.status(10_000).await.revision;
    let config = if private {
        all_present(&revision)
    } else {
        request_state(true, &revision)
    };
    r.configure(config, Arc::new(TestClock)).await.unwrap();
    (dir, r)
}

fn turn() -> AudioUtterance {
    let mut u = command();
    u.utterance_id = "388a983c-ccfd-4844-a823-021ef5ee4403".into();
    u.pcm_f32le = 0.0625f32.to_le_bytes().repeat(1280);
    let energy = vec![2048 * 2048 * 1280u64, 1024 * 1024 * 1280u64];
    u.channels = Some(ChannelComparison {
        live_channel: Some(0),
        voice_frames: 1,
        background_frames: 0,
        energy: energy.clone(),
        voice_energy: energy,
        background_energy: vec![0; 2],
        clipped_samples: vec![0; 2],
        zero_frames: vec![0; 2],
    });
    u
}

fn payload() -> Zeroizing<Vec<u8>> {
    Zeroizing::new((-1024i16).to_le_bytes().repeat(1280))
}

async fn offered(review: &Arc<Review>, session: &mut Session) -> ReviewFetch {
    let u = turn();
    review.attempt(&u, 12_100);
    let fetch = tokio::time::timeout(Duration::from_millis(100), session.next())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fetch.capture_epoch, Some(0));
    assert_eq!(fetch.live_channel, 0);
    assert_eq!(fetch.samples, 1280);
    assert_eq!(fetch.utterance_id, u.utterance_id);
    let expected = ring::digest::digest(&ring::digest::SHA256, &u.pcm_f32le);
    assert_eq!(fetch.active_sha256, expected.as_ref());
    fetch
}

#[tokio::test]
async fn only_an_active_private_session_receives_the_living_room_scope() {
    let (_dir, legacy) = opened(false).await;
    let clear = AmbientControlStatus::default();
    assert!(legacy.pair_session(0, 10_001, clear).is_none());
    let (_dir, r) = opened(true).await;
    for bad in [
        AmbientControlStatus {
            paused: true,
            ..clear
        },
        AmbientControlStatus {
            revision: 1,
            ..clear
        },
        AmbientControlStatus {
            updated_at_unix_ms: 10_004,
            ..clear
        },
    ] {
        assert!(r.pair_session(0, 10_001, bad).is_none())
    }
    assert!(r.pair_session(0, 9_999, clear).is_none());
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let grant = session.renew(&clear, 10_002).unwrap();
    assert_eq!(grant.room_ids, ["living"]);
    assert!(r.pair_session(0, 10_003, clear).is_none());
    assert!(session.renew(&clear, 10_001).is_none());
    let fetch = offered(&r, &mut session).await;
    assert_eq!(grant.session, fetch.session);
    let sealed = pair::seal(&fetch, payload()).unwrap();
    assert!(session.accept(sealed.clone(), &clear, 12_101));
    assert!(!session.accept(sealed, &clear, 12_102));
    assert_eq!(r.status(12_104).await.saved_requests, 1);
    drop(session);
    assert!(r.pair_available());
}

#[tokio::test]
async fn failed_attachment_interrupts_only_current_waiters_when_audio_expired() {
    use futures_util::FutureExt;

    let (_dir, r) = opened(true).await;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    session.renew(&clear, 10_002).unwrap();
    let request = offered(&r, &mut session).await;
    let reply = pair::seal(&request, payload()).unwrap();
    assert!(r.change.notified().now_or_never().is_some());
    // The reviewed row expires after the worker took the lock but even
    // before it first polled its notification. No future job should pay.
    let interrupted = r.change.notified();
    assert!(!session.accept(reply, &clear, 100_000_000));
    assert!(interrupted.now_or_never().is_some());
    assert!(r.change.notified().now_or_never().is_none());
    assert_eq!(
        r.lock()
            .window
            .as_ref()
            .unwrap()
            .archive
            .as_ref()
            .unwrap()
            .retained_rows(),
        0
    );
}

#[tokio::test]
async fn never_offer_stale_or_unscoped_samples_or_non_winning_attempts() {
    for n in 0..9 {
        let (_dir, r) = opened(true).await;
        let mut session = r
            .pair_session(0, 10_001, AmbientControlStatus::default())
            .unwrap();
        let mut u = turn();
        match n {
            0 => u.capture_epoch = 1,
            1 => u.room_id = "other".into(),
            2 => u.audio_start_bound_unix_ms = 10_001,
            3 => u.leading_speech_cut = true,
            4 => {
                u.ambiguous_source = true;
                u.kind = UtteranceKind::RecoveredCommand.into();
            }
            5 => u.kind = UtteranceKind::MultiRateWake.into(),
            6 => u.follow_up_of = "earlier".into(),
            7 => u.channels = None,
            _ => u.kind = UtteranceKind::FollowUp.into(),
        }
        r.attempt(&u, 12_100);
        assert!(
            tokio::time::timeout(Duration::from_millis(4), session.next())
                .await
                .is_err(),
            "{n}"
        );
    }
}

#[tokio::test]
async fn distinct_inflight_turns_in_one_room_keep_independent_exchange_keys() {
    let (_dir, r) = opened(true).await;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let first = offered(&r, &mut session).await;
    let mut u = turn();
    u.utterance_id = "f6ac0499-e3fb-44c8-9f79-30578185ff30".into();
    u.captured_at_unix_ms += 80;
    u.audio_start_bound_unix_ms += 80;
    r.attempt(&u, 12_100);
    let second = tokio::time::timeout(Duration::from_millis(100), session.next())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(second.utterance_id, u.utterance_id);
    assert_ne!(first.ticket, second.ticket);
    assert_ne!(first.exchange_key, second.exchange_key);
    let left = pair::seal(&first, payload()).unwrap();
    let right = pair::seal(&second, payload()).unwrap();
    assert!(session.accept(right.clone(), &clear, 12_101));
    assert!(session.accept(left.clone(), &clear, 12_102));
    assert!(!session.accept(left, &clear, 12_103));
    assert!(!session.accept(right, &clear, 12_104));
}

#[tokio::test]
async fn a_burst_cannot_take_a_different_rooms_comparison_capacity() {
    let (_dir, r) = open_rooms(true, vec!["living".into(), "cocina".into()]).await;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let attempt = |n, room: &str| {
        let mut u = turn();
        u.utterance_id = format!("f6ac0499-e3fb-44c8-9f79-30578185ff{n:02x}");
        u.room_id = room.into();
        r.attempt(&u, 12_100);
    };
    // Hit the limit before the gRPC task even starts polling the queue.
    for i in 0..5 {
        attempt(i, "living");
    }
    attempt(5, "cocina");
    for expected in ["living", "living", "cocina"] {
        let request = tokio::time::timeout(Duration::from_millis(100), session.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(request.room_id, expected);
        assert!(session.accept(pair::seal(&request, payload()).unwrap(), &clear, 12_101));
    }
    // Acceptance must release the room permit immediately.
    attempt(6, "living");
    let next = tokio::time::timeout(Duration::from_millis(100), session.next())
        .await
        .unwrap()
        .unwrap();
    assert!(next.utterance_id.ends_with("06"));
}

#[tokio::test]
async fn registration_of_a_pause_and_erasure_revoke_the_link_before_returning() {
    let clear = AmbientControlStatus::default();
    for erase in [false, true] {
        let (_dir, r) = opened(true).await;
        let mut session = r.pair_session(0, 10_001, clear).unwrap();
        let fetch = offered(&r, &mut session).await;
        let response = pair::seal(&fetch, payload()).unwrap();
        if erase {
            r.forget(&fetch.utterance_id);
        } else {
            let pending = r.register_change().unwrap();
            assert!(!r.pair_available());
            assert!(session.cancelled.is_cancelled());
            drop(pending);
        }
        assert!(session.cancelled.is_cancelled());
        assert!(session.renew(&clear, 12_102).is_none());
        let mut next = r.pair_session(0, 12_105, clear).unwrap();
        assert!(!session.accept(response.clone(), &clear, 12_105));
        assert!(!next.accept(response, &clear, 12_105));
        drop(session);
        assert!(!next.cancelled.is_cancelled());
        assert_ne!(next.renew(&clear, 12_106).unwrap().session, fetch.session);
    }
}

#[tokio::test]
async fn a_new_ambient_revision_a_pause_or_handoff_blocks_inflight_replies() {
    let clear = AmbientControlStatus::default();
    for case in 0..3 {
        let (_dir, r) = opened(true).await;
        let mut session = r.pair_session(0, 10_001, clear).unwrap();
        let fetch = offered(&r, &mut session).await;
        let response = pair::seal(&fetch, payload()).unwrap();
        let mut state = clear;
        match case {
            0 => state.paused = true,
            1 => {
                state.revision = 1;
                state.updated_at_unix_ms = 12_101;
            }
            _ => {
                r.handoff_after_drain().await.unwrap();
                assert!(session.cancelled.is_cancelled());
            }
        }
        assert!(session.renew(&state, 12_102).is_none());
        assert!(!session.accept(response, &state, 12_102));
    }
}

#[tokio::test(start_paused = true)]
async fn periodic_renewal_alone_releases_all_silent_peers_permits() {
    const { assert!(pair::IN_FLIGHT_PER_ROOM <= 256) };
    let (_dir, r) = opened(true).await;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let mut u = turn();
    for i in 0..pair::IN_FLIGHT_PER_ROOM {
        u.utterance_id = format!("f6ac0499-e3fb-44c8-9f79-30578185ff{i:02x}");
        r.attempt(&u, 12_100);
        let fetch = tokio::time::timeout(Duration::from_millis(100), session.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fetch.utterance_id, u.utterance_id);
    }
    // This is the *pending* limit, not the queue limit. All requests
    // were consumed above but the peer has not replied to any of them.
    let blocked = turn();
    r.attempt(&blocked, 12_100);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), session.next())
            .await
            .is_err()
    );
    // No new recordings or replies during expiry. The independent
    // control tick must reclaim capacity even for one active room.
    tokio::time::advance(Duration::from_millis(2_001)).await;
    assert!(session.renew(&clear, 14_100).is_some());
    let mut late = turn();
    late.utterance_id = "a7773bb2-7fba-43d8-80fe-66a71b40fe5f".into();
    late.captured_at_unix_ms = 14_090;
    late.audio_start_bound_unix_ms = 13_000;
    r.attempt(&late, 14_100);
    let fetched = tokio::time::timeout(Duration::from_millis(100), session.next())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fetched.utterance_id, late.utterance_id);
    let sealed = pair::seal(&fetched, payload()).unwrap();
    assert!(session.accept(sealed, &clear, 14_100));
}

fn timed_attempt(r: &Review, ms: u64) {
    let mut u = turn();
    let suffix = u16::try_from(ms).unwrap();
    u.utterance_id = format!("f6ac0499-e3fb-44c8-9f79-30578185{suffix:04x}");
    u.captured_at_unix_ms += ms;
    u.audio_start_bound_unix_ms += ms;
    r.attempt(&u, 12_100 + ms);
}

#[tokio::test(start_paused = true)]
async fn cancelling_a_notified_wait_preserves_offers_in_order() {
    use futures_util::FutureExt;
    use std::{
        sync::atomic::{AtomicBool, Ordering},
        task::{Context, Wake, Waker},
    };
    use tokio::time::Instant;

    struct Woken(AtomicBool);
    impl Wake for Woken {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    let mut turns = [turn(), turn()];
    turns[1].utterance_id = "f6ac0499-e3fb-44c8-9f79-30578185ff30".into();
    // Resume with or without another notification in the meantime.
    for offers in [&turns[..1], &turns[..]] {
        let (_dir, r) = opened(true).await;
        let clear = AmbientControlStatus::default();
        let mut session = r.pair_session(0, 10_001, clear).unwrap();
        let start = Instant::now();
        {
            let woke = Arc::new(Woken(AtomicBool::new(false)));
            let waker = Waker::from(Arc::clone(&woke));
            let mut wait = std::pin::pin!(session.next());
            assert!(
                wait.as_mut()
                    .poll(&mut Context::from_waker(&waker))
                    .is_pending()
            );
            assert!(!woke.0.load(Ordering::Relaxed));
            r.attempt(&offers[0], 12_100);
            assert!(woke.0.load(Ordering::Relaxed));
            // Renewal wins select! after notification, before the next poll.
        }
        session.renew(&clear, 12_100).unwrap();
        for other in &offers[1..] {
            r.attempt(other, 12_100);
        }
        for expected in offers {
            let fetch = session.next().now_or_never().unwrap().unwrap();
            assert_eq!(fetch.utterance_id, expected.utterance_id);
        }
        assert!(session.next().now_or_never().is_none());
        assert_eq!(Instant::now(), start);
    }
}

#[tokio::test(start_paused = true)]
async fn silent_tickets_release_one_room_permit_at_each_deadline_while_waiting() {
    use tokio::time::{Instant, sleep_until, timeout_at};

    const { assert!(pair::IN_FLIGHT_PER_ROOM == 2) };
    let (_dir, r) = opened(true).await;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let start = Instant::now();
    let at = move |ms| start + Duration::from_millis(ms);
    // Independent sender: a dropped offer cannot wake the waiting receiver.
    let sender = tokio::spawn(async move {
        for ms in [500, 1_500, 2_450, 2_550, 3_450, 3_550] {
            sleep_until(at(ms)).await;
            timed_attempt(&r, ms);
        }
    });
    let mut requests = Vec::new();
    // The transport renews the grant every second, cancelling next().
    // The two silent tickets expire *between* renewals, at 2.5 s and 3.5 s.
    for (tick, ms) in [(0, 500), (1_000, 1_500), (2_000, 2_550), (3_000, 3_550)] {
        if tick > 0 {
            assert!(timeout_at(at(tick), session.next()).await.is_err());
        }
        session.renew(&clear, 12_100 + tick).unwrap();
        let result = timeout_at(at(ms + 100), session.next()).await;
        assert!(result.is_ok(), "room still full at {ms} ms");
        let request = result.unwrap().unwrap();
        assert_eq!(request.captured_at_unix_ms, 12_000 + ms);
        requests.push(request);
    }
    sender.await.unwrap();
    // Only the two replacements are current, even in reverse reply order.
    for (i, request) in requests.iter().enumerate().rev() {
        let sealed = pair::seal(request, payload()).unwrap();
        assert_eq!(session.accept(sealed, &clear, 15_700), i >= 2);
    }
}

async fn two_silent_tickets(r: &Review, session: &mut Session) -> [ReviewFetch; 2] {
    use futures_util::FutureExt;

    timed_attempt(r, 0);
    let first = session.next().now_or_never().unwrap().unwrap();
    tokio::time::advance(Duration::from_millis(80)).await;
    timed_attempt(r, 80);
    let second = session.next().now_or_never().unwrap().unwrap();
    [first, second]
}

#[tokio::test(start_paused = true)]
async fn silent_tickets_allow_replacement_between_expiry_and_the_next_poll() {
    use futures_util::FutureExt;
    use tokio::time::advance;

    let (_dir, r) = opened(true).await;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    session.renew(&clear, 11_600).unwrap();
    let [expired, live] = two_silent_tickets(&r, &mut session).await;
    // Keep the grant current. The next renewal is due at 2,500 ms.
    advance(Duration::from_millis(420)).await;
    session.renew(&clear, 12_600).unwrap();
    advance(Duration::from_millis(1_000)).await;
    session.renew(&clear, 13_600).unwrap();
    // The transport selects another branch just before the first expiry.
    advance(Duration::from_millis(499)).await;
    assert!(session.next().now_or_never().is_none());
    advance(Duration::from_millis(2)).await;
    // Neither next() nor renew() runs between expiry and the two new
    // arrivals. Only the first of them can claim the one freed permit.
    timed_attempt(&r, 2_001);
    advance(Duration::from_millis(1)).await;
    timed_attempt(&r, 2_002);
    assert_eq!(r.status(14_102).await.saved_requests, 4);
    let replacement = session.next().now_or_never().unwrap().unwrap();
    assert_eq!(replacement.captured_at_unix_ms, 14_001);
    for ticket in [&live, &replacement] {
        assert!(session.accept(pair::seal(ticket, payload()).unwrap(), &clear, 14_102));
    }
    assert!(!session.accept(pair::seal(&expired, payload()).unwrap(), &clear, 14_102));
    // Even after both live permits return, never replay the discarded offer.
    assert!(session.next().now_or_never().is_none());
    advance(Duration::from_millis(1)).await;
    timed_attempt(&r, 2_003);
    let fresh = session.next().now_or_never().unwrap().unwrap();
    assert_eq!(fresh.captured_at_unix_ms, 14_003);
}

#[tokio::test(start_paused = true)]
async fn silent_tickets_all_four_rooms_replace_only_expired_offers_at_equality() {
    use futures_util::FutureExt;
    use tokio::time::advance;

    const ROOMS: [&str; 4] = ["living", "hall", "escritorio", "cocina"];
    // Both queued, one in flight per room, or all eight already in flight.
    for issued in 0..=2 {
        let (_dir, r) = open_rooms(true, ROOMS.map(String::from).into()).await;
        let clear = AmbientControlStatus::default();
        let mut session = r.pair_session(0, 10_001, clear).unwrap();
        let burst = |batch: u8, ms: u64| {
            for (i, room) in ROOMS.into_iter().enumerate() {
                let mut u = turn();
                u.room_id = room.into();
                u.utterance_id = format!("f6ac0499-e3fb-44c8-9f79-30578185{batch:02x}{i:02x}");
                u.captured_at_unix_ms += ms;
                u.audio_start_bound_unix_ms += ms;
                r.attempt(&u, 12_100 + ms);
            }
        };
        burst(0, 0);
        burst(1, 0);
        for _ in 0..issued * ROOMS.len() {
            let old = session.next().now_or_never().unwrap().unwrap();
            assert_eq!(old.captured_at_unix_ms, 12_000);
        }
        advance(Duration::from_millis(1_999)).await;
        burst(2, 1_999);
        advance(Duration::from_millis(1)).await;
        for batch in 3..=5 {
            burst(batch, 2_000);
        }
        assert_eq!(r.status(14_100).await.saved_requests, 24);
        let mut replies = Vec::new();
        for batch in 3..=4 {
            for (i, room) in ROOMS.into_iter().enumerate() {
                let next = session.next().now_or_never();
                assert!(
                    next.is_some(),
                    "missing batch {batch} room {i} issued {issued}"
                );
                let request = next.unwrap().unwrap();
                assert_eq!(request.room_id, room);
                assert!(
                    request
                        .utterance_id
                        .ends_with(&format!("{batch:02x}{i:02x}"))
                );
                replies.push(pair::seal(&request, payload()).unwrap());
            }
        }
        for reply in replies.into_iter().rev() {
            assert!(session.accept(reply, &clear, 14_100));
        }
        // Neither the early third offer nor the ninth fresh one can surface.
        assert!(session.next().now_or_never().is_none());
        burst(6, 2_000);
        for (i, room) in ROOMS.into_iter().enumerate() {
            let next = session.next().now_or_never().unwrap().unwrap();
            assert_eq!(next.room_id, room);
            assert!(next.utterance_id.ends_with(&format!("06{i:02x}")));
        }
        assert!(session.next().now_or_never().is_none());
    }
}

#[tokio::test(start_paused = true)]
async fn silent_tickets_late_reply_cannot_release_a_replacement_before_polling() {
    use futures_util::FutureExt;
    use tokio::time::advance;

    let (_dir, r) = opened(true).await;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let [expired, live] = two_silent_tickets(&r, &mut session).await;
    advance(Duration::from_millis(1_920)).await;
    timed_attempt(&r, 2_000);
    // Probe the session directly: the transport closes on a rejected reply.
    assert!(!session.accept(pair::seal(&expired, payload()).unwrap(), &clear, 14_100));
    advance(Duration::from_millis(1)).await;
    timed_attempt(&r, 2_001);
    let replacement = session.next().now_or_never().unwrap().unwrap();
    assert_eq!(replacement.captured_at_unix_ms, 14_000);
    assert!(session.next().now_or_never().is_none());
    assert!(session.accept(pair::seal(&live, payload()).unwrap(), &clear, 14_101));
    advance(Duration::from_millis(1)).await;
    timed_attempt(&r, 2_002);
    let _pause = r.register_change().unwrap();
    assert!(matches!(session.next().now_or_never(), Some(None)));
    assert!(!session.accept(pair::seal(&replacement, payload()).unwrap(), &clear, 14_102));
}

#[tokio::test(start_paused = true)]
async fn silent_tickets_queued_replacements_spend_their_own_transit_budget() {
    use futures_util::FutureExt;
    use tokio::time::advance;

    for remaining in [79, 80] {
        let (_dir, r) = opened(true).await;
        let clear = AmbientControlStatus::default();
        let mut session = r.pair_session(0, 10_001, clear).unwrap();
        let _old = two_silent_tickets(&r, &mut session).await;
        advance(Duration::from_millis(1_920)).await;
        timed_attempt(&r, 2_000);
        advance(Duration::from_millis(80)).await;
        timed_attempt(&r, 2_080);
        // The first replacement expires in the queue at exactly 4 s.
        // The second can still be issued but has only 80 ms left.
        advance(Duration::from_millis(1_920)).await;
        let request = session.next().now_or_never().unwrap().unwrap();
        assert_eq!(request.captured_at_unix_ms, 14_080);
        assert!(session.next().now_or_never().is_none());
        let reply = pair::seal(&request, payload()).unwrap();
        advance(Duration::from_millis(remaining)).await;
        assert_eq!(
            session.accept(reply, &clear, 16_100 + remaining),
            remaining == 79
        );
    }
}

#[tokio::test(start_paused = true)]
async fn silent_tickets_expiring_during_cancellation_are_swept_on_resume() {
    use futures_util::FutureExt;
    use tokio::time::advance;

    let (_dir, r) = opened(true).await;
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let _tickets = two_silent_tickets(&r, &mut session).await;
    // Drop the pending future as the transport does on another directive.
    assert!(session.next().now_or_never().is_none());
    advance(Duration::from_millis(1_919)).await;
    timed_attempt(&r, 1_999);
    assert!(session.next().now_or_never().is_none());
    advance(Duration::from_millis(1)).await;
    // The first permit expires at equality. No renewal, reply or new
    // request may be needed to return it when polling resumes.
    assert!(session.next().now_or_never().is_none());
    timed_attempt(&r, 2_000);
    let replacement = session.next().now_or_never().unwrap().unwrap();
    assert_eq!(replacement.captured_at_unix_ms, 14_000);
    let reply = pair::seal(&replacement, payload()).unwrap();
    let before = tokio::time::Instant::now();
    let _pause = r.register_change().unwrap();
    assert!(session.cancelled.is_cancelled());
    // Awaiting next() could auto-advance a paused clock to a ticket timeout.
    assert!(matches!(session.next().now_or_never(), Some(None)));
    assert_eq!(tokio::time::Instant::now(), before);
    assert!(!session.accept(reply, &clear, 14_101));
}

#[tokio::test(start_paused = true)]
async fn monotonic_deadline_and_bad_tags_are_terminal_even_if_wall_time_is_frozen() {
    for delay in [true, false] {
        let (_dir, r) = opened(true).await;
        let clear = AmbientControlStatus::default();
        let mut session = r.pair_session(0, 10_001, clear).unwrap();
        let fetch = offered(&r, &mut session).await;
        let mut response = pair::seal(&fetch, payload()).unwrap();
        let good = response.clone();
        if delay {
            tokio::time::advance(Duration::from_secs(2)).await;
        } else {
            response.body[0] ^= 1;
        }
        assert!(!session.accept(response, &clear, 12_100));
        assert!(!session.accept(good, &clear, 12_100));
    }
}

#[tokio::test]
async fn rw25_only_the_current_private_archive_has_work_counts() {
    let (_legacy_dir, legacy) = opened(false).await;
    assert!(legacy.status(12_000).await.archive_work.is_none());
    let (_dir, review) = opened(true).await;
    let empty = review.status(12_000).await.archive_work.unwrap();
    for rows in [empty.retained, empty.evicted, empty.expired] {
        assert_eq!(rows.unwrap(), Default::default());
    }
    review.attempt(&turn(), 12_000);
    let work = review.status(12_000).await.archive_work.unwrap();
    assert_eq!(work.retained.unwrap().any_pending, 1);
    let retired = review
        .status(12_000 + 86_400_000)
        .await
        .archive_work
        .unwrap();
    assert_eq!(retired.expired, work.retained);
    review.attempt(&turn(), 12_000);
    let paused = review
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(paused.archive_work.is_none());
    let fresh = review
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    assert_eq!(fresh.archive_work, Some(empty));
}
