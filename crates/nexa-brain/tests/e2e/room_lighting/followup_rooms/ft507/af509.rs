//! AF509. A rejection receipt conveys no authority. Exercise the production
//! UDS client with a synthetic clock, silent PCM and an isolated house.
use super::*;
use tokio::sync::oneshot;

#[path = "af509/contexts.rs"]
mod contexts;

fn receipt(u: &v1::AudioUtterance) -> v1::ReleaseRejectedWakeRequest {
    v1::ReleaseRejectedWakeRequest {
        utterance_id: u.utterance_id.clone(),
        room_id: u.room_id.clone(),
        capture_epoch: u.capture_epoch,
    }
}

#[tokio::test]
async fn only_the_denied_wake_is_released_and_the_next_command_stays_live() -> Result {
    for peer in ["ok", "error", "old", "stalled"] {
        let mut lab = Lab::open([true; 4]).await?;
        private_review::private_mode(&mut lab.h, false).await?;
        let mut watch = room_events(&mut lab.h).await?;
        let (tx, entered) = oneshot::channel();
        let (reply, rx) = oneshot::channel();
        let mut held = None;
        // Script even an old server's UNIMPLEMENTED reply. Observe the
        // actual receipt before the next command can race shutdown.
        *lab.h.tail.next_release.lock().await = Some((tx, rx));
        match peer {
            "ok" => assert!(reply.send(Ok(())).is_ok()),
            "error" => assert!(
                reply
                    .send(Err(tonic::Status::unavailable("test fault")))
                    .is_ok()
            ),
            "old" => assert!(
                reply
                    .send(Err(tonic::Status::unimplemented("old audio service")))
                    .is_ok()
            ),
            "stalled" => held = Some(reply),
            _ => unreachable!(),
        }
        let mut first = packet(&lab.h, FIRST, Kind::Command, "");
        first.capture_epoch = 0;
        first.uncontested_wake = false;
        let releases = lab.h.tail.releases.clone();
        let started = std::time::Instant::now();
        lab.h
            .capture_synthetic_wire(first.clone(), vec![read(BARE), read(OFF)])
            .await?;
        let denied = lab.observe(&first, false, [true; 4]).await?;
        silent(&lab, &denied, "voice_rejected", 1);
        missing_name(&mut watch, FIRST).await?;
        let at = tokio::time::timeout(Duration::from_secs(3), entered).await??;
        eprintln!(
            "AF509 synthetic delivery to RPC: {:?}",
            at.duration_since(started)
        );
        // Cover both a new burst and a still-linked but explicitly
        // addressed Command. Neither may produce a rejection receipt.
        let parent = if matches!(peer, "ok" | "error") {
            ""
        } else {
            FIRST
        };
        let mut next = packet(&lab.h, NEXT, Kind::Command, parent);
        next.capture_epoch = first.capture_epoch;
        let off = deliver(&mut lab, next, false).await?;
        assert!(off.switch(DESK, false) && off.completed && !off.permit);
        assert_eq!(lab.counts, [1, 1, 0, 0]);
        if let Some(mut reply) = held {
            tokio::time::timeout(Duration::from_secs(2), reply.closed()).await?;
        }
        drop(watch);
        lab.close().await?;
        assert_eq!(*releases.lock().await, [receipt(&first)]);
    }
    Ok(())
}

#[tokio::test]
async fn a_denial_is_not_itself_a_release_and_only_the_current_identity_is_sent() -> Result {
    let mut lab = Lab::open([true; 4]).await?;
    private_review::private_mode(&mut lab.h, false).await?;
    let releases = lab.h.tail.releases.clone();
    let (tx, entered) = oneshot::channel();
    let (reply, rx) = oneshot::channel();
    *lab.h.tail.next_release.lock().await = Some((tx, rx));
    assert!(reply.send(Ok(())).is_ok());

    let excluded = [
        "cut",
        "tie",
        "continuation",
        "linked",
        "agreed",
        "strong",
        "recovery",
        "followup",
    ];
    for id in excluded {
        let mut u = packet(&lab.h, id, Kind::Command, "");
        match id {
            "cut" => u.leading_speech_cut = true,
            "tie" => {
                u.uncontested_wake = false;
                u.ambiguous_source = true;
            }
            "continuation" => u.continues_segment = true,
            "linked" => u.follow_up_of = "different-parent".into(),
            "agreed" => u.parakeet_shadow_text = BARE.into(),
            "strong" => u.wake_score = 0.92,
            "recovery" => u.kind = Kind::RecoveredCommand.into(),
            "followup" => {
                u.kind = Kind::FollowUp.into();
                u.follow_up_of = "linked".into();
                u.wake_score = 0.0;
            }
            _ => unreachable!(),
        }
        let mut watch = room_events(&mut lab.h).await?;
        if id == "cut" {
            // The expired FollowUp never consumes a read. The last one
            // belongs to the fresh sentinel in the other room.
            lab.h
                .capture_synthetic_wire(u.clone(), vec![read(BARE); excluded.len()])
                .await?;
        } else {
            lab.h.capture.send(Ok(u.clone())).await?;
        }
        let step = lab.observe(&u, false, [true; 4]).await?;
        if id == "followup" {
            silent(&lab, &step, "expired_followups", 0);
        } else {
            silent(&lab, &step, "voice_rejected", 1);
        }
        if matches!(id, "agreed" | "strong" | "linked" | "continuation") {
            // Same rejection label, but no independent weak primary.
            missing_name(&mut watch, id).await?;
        }
    }
    let mut current = packet(&lab.h, "current", Kind::Command, "");
    current.room_id = ROOMS[3].0.into();
    current.capture_epoch = 17;
    let step = deliver(&mut lab, current.clone(), false).await?;
    silent(&lab, &step, "voice_rejected", 1);
    tokio::time::timeout(Duration::from_secs(3), entered).await??;
    lab.close().await?;
    assert_eq!(*releases.lock().await, [receipt(&current)]);
    Ok(())
}

// Keep the runtime runnable while the real local sockets are polled. This
// prevents automatic time jumps from satisfying the timeout being tested.
async fn drive_without_advancing() {
    let started = std::time::Instant::now();
    loop {
        assert!(started.elapsed() < Duration::from_secs(5), "UDS stalled");
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn a_stalled_release_does_not_hold_the_lane_and_is_cancelled_at_the_deadline() -> Result {
    let mut lab = Lab::open([true; 4]).await?;
    private_review::private_mode(&mut lab.h, false).await?;
    let mut watch = room_events(&mut lab.h).await?;
    let releases = lab.h.tail.releases.clone();
    let (tx, entered) = oneshot::channel();
    let (mut reply, rx) = oneshot::channel();
    *lab.h.tail.next_release.lock().await = Some((tx, rx));
    let first = packet(&lab.h, FIRST, Kind::Command, "");
    tokio::time::pause();
    let start = tokio::time::Instant::now();
    let exercise = async {
        lab.h
            .capture_synthetic_wire(first.clone(), vec![read(BARE); 2])
            .await?;
        entered.await?;
        missing_name(&mut watch, FIRST).await?;
        // The second command still has to pass its own name check.
        let mut second = packet(&lab.h, NEXT, Kind::Command, "");
        second.parakeet_shadow_text = BARE.into();
        lab.h.capture.send(Ok(second)).await?;
        missing_name(&mut watch, NEXT).await?;
        assert_eq!(start.elapsed(), Duration::ZERO);
        assert!(!reply.is_closed());
        assert!(lab.h.tail.requests.lock().await.is_empty());
        // One extra ms for the timer wheel, without completing the RPC.
        tokio::time::advance(Duration::from_millis(101)).await;
        reply.closed().await;
        assert_eq!(start.elapsed(), Duration::from_millis(101));
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    };
    tokio::select! {
        result = exercise => result?,
        () = drive_without_advancing() => unreachable!(),
    }
    tokio::time::resume();
    drop(watch);
    lab.close().await?;
    assert_eq!(*releases.lock().await, [receipt(&first)]);
    Ok(())
}
