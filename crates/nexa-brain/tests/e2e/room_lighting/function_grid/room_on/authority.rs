//! AI7: the same model offer, with and without the independent authority
//! to act on the request. Ambient observations use the private review path.
use super::*;

const NAMED: &str = "Nexa, tengo poca luz acá.";
const BARE: &str = "Tengo poca luz acá.";

#[tokio::test]
async fn the_same_offer_can_switch_only_an_authorized_lamp() -> Result {
    trial("model_on", NAMED, HIGH, Input::Primary, Expect::Proposal).await?;
    // Separately hold the topology constant across the permission change.
    for (label, granted, expect) in [
        ("lamp_only", true, Expect::Proposal),
        ("no_grant", false, Expect::Denied),
    ] {
        trial(label, NAMED, HIGH, Input::LampOnly { granted }, expect).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_wake_without_the_name_cannot_grant_the_model_a_lamp() -> Result {
    // Above the high-confidence acoustic wake floor, the private name
    // requirement must still hold, even on an otherwise fresh command.
    for wake in [HIGH.wake, 0.99] {
        trial(
            "bare",
            BARE,
            Signal { wake, ..HIGH },
            Input::Primary,
            Expect::Silent("unverified_wake"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn an_ambient_read_never_enters_the_command_or_model_lane() -> Result {
    let (mut h, ha, state) = house::setup(RoomOn).await?;
    assert!(h.config.core.memory.ambient_enabled);
    assert!(h.config.ha_controls.allows(LIGHT, "turn_on"));
    h.ambient_ready.store(true, Ordering::SeqCst);
    offer_lamp(&ha).await;
    for (i, text) in [NAMED, BARE].into_iter().enumerate() {
        h.clock.advance(10);
        // The scripted command endpoint rejects ambient jobs. Use the
        // fixture's own UTF-8 transcriber, then verify completion in RAM.
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: format!("ai7-ambient-{i}"),
                room_id: "escritorio".into(),
                kind: Kind::Ambient.into(),
                capture_epoch: 7,
                speech_ratio: 0.94,
                ..Default::default()
            },
        )
        .await?;
        let revision = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let s = h
                    .client
                    .get_command_review(v1::ActorRequest {
                        actor: Some(actor(Role::Operator, &[P::AdminManage])),
                    })
                    .await?
                    .into_inner();
                assert!(s.private_mode && s.enabled);
                assert_eq!(s.saved_requests, 0);
                if s.saved_segments as usize == i + 1 {
                    return Ok::<_, tonic::Status>(s.revision);
                }
                tokio::task::yield_now().await;
            }
        })
        .await??;
        let page = private_review::page(&mut h, &revision, "escritorio").await?;
        assert!(page["rows"][0]["text"].as_str() == Some(text));
    }
    assert!(receipts(&mut h).await?.is_empty());
    house::check(&catalog(&mut h).await?, &state, RoomOn, false)?;
    let tails = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let mut tts = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    let mut ambient = 0;
    while let Ok(mode) = modes.try_recv() {
        assert_ne!(mode, SttMode::Command);
        ambient += usize::from(mode == SttMode::Ambient);
    }
    assert!(ambient >= 2);
    assert!(tts.try_recv().is_err() && tails.lock().await.is_empty());
    let log = ha.received_requests().await.ok_or("no transport ledger")?;
    assert!(!log.is_empty());
    assert!(
        log.iter()
            .all(|c| c.method.as_str() == "GET" && house::expected_transport(c))
    );
    Ok(())
}
