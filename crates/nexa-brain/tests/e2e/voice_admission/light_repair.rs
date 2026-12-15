//! No recognition may supply a missing verb. A direct, addressed light
//! fragment can ask for a complete new request after the acoustic check.
use super::*;
use v1::CommandTailState as Tail;

const REPEAT: &str = "No entendí bien. Repetí mi nombre y el pedido.";

#[tokio::test]
async fn bare_light_never_reaches_the_model_or_opens_a_listening_window() -> Result {
    let mut failures = Vec::new();
    for tied in [false, true] {
        for phrase in ["la luz", "luz", "la luz del escritorio"] {
            let (mut h, ha, llm) = suggested_living_actions(&[(phrase, "turn_on", 0.99)]).await?;
            let mut events = h
                .client
                .subscribe_live_events(v1::SubscribeLiveEventsRequest {
                    actor: Some(actor(
                        Role::Operator,
                        &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
                    )),
                })
                .await?
                .into_inner();
            let text = format!("Nexa, {phrase}");
            h.capture_clip(
                &text,
                v1::AudioUtterance {
                    utterance_id: "noun".into(),
                    room_id: "living".into(),
                    kind: Kind::Command.into(),
                    wake_score: 0.98,
                    uncontested_wake: !tied,
                    ambiguous_source: tied,
                    parakeet_shadow_text: if tied {
                        format!("{text}.")
                    } else {
                        String::new()
                    },
                    ..Default::default()
                },
            )
            .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, "noun").await?.payload_json)?;
            assert_eq!(turn["admitted"], true, "{text} {tied} {turn}");
            let reply = receive(&mut h.spoken).await?;
            h.playback().await?;
            let requests = llm
                .received_requests()
                .await
                .ok_or("missing requests")?
                .len();
            let effects = posts(&ha).await?.len();
            assert_eq!(h.tail.requests.lock().await.len(), 1);
            if requests != 0 || effects != 0 || reply != REPEAT {
                failures.push((phrase, tied, turn["path"].clone(), requests, effects, reply));
            } else {
                assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
                assert_eq!(turn["reason"], "weak_named_fragment");
                assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
                h.capture_from("living", "after", "Prendé la luz", Kind::FollowUp, 0.0, "")
                    .await?;
                wait_for_expired_followup(&mut h).await?;
                assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
                assert!(posts(&ha).await?.is_empty());
            }
            h.stop().await?;
        }
    }
    assert!(
        failures.is_empty(),
        "phrase/tie/path/model/effects/reply {failures:?}"
    );
    Ok(())
}

#[tokio::test]
async fn a_late_suffix_or_lost_audio_still_cancels_the_local_repeat() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, state, reason) in [
        ("quote", Tail::Continued, "speech_continued"),
        ("lost", Tail::Unspecified, "speech_tail_unavailable"),
    ] {
        h.tail.answer(id, state).await;
        h.utterance(id, "Nexa, la luz", Kind::Command).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{id}");
        assert_eq!(turn["reason"], reason, "{id}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    assert_eq!(h.tail.requests.lock().await.len(), 2);
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}
