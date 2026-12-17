//! BA27. Agreeing on a physical lamp must not replace the evidence for
//! two named rooms, or the permission to switch every affected device.
use super::*;

const OFF: &str = "Nexa, ¿podés apagar la luz del hall y apagar la luz del living?";
const SWAPPED: &str = "Nexa, ¿podés apagar la luz del living y apagar la luz del hall?";
const COSMOS: &str = "switch.living_cosmos";
const FIRST: &str = "light.living_a";
const LAST: &str = "light.living_b";

#[tokio::test]
async fn both_equal_operations_must_name_their_destinations() -> Result {
    for text in [
        "Nexa, ¿podés apagar la luz del hall y apagar la luz?",
        "Nexa, ¿podés apagar la luz y apagar la luz del hall?",
        "Nexa, ¿podés prender la luz del hall y encender la luz?",
        "Nexa, ¿podés prender la luz y encender la luz del hall?",
    ] {
        no_effect_or_reply(text, text, Signal::SharedLamp, Some(UNVERIFIED)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn repeating_a_named_room_cannot_substitute_for_its_neighbour() -> Result {
    for text in [
        "Nexa, ¿podés apagar la luz del hall y apagar la luz del hall?",
        "Nexa, ¿podés apagar la luz del living y apagar la luz del living?",
    ] {
        let got = no_effect(text, text, Signal::SharedLamp).await?;
        assert_eq!(got.turn["reason"], "incomplete_home_command");
    }
    Ok(())
}

#[tokio::test]
async fn physical_equality_does_not_authorize_disagreeing_readings() -> Result {
    for (shadow, reason) in [
        ("", "unverified_modal_lights"),
        (SWAPPED, "conflicting_action_evidence"),
        (
            "Nexa, ¿podés apagar la luz del hall y no apagar la luz del living?",
            "conflicting_action_evidence",
        ),
        (
            "Nexa, ¿podés apagar la luz del hall y prender la luz del living?",
            "conflicting_action_evidence",
        ),
    ] {
        let got = no_effect(OFF, shadow, Signal::SharedLamp).await?;
        assert_eq!(got.turn["reason"], reason);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trial {
    Two,
    InferredLiving,
    Third,
    DeniedRoot,
    DeniedLeaf,
    Contested,
    Continued,
    Unknown,
}

// Both lamps and Cosmos begin on. No HA state stream or real model.
// The permitted fallback entities make an accidental alternative POST visible.
async fn house(trial: Trial) -> Result<(Harness, MockServer, MockServer)> {
    let ha = MockServer::start().await;
    let model = MockServer::start().await;
    for id in [LIVING, HALL, COSMOS, FIRST, LAST] {
        let attributes = if trial == Trial::DeniedLeaf && id == LIVING {
            json!({"entity_id":[FIRST, LAST]})
        } else {
            json!({})
        };
        Mock::given(method("GET"))
            .and(path(format!("/api/states/{id}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "entity_id":id, "state":"on", "attributes":attributes
            })))
            .mount(&ha)
            .await;
    }
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&ha)
        .await;
    let h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.llm.fast_router_url = format!("{}/fast/v1", model.uri());
            cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", model.uri());
            for room in &mut cfg.rooms.rooms {
                match room.room_id.as_str() {
                    "living" if trial == Trial::InferredLiving => room.default_light = None,
                    "living" | "hall" => room.default_light = Some(LIVING.into()),
                    "cocina" if trial == Trial::Third => {
                        // A configured owner outside the spoken location vocabulary.
                        room.room_id = "altillo".into();
                        room.name = "Altillo".into();
                        room.default_light = Some(LIVING.into());
                    }
                    _ => (),
                }
            }
            let grants = &mut cfg.ha_controls;
            for id in [LIVING, HALL, COSMOS, FIRST, LAST] {
                let mut operations = vec!["turn_on".into()];
                if !matches!(
                    (trial, id),
                    (Trial::DeniedRoot, LIVING) | (Trial::DeniedLeaf, LAST)
                ) {
                    operations.push("turn_off".into());
                }
                grants.entities.insert(id.into(), operations);
            }
            if trial == Trial::DeniedLeaf {
                grants
                    .groups
                    .insert(LIVING.into(), vec![FIRST.into(), LAST.into()]);
            }
        },
        true,
    )
    .await?;
    h.config.rooms.validate()?;
    h.config.ha_controls.validate()?;
    h.config
        .ha_controls
        .validate_room_lighting(&h.config.rooms)?;
    let owners = h
        .config
        .rooms
        .rooms
        .iter()
        .filter(|room| room.default_light.as_deref() == Some(LIVING))
        .map(|room| room.room_id.as_str())
        .collect::<Vec<_>>();
    match trial {
        Trial::InferredLiving => assert_eq!(owners, ["hall"]),
        Trial::Third => assert_eq!(owners, ["living", "hall", "altillo"]),
        _ => assert_eq!(owners, ["living", "hall"]),
    }
    assert_eq!(
        h.config.ha_controls.allows(LIVING, "turn_off"),
        trial != Trial::DeniedRoot
    );
    assert_eq!(
        h.config.ha_controls.allows(LAST, "turn_off"),
        trial != Trial::DeniedLeaf
    );
    Ok((h, ha, model))
}

async fn switch_off(text: &str, trial: Trial) -> Result {
    let (mut h, ha, model) = house(trial).await?;
    private_review::private_mode(&mut h, true).await?;
    let mut published = h.brain.events.subscribe();
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
        })
        .await?
        .into_inner();
    let tail = match trial {
        Trial::Continued => Tail::Continued,
        Trial::Unknown => Tail::Unspecified,
        _ => Tail::Quiet,
    };
    h.tail.answer(TURN, tail).await;
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: TURN.into(),
            room_id: "living".into(),
            capture_epoch: 7,
            kind: Kind::Command.into(),
            rms: 0.08,
            wake_score: 0.99,
            uncontested_wake: trial != Trial::Contested,
            parakeet_shadow_text: text.into(),
            ..Default::default()
        },
        64_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.10,
            no_speech_prob: 0.001,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    next_event(&mut events, &mut published, Event::Wake).await?;
    let initial = next_event(&mut events, &mut published, Event::Turn).await?;
    let turn: Value = serde_json::from_str(&initial.payload_json)?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    redacted(&turn);
    let answer = if turn["admitted"] == true {
        let text = receive(&mut h.spoken).await?;
        assert!(h.playback().await?.iter().any(|c| !c.pcm_f32le.is_empty()));
        for status in ["started", "completed"] {
            let event = next_event(&mut events, &mut published, Event::Tts).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&event.payload_json)?,
                json!({"status":status})
            );
        }
        Some(text)
    } else {
        None
    };
    let history = conversations(&mut h).await?;
    absent_words(&turn, text, text);
    absent_words(&history, text, text);
    // A collapsed plan must never inherit a local switch's follow-up.
    h.capture_clip(
        FOLLOWUP,
        v1::AudioUtterance {
            utterance_id: "after".into(),
            room_id: "living".into(),
            capture_epoch: 7,
            kind: Kind::FollowUp.into(),
            follow_up_of: TURN.into(),
            ..Default::default()
        },
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert_eq!(conversations(&mut h).await?, history);
    let requests = h.tail.requests.clone();
    drop(events);
    h.stop().await?;
    assert!(
        model
            .received_requests()
            .await
            .ok_or("no model log")?
            .is_empty()
    );
    let sent = posts(&ha).await?;
    let tails = requests.lock().await;
    for request in tails.iter() {
        assert_eq!(request.utterance_id, TURN);
        assert_eq!(request.capture_epoch, 7);
        assert_eq!(request.room_id, "living");
    }
    let rejected = match trial {
        Trial::Contested => Some(("unverified_modal_lights", 0)),
        Trial::Continued => Some(("speech_continued", 1)),
        Trial::Unknown => Some(("speech_tail_unavailable", 1)),
        _ => None,
    };
    if let Some((reason, expected_tails)) = rejected {
        assert!(sent.is_empty(), "{trial:?}: {sent:?}");
        assert_eq!(turn["reason"], reason, "{trial:?}: {turn}");
        assert_eq!(turn["admitted"], false);
        assert_eq!(tails.len(), expected_tails);
        assert!(answer.is_none());
        assert_eq!(history, json!([]));
    } else if trial == Trial::Two {
        assert_eq!(
            sent,
            [json!(["/api/services/light/turn_off", {"entity_id":LIVING}])],
            "{turn}"
        );
        assert_eq!(tails.len(), 1);
        assert_eq!(turn["admitted"], true);
        assert_eq!(turn["path"], "PATH_TYPE_COMPOUND");
        assert_eq!(turn["reason"], "duplicate_effect_collapsed");
        assert_eq!(answer.as_deref(), Some("Mandé la orden."));
        assert_eq!(history.as_array().ok_or("missing history")?.len(), 1);
        let routing = &history[0]["routing"];
        assert_eq!(
            routing["actions"],
            json!([{
                "entity_id":LIVING, "operation":"turn_off", "status":"accepted", "detail":""
            }])
        );
        assert_eq!(routing["executed_entity"], LIVING);
        assert_eq!(routing["executed_operation"], "turn_off");
    } else {
        assert!(sent.is_empty(), "{trial:?}: {sent:?}");
        assert!(tails.is_empty(), "{trial:?}");
        assert_eq!(answer.as_deref(), Some(UNVERIFIED), "{trial:?}");
        assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
        assert_eq!(turn["reason"], "unverified_device_effects");
        assert_eq!(
            history,
            expected_history(
                &initial,
                &turn,
                Kind::Command,
                text,
                Some(UNVERIFIED),
                false
            )
        );
    }
    Ok(())
}

#[tokio::test]
async fn inferred_or_third_owner_cannot_join_the_exception() -> Result {
    for trial in [Trial::InferredLiving, Trial::Third] {
        switch_off(OFF, trial).await?;
    }
    Ok(())
}

#[tokio::test]
async fn missing_grant_at_root_or_last_leaf_vetoes_every_send() -> Result {
    for trial in [Trial::DeniedRoot, Trial::DeniedLeaf] {
        switch_off(OFF, trial).await?;
    }
    Ok(())
}

#[tokio::test]
async fn both_explicit_destinations_switch_off_once_in_either_order() -> Result {
    for text in [OFF, SWAPPED] {
        switch_off(text, Trial::Two).await?;
    }
    Ok(())
}

#[tokio::test]
async fn opposite_directions_clarify_for_two_explicit_destinations() -> Result {
    for text in [
        "Nexa, ¿podés apagar la luz del hall y prender la luz del living?",
        REVERSE,
    ] {
        no_effect_or_reply(text, text, Signal::SharedLamp, Some(OVERLAP)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn opposite_directions_clarify_even_with_local_first() -> Result {
    let text = "Nexa, ¿podés apagar la luz y prender la luz del hall?";
    no_effect_or_reply(text, text, Signal::SharedLamp, Some(OVERLAP)).await?;
    Ok(())
}

#[tokio::test]
async fn two_explicit_rooms_do_not_bypass_source_verification() -> Result {
    switch_off(OFF, Trial::Contested).await
}

#[tokio::test]
async fn collapsed_action_requires_a_verified_quiet_tail() -> Result {
    for trial in [Trial::Continued, Trial::Unknown] {
        switch_off(OFF, trial).await?;
    }
    Ok(())
}
