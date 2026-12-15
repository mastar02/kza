//! Two synthetic STT readings. The reviewed group has a single leaf;
//! its POST, Cosmos and either LLM are all visible at one mock server.
use super::*;

const ON: &str = "Nexa, por favor, préndeme la luz.";
const OTHER: &str = "Nexa, por favor, prendeme la luz.";

async fn verify_turn(
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
    expected: bool,
) -> Result {
    let turn: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(turn["admitted"], expected, "{id} {turn}");
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    if expected {
        assert_eq!(turn["multi_rate_gate"], "matched", "{id} {turn}");
        assert_eq!(turn["reason"], "verified_multi_rate_wake");
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
    }
    Ok(())
}

async fn verify_posts(ha: &MockServer, expected: &[&str]) -> Result {
    let posts = ha
        .received_requests()
        .await
        .ok_or("recording disabled")?
        .into_iter()
        .filter(|r| r.method.as_str() == "POST")
        .collect::<Vec<_>>();
    assert_eq!(posts.len(), expected.len());
    for (r, op) in posts.iter().zip(expected) {
        assert_eq!(r.url.path(), format!("/api/services/light/{op}"));
        assert_eq!(r.body_json::<Value>()?, json!({"entity_id":LAMP}));
    }
    Ok(())
}

#[tokio::test]
async fn paired_courtesy_reaches_only_the_local_group_at_the_observed_confidence() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    let mut clip = multi_rate_clip(&h, "polite", OTHER);
    clip.wake_score = 0.995;
    clip.rms = 0.08;
    h.capture_scripted(
        clip,
        48_000,
        vec![v1::TranscribeResponse {
            text: ON.into(),
            avg_logprob: -0.21,
            no_speech_prob: 0.01,
            compression_ratio: 1.2,
            ..Default::default()
        }],
    )
    .await?;
    verify_turn(&mut events, "polite", true).await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz encendida en el escritorio."
    );
    h.playback().await?;
    let catalog = catalog(&mut h).await?;
    assert_eq!(
        catalog
            .entities
            .iter()
            .find(|e| e.entity_id == ROOM)
            .map(|e| e.state.as_str()),
        Some("mixed")
    );
    let history = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::ConversationsRead, P::DiagnosticsRead, P::AdminManage],
            )),
            ..Default::default()
        })
        .await?
        .into_inner();
    let history: Value = serde_json::from_str(&history.payload_json)?;
    assert_eq!(history[0]["routing"]["executed_entity"], LIGHT, "{history}");
    assert_eq!(history[0]["routing"]["executed_status"], "confirmed");
    assert!(history[0]["routing"]["transcript"].is_null());
    h.capture_clip(
        "Apagá la luz",
        v1::AudioUtterance {
            utterance_id: "unclaimed".into(),
            room_id: "escritorio".into(),
            kind: Kind::FollowUp.into(),
            capture_epoch: 7,
            follow_up_of: "polite".into(),
            ..Default::default()
        },
    )
    .await?;
    wait_for_expired_followup(&mut h).await?;
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &["turn_on"]).await
}

#[tokio::test]
async fn exact_local_verbs_and_one_optional_courtesy_preserve_the_operation() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    let mut expected = Vec::new();
    for (index, (first, second)) in [
        ("Nexa, prendeme la luz.", "Nexa préndeme la luz"),
        (
            "Nexa, apagame las luces, porfa.",
            "Nexa apágame las luces porfa",
        ),
        (
            "Nexa, porfa encendeme la luz.",
            "Nexa porfa, encendeme la luz",
        ),
        (
            "Nexa, por favor, apagá la luz.",
            "Nexa por favor apaga la luz",
        ),
        (
            "Nexa, prendé las luces, por favor.",
            "Nexa prende las luces por favor",
        ),
        (
            "Nexa, porfa, apagame la luz del escritorio.",
            "Nexa porfa apagame la luz del escritorio",
        ),
        (
            "Nexa, encendeme las luces del escritorio, por favor.",
            "Nexa encendeme las luces del escritorio por favor",
        ),
        ("Nexa, apagame la luz.", "Nexa, apágame la luz."),
        ("Nexa, encendé la luz porfa.", "Nexa encende la luz porfa"),
        (
            "Nexa, apagá la luz, por favor.",
            "Nexa apaga la luz por favor",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        h.clock.advance(12);
        let id = format!("paired-{index}");
        let mut clip = multi_rate_clip(&h, &id, second);
        clip.wake_score = 0.60;
        h.capture_clip(first, clip).await?;
        verify_turn(&mut events, &id, true).await?;
        let on = index % 2 == 0;
        let response = if on {
            "Luz encendida en el escritorio."
        } else {
            "Luz apagada en el escritorio."
        };
        assert_eq!(receive(&mut h.spoken).await?, response, "{first}");
        h.playback().await?;
        expected.push(if on { "turn_on" } else { "turn_off" });
    }
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &expected).await
}

#[tokio::test]
async fn neither_reader_can_authorize_indirect_nonlocal_or_incomplete_switches() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    // Valid separately, but never interchangeable corroborating evidence.
    for (i, other) in [
        "Nexa, por favor, apagame la luz.",
        "Nexa, por favor, encendeme la luz.",
        "Nexa, por favor, prendeme las luces.",
        "Nexa, por favor, prendé la luz.",
        "Nexa, porfa, prendeme la luz.",
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (primary, shadow)) in [(ON, other), (other, ON)].into_iter().enumerate() {
            let id = format!("different-{i}-{side}");
            h.capture_clip(primary, multi_rate_clip(&h, &id, shadow))
                .await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    for (index, bad) in [
        "Nexa, por favor, ¿prendeme la luz?",
        "Nexa, por favor, prendeme la luz?",
        "Nexa, por favor, «prendeme la luz»",
        "Nexa, por favor, “prendeme la luz”",
        "Nexa, por favor, 'prendeme la luz'",
        "Nexa, por favor. Prendeme la luz.",
        "Nexa, por favor: prendeme la luz.",
        "Nexa, por favor, prendeme, la luz.",
        "Nexa, por favor, prendeme la, luz.",
        "Nexa, por favor, prendeme la luz...",
        "Nexa, por favor, no me prendas la luz.",
        "Nexa, por favor, prendeme la luz, no.",
        "Nexa, por favor, prendeme la luz, mejor no.",
        "Nexa, por favor, prendeme la luz del living.",
        "Nexa, prendeme la luz del living.",
        "Nexa, apagame la luz de la cocina.",
        "Nexa, por favor, prendeme la luz de la cocina.",
        "Nexa, por favor, prendeme la luz de la casa.",
        "Nexa, por favor, prendeme la luz del escritorio y la cocina.",
        "Nexa, por favor, prendeme el escritorio.",
        "Nexa, por favor, prendeme el aire.",
        "Nexa, por favor, prendeme la luz al 40 por ciento.",
        "Nexa, por favor, prendeme la luz amarilla.",
        "Nexa, por favor, prendeme la luz, Alexa.",
        "Nexa, por favor, prendeme la luz, Ana.",
        "Nexa, Alexa, por favor, prendeme la luz.",
        "Nexa, Nexa, por favor, prendeme la luz.",
        "Nexa, por favor, prendeme la luz, porfa.",
        "Nexa, por favor, por favor, prendeme la luz.",
        "Nexa, prendeme la luz, prendeme la luz.",
        "Nexa, prendeme la luz y apagá el escritorio.",
        "Nexa, por favor, prendeme la luz mañana.",
        "Nexa, por favor, prendeme la luz a las diez.",
        "Nexa, por favor, prender la luz.",
        "Nexa, por favor, prendía la luz.",
        "Nexa, por favor, prendele la luz.",
        "Nexa, por favor, prendiste la luz.",
        "Nexa, por favor, prendé la.",
        "Nexa, por favor, prendeme.",
        "Nexa, por favor, aprendeme la luz.",
        "Nexa, por favor, prendeme la luz si oscurece.",
        "Alexa, por favor, prendeme la luz.",
        "Dije Nexa, por favor, prendeme la luz.",
        "Por favor, prendeme la luz.",
        "Prendeme la luz.",
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (primary, shadow)) in [(bad, OTHER), (ON, bad), (bad, bad)]
            .into_iter()
            .enumerate()
        {
            let id = format!("unsafe-{index}-{side}");
            h.capture_clip(primary, multi_rate_clip(&h, &id, shadow))
                .await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &[]).await
}

#[tokio::test]
async fn polite_requests_never_override_locality_integrity_or_wake_floors() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    for (i, text) in [
        ON,
        "Nexa, apagame las luces.",
        "Nexa, prendeme la luz del escritorio porfa.",
    ]
    .into_iter()
    .enumerate()
    {
        for j in 0..9 {
            let id = format!("weak-{i}-{j}");
            let mut clip = multi_rate_clip(&h, &id, text);
            match j {
                0 => clip.wake_score = 0.5999,
                1 => clip.uncontested_wake = false,
                2 => clip.ambiguous_source = true,
                3 => clip.leading_speech_cut = true,
                4 => clip.audio_start_bound_unix_ms = 0,
                5 => clip.continues_segment = true,
                6 => clip.follow_up_of = "previous".into(),
                7 => clip.parakeet_shadow_text.clear(),
                _ => clip.room_id = "living".into(),
            }
            h.capture_clip(text, clip).await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &[]).await
}

#[tokio::test]
async fn paired_switch_requires_the_requested_grant_and_a_unique_destination() -> Result {
    // Keep catalog, group members and both STT readings identical to the
    // positive control. Change one condition per negative case.
    for (grant, shared) in [(true, false), (false, false), (true, true)] {
        let (mut h, ha) = setup_with_policy(Mode::Healthy, true, 1, true, |cfg| {
            // A Cosmos plan requires both grants and a unique group at load
            // time. Single-light routing must enforce its own checks too.
            cfg.ha_controls.room_lighting.remove("escritorio");
            if !grant {
                cfg.ha_controls
                    .entities
                    .insert(LIGHT.into(), vec!["turn_off".into()]);
            }
            if shared {
                let other = cfg
                    .rooms
                    .rooms
                    .iter_mut()
                    .find(|r| r.room_id == "living")
                    .unwrap();
                other.default_light = Some(LIGHT.into());
            }
        })
        .await?;
        let mut events = room_events(&mut h).await?;
        let mut clip = multi_rate_clip(&h, "restricted-light", OTHER);
        clip.wake_score = 0.995;
        h.capture_clip(ON, clip).await?;
        let accepted = grant && !shared;
        verify_turn(&mut events, "restricted-light", accepted).await?;
        if accepted {
            assert_eq!(
                receive(&mut h.spoken).await?,
                "Luz encendida en el escritorio."
            );
            h.playback().await?;
        }
        assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
        h.stop().await?;
        verify_posts(&ha, if accepted { &["turn_on"] } else { &[] }).await?;
    }
    Ok(())
}

#[tokio::test]
async fn paired_switch_cannot_bypass_changed_group_membership_at_preflight() -> Result {
    let (mut h, ha) = setup_fixture(Mode::ForeignMember, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    h.capture_clip(ON, multi_rate_clip(&h, "changed-group", OTHER))
        .await?;
    // The syntax and local grants are valid. The live group has drifted,
    // so execution must stop at its membership check with no success claim.
    verify_turn(&mut events, "changed-group", true).await?;
    assert_eq!(receive(&mut h.spoken).await?, "No pude enviar la orden.");
    h.playback().await?;
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &[]).await
}
