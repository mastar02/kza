//! Two synthetic STT readings. The reviewed group has a single leaf;
//! its POST, Cosmos and either LLM are all visible at one mock server.
use super::*;

#[path = "multi_rate_switches/paused_courtesy.rs"]
mod paused_courtesy;
#[path = "multi_rate_switches/plural.rs"]
mod plural;

const ON: &str = "Nexa, por favor, préndeme la luz.";
const OTHER: &str = "Nexa, por favor, prendeme la luz.";
const ASK_ON: &str = "Nexa, podés prender la luz.";
const ASK_OFF: &str = "Nexa, podés apagar la luz.";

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
        ASK_ON,
        ASK_OFF,
    ]
    .into_iter()
    .enumerate()
    {
        for j in 0..12 {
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
                8 => clip.room_id = "living".into(),
                9 => clip.audio_start_bound_unix_ms -= 2_000,
                10 => h.tail.answer(&id, v1::CommandTailState::Continued).await,
                _ => h.tail.answer(&id, v1::CommandTailState::Unspecified).await,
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
    verify_switch_policy(ON, OTHER, true).await
}

#[tokio::test]
async fn pol2_requires_the_requested_grant_and_a_unique_destination() -> Result {
    verify_switch_policy(ASK_ON, "Nexa, ¿podes prender la luz?", true).await
}

#[tokio::test]
async fn pol2_off_cannot_use_the_on_grant_or_a_shared_group() -> Result {
    verify_switch_policy(ASK_OFF, "Nexa, podes apagar la luz.", false).await
}

async fn verify_switch_policy(primary: &str, second: &str, on: bool) -> Result {
    verify_switch_configurations(
        primary,
        second,
        on,
        &[(true, false), (false, false), (true, true)],
    )
    .await
}

async fn verify_switch_configurations(
    primary: &str,
    second: &str,
    on: bool,
    configurations: &[(bool, bool)],
) -> Result {
    let (requested, opposite, reply) = if on {
        ("turn_on", "turn_off", "Luz encendida en el escritorio.")
    } else {
        ("turn_off", "turn_on", "Luz apagada en el escritorio.")
    };
    // Keep catalog, group members and both STT readings identical to the
    // positive control. Change one condition per negative case.
    for &(grant, shared) in configurations {
        let (mut h, ha) = setup_with_policy(Mode::Healthy, true, 1, true, |cfg| {
            // A Cosmos plan requires both grants and a unique group at load
            // time. Single-light routing must enforce its own checks too.
            cfg.ha_controls.room_lighting.remove("escritorio");
            if !grant {
                cfg.ha_controls
                    .entities
                    .insert(LIGHT.into(), vec![opposite.into()]);
            }
            if shared
                && let Some(other) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == "living")
            {
                other.default_light = Some(LIGHT.into());
            }
        })
        .await?;
        let mut owners = h
            .config
            .rooms
            .rooms
            .iter()
            .filter(|r| r.default_light.as_deref() == Some(LIGHT))
            .map(|r| r.room_id.as_str())
            .collect::<Vec<_>>();
        owners.sort_unstable();
        let expected_owners: &[&str] = if shared {
            &["escritorio", "living"]
        } else {
            &["escritorio"]
        };
        assert_eq!(owners, expected_owners);
        let policy = &h.config.ha_controls;
        assert_eq!(policy.allows(LIGHT, requested), grant);
        assert!(policy.allows(LIGHT, opposite));
        assert!(policy.allows(LAMP, requested));

        let mut expected = Vec::new();
        if !on {
            // Seed by explicit entity, without assuming any voice destination.
            let mut seed = panel("seed", "turn_on");
            seed.entity_id = LIGHT.into();
            let receipt = h.client.execute_home_action(seed).await?.into_inner();
            assert_eq!(receipt.status, "confirmed");
            expected.push("turn_on");
        }
        let mut events = room_events(&mut h).await?;
        let mut clip = multi_rate_clip(&h, "restricted-light", second);
        clip.wake_score = 0.995;
        h.capture_clip(primary, clip).await?;
        let accepted = grant && !shared;
        verify_turn(&mut events, "restricted-light", accepted).await?;
        if accepted {
            assert_eq!(receive(&mut h.spoken).await?, reply);
            h.playback().await?;
            expected.push(requested);
        }
        assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
        h.stop().await?;
        verify_posts(&ha, &expected).await?;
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

async fn lit_fixture() -> Result<(Harness, MockServer, tonic::Streaming<v1::LiveRuntimeEvent>)> {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    h.capture_clip(ON, multi_rate_clip(&h, "seed", OTHER))
        .await?;
    verify_turn(&mut events, "seed", true).await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz encendida en el escritorio."
    );
    h.playback().await?;
    h.clock.advance(12);
    verify_lamp(&mut h, true).await?;
    Ok((h, ha, events))
}

async fn verify_lamp(h: &mut Harness, on: bool) -> Result {
    let view = catalog(h).await?;
    let row = |id: &str| {
        view.entities
            .iter()
            .find(|e| e.entity_id == id)
            .map(|e| e.state.as_str())
    };
    assert_eq!(row(LAMP), Some(if on { "on" } else { "off" }));
    // The room is mixed exactly when the lamp is on and Cosmos stays off.
    assert_eq!(row(ROOM), Some(if on { "mixed" } else { "off" }));
    Ok(())
}

#[tokio::test]
async fn pol2_paired_request_at_ks2_confidence_switches_off_only_the_lit_lamp() -> Result {
    let (mut h, ha, mut events) = lit_fixture().await?;
    let mut clip = multi_rate_clip(&h, "ks2", "Nexa, podes apagar la luz.");
    clip.wake_score = 0.98;
    clip.rms = 0.08;
    h.capture_scripted(
        clip,
        48_000,
        vec![v1::TranscribeResponse {
            text: ASK_OFF.into(),
            avg_logprob: -0.468,
            no_speech_prob: 0.0,
            compression_ratio: 1.2,
            ..Default::default()
        }],
    )
    .await?;
    verify_turn(&mut events, "ks2", true).await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Luz apagada en el escritorio."
    );
    h.playback().await?;
    verify_lamp(&mut h, false).await?;
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &["turn_on", "turn_off"]).await
}

#[tokio::test]
async fn pol2_both_surfaces_preserve_infinitive_number_and_direction() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    for (index, (primary, shadow)) in [
        ("Nexa, ¿podés prender la luz?", "Nexa podes prender la luz"),
        ("Nexa, podes apagar la luz.", "Nexa, ¿podés apagar la luz?"),
        (
            "Nexa, puedes encender las luces?",
            "Nexa, puedes encender las luces.",
        ),
        (
            "Nexa, ¿podrías apagar las luces?",
            "Nexa podrías apagar las luces",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        h.clock.advance(12);
        let id = format!("modal-{index}");
        let mut clip = multi_rate_clip(&h, &id, shadow);
        clip.wake_score = 0.60;
        h.capture_clip(primary, clip).await?;
        verify_turn(&mut events, &id, true).await?;
        let on = index % 2 == 0;
        let response = if on {
            "Luz encendida en el escritorio."
        } else {
            "Luz apagada en el escritorio."
        };
        assert_eq!(receive(&mut h.spoken).await?, response, "{id}");
        h.playback().await?;
        verify_lamp(&mut h, on).await?;
    }
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &["turn_on", "turn_off", "turn_on", "turn_off"]).await
}

#[tokio::test]
async fn vf106_light_off_still_needs_an_off_grant_and_an_unshared_group() -> Result {
    verify_switch_policy(
        "Nexa podrias apagar la luz",
        "Nexa, ¿podrías apagar la luz?",
        false,
    )
    .await
}

#[tokio::test]
async fn vf106_two_readings_cannot_restore_a_missing_guard() -> Result {
    use tokio::sync::mpsc::error::TryRecvError::Empty;

    async fn rejected(
        events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
        id: &str,
        cut: bool,
    ) -> Result {
        let turn: Value =
            serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{id} {turn}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        let reason = if cut {
            "preceding_speech_cut"
        } else {
            "unverified_multi_rate_wake"
        };
        assert_eq!(turn["reason"], reason, "{id} {turn}");
        Ok(())
    }

    let (mut h, ha, mut events) = lit_fixture().await?;
    let unmarked = "Nexa podrias apagar la luz";
    let ask = "Nexa, ¿cómo está la luz del escritorio, por favor?";
    let status = "Nexa como esta la luz del escritorio por favor";
    let short = "Nexa, ¿cómo está la luz del escritorio, porfa?";
    let short_plain = "Nexa como esta la luz del escritorio porfa";
    let paused = "Nexa… ¿cómo está la luz del escritorio, por favor?";
    let personal = "Nexa, ¿me decís cómo está la luz del escritorio?";
    let personal_plain = "Nexa me decis como esta la luz del escritorio";
    for (i, (first, other)) in [
        (ask, status),
        (status, ask),
        (short, short),
        (short, short_plain),
        (short_plain, short),
        (paused, status),
        (status, paused),
        (paused, paused),
        (personal, personal_plain),
        (personal_plain, personal),
        (personal, personal),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("vf106-clear-question-{i}");
        h.capture_clip(first, multi_rate_clip(&h, &id, other))
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{id} {turn}");
        assert_eq!(turn["reason"], "verified_multi_rate_query");
        assert_eq!(receive(&mut h.spoken).await?, "La luz está encendida.");
        h.playback().await?;
        h.clock.advance(12);
    }
    for (i, (a, b)) in [
        (ask, status),
        (status, ask),
        (short, short),
        (paused, status),
        (status, paused),
        (paused, paused),
        (personal, personal_plain),
        (personal_plain, personal),
        (personal, personal),
        ("Nexa, ¿podrías apagar la luz?", unmarked),
        (unmarked, "Nexa, ¿podrías apagar la luz?"),
    ]
    .into_iter()
    .enumerate()
    {
        for check in 0..4 {
            let id = format!("vf106-gate-{i}-{check}");
            let mut clip = multi_rate_clip(&h, &id, b);
            match check {
                0 => clip.wake_score = 0.5999,
                1 => clip.ambiguous_source = true,
                2 => clip.uncontested_wake = false,
                _ => clip.leading_speech_cut = true,
            }
            h.capture_clip(a, clip).await?;
            rejected(&mut events, &id, check == 3).await?;
        }
    }
    // A clause can be vetoed even before the local question grammar.
    // Two identical readings must never override that earlier decision.
    for (i, text) in [
        "Nexa, no me decís cómo está la luz del escritorio.",
        "Nexa, ¿le decís a Juan cómo está la luz del escritorio?",
        "Nexa, ella preguntó cómo está la luz del escritorio, por favor.",
        "Nexa, ¿me decís cómo está la luz del escritorio y la apagás?",
        "Nexa, ¿me decís cómo está la luz del escritorio? Cancelá.",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("in577-clause-{i}");
        h.capture_clip(text, multi_rate_clip(&h, &id, text)).await?;
        rejected(&mut events, &id, false).await?;
    }
    for (i, (a, b)) in [
        (ask, "Nexa, cómo está la luz del escritorio. Por favor."),
        (status, "Nexa, «cómo está la luz del escritorio por favor»"),
        (short, "Nexa como esta la luz del living porfa"),
        (short, "Nexa como esta la luz del escritorio porfa porfa"),
        (paused, "Nexa… «cómo está la luz del escritorio, por favor»"),
        (personal, "Nexa, «me decís cómo está la luz del escritorio»"),
        (unmarked, "Nexa, ¿podrías prender la luz?"),
        (unmarked, "Nexa podrias apagar las luces"),
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (first, other)) in [(a, b), (b, a)].into_iter().enumerate() {
            let id = format!("vf106-mixed-{i}-{side}");
            h.capture_clip(first, multi_rate_clip(&h, &id, other))
                .await?;
            rejected(&mut events, &id, false).await?;
        }
    }
    verify_lamp(&mut h, true).await?;
    assert!(matches!(h.spoken.try_recv(), Err(Empty)));
    assert!(matches!(h.queries.try_recv(), Err(Empty)));
    // Same light, policy and readings as the veto cases above. Restore the lamp
    // in between to require a real transition on both orders of the readings.
    let marked = "Nexa, ¿podrías apagar la luz?";
    for (i, (first, other, lit)) in [
        (marked, unmarked, false),
        (ON, OTHER, true),
        (unmarked, marked, false),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("vf106-same-fixture-{i}");
        h.capture_clip(first, multi_rate_clip(&h, &id, other))
            .await?;
        verify_turn(&mut events, &id, true).await?;
        let reply = if lit {
            "Luz encendida en el escritorio."
        } else {
            "Luz apagada en el escritorio."
        };
        assert_eq!(receive(&mut h.spoken).await?, reply);
        h.playback().await?;
        h.clock.advance(12);
        verify_lamp(&mut h, lit).await?;
    }
    assert!(matches!(h.queries.try_recv(), Err(Empty)));
    h.stop().await?;
    verify_posts(&ha, &["turn_on", "turn_off", "turn_on", "turn_off"]).await
}

#[tokio::test]
async fn vf106_second_person_agreement_never_repairs_a_veto() -> Result {
    let (mut h, ha, mut events) = lit_fixture().await?;
    let plain = "Nexa podrias apagar la luz";
    for (i, bad) in [
        "Nexa, «podrias apagar la luz».",
        "Nexa podrias. Apagar la luz.",
        "Nexa podrias apagar, la luz",
        "Nexa ¿podrias apagar la luz.",
        "Nexa podrias apagar la luz??",
        "Nexa, podrias apagar la luz, mejor no.",
        "Nexa, podrias apagar la luz cuando te avise.",
        "Nexa, podrias no apagar la luz.",
        "Nexa no podrias apagar la luz",
        "No, Nexa podrias apagar la luz",
        "Nexa podrias apagar la luz del living",
        "Nexa podrias apagar la luz y el aire",
        "Nexa podrias apagarme la luz",
        "Nexa podria apagar la luz",
        "Nexa podre apagar la luz",
        "Dijo Nexa podrias apagar la luz",
        "Nexa Juan podrias apagar la luz",
        "Alexa podrias apagar la luz",
        "podrias apagar la luz",
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (a, b)) in [(plain, bad), (bad, plain), (bad, bad)]
            .into_iter()
            .enumerate()
        {
            let id = format!("vf106-{i}-{side}");
            h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    for i in 0..4 {
        let id = format!("vf106-bounds-{i}");
        let mut clip = multi_rate_clip(&h, &id, plain);
        match i {
            0 => clip.wake_score = 0.59,
            1 => clip.uncontested_wake = false,
            2 => clip.ambiguous_source = true,
            _ => clip.leading_speech_cut = true,
        }
        h.capture_clip(plain, clip).await?;
        verify_turn(&mut events, &id, false).await?;
    }
    verify_lamp(&mut h, true).await?;
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &["turn_on"]).await
}

#[tokio::test]
async fn pol2_neither_reader_can_erase_context_or_consent_for_the_other() -> Result {
    let (mut h, ha, mut events) = lit_fixture().await?;
    for (i, different) in [
        ASK_ON,
        "Nexa, puedes apagar la luz.",
        "Nexa, podés apagar las luces.",
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (primary, shadow)) in [(ASK_OFF, different), (different, ASK_OFF)]
            .into_iter()
            .enumerate()
        {
            let id = format!("disagree-{i}-{side}");
            h.capture_clip(primary, multi_rate_clip(&h, &id, shadow))
                .await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    for (i, bad) in [
        // The first cases have the same folded words as the valid request.
        "Nexa, «podés apagar la luz».",
        "Nexa, “podés apagar la luz”",
        "Nexa, podés 'apagar la luz'.",
        "Nexa, podés. Apagar la luz.",
        "Nexa, podés apagar, la luz.",
        "Nexa, ¿podés apagar la luz.",
        "Nexa, podés apagar la luz??",
        "Nexa, podés apagár la luz.",
        "Nexa, apagá la luz?",
        "Nexa, ¿apagá la luz?",
        "Nexa, ¿podés apagá la luz?",
        "Nexa, ¿podés apagarme la luz?",
        "Nexa, ¿podés no apagar la luz?",
        "Nexa, ¿no podés apagar la luz?",
        "Nexa, podés apagar la luz, mejor no.",
        "Nexa, podés apagar la luz cuando te avise.",
        "Nexa, podés decirle a Ana que apague la luz.",
        "Nexa, Ana, ¿podés apagar la luz?",
        "Nexa, ¿podés apagar la luz, Ana?",
        "Nexa, ¿podés apagar la luz del escritorio?",
        "Nexa, podés apagar la luz del living.",
        "Nexa, podés apagar la luz acá.",
        "Nexa, podés apagar el escritorio.",
        "Nexa, podés apagar Cosmos.",
        "Nexa, podés apagar la lámpara.",
        "Nexa, podés apagar la luz y prender las luces.",
        "Nexa, podés apagar la luz al cuarenta por ciento.",
        "Nexa, podés apagar la luz por favor.",
        "Nexa, podés apagar la.",
        "Nexa, ¿podría apagar la luz?",
        "Nexa, ¿podré apagar la luz?",
        "Dijo Nexa, podés apagar la luz.",
        "Alexa, podés apagar la luz.",
        "Podés apagar la luz.",
    ]
    .into_iter()
    .enumerate()
    {
        for (side, (primary, shadow)) in [(bad, ASK_OFF), (ASK_OFF, bad), (bad, bad)]
            .into_iter()
            .enumerate()
        {
            let id = format!("modal-veto-{i}-{side}");
            h.capture_clip(primary, multi_rate_clip(&h, &id, shadow))
                .await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    verify_lamp(&mut h, true).await?;
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &["turn_on"]).await
}
