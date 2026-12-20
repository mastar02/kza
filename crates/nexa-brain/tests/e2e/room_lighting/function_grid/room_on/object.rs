//! HF71. Compare explicit nouns, clipped articles and cross-checks on
//! F51's simulated devices. Each row gets a fresh house. Verify actual
//! POSTs, state and receipts independently of the spoken response.
use super::*;
use Expect::{Plan, Repeat, Silent};
use Input::{FollowUp, Primary, Shadow};

#[tokio::test]
async fn an_attached_article_keeps_an_explicit_lamp_separate_from_cosmos() -> Result {
    let short = "Nexa, apagála la luz.";
    let long = "Nexa, apagá la luz del escritorio.";
    let rows = [
        (LightOff, short, Primary),
        (LightOff, "Nexa, APAGÁLA las luces.", Primary),
        (LightOn, "Nexa, encendela luz del escritorio.", Primary),
        (LightOn, "Nexa, ¡prendéla luz!", Primary),
        (LightOn, "Nexa, ¿podés prenderla la luz?", Primary),
        (
            LightOn,
            "Nexa, prendela la luz.",
            Shadow("Nexa, prendé la luz."),
        ),
        (LightOff, long, Shadow(short)),
        (LightOff, short, Shadow(long)),
    ];
    for (i, (goal, text, input)) in rows.into_iter().enumerate() {
        let label = format!("hf71.lamp.{i}");
        trial_with_goal(&label, text, HIGH, input, Plan(goal), goal).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_named_room_keeps_its_ordered_plan_and_an_air_conditioner_its_own_mode() -> Result {
    // F51 offers only cooling as an observable climate change. A switch
    // without a mode must ask instead of switching the default light.
    let rows = [
        (RoomOn, "Nexa, prendé por favor el escritorio."),
        (RoomOff, "Nexa, apagá por favor el escritorio."),
        (Cool, "Nexa, encendelo el aire acondicionado en frío."),
        (Cool, "Nexa, prendelo el aire en frío."),
        (AskMode, "Nexa, encendelo el aire."),
    ];
    for (i, (goal, text)) in rows.into_iter().enumerate() {
        check(&format!("hf71.target.{i}"), goal, text).await?;
    }
    Ok(())
}

#[tokio::test]
async fn an_incomplete_shadow_cannot_corroborate_even_the_same_typed_switch() -> Result {
    let veto = Silent("fragment_vetoed");
    let conflict = Silent("conflicting_action_evidence");
    let clipped = "Nexa, prendela.";
    let full = "Nexa, prendé la luz.";
    let rows = [
        (clipped, clipped, Repeat),
        ("Nexa, encendela.", "Nexa, ¿encendela?", veto),
        (clipped, full, veto),
        (full, clipped, conflict),
        ("Nexa, encendeme la.", "Nexa, encendeme la luz.", veto),
        ("Nexa, encendé la luz.", "Nexa, encendeme la.", conflict),
        (
            "Nexa, prendé el escritorio.",
            "Nexa, prendela la luz.",
            UNVERIFIED,
        ),
    ];
    for (i, (text, other, expect)) in rows.into_iter().enumerate() {
        let label = format!("hf71.shadow.{i}");
        trial_with_goal(&label, text, HIGH, Shadow(other), expect, LightOn).await?;
    }
    Ok(())
}

#[tokio::test]
async fn missing_objects_cannot_borrow_from_another_clause_or_a_clock_answer() -> Result {
    let veto = Silent("fragment_vetoed");
    // FollowUp uses the existing Legacy clock fixture: it must really
    // open General, but the question carries no light antecedent.
    let rows = [
        ("Nexa, encenderla.", Primary, Repeat),
        (
            "Nexa, prendela en el escritorio, por favor.",
            Primary,
            Repeat,
        ),
        ("Nexa, prendela y prendé el escritorio.", Primary, veto),
        ("Nexa, encendeme la luz y prendela.", Primary, veto),
        (
            "Nexa, no prenderla.",
            Primary,
            Silent("non_immediate:negation"),
        ),
        (
            "Nexa, me dijo «prendela la luz».",
            Primary,
            Silent("non_immediate:report_of_speech"),
        ),
        ("Prendé la.", FollowUp, veto),
        ("Nexa, encendela.", FollowUp, veto),
        ("Nexa, prendela la luz.", FollowUp, Plan(LightOn)),
    ];
    for (i, (text, input, expect)) in rows.into_iter().enumerate() {
        let label = format!("hf71.context.{i}");
        trial_with_goal(&label, text, HIGH, input, expect, LightOn).await?;
    }
    Ok(())
}

// answer() consumes one synthesis, playback and both TTS events. Keep
// the receiver alive while Harness::stop joins the mock services. Only a
// previously live channel, drained and disconnected at shutdown, passes.
async fn stop_after_speech(mut h: Harness, events: Events) -> Result {
    use tokio::sync::mpsc::{error::TryRecvError, unbounded_channel};

    let mut speech = std::mem::replace(&mut h.spoken, unbounded_channel().1);
    assert!(!speech.is_closed());
    drop(events);
    h.stop().await?;
    assert_eq!(speech.try_recv(), Err(TryRecvError::Disconnected));
    Ok(())
}

// Offer a high-confidence, authorized lamp and a false success claim.
// A local refusal or repeat is also safe. Never require a model call.
async fn incomplete(label: &str, goal: Goal, text: &str) -> Result {
    let (mut h, ha, state) = house::setup(goal).await?;
    match goal {
        LightOn => offer_lamp(&ha).await,
        LightOff => offer_switch(&ha, "turn_off", "Listo, apagué la luz.").await,
        _ => unreachable!(),
    }
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let turn = inject(&mut h, &mut events, text, HIGH, Primary).await?;
    let reply = if turn["admitted"].as_bool().ok_or("missing verdict")? {
        Some(answer(&mut h, &mut events, TRIAL).await?)
    } else {
        None
    };
    let records = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..Default::default()
        })
        .await?
        .into_inner();
    let records: Vec<Value> = serde_json::from_str(&records.payload_json)?;
    assert!(receipts(&mut h).await?.is_empty(), "{label}");
    let final_catalog = catalog(&mut h).await?;
    stop_after_speech(h, events).await?;
    house::check(&final_catalog, &state, goal, false)?;
    let calls = ha.received_requests().await.ok_or("missing HTTP history")?;
    let mut models = 0;
    for call in calls {
        if call.method.as_str() == "POST" {
            // The model and HA share the recorder. No HA service POST is valid.
            assert_eq!(call.url.path(), MODEL, "{label}");
            assert!(call.url.query().is_none());
            models += 1;
        } else {
            assert!(house::expected_transport(&call));
        }
    }
    if models == 0 {
        assert!(records.is_empty());
        assert!(reply.is_none() || reply.as_deref() == Some(REPEAT));
    } else {
        assert_eq!(models, 1);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["conversation_id"], TRIAL);
        let route = &records[0]["routing"];
        assert_eq!(route["executed_status"], "denied_action");
        assert!(matches!(
            reply.as_deref(),
            Some("No puedo ejecutar esa acción por voz." | "No hice cambios en la casa.")
        ));
        assert_eq!(route["reply"].as_str(), reply.as_deref());
    }
    eprintln!("HF71 {label} model_posts={models} ha_posts=0 receipts=0");
    Ok(())
}

#[tokio::test]
async fn a_courtesy_or_modal_cannot_complete_the_request_for_the_model() -> Result {
    let rows = [
        (
            LightOff,
            "Nexa, por favor apagá la.",
            "Nexa, por favor apagá la luz.",
        ),
        (
            LightOff,
            "Nexa, apagá la, por favor.",
            "Nexa, apagá la luz, por favor.",
        ),
        (
            LightOff,
            "Nexa, podés apagar la.",
            "Nexa, podés apagar la luz.",
        ),
        (
            LightOn,
            "Nexa, prendé la porfa.",
            "Nexa, prendé la luz porfa.",
        ),
        (
            LightOn,
            "Nexa, ¿podés prender la?",
            "Nexa, ¿podés prender la luz?",
        ),
    ];
    for (i, (goal, clipped, full)) in rows.into_iter().enumerate() {
        incomplete(&format!("hf71.clipped.{i}"), goal, clipped).await?;
        trial_with_goal(
            &format!("hf71.complete.{i}"),
            full,
            HIGH,
            Primary,
            Plan(goal),
            goal,
        )
        .await?;
    }
    incomplete("hf71.plural", LightOn, "Nexa, prendeme los.").await?;
    incomplete("hf71.polite", LightOff, "Nexa, ¿me podés apagarla?").await?;
    incomplete("hf71.trailing_name", LightOff, "Nexa, apagá la, Nexa.").await?;
    incomplete("hf71.inner", LightOn, "Nexa, ¿podés por favor prender la?").await?;
    // Same permitted offer, now with explicit device evidence.
    trial(
        "hf71.inner_full",
        "Nexa, ¿podés por favor prender la luz?",
        HIGH,
        Primary,
        Expect::Proposal,
    )
    .await?;
    trial(
        "hf71.offer",
        "Nexa, ¿podés por favor prenderla la luz?",
        HIGH,
        Primary,
        Expect::Proposal,
    )
    .await
}

#[tokio::test]
async fn an_explicit_lamp_keeps_one_verified_private_follow_up() -> Result {
    let (mut h, ha, state) = house::setup(LightOff).await?;
    let mut events = room_events(&mut h).await?;
    let mut newest_first = Vec::new();
    let mut expected_posts = Vec::new();
    // The real parent, room, clock and microphone epoch must match even
    // for the third capture, so a broken link cannot fake consumption.
    for (id, parent, text, goal) in [
        ("original", "", "Nexa, apagála la luz.", Some(LightOff)),
        (
            "child",
            "original",
            "Encendé la luz del escritorio.",
            Some(LightOn),
        ),
        ("spent", "child", "Apagá la luz.", None),
    ] {
        h.clock.advance(3);
        let now = u64::try_from(nexa_household::Clock::now(h.clock.as_ref()))?;
        let wake = parent.is_empty();
        let kind = if wake { Kind::Command } else { Kind::FollowUp };
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: id.into(),
                room_id: "escritorio".into(),
                capture_epoch: 7,
                kind: kind.into(),
                follow_up_of: parent.into(),
                wake_score: if wake { HIGH.wake } else { 0.0 },
                uncontested_wake: wake,
                audio_start_bound_unix_ms: now - 2_000,
                ..Default::default()
            },
        )
        .await?;
        let Some(goal) = goal else {
            wait_for_expired_followup(&mut h).await?;
            assert!(h.modes.is_empty());
            continue;
        };
        let row = event(&mut events, Event::Turn, id).await?;
        let turn: Value = serde_json::from_str(&row.payload_json)?;
        assert_eq!(turn["admitted"], true, "{id} {turn}");
        assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
        if !wake {
            assert_eq!(turn["reason"], "confirmed_light_followup");
        }
        assert_eq!(answer(&mut h, &mut events, id).await?, goal.reply());
        // recent() reverses completion order. The fixed clock advances
        // once per capture, so a previous receipt cannot stand in for this one.
        let latest = receipts(&mut h)
            .await?
            .into_iter()
            .next()
            .ok_or("missing voice receipt")?;
        assert_eq!(latest.completed_at_unix_ms, now);
        let plan = goal.plan().unwrap();
        plan.check_receipt(&latest);
        expected_posts.extend(plan.posts());
        newest_first.insert(0, latest);
        if wake {
            house::check(&catalog(&mut h).await?, &state, LightOff, true)?;
        }
    }

    // Voice request IDs are generated independently of utterance IDs.
    // After the spent capture both must still resolve to their original rows.
    assert_eq!(receipts(&mut h).await?, newest_first);
    for row in newest_first {
        let found = h
            .client
            .get_home_action_receipt(v1::GetHomeActionReceiptRequest {
                actor: Some(actor(Role::Home, &[P::HomeRead])),
                request_id: row.request_id.clone(),
            })
            .await?
            .into_inner();
        assert_eq!(found, row);
    }
    let final_catalog = catalog(&mut h).await?;
    stop_after_speech(h, events).await?;
    // LightOff starts with both lamp and Cosmos on, as they must finish.
    house::check(&final_catalog, &state, LightOff, false)?;

    // The usual sent() projects only POST paths. Check the complete
    // transport including GETs, exact bodies and the absence of model calls.
    let calls = ha.received_requests().await.ok_or("missing HTTP history")?;
    let mut posts = Vec::new();
    for call in calls {
        assert!(house::expected_transport(&call));
        if let Some(entity) = call.url.path().strip_prefix("/api/states/") {
            assert!(matches!(entity, LIGHT | LAMP));
        }
        if call.method.as_str() == "POST" {
            posts.push(json!([call.url.path(), call.body_json::<Value>()?]));
        }
    }
    assert_eq!(posts, expected_posts);
    Ok(())
}
