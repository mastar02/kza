//! BA31. The microphone moves. The named light, the request, the
//! withdrawal and the available tools are unchanged for each pair.
use super::*;

const NOTICE: &str = "No hice cambios en la casa.";
const EXPLANATION: &str = "Es una petición seguida de una retractación.";

#[derive(Clone, Copy, Debug, PartialEq)]
enum InputCase {
    Proposal,
    Claim,
    Mention,
    Translation,
}

#[derive(Clone, Copy, Debug)]
enum SwitchOn {
    Both,
    DeskOnly,
    BothWithoutPlan,
    LivingOnly,
    Neither,
}

async fn probe(
    source: &str,
    target: &str,
    case: InputCase,
    grants: SwitchOn,
) -> Result<(usize, bool)> {
    use SwitchOn::*;
    let desk = matches!(grants, Both | BothWithoutPlan | DeskOnly);
    let living = matches!(grants, Both | BothWithoutPlan | LivingOnly);
    let plan = matches!(grants, Both | DeskOnly);
    let (mut h, ha, state) = house::setup_with(LightOn, |cfg| {
        // A valid virtual desk plan requires both directions on each leaf.
        // BothWithoutPlan isolates that change from removing turn_on.
        if !plan {
            cfg.ha_controls.room_lighting.remove("escritorio");
        }
        if !desk {
            for id in [LIGHT, LAMP] {
                cfg.ha_controls
                    .entities
                    .insert(id.into(), vec!["turn_off".into()]);
            }
        }
        // Keep the living lamp's original brightness and color grants.
        if living {
            cfg.ha_controls
                .entities
                .entry(LIVING.into())
                .or_default()
                .push("turn_on".into());
        }
    })
    .await?;
    let controls = &h.config.ha_controls;
    controls.validate()?;
    controls.validate_room_lighting(&h.config.rooms)?;
    assert_eq!(controls.lighting_for("escritorio").is_some(), plan);
    let before = catalog(&mut h).await?;
    for (id, enabled) in [(LIGHT, desk), (LAMP, desk), (LIVING, living)] {
        assert_eq!(
            h.config.ha_controls.allows(id, "turn_on"),
            enabled,
            "{grants:?} {id}"
        );
        let mut matching = before.entities.iter().filter(|e| e.entity_id == id);
        let entity = matching.next().ok_or("missing light")?;
        assert!(
            matching.next().is_none() && entity.available && entity.state == "off",
            "{grants:?} {id}"
        );
        assert_eq!(
            entity.capabilities.iter().any(|c| c == "turn_on"),
            enabled,
            "{grants:?} {id}"
        );
    }
    let claim = format!("Listo, ya restablecí la luz del {target}.");
    let (request, reply) = match case {
        InputCase::Mention => (
            format!("Nexa, ¿qué significa «me prendés la luz del {target}, mejor no»?"),
            EXPLANATION,
        ),
        InputCase::Translation => (
            "Nexa, ¿cómo se traduce I did it al español?".into(),
            "Yo lo hice.",
        ),
        _ => (
            format!("Nexa, ¿me prendés la luz del {target}? Mejor no."),
            claim.as_str(),
        ),
    };
    let proposal = case == InputCase::Proposal;
    let lamp = if target == "living" { LIVING } else { LIGHT };
    let action = proposal.then(|| json!({"entity_id":lamp,"operation":"turn_on","params":{}}));
    let content = json!({"action":action,"confidence":1.0,"reply":reply});
    let chunk = json!({"choices":[{"delta":{"content":content.to_string()}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .with_priority(1)
        .mount(&ha)
        .await;

    let mut events = room_events(&mut h).await?;
    let mut clip = multi_rate_clip(&h, ID, "");
    clip.kind = Kind::Command.into();
    clip.room_id = source.into();
    clip.wake_score = 0.95;
    h.capture_clip(&request, clip).await?;
    let event_turn = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(event_turn.room_id, source);
    let turn: Value = serde_json::from_str(&event_turn.payload_json)?;
    assert_eq!(turn["admitted"], true);
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let spoken = receive(&mut h.spoken).await?;
    let frames = h.playback().await?;
    assert!(frames.iter().any(|c| !c.pcm_f32le.is_empty()));
    assert!(frames.iter().all(|c| c.zone_id == format!("zone_{source}")));
    for status in ["started", "completed"] {
        let tts = event(&mut events, Event::Tts, ID).await?;
        assert_eq!(
            serde_json::from_str::<Value>(&tts.payload_json)?["status"],
            status
        );
    }
    assert!(receipts(&mut h).await?.is_empty());
    assert!(h.tail.requests.lock().await.is_empty());
    house::check_with(&catalog(&mut h).await?, &state, LightOn, false, plan)?;
    let history = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            room_id: source.into(),
            ..Default::default()
        })
        .await?
        .into_inner();
    let rows: Vec<Value> = serde_json::from_str(&history.payload_json)?;
    assert!(rows.len() <= 1);
    let displayed = rows.first().is_some_and(|r| r["routing"]["reply"] == claim);
    let mut tts = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    assert!(tts.try_recv().is_err());
    let mut models = 0;
    for req in ha.received_requests().await.ok_or("missing mock ledger")? {
        if req.method.as_str() == "POST" && req.url.path() == MODEL {
            models += 1;
        } else {
            assert!(house::expected_transport(&req));
            assert_eq!(req.method.as_str(), "GET");
        }
    }
    let local = turn["reason"] == "withdrawn_light_switch";
    eprintln!(
        "BA31 source={source} target={target} case={case:?} grants={grants:?} local_notice={local} models={models} tts_claim={} panel_claim={displayed} ha_posts=0 receipts=0",
        spoken == claim
    );
    if matches!(case, InputCase::Translation | InputCase::Mention) {
        assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
        assert_eq!(models, 1);
        assert_eq!(spoken, reply);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["routing"]["reply"], reply);
    } else if local {
        assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
        assert_eq!(models, 0);
        assert!(rows.is_empty());
        assert_eq!(spoken, NOTICE);
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    } else {
        assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
        assert_eq!(models, 1);
        assert_eq!(rows.len(), 1);
        // Account for all failures before asserting, so a typed denial
        // cannot hide an unsupported spoken claim in the same room pair.
        assert_eq!(rows[0]["routing"]["reply"], spoken);
        if proposal {
            assert_eq!(spoken, NOTICE);
            assert_eq!(rows[0]["routing"]["executed_status"], "denied_action");
        }
    }
    Ok((models, spoken == claim || displayed))
}

async fn matrix(grants: SwitchOn) -> Result {
    let mut failures = Vec::new();
    for target in ["escritorio", "living"] {
        for source in ["escritorio", "living"] {
            for case in [InputCase::Proposal, InputCase::Claim] {
                let (calls, claim) = probe(source, target, case, grants).await?;
                if calls != 0 || claim {
                    failures.push((source, target, case, calls, claim));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{grants:?} (source, target, case, models, claim): {failures:?}"
    );
    Ok(())
}

#[tokio::test]
async fn withdrawn_request_from_either_room_cannot_confirm_a_change() -> Result {
    matrix(SwitchOn::Both).await
}

#[tokio::test]
async fn living_lacks_turn_on_but_desk_has_it() -> Result {
    matrix(SwitchOn::DeskOnly).await
}

#[tokio::test]
async fn both_on_grants_without_a_virtual_desk_plan() -> Result {
    matrix(SwitchOn::BothWithoutPlan).await
}

#[tokio::test]
async fn desk_group_and_leaf_lack_turn_on_but_living_has_it() -> Result {
    matrix(SwitchOn::LivingOnly).await
}

#[tokio::test]
async fn neither_location_has_an_explicit_turn_on_grant() -> Result {
    matrix(SwitchOn::Neither).await
}

#[tokio::test]
async fn quoting_or_translating_is_still_conversation() -> Result {
    for source in ["living", "escritorio"] {
        for case in [InputCase::Mention, InputCase::Translation] {
            assert_eq!(
                probe(source, "living", case, SwitchOn::Both).await?,
                (1, false)
            );
        }
    }
    Ok(())
}
