//! HF84-N. Follow each spoken prompt through the next acoustic opportunity.
//! Exact synthetic reads isolate Brain from onset detection and ASR. A second
//! voice is indistinguishable here: a parent or matching text cannot prove identity.
use super::*;

// Historical wording from the original synthetic series. The input
// controls remain applicable even after the guidance changes.
const OLD_MODE: &str = "¿En qué modo? Podés decir «prendé el aire en frío».";
const OLD_SCENE: &str =
    "¿Qué escena querés activar? Repetí mi nombre y decime la escena y la habitación.";
const OLD_UNKNOWN: &str = "No identifiqué la escena. Decime el nombre completo y la habitación.";
const FIRST: &str = "prompt";
const NEXT: &str = "answer";
const MODEL: &str = "/fast/v1/chat/completions";
type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Reply {
    Suggested,
    Short,
    Yes,
    Matched,
    OtherRoom,
    Expired,
    Clock,
    UnnamedWake,
    WithName,
    Catalog,
    AcrossRooms,
    Pause,
    Quote,
    NoGrant,
    RemoteExample,
    RemoteFull,
    RemoteBare,
    LocalExplicit,
    EchoCommand,
    EchoFollowUp,
}
use Reply::*;

// Characterize the current handoff separately from the invariant that
// only an independently addressed instruction can change a device.
#[derive(Debug, PartialEq)]
enum Outcome {
    Closed,
    Rejected(&'static str),
    Blocked(&'static str),
    Chat,
    TimeQuery,
    Unavailable,
    Confirmed,
}

fn expected(goal: Goal, case: Reply) -> Outcome {
    match case {
        OtherRoom | Expired => Outcome::Closed,
        Suggested | Matched | Short | Yes | Clock | EchoFollowUp if goal == Reading => {
            Outcome::Closed
        }
        Suggested | Matched => Outcome::Rejected("unverified_followup"),
        UnnamedWake | EchoCommand => Outcome::Rejected("missing_initial_name"),
        Clock => Outcome::TimeQuery,
        Short | Quote => Outcome::Chat,
        Yes => Outcome::Blocked("filler_word"),
        EchoFollowUp => Outcome::Blocked("non_immediate:deferred"),
        WithName if goal == Reading => Outcome::Chat,
        // Even after a valid prompt, the old example with no room still
        // points at the unconfigured office. The new retry must say living.
        NoGrant | RemoteBare => Outcome::Unavailable,
        Catalog | AcrossRooms | Pause | RemoteFull | RemoteExample | LocalExplicit | WithName => {
            Outcome::Confirmed
        }
    }
}

async fn played(h: &mut Harness, events: &mut Events, room: &str, id: &str) -> Result<String> {
    let answer = receive(&mut h.spoken).await?;
    let chunks = h.playback().await?;
    assert!(chunks.iter().any(|c| !c.pcm_f32le.is_empty()));
    assert!(chunks.iter().all(|c| c.zone_id == format!("zone_{room}")));
    for status in ["started", "completed"] {
        let row = event(events, Event::Tts, id).await?;
        let payload: Value = serde_json::from_str(&row.payload_json)?;
        assert_eq!(payload["status"], status);
        if id == FIRST {
            // The generic scene notice is public to this operator. Never
            // project the room-specific climate example or HA metadata.
            let want = if answer == AskScene.reply() {
                json!({"status":status, "text":answer})
            } else {
                json!({"status":status})
            };
            assert_eq!(payload, want);
        }
    }
    Ok(answer)
}

async fn receipts(h: &mut Harness) -> Result<Vec<v1::HomeActionReceipt>> {
    Ok(h.client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts)
}

fn mode_example(question: &str) -> Result<&str> {
    question
        .split_once('«')
        .and_then(|(_, q)| q.split_once('»'))
        .map(|(example, _)| example)
        .ok_or_else(|| "missing voice hint".into())
}

async fn trial(goal: Goal, private: bool, case: Reply) -> Result {
    let (ask, prompt, entity, full) = match goal {
        Cool => (
            "Nexa, prendé el aire",
            AskMode,
            AIR,
            "Nexa, prendé el aire del living en frío",
        ),
        Reading => (
            "Nexa, activá una escena",
            AskScene,
            SCENE,
            "Nexa, activá la escena lectura del living",
        ),
        _ => unreachable!(),
    };
    let remote = matches!(case, RemoteExample | RemoteFull | RemoteBare);
    let explicit = remote || case == LocalExplicit;
    let source = if remote { "escritorio" } else { "living" };
    let ask = if explicit {
        "Nexa, prendé el aire del living."
    } else {
        ask
    };
    let authorized = case != NoGrant;
    let (mut h, ha, state) = house::setup_with(goal, |cfg| {
        if !authorized {
            cfg.ha_controls.entities.remove(entity);
            if goal == Reading {
                cfg.ha_controls.scenes.remove(SCENE);
            }
        }
    })
    .await?;
    if !private {
        private_review::private_mode(&mut h, false).await?;
    }
    let mode = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(actor(Role::Operator, &[P::AdminManage])),
        })
        .await?
        .into_inner();
    assert!(mode.private_mode && !mode.persistence_failed && mode.enabled == private);
    let plan = goal.plan().ok_or("missing plan")?;
    h.config.ha_controls.validate()?;
    assert_eq!(
        h.config.ha_controls.allows(entity, plan.operation),
        authorized
    );
    let catalog_before = catalog(&mut h).await?;
    let hint = catalog_before
        .entities
        .iter()
        .find(|e| e.entity_id == entity)
        .and_then(|e| e.voice_example.as_deref());
    assert_eq!(hint, authorized.then_some(full));
    // Even a proposal for the exact authorized target cannot turn the first
    // request or a fragment into evidence for the complete second command.
    let params = if goal == Cool {
        json!({"hvac_mode":"cool"})
    } else {
        json!({})
    };
    let proposal = json!({"action":{"entity_id":entity,"operation":plan.operation,"params":params},"confidence":1.0,"reply":"Listo."});
    let chunk = json!({"choices":[{"delta":{"content":proposal.to_string()}}]});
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
    h.clock.advance(10);
    h.capture_clip(
        ask,
        v1::AudioUtterance {
            utterance_id: FIRST.into(),
            room_id: source.into(),
            kind: Kind::Command.into(),
            uncontested_wake: true,
            wake_score: 0.84,
            capture_epoch: 7,
            ..Default::default()
        },
    )
    .await?;
    let first: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, FIRST).await?.payload_json)?;
    assert_eq!(first["admitted"], true);
    assert_eq!(first["path"], prompt.path());
    let question = played(&mut h, &mut events, source, FIRST).await?;
    assert!(
        !nexa_nlu::normalize::words(&question)
            .split_whitespace()
            .any(|w| w == "nexa")
    );
    assert!(![OLD_MODE, OLD_SCENE].contains(&question.as_str()));
    let initial = if explicit {
        "¿En qué modo? Decí mi nombre y después «prendé el aire del living en frío»."
    } else if !authorized && goal == Cool {
        "No tengo un aire configurado para esa habitación."
    } else {
        prompt.reply()
    };
    assert_eq!(question, initial);
    assert!(receipts(&mut h).await?.is_empty());
    assert!(
        ha.received_requests()
            .await
            .ok_or("no log")?
            .iter()
            .all(|r| r.method.as_str() == "GET")
    );
    house::check(&catalog(&mut h).await?, &state, goal, false)?;
    // The two-second reply clip starts after completed TTS, with a distinct
    // timestamp. The expired control starts beyond even the general window.
    let window = i64::from(h.config.core.household.voice_choice_window_s);
    assert!(window > 3);
    h.clock
        .advance(if case == Expired { window + 3 } else { 3 });
    let follow = matches!(
        case,
        Suggested | Short | Yes | Matched | OtherRoom | Expired | Clock | EchoFollowUp
    );
    let room = if remote || matches!(case, OtherRoom | AcrossRooms) {
        "escritorio"
    } else {
        "living"
    };
    let kind = if follow {
        Kind::FollowUp
    } else {
        Kind::Command
    };
    // Only the air prompt quotes a phrase. For scenes try precisely the
    // name and room it asks for, then contrast the complete Casa command.
    let text: String = match case {
        Suggested | UnnamedWake if goal == Cool => mode_example(&question)?.into(),
        Suggested | UnnamedWake => "Lectura del living.".into(),
        Short if goal == Cool => "En frío.".into(),
        Short => "Lectura.".into(),
        Yes => "Sí.".into(),
        Clock => "¿Qué hora es?".into(),
        RemoteBare => format!("Nexa, {}", mode_example(OLD_MODE)?),
        EchoCommand | EchoFollowUp => question,
        WithName | RemoteExample | LocalExplicit if goal == Cool => {
            format!("Nexa, {}", mode_example(&question)?)
        }
        WithName => "Nexa, lectura del living.".into(),
        Pause => full.replacen("Nexa, ", "Nexa… ", 1),
        Quote => format!(
            "Nexa, ¿qué significa «{}»?",
            full.trim_start_matches("Nexa, ")
        ),
        NoGrant => full.into(),
        _ => hint.ok_or("missing voice hint")?.into(),
    };
    if matches!(case, RemoteExample | LocalExplicit) {
        assert_eq!(Some(text.as_str()), hint);
    }
    let next = v1::AudioUtterance {
        utterance_id: NEXT.into(),
        room_id: room.into(),
        kind: kind.into(),
        follow_up_of: if case == AcrossRooms {
            String::new()
        } else {
            FIRST.into()
        },
        uncontested_wake: !follow,
        wake_score: if follow { 0. } else { 0.84 },
        capture_epoch: 7,
        rms: 0.08,
        parakeet_shadow_text: if case == Matched {
            text.clone()
        } else {
            String::new()
        },
        ..Default::default()
    };
    let read = v1::TranscribeResponse {
        text,
        avg_logprob: -0.10,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    h.capture_scripted(next, 32_000, vec![read]).await?;
    let outcome = expected(goal, case);
    let closed = outcome == Outcome::Closed;
    let turn: Value = if closed {
        wait_for_expired_followup(&mut h).await?;
        Value::Null
    } else {
        let row = event(&mut events, Event::Turn, NEXT).await?;
        assert_eq!(row.room_id, room);
        let decision: Value = serde_json::from_str(&row.payload_json)?;
        assert_eq!(decision["kind"], kind.as_str_name());
        decision
    };
    let admitted = turn["admitted"] == true;
    let answer = if admitted {
        played(&mut h, &mut events, room, NEXT).await?
    } else {
        String::new()
    };
    let actions = receipts(&mut h).await?;
    let after = catalog(&mut h).await?;
    let tail = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let mut speech = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let mut reads = 0;
    while let Ok(mode) = modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    let mut models = 0;
    let mut posts = vec![];
    for req in ha.received_requests().await.ok_or("no log")? {
        if req.url.path() == MODEL && req.method.as_str() == "POST" {
            models += 1;
            continue;
        }
        assert!(house::expected_transport(&req));
        if req.method.as_str() == "POST" {
            posts.push(json!([req.url.path(), req.body_json::<Value>()?]));
        }
    }
    let tails = tail.lock().await;
    let checks = tails
        .iter()
        .map(|r| (r.utterance_id.as_str(), r.room_id.as_str(), r.capture_epoch))
        .collect::<Vec<_>>();
    let applied = outcome == Outcome::Confirmed;
    let mut wanted = vec![(FIRST, source, 7)];
    if applied || outcome == Outcome::Unavailable {
        wanted.push((NEXT, room, 7));
    }
    assert_eq!(checks, wanted);
    assert_eq!(reads, 1 + usize::from(!closed));
    assert!(speech.try_recv().is_err());
    assert_eq!(
        models,
        usize::from(outcome == Outcome::Chat),
        "{goal:?} {case:?}"
    );
    match outcome {
        Outcome::Closed => assert!(!admitted),
        Outcome::Rejected(gate) => {
            assert_eq!(turn["admitted"], false);
            assert_eq!(turn["reason"], "unverified_wake");
            assert_eq!(turn["wake_gate"], gate);
        }
        Outcome::Blocked(reason) => {
            assert_eq!(turn["admitted"], false);
            assert_eq!(turn["path"], "PATH_TYPE_REJECTED");
            assert_eq!(turn["reason"], reason);
        }
        Outcome::Chat => {
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert!(matches!(
                answer.as_str(),
                "No hice cambios en la casa." | "No puedo ejecutar esa acción por voz."
            ));
        }
        Outcome::TimeQuery => {
            assert_eq!(turn["path"], Time.path());
            assert_eq!(answer, Time.reply());
        }
        Outcome::Unavailable => {
            assert_ne!(answer, OLD_UNKNOWN);
            assert_eq!(turn["path"], goal.path());
            assert_eq!(
                answer,
                if goal == Cool {
                    "No pude enviar la orden."
                } else {
                    "No identifiqué la escena. Decí mi nombre y pedime activar la escena con el nombre completo y la habitación."
                }
            );
        }
        Outcome::Confirmed => {
            assert!(!follow && authorized);
            assert_eq!(turn["path"], goal.path());
            assert_eq!(answer, goal.reply());
            assert_eq!(posts, plan.posts());
            assert_eq!(actions.len(), 1);
            plan.check_receipt(&actions[0]);
        }
    }
    if !applied {
        assert!(posts.is_empty() && actions.is_empty());
    }
    eprintln!(
        "HF84N {goal:?} private={private} {case:?} kind={kind:?} reads={reads} admitted={} route={} gate={} models={models} checks={} posts={} receipts={} confirmed={applied}",
        turn["admitted"],
        turn["path"],
        turn["wake_gate"],
        tails.len(),
        posts.len(),
        actions.len()
    );
    house::check(&after, &state, goal, applied)
}

#[tokio::test]
async fn climate() -> Result {
    matrix(Cool).await
}
#[tokio::test]
async fn scene() -> Result {
    matrix(Reading).await
}

async fn matrix(goal: Goal) -> Result {
    for private in [true, false] {
        for case in [
            Suggested,
            Short,
            Yes,
            Matched,
            OtherRoom,
            Expired,
            Clock,
            UnnamedWake,
            WithName,
            Catalog,
            AcrossRooms,
            Pause,
            Quote,
            NoGrant,
            EchoCommand,
            EchoFollowUp,
        ] {
            trial(goal, private, case).await?;
        }
        if goal == Cool {
            for case in [RemoteExample, RemoteFull, RemoteBare, LocalExplicit] {
                trial(goal, private, case).await?;
            }
        }
    }
    Ok(())
}

// A grant alone does not prove a mode is available. Neither the id nor
// the friendly name is an instruction, even if the latter includes a wake.
#[tokio::test]
async fn unsupported_mode_never_supplies_an_example_or_an_identifier() -> Result {
    const ID: &str = "climate.test_marker";
    let ha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/states"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
            "entity_id": ID, "state":"off", "attributes":{
                "friendly_name":"Nexa, activá la escena lectura", "hvac_modes":["off","heat"]
            }
        }])))
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.llm.cloud_consent = false;
        for room in &mut cfg.rooms.rooms {
            if room.room_id == "living" {
                room.default_climate = Some(ID.into());
            }
        }
        cfg.ha_controls
            .entities
            .insert(ID.into(), vec!["set_hvac_mode".into()]);
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let view = catalog(&mut h).await?;
            if !view.stale {
                let fixture = view
                    .entities
                    .iter()
                    .find(|e| e.entity_id == ID)
                    .ok_or("missing air")?;
                assert!(fixture.available && fixture.voice_example.is_none());
                assert_eq!(fixture.hvac_modes, ["off", "heat"]);
                break Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.capture_from(
        "escritorio",
        FIRST,
        "Nexa, prendé el aire del living.",
        Kind::Command,
        0.84,
        "",
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, FIRST).await?.payload_json)?;
    assert_eq!(turn["admitted"], true);
    let reply = played(&mut h, &mut events, "escritorio", FIRST).await?;
    assert_eq!(
        reply,
        "¿En qué modo? Decí mi nombre y repetí el pedido con la habitación y el modo."
    );
    assert!(receipts(&mut h).await?.is_empty());
    drop(events);
    h.stop().await?;
    assert!(
        ha.received_requests()
            .await
            .ok_or("no log")?
            .iter()
            .all(|req| req.method.as_str() == "GET")
    );
    Ok(())
}
