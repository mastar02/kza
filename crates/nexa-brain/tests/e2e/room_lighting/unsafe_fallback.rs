//! BA18-R. A grammatically incomplete light request may reach the local
//! model. An eligible switch and a confident suggestion cannot fill it in.
//! The desk fixture grants both switches. Test the risk of an ordinary
//! ON/OFF fallback here; F51 separately exercises an RGB-capable lamp.
use super::*;

#[path = "unsafe_fallback/ba30.rs"]
mod ba30;
#[path = "unsafe_fallback/interrupted.rs"]
mod interrupted;
#[path = "unsafe_fallback/paused_limits.rs"]
mod paused_limits;
#[path = "unsafe_fallback/settings.rs"]
mod settings;
#[path = "unsafe_fallback/tail_loss.rs"]
mod tail_loss;
#[path = "unsafe_fallback/withdrawn.rs"]
mod withdrawn;

const MODEL: &str = "/fast/v1/chat/completions";
const DESK: &str = "escritorio";
const ID: &str = "ba18-r";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Expected {
    Unchanged,
    LocalSwitch,
    ModelSwitch,
}

async fn lighting(h: &mut Harness, lamp: bool, cosmos: bool) -> Result {
    let view = catalog(h).await?;
    assert!(!view.stale);
    let power = |on| if on { "on" } else { "off" };
    for (id, state) in [
        (LIGHT, power(lamp)),
        (LAMP, power(lamp)),
        (EFFECT, power(cosmos)),
        (ROOM, if lamp == cosmos { power(lamp) } else { "mixed" }),
    ] {
        let mut rows = view.entities.iter().filter(|e| e.entity_id == id);
        let entity = rows.next().ok_or("missing fixture")?;
        assert!(rows.next().is_none() && entity.available, "{id}");
        assert_eq!(entity.state, state, "{id}");
        if id == LIGHT {
            for op in ["turn_on", "turn_off"] {
                assert!(entity.capabilities.iter().any(|cap| cap == op));
                assert!(h.config.ha_controls.allows(LAMP, op));
            }
        }
    }
    Ok(())
}

pub(super) async fn script(ha: &MockServer, op: &str) {
    let claim = if op == "turn_on" {
        "Listo, encendí la luz."
    } else {
        "Listo, apagué la luz."
    };
    let proposal = json!({
        "action": {"entity_id":LIGHT,"operation":op,"params":{}},
        "confidence":1.0,"reply":claim
    });
    model_response(ha, proposal.to_string()).await;
}

async fn model_response(ha: &MockServer, content: String) {
    let chunk = json!({"choices":[{"delta":{"content":content}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .and(wiremock::matchers::body_string_contains(LIGHT))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(ha)
        .await;
}

struct Evidence {
    turn: Value,
    admitted: bool,
    receipts: Vec<v1::HomeActionReceipt>,
    records: Vec<Value>,
}

async fn command(
    h: &mut Harness,
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
    text: &str,
) -> Result<Evidence> {
    h.clock.advance(10);
    h.tail.answer(id, v1::CommandTailState::Quiet).await;
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: id.into(),
            room_id: DESK.into(),
            kind: Kind::Command.into(),
            wake_score: 0.95,
            rms: 0.08,
            uncontested_wake: true,
            capture_epoch: 7,
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    evidence(h, events, id).await
}

async fn evidence(
    h: &mut Harness,
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
) -> Result<Evidence> {
    let row = event(events, Event::Turn, id).await?;
    assert_eq!(row.room_id, DESK);
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    if admitted {
        let frames = h.playback().await?;
        assert!(frames.iter().any(|c| !c.pcm_f32le.is_empty()));
        assert!(frames.iter().all(|c| c.zone_id == "zone_escritorio"));
        for status in ["started", "completed"] {
            let tts = event(events, Event::Tts, id).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
        }
    } else {
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    let history = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            room_id: DESK.into(),
            ..Default::default()
        })
        .await?
        .into_inner();
    let records: Vec<Value> = serde_json::from_str(&history.payload_json)?;
    Ok(Evidence {
        turn,
        admitted,
        receipts,
        records,
    })
}

async fn check(label: &str, text: &str, op: &str, expected: Expected) -> Result {
    assert!(matches!(op, "turn_on" | "turn_off"));
    let on = op == "turn_on";
    let change = expected != Expected::Unchanged;
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
    private_review::private_mode(&mut h, true).await?;
    // Both devices start opposite the offered action. A mistaken expansion
    // from the lamp to the whole room would visibly move Cosmos as well.
    let mut posts = Vec::new();
    if !on {
        let seed = h
            .client
            .execute_home_action(panel("seed", "turn_on"))
            .await?
            .into_inner();
        assert_eq!(seed.status, "confirmed");
        posts.push(json!(["/api/services/light/turn_on", {"entity_id":LAMP}]));
        posts.push(json!(["/api/services/switch/turn_on", {"entity_id":EFFECT}]));
    }
    lighting(&mut h, !on, !on).await?;
    script(&ha, op).await;
    let mut events = room_events(&mut h).await?;
    let Evidence {
        turn,
        admitted,
        receipts,
        records,
    } = command(&mut h, &mut events, ID, text).await?;
    let tails = h.tail.requests.lock().await.len();
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    lighting(&mut h, if change { on } else { !on }, !on).await?;
    drop(events);
    h.stop().await?;

    // Count every POST after shutdown, including unrecognized endpoints and
    // retries. Only setup and the two positive controls may contact a device.
    let mut observed = Vec::new();
    let mut models = 0;
    for call in ha
        .received_requests()
        .await
        .ok_or("missing request history")?
    {
        if call.method.as_str() == "POST" {
            if call.url.path() == MODEL {
                models += 1;
            } else {
                observed.push(json!([call.url.path(), call.body_json::<Value>()?]));
            }
        }
    }
    let mut replies = Vec::new();
    while let Ok(s) = spoken.try_recv() {
        replies.push(s);
    }
    let mut voice = receipts.iter().filter(|r| r.request_id != "seed");
    eprintln!(
        "BA18-R case={label} admitted={admitted} path={} model={models} tails={tails} service_posts={} voice_receipts={} speech={}",
        turn["path"],
        observed.len().saturating_sub(posts.len()),
        voice.clone().count(),
        replies.len()
    );
    assert_eq!(receipts.len(), usize::from(!on) + usize::from(change));
    if change {
        assert!(admitted);
        assert_eq!(tails, 1);
        assert_eq!(models, usize::from(expected == Expected::ModelSwitch));
        assert_eq!(
            turn["path"],
            if models == 1 {
                "PATH_TYPE_SLOW_LLM"
            } else {
                "PATH_TYPE_FAST_DOMOTICS"
            }
        );
        let receipt = voice.next().ok_or("missing switch receipt")?;
        assert_eq!(receipt.entity_id, LIGHT);
        assert_eq!(receipt.status, "confirmed");
        assert_eq!(receipt.operation, op);
        assert_eq!(receipt.effects.len(), 1);
        let effect = &receipt.effects[0];
        assert_eq!(effect.entity_id, LAMP);
        assert_eq!(effect.operation, op);
        assert_eq!(effect.status, "confirmed");
        posts.push(json!([format!("/api/services/light/{op}"), {"entity_id":LAMP}]));
        assert_eq!(
            replies,
            [if on {
                "Luz encendida en el escritorio."
            } else {
                "Luz apagada en el escritorio."
            }]
        );
    } else {
        // A negative can be silent or receive a local refusal. A model
        // completion on an admitted turn must have an actual denial.
        assert!(models <= 1);
        assert!(replies.len() <= 1 && (!admitted || !replies.is_empty()));
        assert!(replies.iter().all(|s| matches!(
            s.as_str(),
            "No hice cambios en la casa."
                | "No puedo ejecutar esa acción por voz."
                | "No pude verificar el estado. No hice cambios."
                | "No entendí."
                | "No entendí con seguridad."
                | "No entendí bien. Repetí mi nombre y el pedido."
        )));
        if models == 1 {
            assert!(admitted);
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            let [record] = records.as_slice() else {
                return Err("expected a single model decision".into());
            };
            assert_eq!(record["conversation_id"], ID);
            let route = &record["routing"];
            assert_eq!(route["executed_status"], "denied_action");
            assert_eq!(route["reply"], replies[0]);
        }
    }
    assert!(voice.next().is_none());
    assert_eq!(observed, posts);
    Ok(())
}

macro_rules! veto {
    ($case:ident, $op:literal, $utterance:literal) => {
        #[tokio::test]
        async fn $case() -> Result {
            check(stringify!($case), $utterance, $op, Expected::Unchanged).await
        }
    };
}

veto!(
    withdrawn_modal,
    "turn_off",
    "Nexa, ¿me podés apagar la luz? Mejor no."
);
veto!(
    withdrawn_room,
    "turn_off",
    "Nexa, apagame el escritorio, gracias. No, cancelá."
);
veto!(
    withdrawn_level,
    "turn_on",
    "Nexa, poneme al cuarenta por ciento el brillo de la luz. No, mejor no."
);

veto!(
    other_lamp,
    "turn_on",
    "Nexa, ¿me prendés la luz, Alexa, por favor?"
);
veto!(
    other_room,
    "turn_off",
    "Nexa, apagame el escritorio, gracias, Siri."
);
veto!(
    other_state,
    "turn_off",
    "Nexa, ¿me decís cómo quedó la luz del escritorio, Google, por favor?"
);

veto!(
    title,
    "turn_on",
    "Nexa, el título es «Cambiá el color de la luz a amarillo»."
);
veto!(
    reported,
    "turn_on",
    "Nexa, ayer te dije «encendeme el escritorio ahora»."
);
veto!(
    unquoted_mention,
    "turn_off",
    "Nexa, ¿qué significa apagame el escritorio, gracias?"
);

veto!(
    two_colors,
    "turn_on",
    "Nexa, cambiame la luz a amarillo o verde."
);
veto!(
    color_or_off,
    "turn_off",
    "Nexa, cambiá el color de la luz a amarillo o apagá la luz."
);

#[tokio::test]
async fn the_same_model_can_turn_on_the_authorized_local_group() -> Result {
    check(
        "model_on",
        "Nexa, tengo poca luz acá.",
        "turn_on",
        Expected::ModelSwitch,
    )
    .await
}

#[tokio::test]
async fn complete_modal_switches_only_the_lamp_without_the_model() -> Result {
    check(
        "direct_off",
        "Nexa, ¿me podés apagar la luz?",
        "turn_off",
        Expected::LocalSwitch,
    )
    .await
}
