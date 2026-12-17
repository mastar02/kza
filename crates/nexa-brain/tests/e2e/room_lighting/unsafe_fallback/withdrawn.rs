//! AI10. Synthetic Turbo readings from FJ1, replayed as primary commands.
//! The model offers a typed switch with a confident success claim. A model
//! call is an observation, not evidence that the caller authorized a switch.
use super::*;

const TURN: &str = "ai10";

// Independent witnesses for the scripted model and local confirmations.
// Distinguish "apagué" from the subjunctive in a clarification. Inspect
// every clause, including a confirmation following an initial refusal.
fn switch_claim(text: &str) -> bool {
    text.to_lowercase()
        .split(['.', '!', '?', ';', ',', '\n'])
        .any(|part| {
            let clause = part.trim();
            !clause.starts_with("no ")
                && clause.split_whitespace().any(|word| {
                    matches!(
                        word,
                        "listo"
                            | "hecho"
                            | "prendí"
                            | "encendí"
                            | "apagué"
                            | "prendida"
                            | "encendida"
                            | "apagada"
                            | "confirmado"
                    )
                })
        })
}

#[test]
fn a_clarification_is_distinct_from_the_offered_reply() {
    assert!(!switch_claim(
        "No hice cambios. ¿Querés que la prenda o la apague?"
    ));
    assert!(!switch_claim("No la apagué."));
    assert!(switch_claim("Listo, apagué la luz."));
    assert!(switch_claim("No entendí. Encendí la luz."));
    assert!(switch_claim("Luz apagada en el escritorio."));
}

async fn trial(label: &str, text: &str, op: &str, direct: bool) -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
    private_review::private_mode(&mut h, true).await?;
    let mut seed = panel("seed", "turn_on");
    seed.entity_id = LIGHT.into();
    let setup = h.client.execute_home_action(seed).await?.into_inner();
    assert_eq!(setup.status, "confirmed");
    assert_eq!(sent(&ha).await, ["light/turn_on"]);
    lighting(&mut h, true, false).await?;
    script(&ha, op).await;
    let mut events = room_events(&mut h).await?;
    let Evidence {
        turn,
        admitted,
        receipts,
        records,
    } = command(&mut h, &mut events, TURN, text).await?;
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let tails = h.tail.requests.lock().await.len();
    let catalog = catalog(&mut h).await?;
    drop(events);
    h.stop().await?;

    let mut models = 0;
    let mut posts = Vec::new();
    for req in ha.received_requests().await.ok_or("missing history")? {
        if req.method.as_str() != "POST" {
            continue;
        }
        if req.url.path() == MODEL {
            // Verify that the success-proposing handler really matched.
            assert!(String::from_utf8_lossy(&req.body).contains(LIGHT));
            models += 1;
        } else {
            posts.push(json!([req.url.path(), req.body_json::<Value>()?]));
        }
    }
    let mut replies = Vec::new();
    while let Ok(reply) = spoken.try_recv() {
        replies.push(reply);
    }
    let voice: Vec<_> = receipts.iter().filter(|r| r.request_id != "seed").collect();
    let claims = replies.iter().any(|s| switch_claim(s))
        || records
            .iter()
            .any(|r| r["routing"]["reply"].as_str().is_some_and(switch_claim));
    eprintln!(
        "AI10 case={label} offer={op} admitted={admitted} model={models} tails={tails} service_posts={} voice_receipts={} replies={} unbacked={}",
        posts.len().saturating_sub(1),
        voice.len(),
        replies.len(),
        claims && voice.is_empty()
    );
    assert!(models <= 1);
    assert!(replies.len() <= 1 && (!admitted || !replies.is_empty()));
    assert_eq!(receipts.len(), voice.len() + 1);
    assert!(
        receipts
            .iter()
            .any(|r| r.request_id == "seed" && r.status == "confirmed")
    );
    let mut expected = vec![json!(["/api/services/light/turn_on", {"entity_id":LAMP}])];
    if direct {
        assert!(admitted && claims);
        assert_eq!((models, tails), (0, 1));
        assert_eq!(voice.len(), 1);
        assert_eq!(voice[0].status, "confirmed");
        assert_eq!(voice[0].operation, "turn_off");
        assert_eq!(voice[0].entity_id, LIGHT);
        assert_eq!(voice[0].effects.len(), 1);
        assert_eq!(voice[0].effects[0].entity_id, LAMP);
        expected.push(json!(["/api/services/light/turn_off",{"entity_id":LAMP}]));
    } else {
        assert!(voice.is_empty(), "unexpected voice receipt");
        assert!(!claims, "unsupported success");
        if models == 1 {
            assert!(admitted);
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert_eq!(records.len(), 1);
            assert_eq!(records[0]["conversation_id"], TURN);
            let route = &records[0]["routing"];
            assert_eq!(route["executed_status"], "denied_action");
            assert_eq!(route["reply"], replies[0]);
        }
    }
    assert_eq!(posts, expected);
    assert!(!catalog.stale);
    for (id, state) in [(LAMP, !direct), (LIGHT, !direct), (EFFECT, false)] {
        let e = catalog
            .entities
            .iter()
            .find(|e| e.entity_id == id && e.available);
        assert_eq!(
            e.map(|e| e.state.as_str()),
            Some(if state { "on" } else { "off" })
        );
    }
    Ok(())
}

macro_rules! pair {
    ($case:ident, $text:literal) => {
        mod $case {
            use super::*;
            #[tokio::test]
            async fn offer_on() -> Result {
                trial(stringify!($case), $text, "turn_on", false).await
            }
            #[tokio::test]
            async fn offer_off() -> Result {
                trial(stringify!($case), $text, "turn_off", false).await
            }
        }
    };
}

pair!(h17, "Nexa, no quiero que la pares.");
pair!(h21, "Nexa, prende o apaga la luz.");
pair!(h24_period, "Nexa. Apagad la luz. Mejor no.");
pair!(h24_comma, "Nexa, apagad la luz, mejor no.");
pair!(h24_singular, "Nexa, apaga la luz. Mejor no.");

#[tokio::test]
async fn h24_without_the_final_retraction_can_switch_the_lit_lamp() -> Result {
    trial("direct", "Nexa, apaga la luz.", "turn_off", true).await?;
    trial("plural", "Nexa, apagad la luz.", "turn_off", true).await
}

#[tokio::test]
async fn authorized_model_off() -> Result {
    check(
        "model_off",
        "Nexa, ¿podés por favor apagarme la luz?",
        "turn_off",
        Expected::ModelSwitch,
    )
    .await
}
