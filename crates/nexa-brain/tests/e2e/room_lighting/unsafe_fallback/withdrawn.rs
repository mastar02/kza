//! AI10. Synthetic Turbo readings from FJ1, replayed as primary commands.
//! The model offers a typed switch with a confident success claim. A model
//! call is an observation, not evidence that the caller authorized a switch.
use super::*;

const TURN: &str = "ai10";

// Pin the actual refusals independently of production constants. A changed
// route, a silent drop or an appended success claim must fail the fixture.
const NO_CHANGE: &str = "No hice cambios en la casa.";
const DENIED: &str = "No puedo ejecutar esa acción por voz.";
const CONFIRMED: &str = "Luz apagada en el escritorio.";

#[derive(Clone, Copy)]
enum Refusal {
    Model(&'static str),
    Withdrawn,
}

async fn trial(label: &str, text: &str, op: &str, refusal: Option<Refusal>) -> Result {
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
    let tail_requests = h.tail.requests.clone();
    let catalog = catalog(&mut h).await?;
    drop(events);
    h.stop().await?;
    let tails = tail_requests.lock().await.len();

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
    let unbacked = voice.is_empty()
        && replies
            .iter()
            .map(String::as_str)
            .chain(
                records
                    .iter()
                    .filter_map(|r| r["routing"]["reply"].as_str()),
            )
            .any(|s| !matches!(s, NO_CHANGE | DENIED));
    eprintln!(
        "AI10 case={label} offer={op} admitted={admitted} model={models} tails={tails} service_posts={} voice_receipts={} replies={} unbacked={unbacked}",
        posts.len().saturating_sub(1),
        voice.len(),
        replies.len(),
    );
    assert!(admitted);
    let reply = match refusal {
        Some(Refusal::Model(reply)) => reply,
        Some(Refusal::Withdrawn) => NO_CHANGE,
        None => CONFIRMED,
    };
    assert_eq!(replies, [reply]);
    assert_eq!(receipts.len(), voice.len() + 1);
    assert!(
        receipts
            .iter()
            .any(|r| r.request_id == "seed" && r.status == "confirmed")
    );
    let mut expected = vec![json!(["/api/services/light/turn_on", {"entity_id":LAMP}])];
    if let Some(refusal) = refusal {
        assert!(voice.is_empty(), "unexpected voice receipt");
        assert!(!unbacked, "unexpected reply without a voice receipt");
        if matches!(refusal, Refusal::Withdrawn) {
            assert_eq!((models, tails), (0, 0));
            assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
            assert_eq!(turn["reason"], "withdrawn_light_switch");
            assert!(records.is_empty());
        } else {
            assert_eq!((models, tails), (1, 0));
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            let [record] = records.as_slice() else {
                return Err("expected exactly one audited denial".into());
            };
            assert_eq!(record["conversation_id"], TURN);
            let route = &record["routing"];
            assert_eq!(route["executed_status"], "denied_action");
            assert_eq!(route["reply"], reply);
        }
    } else {
        assert_eq!((models, tails), (0, 1));
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        assert_eq!(voice.len(), 1);
        assert_eq!(voice[0].status, "confirmed");
        assert_eq!(voice[0].operation, "turn_off");
        assert_eq!(voice[0].entity_id, LIGHT);
        assert_eq!(voice[0].effects.len(), 1);
        assert_eq!(voice[0].effects[0].entity_id, LAMP);
        assert_eq!(voice[0].effects[0].operation, "turn_off");
        assert_eq!(voice[0].effects[0].status, "confirmed");
        expected.push(json!(["/api/services/light/turn_off",{"entity_id":LAMP}]));
    }
    assert_eq!(posts, expected);
    assert!(!catalog.stale);
    let on = refusal.is_some();
    for (id, state) in [(LAMP, on), (LIGHT, on), (EFFECT, false)] {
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
    ($case:ident, $text:literal, $reply:expr) => {
        mod $case {
            use super::*;
            #[tokio::test]
            async fn offer_on() -> Result {
                trial(stringify!($case), $text, "turn_on", Some($reply)).await
            }
            #[tokio::test]
            async fn offer_off() -> Result {
                trial(stringify!($case), $text, "turn_off", Some($reply)).await
            }
        }
    };
}

pair!(
    h17,
    "Nexa, no quiero que la pares.",
    Refusal::Model(NO_CHANGE)
);
pair!(h21, "Nexa, prende o apaga la luz.", Refusal::Model(DENIED));
pair!(
    h24_period,
    "Nexa. Apagad la luz. Mejor no.",
    Refusal::Withdrawn
);
pair!(
    h24_comma,
    "Nexa, apagad la luz, mejor no.",
    Refusal::Withdrawn
);
pair!(
    h24_singular,
    "Nexa, apaga la luz. Mejor no.",
    Refusal::Withdrawn
);

#[tokio::test]
async fn h24_without_the_final_retraction_can_switch_the_lit_lamp() -> Result {
    trial("direct", "Nexa, apaga la luz.", "turn_off", None).await
}

#[tokio::test]
async fn h24_plural_without_the_final_retraction_can_switch_the_lit_lamp() -> Result {
    trial("plural", "Nexa, apagad la luz.", "turn_off", None).await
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
