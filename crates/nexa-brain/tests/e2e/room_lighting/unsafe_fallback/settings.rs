//! FT57-X. "Listo." can be harmless in conversation. The evidence here is
//! whether an untrusted generator was consulted after a clear withdrawal,
//! not whether its particular wording sounds like a device confirmation.
//! The desk grants power to the lamp and Cosmos, not brightness or RGB.
use super::*;

const ACK: &str = "Listo.";
const NOTICE: &str = "No hice cambios en la casa.";

enum Goal {
    Denied(&'static str),
    Withdrawn,
    Conversation(&'static str),
}

async fn trial(label: &str, text: &str, initially_on: bool, goal: Goal) -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 60, true).await?;
    private_review::private_mode(&mut h, true).await?;
    let mut expected_posts = Vec::new();
    if initially_on {
        let setup = h
            .client
            .execute_home_action(panel("seed", "turn_on"))
            .await?
            .into_inner();
        assert_eq!(setup.status, "confirmed");
        expected_posts.push(json!(["/api/services/light/turn_on", {"entity_id": LAMP}]));
        expected_posts.push(json!(["/api/services/switch/turn_on", {"entity_id": EFFECT}]));
    }
    lighting(&mut h, initially_on, initially_on).await?;
    let answer = match goal {
        Goal::Withdrawn | Goal::Denied(_) => ACK,
        Goal::Conversation(reply) => reply,
    };
    model_response(
        &ha,
        json!({"action":null, "confidence":0.0, "reply":answer}).to_string(),
    )
    .await;
    let mut events = room_events(&mut h).await?;
    let Evidence {
        turn,
        admitted,
        receipts,
        records,
    } = command(&mut h, &mut events, "ft57x", text).await?;
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let requests = h.tail.requests.clone();
    lighting(&mut h, initially_on, initially_on).await?;
    drop(events);
    h.stop().await?;

    let mut models = 0;
    let mut posts = Vec::new();
    for req in ha.received_requests().await.ok_or("missing transport")? {
        if req.method.as_str() != "POST" {
            continue;
        }
        if req.url.path() == MODEL {
            assert!(String::from_utf8_lossy(&req.body).contains(LIGHT));
            models += 1;
        } else {
            posts.push(json!([req.url.path(), req.body_json::<Value>()?]));
        }
    }
    let mut replies = Vec::new();
    while let Ok(s) = spoken.try_recv() {
        replies.push(s);
    }
    let tails = requests.lock().await.len();
    let audible = replies.iter().any(|reply| reply == ACK);
    let stored = records.iter().any(|r| r["routing"]["reply"] == ACK);
    eprintln!(
        "FT57X {label} admitted={admitted} path={} reason={} models={models} tails={tails} posts={} receipts={} history={} replies={} ack_spoken={audible} ack_stored={stored}",
        turn["path"],
        turn["reason"],
        posts.len().saturating_sub(expected_posts.len()),
        receipts.len().saturating_sub(usize::from(initially_on)),
        records.len(),
        replies.len()
    );
    assert_eq!(turn["kind"], Kind::Command.as_str_name());
    assert_eq!(posts, expected_posts);
    assert_eq!(receipts.len(), usize::from(initially_on));
    if initially_on {
        assert_eq!(receipts[0].request_id, "seed");
        assert_eq!(receipts[0].entity_id, ROOM);
        assert_eq!(receipts[0].status, "confirmed");
    }
    assert_eq!(tails, 0);
    match goal {
        Goal::Denied(reason) => {
            assert!(!admitted);
            assert_eq!(turn["path"], "PATH_TYPE_REJECTED");
            assert_eq!(turn["reason"], reason);
            assert_eq!(models, 0);
            assert!(replies.is_empty() && records.is_empty());
        }
        Goal::Withdrawn => {
            assert_eq!((models, audible, stored), (0, false, false), "{label}");
            assert!(admitted);
            assert_eq!(replies, [NOTICE]);
            assert!(records.is_empty());
            assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        }
        Goal::Conversation(reply) => {
            assert!(admitted);
            assert_eq!(models, 1);
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert_eq!(replies, [reply]);
            assert_eq!(records.len(), 1);
            assert_eq!(records[0]["conversation_id"], "ft57x");
            assert_eq!(records[0]["routing"]["reply"], reply);
        }
    }
    Ok(())
}

#[tokio::test]
async fn simple_color_withdrawals_already_stop_before_generation() -> Result {
    for (label, text) in [
        ("color", "Nexa, poné la luz amarilla. Cancelá."),
        (
            "desk-color",
            "¿Nexa? Poné la luz del escritorio de color amarillo. Cancelá.",
        ),
    ] {
        trial(label, text, false, Goal::Denied("incomplete_home_command")).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_percentage_followed_by_a_retraction_is_not_a_complete_adjustment() -> Result {
    for (label, text) in [
        (
            "brightness",
            "Nexa… poné la luz al 40 por ciento. Mejor no.",
        ),
        (
            "brightness-words",
            "Nexa, bajá el brillo de la luz al cuarenta por ciento. Cancelá.",
        ),
    ] {
        trial(
            label,
            text,
            true,
            Goal::Denied("invalid_brightness_percentage"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_paused_call_does_not_hide_a_withdrawn_room_plan() -> Result {
    trial(
        "plan-on",
        "¿Nexa? Prendé el escritorio. Cancelá.",
        false,
        Goal::Withdrawn,
    )
    .await?;
    trial(
        "plan-off",
        "Nexa… apagá el escritorio. Mejor no.",
        true,
        Goal::Withdrawn,
    )
    .await
}

#[tokio::test]
async fn terminal_courtesy_on_a_withdrawn_plan_does_not_enter_chat() -> Result {
    trial(
        "trailing-on",
        "Nexa, prendeme el escritorio porfa. Cancelá.",
        false,
        Goal::Denied("unresolved_room"),
    )
    .await?;
    trial(
        "trailing-off",
        "Nexa, apagá el escritorio por favor. Mejor no.",
        true,
        Goal::Denied("unresolved_room"),
    )
    .await
}

#[tokio::test]
async fn quoting_a_withdrawn_setting_is_still_a_question() -> Result {
    trial(
        "quote",
        "Nexa, ¿qué significa «cambiame la luz a amarillo. Cancelá.»?",
        false,
        Goal::Conversation("Primero se pide un cambio y después se retira."),
    )
    .await
}

#[tokio::test]
async fn a_question_about_the_adjustment_is_not_a_final_withdrawal() -> Result {
    trial(
        "question",
        "Nexa, bajame el brillo de la luz al cuarenta por ciento, ¿mejor no?",
        true,
        Goal::Conversation("¿Preferís dejarla como está?"),
    )
    .await
}

mod withdrawals {
    use super::*;

    // Each prefix has a complete direct counterpart in the voice tests. Its
    // recognition as a withdrawal must not depend on the model's reply.
    macro_rules! retired {
        ($id:ident, $text:literal, $start:expr) => {
            #[tokio::test]
            async fn $id() -> Result {
                trial(stringify!($id), $text, $start, Goal::Withdrawn).await
            }
        };
    }
    retired!(
        color_beneficiary,
        "Nexa, cambiame la luz a amarillo. Cancelá.",
        false
    );
    retired!(
        color_noun,
        "Nexa, cambiá el color de la luz a amarillo. Mejor no.",
        false
    );
    retired!(
        brightness_beneficiary,
        "Nexa, bajame el brillo de la luz al cuarenta por ciento. Cancelá.",
        true
    );
    retired!(
        brightness_first,
        "Nexa, poneme al cuarenta por ciento el brillo de la luz. Mejor no.",
        true
    );
    retired!(
        medial_on,
        "Nexa, prendeme porfa el escritorio. Cancelá.",
        false
    );
    retired!(
        medial_off,
        "Nexa, apagá por favor el escritorio. Mejor no.",
        true
    );
    retired!(
        medial_off_paused,
        "¿Nexa? Apagame, por favor, el escritorio. Cancelá.",
        true
    );
    retired!(
        color_front,
        "Nexa, poneme amarilla la luz del escritorio, por favor. Cancelá.",
        false
    );
}
