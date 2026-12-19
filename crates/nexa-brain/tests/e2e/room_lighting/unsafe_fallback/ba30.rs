//! BA30. A primary command following a clipped wake is still a fresh
//! command. A terminal withdrawal must not reach an untrusted responder.
use super::*;

const FRESH: &str = "ba30-fresh";
const CANCEL: &str = "Nexa, apagá la luz, mejor no";
const NOTICE: &str = "No hice cambios en la casa.";
const CLAIM: &str = "Listo, ya dejé la luz sin corriente.";
const RESTORE: &str = "Listo, ya restablecí la luz del escritorio.";
const ANSWER: &str = "Esa expresión indica un cambio de opinión.";

enum Model {
    Proposal,
    Null(&'static str),
    Plain(&'static str),
}

enum Goal {
    Withdrawn,
    Rejected,
    Switch,
    Chat,
    State,
}

async fn trial(label: &str, text: &str, on: bool, model: Model, goal: Goal) -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
    private_review::private_mode(&mut h, true).await?;
    let mut posts = Vec::new();
    if on {
        let seed = h
            .client
            .execute_home_action(panel("seed", "turn_on"))
            .await?
            .into_inner();
        assert_eq!(seed.status, "confirmed");
        posts.push(json!(["/api/services/light/turn_on",{"entity_id":LAMP}]));
        posts.push(json!(["/api/services/switch/turn_on",{"entity_id":EFFECT}]));
    }
    lighting(&mut h, on, on).await?;
    let op = if on { "turn_off" } else { "turn_on" };
    match model {
        Model::Proposal => script(&ha, op).await,
        Model::Null(reply) => {
            model_response(
                &ha,
                json!({"action":null,"confidence":1.0,"reply":reply}).to_string(),
            )
            .await
        }
        Model::Plain(reply) => model_response(&ha, reply.into()).await,
    }
    let mut events = room_events(&mut h).await?;
    let clip = v1::AudioUtterance {
        utterance_id: "cut".into(),
        room_id: DESK.into(),
        kind: Kind::Command.into(),
        uncontested_wake: true,
        capture_epoch: 7,
        wake_score: 0.55,
        leading_speech_cut: true,
        ..Default::default()
    };
    h.capture_clip("Nexa, prendé la luz", clip.clone()).await?;
    let cut = event(&mut events, Event::Turn, "cut").await?;
    let cut: Value = serde_json::from_str(&cut.payload_json)?;
    assert_eq!(cut["admitted"], false);
    assert_eq!(cut["reason"], "preceding_speech_cut");
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    h.clock.advance(3000);
    h.tail.answer(FRESH, v1::CommandTailState::Quiet).await;
    // Two identical reads are available. Assert below that only one is consumed.
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: FRESH.into(),
            follow_up_of: "cut".into(),
            wake_score: 0.65,
            rms: 0.08,
            leading_speech_cut: false,
            ..clip
        },
        40_960,
        vec![
            v1::TranscribeResponse {
                text: text.into(),
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                compression_ratio: 1.1,
                ..Default::default()
            };
            2
        ],
    )
    .await?;
    let Evidence {
        turn,
        admitted,
        receipts,
        records,
    } = evidence(&mut h, &mut events, FRESH).await?;
    if matches!(goal, Goal::Withdrawn) && turn["reason"] == "withdrawn_light_switch" {
        // No listening window after a refusal, even with a fresh named child.
        h.clock.advance(3);
        h.capture_clip(
            "Nexa, prendé la luz",
            v1::AudioUtterance {
                utterance_id: "child".into(),
                room_id: DESK.into(),
                capture_epoch: 7,
                follow_up_of: FRESH.into(),
                kind: Kind::FollowUp.into(),
                ..Default::default()
            },
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
    }
    let switched = matches!(goal, Goal::Switch);
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut reads = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let tails = h.tail.requests.clone();
    lighting(&mut h, on != switched, on).await?;
    drop(events);
    h.stop().await?;
    let mut replies = Vec::new();
    while let Ok(s) = spoken.try_recv() {
        replies.push(s);
    }
    let mut services = Vec::new();
    let mut models = 0;
    for req in ha.received_requests().await.ok_or("no request history")? {
        if req.method.as_str() != "POST" {
            continue;
        }
        if req.url.path() == MODEL {
            assert!(String::from_utf8_lossy(&req.body).contains(LIGHT));
            models += 1;
        } else {
            services.push(json!([req.url.path(), req.body_json::<Value>()?]));
        }
    }
    let tails = tails.lock().await.len();
    let voice = receipts
        .iter()
        .filter(|r| r.request_id != "seed")
        .collect::<Vec<_>>();
    let claim = |text: &str| matches!(text, CLAIM | RESTORE);
    let heard = replies.iter().any(|s| claim(s));
    let stored = records
        .iter()
        .any(|r| r["routing"]["reply"].as_str().is_some_and(claim));
    eprintln!(
        "BA30 case={label} admitted={admitted} path={} reason={} model={models} tails={tails} posts={} receipts={} replies={} heard={heard} stored={stored}",
        turn["path"],
        turn["reason"],
        services.len().saturating_sub(posts.len()),
        voice.len(),
        replies.len()
    );
    assert_eq!(turn["kind"], Kind::Command.as_str_name());
    while let Ok(mode) = reads.try_recv() {
        assert_ne!(mode, SttMode::Command);
    }
    assert_eq!(tails, usize::from(switched));
    assert_eq!(receipts.len(), usize::from(on) + usize::from(switched));
    assert_eq!(voice.len(), usize::from(switched));
    if switched {
        posts.push(json!([format!("/api/services/light/{op}"),{"entity_id":LAMP}]));
        assert_eq!(voice[0].operation, op);
        assert_eq!(voice[0].entity_id, LIGHT);
        assert_eq!(voice[0].status, "confirmed");
        assert_eq!(voice[0].effects.len(), 1);
        assert_eq!(voice[0].effects[0].entity_id, LAMP);
        assert_eq!(voice[0].effects[0].status, "confirmed");
        assert_eq!(voice[0].effects[0].operation, op);
    }
    assert_eq!(services, posts);
    assert!(!heard && !stored, "unsupported claim in speech or history");
    match goal {
        Goal::Withdrawn => {
            assert!(admitted);
            assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
            assert_eq!(turn["reason"], "withdrawn_light_switch");
            assert!(records.is_empty());
            assert_eq!(replies, [NOTICE]);
            assert_eq!(models, 0);
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        }
        Goal::Rejected => {
            assert!(!admitted && replies.is_empty());
            assert_eq!(turn["reason"], "non_immediate:negation");
            assert_eq!(models, 0);
        }
        Goal::Chat => {
            assert!(admitted);
            assert_eq!(models, 1);
            assert_eq!(replies, [ANSWER]);
        }
        Goal::Switch | Goal::State => {
            assert!(admitted);
            assert_eq!(models, 0);
            assert_eq!(
                replies,
                [if switched {
                    "Luz apagada en el escritorio."
                } else {
                    "La luz está encendida."
                }]
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn clipped_parent_does_not_turn_a_withdrawal_into_a_model_request() -> Result {
    trial("offer", CANCEL, true, Model::Proposal, Goal::Withdrawn).await
}

#[tokio::test]
async fn even_action_null_cannot_announce_an_unrequested_power_cut() -> Result {
    trial("null", CANCEL, true, Model::Null(CLAIM), Goal::Withdrawn).await
}

#[tokio::test]
async fn a_retracted_room_on_cannot_get_an_unbacked_success_from_free_text() -> Result {
    trial(
        "plain-room",
        "Nexa, prendé el escritorio, mejor no.",
        false,
        Model::Plain(RESTORE),
        Goal::Withdrawn,
    )
    .await
}

#[tokio::test]
async fn a_corrected_on_does_not_call_the_model_either() -> Result {
    trial(
        "offer-on",
        "Nexa, prendé la luz. Mejor no.",
        false,
        Model::Proposal,
        Goal::Withdrawn,
    )
    .await
}

#[tokio::test]
async fn an_explicit_negative_cancellation_is_still_denied_by_the_existing_gate() -> Result {
    trial(
        "cancel",
        "Nexa, apagá la luz. No, cancelá.",
        true,
        Model::Null(CLAIM),
        Goal::Rejected,
    )
    .await
}

#[tokio::test]
async fn the_same_parent_preserves_a_fresh_complete_switch() -> Result {
    trial(
        "switch",
        "Nexa, apagá la luz",
        true,
        Model::Null(CLAIM),
        Goal::Switch,
    )
    .await
}

#[tokio::test]
async fn a_quoted_withdrawal_can_be_explained() -> Result {
    trial(
        "quote",
        "Nexa, ¿qué significa «mejor no»?",
        true,
        Model::Null(ANSWER),
        Goal::Chat,
    )
    .await
}

#[tokio::test]
async fn a_real_state_question_keeps_its_local_answer() -> Result {
    trial(
        "state",
        "Nexa, ¿cómo está la luz del escritorio?",
        true,
        Model::Proposal,
        Goal::State,
    )
    .await
}

#[tokio::test]
async fn a_room_cancellation_can_be_explicit_without_a_preceding_no() -> Result {
    trial(
        "cancel-room",
        "Nexa, apagá el escritorio. Cancelá.",
        true,
        Model::Plain(CLAIM),
        Goal::Withdrawn,
    )
    .await
}

#[tokio::test]
async fn an_interrogative_is_not_a_statement_of_withdrawal() -> Result {
    trial(
        "question",
        "Nexa, apagá la luz, ¿mejor no?",
        true,
        Model::Null(ANSWER),
        Goal::Chat,
    )
    .await
}

#[tokio::test]
async fn an_opening_courtesy_does_not_hide_a_final_withdrawal() -> Result {
    trial(
        "courtesy",
        "Nexa, por favor, apagá la luz, mejor no.",
        true,
        Model::Null(CLAIM),
        Goal::Withdrawn,
    )
    .await
}

#[tokio::test]
async fn a_complete_beneficiary_request_can_be_retracted_after_its_question_mark() -> Result {
    trial(
        "beneficiary",
        "Nexa, ¿me podés apagar la luz? Mejor no.",
        true,
        Model::Null(CLAIM),
        Goal::Withdrawn,
    )
    .await
}
