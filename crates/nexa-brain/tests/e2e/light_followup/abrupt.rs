//! HF71. Even two matching readings can turn a truncated article into a
//! pronoun. With no previous turn there is no object for that pronoun.
use super::*;

const ID: &str = "cold";
const OFF: &str = "¡Nexa, apagala!";
const ON: &str = "Nexa, prendela";
const REPEAT: &str = "No entendí bien. Repetí mi nombre y el pedido.";

// Start in the opposite state for each direction. The same recorder sees
// both model endpoints and HA, including any unexpected service call.
async fn house(initial: bool) -> Result<(Harness, MockServer, Arc<AtomicBool>)> {
    let server = MockServer::start().await;
    let lamp = Arc::new(AtomicBool::new(initial));
    for url in ["/api/states", "/api/states/light.escritorio"] {
        let lamp = lamp.clone();
        Mock::given(method("GET"))
            .and(path(url))
            .respond_with(move |_: &wiremock::Request| {
                let state = if lamp.load(Ordering::SeqCst) {
                    "on"
                } else {
                    "off"
                };
                let row = json!({"entity_id":"light.escritorio","state":state,"attributes":{}});
                ResponseTemplate::new(200).set_body_json(if url == "/api/states" {
                    json!([row])
                } else {
                    row
                })
            })
            .mount(&server)
            .await;
    }
    for (op, next) in [("turn_off", false), ("turn_on", true)] {
        let lamp = lamp.clone();
        Mock::given(method("POST"))
            .and(path(format!("/api/services/light/{op}")))
            .and(body_json(json!({"entity_id":"light.escritorio"})))
            .respond_with(move |_: &wiremock::Request| {
                lamp.store(next, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .mount(&server)
            .await;
    }
    let h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = server.uri();
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", server.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", server.uri());
        cfg.core.audio.wake_threshold = 0.40;
        cfg.ha_controls.entities.insert(
            "light.escritorio".into(),
            vec!["turn_on".into(), "turn_off".into()],
        );
    })
    .await?;
    Ok((h, server, lamp))
}

// A follow-up with the actual parent, epoch and room must expire before
// transcription. Silence alone cannot distinguish that from a failed read.
async fn follow_up_open(h: &mut Harness, events: &mut Events) -> Result<bool> {
    h.clock.advance(3);
    let now = u64::try_from(nexa_household::Clock::now(&*h.clock))?;
    h.capture_clip(
        "Nexa, ¿qué hora es?",
        v1::AudioUtterance {
            utterance_id: "probe".into(),
            kind: Kind::FollowUp.into(),
            room_id: "escritorio".into(),
            capture_epoch: 1,
            follow_up_of: ID.into(),
            audio_start_bound_unix_ms: now - 2_000,
            ..Default::default()
        },
    )
    .await?;
    tokio::select! {
        turn = event(events, Event::Turn, "probe") => {
            turn?;
            assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
            Ok(true)
        }
        expired = wait_for_expired_followup(h) => {
            expired?;
            assert!(h.modes.is_empty());
            Ok(false)
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Expected {
    Repeat,
    Cut,
    Continued,
    Explicit,
    Denied(&'static str),
}

async fn cold(text: &str, shadow: &str, expected: Expected) -> Result {
    let initial = text != ON;
    let (mut h, server, lamp) = house(initial).await?;
    private_review::private_mode(&mut h, true).await?;
    h.clock.advance(90);
    let observer = actor(
        Role::Operator,
        &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
    );
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(observer.clone()),
        })
        .await?
        .into_inner();
    if expected == Expected::Continued {
        h.tail.answer(ID, v1::CommandTailState::Continued).await;
    }
    // The text fixture returns the same confident transcript on each read
    // of this clip. The probe has its own independent clock question.
    h.capture_clip(
        text,
        v1::AudioUtterance {
            capture_epoch: 1,
            leading_speech_cut: expected == Expected::Cut,
            parakeet_shadow_text: shadow.into(),
            ..solo(ID, 0.98)
        },
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, ID).await?.payload_json)?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert!(h.modes.is_empty());
    if !matches!(expected, Expected::Cut | Expected::Denied(_)) {
        let tails = h.tail.requests.lock().await;
        assert_eq!(tails.len(), 1, "{turn}");
        assert_eq!(tails[0].utterance_id, ID);
    } else {
        assert!(h.tail.requests.lock().await.is_empty());
    }
    let mut reply = None;
    if turn["admitted"] == true {
        reply = Some(receive(&mut h.spoken).await?);
        assert!(h.playback().await?.iter().any(|p| !p.pcm_f32le.is_empty()));
        for status in ["started", "completed"] {
            let tts: Value =
                serde_json::from_str(&event(&mut events, Event::Tts, ID).await?.payload_json)?;
            assert_eq!(tts["status"], status);
            if turn["reason"] == "weak_named_fragment" {
                assert_eq!(tts["text"], REPEAT);
            }
        }
    }
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(observer.clone()),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    let history = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(observer),
            ..Default::default()
        })
        .await?
        .into_inner();
    let history: Vec<Value> = serde_json::from_str(&history.payload_json)?;
    assert!(h.queries.is_empty() && h.spoken.is_empty() && h.played.is_empty());
    let follow_up = follow_up_open(&mut h, &mut events).await?;
    if !follow_up {
        assert!(h.queries.is_empty() && h.spoken.is_empty() && h.played.is_empty());
    }
    h.stop().await?;
    let requests = server
        .received_requests()
        .await
        .ok_or("missing HTTP history")?;
    let sent: Vec<_> = requests
        .iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| r.url.path())
        .collect();
    let changed = initial != lamp.load(Ordering::SeqCst);
    if expected == Expected::Explicit {
        assert_eq!(turn["admitted"], true);
        assert_eq!(reply.as_deref(), Some("Luz apagada en el escritorio."));
        assert_eq!(sent, ["/api/services/light/turn_off"]);
        assert!(changed && follow_up);
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0].status, "confirmed");
        return Ok(());
    }
    assert!(
        sent.is_empty() && !changed && receipts.is_empty() && !follow_up && history.is_empty(),
        "posts={sent:?} changed={changed} receipts={} follow_up={follow_up} history={} reply={reply:?}",
        receipts.len(),
        history.len()
    );
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    if let Expected::Denied(reason) = expected {
        assert_eq!(turn["admitted"], false);
        assert_eq!(turn["reason"], reason);
        assert!(reply.is_none());
    } else if matches!(expected, Expected::Cut | Expected::Continued) {
        assert_eq!(turn["admitted"], false);
        let reason = if expected == Expected::Cut {
            "preceding_speech_cut"
        } else {
            "speech_continued"
        };
        assert_eq!(turn["reason"], reason);
        assert!(reply.is_none());
    } else {
        assert_eq!(turn["admitted"], true);
        assert_eq!(turn["reason"], "weak_named_fragment");
        assert_eq!(reply.as_deref(), Some(REPEAT));
    }
    Ok(())
}

#[tokio::test]
async fn cold_off_cannot_supply_a_missing_object() -> Result {
    cold(OFF, "", Expected::Repeat).await
}

#[tokio::test]
async fn matching_shadow_cannot_supply_a_missing_object() -> Result {
    cold(OFF, OFF, Expected::Repeat).await
}

#[tokio::test]
async fn cold_on_cannot_supply_a_missing_object() -> Result {
    cold(ON, "", Expected::Repeat).await
}

#[tokio::test]
async fn a_continuing_speaker_still_vetoes_even_the_repeat_prompt() -> Result {
    cold(OFF, "", Expected::Continued).await
}

#[tokio::test]
async fn a_cut_still_vetoes_even_the_repeat_prompt() -> Result {
    cold(OFF, OFF, Expected::Cut).await
}

#[tokio::test]
async fn a_missing_verb_already_gets_just_the_local_repeat() -> Result {
    cold("Nexa, la luz", "", Expected::Repeat).await
}

#[tokio::test]
async fn a_complete_named_switch_still_confirms_and_opens_followup() -> Result {
    cold("Nexa, apagá la luz", "", Expected::Explicit).await
}

#[tokio::test]
async fn an_explicit_phrase_cannot_corroborate_a_missing_object_or_vice_versa() -> Result {
    cold(
        "Nexa, apagá la luz",
        OFF,
        Expected::Denied("conflicting_action_evidence"),
    )
    .await?;
    cold(
        OFF,
        "Nexa, apagá la luz",
        Expected::Denied("fragment_vetoed"),
    )
    .await?;
    cold(OFF, "¿Nexa, apagala?", Expected::Denied("fragment_vetoed")).await
}

#[tokio::test]
async fn a_room_or_repeated_name_cannot_supply_an_object() -> Result {
    for text in [
        "Nexa, apagala en el escritorio",
        "Nexa, apagalo, Nexa, apagalo.",
    ] {
        cold(text, "", Expected::Repeat).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_second_unspecified_switch_cannot_authorize_a_partial_plan() -> Result {
    cold(
        "Nexa, apagá la luz de la cocina y apagala",
        "",
        Expected::Denied("fragment_vetoed"),
    )
    .await
}

#[tokio::test]
async fn an_inner_courtesy_cannot_let_a_model_guess_a_missing_object() -> Result {
    cold(
        "Nexa, ¿podés por favor apagarla?",
        "",
        Expected::Denied("fragment_vetoed"),
    )
    .await
}

#[tokio::test]
async fn an_explicit_light_noun_keeps_its_normal_voice_path() -> Result {
    for text in ["Nexa, apagame la luz", "Nexa, apagala luz"] {
        cold(text, "", Expected::Explicit).await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_unfused_article_cannot_authorize_a_switch_either() -> Result {
    for text in [
        "Nexa, apagá la",
        "Nexa, apagame la",
        "Nexa, prendé el",
        "Nexa, encendeme el",
    ] {
        cold(text, "", Expected::Repeat).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_confirmed_switch_does_not_authorize_a_clipped_follow_up() -> Result {
    for shadow in ["", "Prendela"] {
        let (mut h, ha, mut events) = setup().await?;
        prime(&mut h, &mut events, "parent").await?;
        h.clock.advance(1);
        h.capture_from("escritorio", ID, "Prendela", Kind::FollowUp, 0.0, shadow)
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, ID).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{turn}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert!(h.spoken.is_empty() && h.queries.is_empty());
        h.clock.advance(1);
        h.capture_from(
            "escritorio",
            "spent",
            "Prendé la luz",
            Kind::FollowUp,
            0.0,
            "",
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
        h.stop().await?;
        assert_eq!(posts(&ha).await, ["/api/services/light/turn_off"]);
    }
    Ok(())
}
