//! FT241. A replacement is neither a second command nor evidence of
//! success. Exercise the reply and history, not just the initial Turn.
use super::*;

const PLAIN: &str = "Nexa, apagá la luz";
const VERB: &str = "Nexa, apagá la luz. Digo, prendé la luz.";
const ROOM: &str = "Nexa, apagá la luz. Digo, la del living.";
const CHAT: &str = "Nexa, ¿qué significa «apagá la luz»?";
const CLAIM: &str = "Listo, quedó como pediste.";
const EXPLANATION: &str = "Es un imperativo.";

#[derive(Clone, Copy, Debug)]
enum Answer {
    Free,
    Offer,
    Explain,
}

// Each choice gets a fresh house, one scripted transcription and an
// independent model ledger. Never use the submitted text as an answer.
async fn reached_model(
    primary: &'static str,
    input: Input,
    answer: Answer,
    private: bool,
) -> Result<bool> {
    let model = MockServer::start().await;
    let (goal, target, op) = if primary == VERB || input == Shadow(VERB) {
        (LightOn, LIGHT, "turn_on")
    } else {
        (LightOff, LIVING, "turn_off")
    };
    let content = match answer {
        Answer::Free => CLAIM.into(),
        Answer::Explain => EXPLANATION.into(),
        Answer::Offer => json!({
            "action":{"entity_id":target,"operation":op,"params":{}},
            "confidence":1.0,"reply":CLAIM
        })
        .to_string(),
    };
    let chunk = json!({"choices":[{"delta":{"content":content}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(&model)
        .await;
    let (mut h, ha, state) =
        house::setup_with_mode(goal, |cfg| setup(cfg, goal, input, op, &model), private).await?;
    assert!(h.config.ha_controls.allows(LAMP, op));
    assert!(h.config.ha_controls.allows(LIVING, op));
    let mut events = room_events(&mut h).await?;
    let (_, turn) = issue(&mut h, &mut events, primary, input).await?;
    if input == Secondary {
        rejected(&turn, "unverified_multi_rate_wake");
    } else if primary == PLAIN {
        // An independent reading that contradicts a plain imperative
        // already blocks the turn. Keep this distinct from a repair.
        rejected(&turn, "conflicting_action_evidence");
    }
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let reply = if turn["admitted"].as_bool().ok_or("missing admission")? {
        let text = receive(&mut h.spoken).await?;
        let played = h.playback().await?;
        assert!(played.iter().any(|f| !f.pcm_f32le.is_empty()));
        tts(&mut events, TEST, "started").await?;
        tts(&mut events, TEST, "completed").await?;
        Some(text)
    } else {
        None
    };
    let records: Vec<Value> = serde_json::from_str(
        &h.client
            .list_conversations(v1::ListConversationsRequest {
                actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                room_id: DESK.into(),
                ..Default::default()
            })
            .await?
            .into_inner()
            .payload_json,
    )?;
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    let snapshot = catalog(&mut h).await?;
    let tails = h.tail.requests.clone();
    let mut queries = std::mem::replace(&mut h.queries, mpsc::unbounded_channel().1);
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let calls = model
        .received_requests()
        .await
        .ok_or("missing model ledger")?;
    let requests = ha.received_requests().await.ok_or("missing HA ledger")?;
    let posts = requests
        .iter()
        .filter(|r| r.method.as_str() == "POST")
        .count();
    let tails = tails.lock().await.len();
    let reply = reply.as_deref();
    let stored = records.first().and_then(|r| r["routing"]["reply"].as_str());
    eprintln!(
        "FT241 {answer:?} private={private} reason={} model={} spoken={reply:?} stored={stored:?} tails={tails} posts={posts} receipts={}",
        turn["reason"],
        calls.len(),
        receipts.len()
    );
    assert!(spoken.try_recv().is_err());
    assert!(modes.try_recv().is_err());
    assert!(requests.iter().all(house::expected_transport));
    assert_eq!((tails, posts, receipts.len()), (0, 0, 0));
    house::check(&snapshot, &state, goal, false)?;
    if calls.is_empty() {
        assert!(queries.try_recv().is_err());
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert!(records.is_empty());
        if input == Secondary || primary == PLAIN {
            assert!(reply.is_none());
        } else {
            assert_eq!(turn["reason"], "repaired_light_switch");
            assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
            assert_eq!(
                reply,
                Some("No entendí bien. Repetí mi nombre y el pedido.")
            );
        }
        return Ok(false);
    }
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].method.as_str(), "POST");
    assert_eq!(calls[0].url.path(), MODEL);
    assert!(std::str::from_utf8(&calls[0].body)?.contains(target));
    assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["conversation_id"], TEST);
    assert_eq!(stored, reply);
    match answer {
        Answer::Free => assert_eq!(reply, Some(CLAIM)),
        Answer::Explain => assert_eq!(reply, Some(EXPLANATION)),
        Answer::Offer => {
            assert_eq!(records[0]["routing"]["executed_status"], "denied_action");
            assert!(matches!(
                reply,
                Some(NOTICE | "No puedo ejecutar esa acción por voz.")
            ));
        }
    }
    Ok(true)
}

#[tokio::test]
async fn discussion_stays_conversational_and_unverified_secondary_stays_silent() -> Result {
    for private in [false, true] {
        assert!(reached_model(CHAT, Shadow(CHAT), Answer::Explain, private).await?);
        for correction in [VERB, ROOM] {
            assert!(!reached_model(correction, Secondary, Answer::Free, private).await?);
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_replacement_cannot_generate_an_acknowledgement_or_a_tool_offer() -> Result {
    let mut escaped = Vec::new();
    for private in [false, true] {
        for (label, corrected) in [("verb", VERB), ("room", ROOM)] {
            for (heard, primary, input) in [
                ("single", corrected, Direct),
                ("both", corrected, Shadow(corrected)),
                ("primary", corrected, Shadow(PLAIN)),
                ("shadow", PLAIN, Shadow(corrected)),
            ] {
                for answer in [Answer::Free, Answer::Offer] {
                    if reached_model(primary, input, answer, private).await? {
                        escaped.push((label, heard, answer, private));
                    }
                }
            }
        }
    }
    assert!(escaped.is_empty(), "model reached for {escaped:?}");
    Ok(())
}

// FT252. The same disputed room can be repeated with a masculine article.
// A free-text answer can claim success without ever offering a tool.
const ROOM_QUESTION: &str = "Nexa, apagá la luz. Digo, ¿el living?";

#[tokio::test]
async fn room_question_controls_keep_the_existing_repair_and_rejections() -> Result {
    let feminine = "Nexa, apagá la luz. Perdón, ¿la del living?";
    for private in [false, true] {
        assert!(!reached_model(feminine, Shadow(feminine), Answer::Free, private).await?);
        assert!(!reached_model(ROOM_QUESTION, Secondary, Answer::Free, private).await?);
    }
    assert_eq!(
        trial(
            "unaddressed",
            LightOff,
            "Digo, ¿el living?",
            OtherText,
            true
        )
        .await?,
        Silent
    );
    Ok(())
}

#[tokio::test]
async fn a_masculine_room_question_cannot_generate_a_false_acknowledgement() -> Result {
    let mut escaped = Vec::new();
    for (label, question) in [
        ("room", ROOM_QUESTION),
        ("object", "Nexa, apagá la luz. Perdón, ¿el del living?"),
        ("switch", "Nexa, apagá el escritorio. Perdón, ¿el living?"),
        ("kitchen", "Nexa, apagá la luz. Perdón, ¿la cocina?"),
        ("en", "Nexa, apagá la luz. Perdón, ¿en el hall?"),
    ] {
        for private in [false, true] {
            for (heard, input) in [("single", Direct), ("both", Shadow(question))] {
                for answer in [Answer::Free, Answer::Offer] {
                    if reached_model(question, input, answer, private).await? {
                        escaped.push((label, heard, answer, private));
                    }
                }
            }
        }
    }
    assert!(escaped.is_empty(), "model reached for {escaped:?}");
    Ok(())
}
