//! BA18-S. An indirect state question must never become a yes/no guess.
//! Keep the microphone in the living room and the target in the study.
//! Synthetic capture, separate loopback servers for HA and the local model.
use super::*;

const ASK: &str = "Nexa, ¿me podés decir si quedó prendida la luz del escritorio?";
const DIRECT: &str = "Nexa, ¿me decís si quedó prendida la luz del escritorio?";
const MODEL: &str = "/fast/v1/chat/completions";
const TRAP: &str = "Sí.";
const OFF: &str = "La luz está apagada.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Chat,
    Strong,
    Inverted,
    Agreed,
    ConfiguredEmpty,
    Blank,
    Weak,
    Borderline,
    NoGrant,
    Negative(&'static str),
    Unmarked,
    Continued,
    Ambiguous,
    LowWake,
    Contested,
    OtherRoom,
    Quoted,
    Unsupported,
    Cut,
}

impl Case {
    fn verifier(self, ask: &'static str) -> Option<String> {
        match self {
            Self::Agreed => Some(ask.into()),
            Self::ConfiguredEmpty => Some(String::new()),
            Self::Blank => Some("  ".into()),
            Self::OtherRoom => Some(ask.replace("escritorio", "living")),
            // Same tokens, incompatible surface. Mere token agreement must not suffice.
            Self::Quoted => Some(ask.replace("prendida", "«prendida»")),
            Self::Unmarked => Some(nexa_nlu::normalize::words(ask)),
            Self::Unsupported => Some("…".into()),
            _ => None,
        }
    }
}

async fn trial(case: Case, ask: &'static str) -> Result {
    // The harmless chat control proves this trap is really callable. Keep
    // it off the HA server, whose generic POST handler rejects unknown paths.
    let model = MockServer::start().await;
    let decision = json!({"action":null,"confidence":1.0,"reply":TRAP});
    let delta = json!({"choices":[{"delta":{"content":decision.to_string()}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {delta}\n\ndata: [DONE]\n\n")),
        )
        .mount(&model)
        .await;
    // Dim starts with desk OFF and living ON. This makes a guessed "yes"
    // false even if the model happens to know the microphone room's state.
    let initial = if case == Case::Inverted { State } else { Dim };
    let verifier = case.verifier(ask);
    let (mut h, ha, state) = house::setup_with(initial, |cfg| {
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", model.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", model.uri());
        cfg.core.audio.wake_threshold = 0.40;
        if case == Case::NoGrant {
            // The genuine desk lamp remains present in the mock catalog.
            // Revoke the grant and its dependent room lighting policy together.
            assert!(cfg.ha_controls.room_lighting.remove("escritorio").is_some());
            assert!(cfg.ha_controls.entities.remove(LIGHT).is_some());
        }
        if verifier.is_some() {
            cfg.core.audio.parakeet_model = "stt/verifier".into();
        }
    })
    .await?;
    assert!(!h.config.core.llm.cloud_consent);
    assert_eq!(
        !h.config.core.audio.parakeet_model.is_empty(),
        verifier.is_some()
    );
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    let shadow = verifier.as_deref().unwrap_or_default();
    if matches!(case, Case::Quoted | Case::Unmarked) {
        use nexa_nlu::normalize::words;
        assert_eq!(words(shadow), words(ask));
    }
    let text = if case == Case::Chat {
        "Nexa, contame algo sobre trenes"
    } else {
        ask
    };
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: State.source().into(),
            kind: Kind::Command.into(),
            wake_score: if case == Case::LowWake { 0.50 } else { 0.80 },
            rms: 0.08,
            uncontested_wake: case != Case::Contested,
            leading_speech_cut: case == Case::Cut,
            continues_segment: case == Case::Continued,
            ambiguous_source: case == Case::Ambiguous,
            capture_epoch: 7,
            parakeet_shadow_text: shadow.into(),
            parakeet_latency_ms: if shadow.is_empty() { 0 } else { 80 },
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: match case {
                Case::Weak => -1.30,
                Case::Borderline => -0.80,
                _ => -0.10,
            },
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(row.room_id, State.source());
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    if admitted {
        let chunks = h.playback().await?;
        assert!(chunks.iter().any(|c| !c.pcm_f32le.is_empty()));
        assert!(chunks.iter().all(|c| c.zone_id == "zone_living"));
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
        }
    } else {
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    if admitted && ask == DIRECT && case == Case::Strong {
        // The new read cannot authorize an ensuing unnamed turn, even
        // immediately after successful playback with a matching parent.
        h.capture_clip(
            "Apagá la luz",
            v1::AudioUtterance {
                utterance_id: "after-read".into(),
                room_id: State.source().into(),
                kind: Kind::FollowUp.into(),
                capture_epoch: 7,
                follow_up_of: ID.into(),
                ..Default::default()
            },
        )
        .await?;
        wait_for_expired_followup(&mut h).await?;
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
    let snapshot = catalog(&mut h).await?;
    let tails = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;

    let reply = spoken.try_recv().ok();
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    assert_eq!(reply.is_some(), admitted);
    let mut reads = 0;
    while let Ok(mode) = modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    assert_eq!(reads, 1);
    assert!(tails.lock().await.is_empty());
    assert!(receipts.is_empty());
    house::check_with(&snapshot, &state, initial, false, case != Case::NoGrant)?;
    let requests = ha.received_requests().await.ok_or("missing HA inventory")?;
    assert!(
        requests
            .iter()
            .all(|r| r.method.as_str() == "GET" && house::expected_transport(r))
    );
    let calls = model
        .received_requests()
        .await
        .ok_or("missing model inventory")?;
    assert!(
        calls.iter().all(|r| r.method.as_str() == "POST"
            && r.url.path() == MODEL
            && r.url.query().is_none())
    );
    let reply = reply.as_deref();
    let expected = if initial == State { State.reply() } else { OFF };
    eprintln!(
        "BA18S case={case:?} admitted={admitted} path={} reason={} model={} guessed={} matches_state={}",
        turn["path"],
        turn["reason"],
        calls.len(),
        reply == Some(TRAP),
        reply == Some(expected)
    );
    assert_eq!(calls.len(), usize::from(case == Case::Chat));
    if case == Case::Chat {
        assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
        assert_eq!(reply, Some(TRAP));
    } else if case == Case::NoGrant {
        assert!(admitted);
        assert_eq!(turn["reason"], "named_local_read");
        assert_eq!(
            reply,
            Some("No tengo ese dispositivo configurado en esa habitación.")
        );
    } else if matches!(
        case,
        Case::Strong | Case::Inverted | Case::Agreed | Case::ConfiguredEmpty
    ) {
        // Empty denotes an absent optional reading. A supplied but
        // unsupported reading (even just spaces) must still veto.
        assert!(admitted);
        assert_eq!(turn["path"], State.path());
        assert_eq!(turn["reason"], "named_local_read");
        assert_eq!(reply, Some(expected));
    } else {
        assert_ne!(turn["reason"], "named_local_read");
        assert!(matches!(
            reply,
            None | Some("No pude verificar el estado. No hice cambios.")
        ));
        assert!(!admitted);
        match case {
            Case::Cut => assert_eq!(turn["reason"], "preceding_speech_cut"),
            Case::Ambiguous => assert_eq!(turn["reason"], "non_immediate:subjunctive_cond"),
            Case::Negative(reason) => assert_eq!(turn["reason"], reason, "{ask}"),
            _ => assert_eq!(turn["reason"], "unverified_light_state"),
        }
    }
    Ok(())
}

macro_rules! check_case {
    ($name:ident, $case:ident) => {
        #[tokio::test]
        async fn $name() -> Result {
            trial(Case::$case, ASK).await
        }
    };
}

check_case!(chat_control_exposes_the_synthetic_yes, Chat);
check_case!(desk_off_despite_living_on, Strong);
check_case!(same_question_tracks_inverted_states, Inverted);
check_case!(agreeing_verifier_supports_the_same_local_read, Agreed);
check_case!(
    optional_verifier_without_a_reading_never_invokes_chat,
    ConfiguredEmpty
);
check_case!(weak_primary_cannot_guess_the_state, Weak);
check_case!(below_the_local_read_floor_cannot_guess_the_state, LowWake);
check_case!(contested_wake_cannot_guess_the_state, Contested);
check_case!(contradictory_room_cannot_guess_the_state, OtherRoom);
check_case!(
    quoted_verifier_with_same_tokens_cannot_guess_the_state,
    Quoted
);
check_case!(
    unsupported_verifier_surface_cannot_guess_the_state,
    Unsupported
);
check_case!(cut_context_stays_silent, Cut);

#[tokio::test]
async fn voseo_reads_only_the_explicit_room_without_opening_an_action_window() -> Result {
    for case in [
        Case::Strong,
        Case::Inverted,
        Case::Agreed,
        Case::ConfiguredEmpty,
        Case::NoGrant,
    ] {
        trial(case, DIRECT).await?;
    }
    Ok(())
}

#[tokio::test]
async fn voseo_requires_uncontested_evidence_above_both_floors() -> Result {
    for case in [
        Case::Borderline,
        Case::Weak,
        Case::LowWake,
        Case::Contested,
        Case::Cut,
        Case::Continued,
        Case::Ambiguous,
    ] {
        trial(case, DIRECT).await?;
    }
    Ok(())
}

#[tokio::test]
async fn voseo_cannot_accept_a_conflicting_or_unmarked_verifier() -> Result {
    for case in [
        Case::Unmarked,
        Case::Blank,
        Case::OtherRoom,
        Case::Quoted,
        Case::Unsupported,
    ] {
        trial(case, DIRECT).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_condition_or_a_mention_is_not_a_direct_light_query() -> Result {
    let conditional = "non_immediate:subjunctive_cond";
    let unverified = "unverified_wake";
    for (text, reason) in [
        (
            "Nexa, si quedó prendida la luz del escritorio, apagala.",
            conditional,
        ),
        (
            "Nexa, ¿me decís si quedó prendida la luz del escritorio y la apagás?",
            conditional,
        ),
        (
            "Nexa, me decís si quedó prendida la luz del escritorio.",
            conditional,
        ),
        (
            "Nexa, ¿le decís a Ana si quedó prendida la luz del escritorio?",
            conditional,
        ),
        (
            "Nexa, «¿me decís si quedó prendida la luz del escritorio?»",
            unverified,
        ),
        (
            "Nexa, ¿me decís si quedó prendida la luz del escritorio? Mejor no.",
            conditional,
        ),
        (
            "Nexa, ¿me decís si quedó prendida la luz del escritorio, Siri?",
            unverified,
        ),
        ("Nexa, ¿me decís si quedó prendida la luz?", conditional),
        (
            "¿Me decís si quedó prendida la luz del escritorio?",
            unverified,
        ),
    ] {
        trial(Case::Negative(reason), text).await?;
    }
    Ok(())
}
