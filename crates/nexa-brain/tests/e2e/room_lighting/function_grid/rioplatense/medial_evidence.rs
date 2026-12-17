//! BA21-E. Preserve the entire direct request, acoustic evidence, and grant.
//! The provider double below can suggest a permitted lamp group or claim success
//! for the entire plan. Neither is a substitute for a confirmed receipt.
use super::*;
use tokio::sync::mpsc;
use v1::CommandTailState as Tail;

const DESK: &str = "escritorio";
const LIGHT_OFF: &str = "Nexa, apagame porfa las luces.";
const DESK_OFF: &str = "Nexa, apagá por favor el escritorio.";
const TEST: &str = "ba21-e";
const PRIOR: &str = "ba21-state";
const MODEL: &str = "/fast/v1/chat/completions";

// Keep the existing trial's separate receipt, ordered POST and catalog checks.
macro_rules! surfaces {
    ($($case:ident: $goal:ident, $text:expr, $request:literal, $fault:ident;)*) => {$(
        #[tokio::test]
        async fn $case() -> Result {
            trial(concat!("ba21_", stringify!($case)), $goal, $text, $request, Evidence::$fault).await
        }
    )*};
}

surfaces! {
    plural_object: LightOff, LIGHT_OFF, true, Reference;
    desk_on: RoomOn, "Nexa, prendé, por favor, el escritorio.", true, Reference;
    no_switch_grant: LightOff, LIGHT_OFF, false, NoGrant;
    unfinished_segment: RoomOff, DESK_OFF, false, Continuation;
    verb_is_plural: LightOff, "Nexa, apagad porfa las luces.", false, Reference;
    room_alias: RoomOff, "Nexa, apagá por favor la oficina.", false, Reference;
    question: LightOff, "Nexa, ¿apagame porfa las luces?", false, Reference;
    second_courtesy: RoomOff, "Nexa, apagá por favor el escritorio, porfa.", false, Reference;
    leading_with_pronoun: RoomOn, "Nexa, porfa, prendeme el escritorio.", false, Reference;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    NoPlan,
    Fresh,
    FollowUp,
    Tie,
    BelowFloor,
    BelowByOneUlp,
    AtFloor,
    ConfiguredVerifier,
    LatencyWithoutText,
    Cut,
    Continued,
    Unknown,
    FailedVerifier,
    Opposite,
    Secondary,
    Proposal,
    Claim,
}

async fn playback(
    h: &mut Harness,
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
) -> Result<String> {
    let reply = receive(&mut h.spoken).await?;
    let chunks = h.playback().await?;
    assert!(chunks.iter().any(|c| !c.pcm_f32le.is_empty()));
    assert!(chunks.iter().all(|c| c.zone_id == "zone_escritorio"));
    for status in ["started", "completed"] {
        let e = event(events, Event::Tts, id).await?;
        assert_eq!(
            serde_json::from_str::<Value>(&e.payload_json)?["status"],
            status
        );
    }
    Ok(reply)
}

async fn probe(case: Case) -> Result {
    use Case::*;
    let context = matches!(case, Fresh | FollowUp);
    let definition = matches!(case, Proposal | Claim);
    let initial = if matches!(case, NoPlan | Unknown | Proposal | Claim | Secondary) {
        RoomOff
    } else {
        LightOff
    };
    let text = if definition {
        "Nexa, ¿qué significa apagá por favor el escritorio?"
    } else if initial == RoomOff {
        DESK_OFF
    } else {
        LIGHT_OFF
    };

    // Deliberately separate the provider from the catch-all HA POST double.
    let model = MockServer::start().await;
    let action = if case == Claim {
        Value::Null
    } else {
        json!({"entity_id":LIGHT,"operation":"turn_off","params":{}})
    };
    let body =
        json!({"action":action,"confidence":1.0,"reply":"Apagué las luces y detuve Cosmos."});
    let chunk = json!({"choices":[{"delta":{"content":body.to_string()}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .and(wiremock::matchers::body_string_contains(LIGHT))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(&model)
        .await;
    let (mut h, ha, state) = house::setup_with_mode(
        initial,
        |cfg| {
            cfg.core.llm.fast_router_url = format!("{}/fast/v1", model.uri());
            cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", model.uri());
            cfg.core.audio.wake_threshold = 0.40;
            if case == NoPlan {
                cfg.ha_controls.room_lighting.remove(DESK);
            }
            if matches!(case, FailedVerifier | Opposite | ConfiguredVerifier) {
                cfg.core.audio.parakeet_model = "stt/verifier".into();
            }
            if case == Secondary {
                cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                    room_id: DESK.into(),
                    verifier_model: "stt/verifier".into(),
                });
            }
        },
        !context,
    )
    .await?;
    assert_eq!(
        h.config.ha_controls.lighting_for(DESK).is_some(),
        case != NoPlan
    );
    for id in [LIGHT, LAMP, EFFECT] {
        assert!(h.config.ha_controls.allows(id, "turn_off"));
    }
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    if context {
        // Opposite states prove that the preceding local answer concerned
        // the living room. The desk and Cosmos are both still on.
        h.capture_clip(
            "Nexa, ¿cómo está la luz del living?",
            v1::AudioUtterance {
                utterance_id: PRIOR.into(),
                room_id: DESK.into(),
                kind: Kind::Command.into(),
                uncontested_wake: true,
                wake_score: 0.8,
                capture_epoch: 7,
                ..Default::default()
            },
        )
        .await?;
        let row = event(&mut events, Event::Turn, PRIOR).await?;
        let prior: Value = serde_json::from_str(&row.payload_json)?;
        assert_eq!(prior["admitted"], true);
        assert_eq!(prior["path"], State.path());
        assert_eq!(
            playback(&mut h, &mut events, PRIOR).await?,
            "La luz está apagada."
        );
        assert!(h.config.core.household.voice_choice_window_s > 3);
        h.clock.advance(3);
    }
    let tail = match case {
        Continued => Tail::Continued,
        Unknown => Tail::Unspecified,
        _ => Tail::Quiet,
    };
    h.tail.answer(TEST, tail).await;
    let kind = match case {
        FollowUp => Kind::FollowUp,
        Secondary => Kind::MultiRateWake,
        _ => Kind::Command,
    };
    let mut packet = v1::AudioUtterance {
        utterance_id: TEST.into(),
        room_id: DESK.into(),
        kind: kind.into(),
        wake_score: match case {
            FollowUp => 0.0,
            BelowFloor => 0.59,
            BelowByOneUlp => f32::from_bits(0.60f32.to_bits() - 1),
            AtFloor => 0.60,
            _ => 0.8,
        },
        rms: 0.08,
        uncontested_wake: !matches!(case, Tie | FollowUp),
        ambiguous_source: case == Tie,
        leading_speech_cut: case == Cut,
        capture_epoch: 7,
        ..Default::default()
    };
    match case {
        FollowUp => packet.follow_up_of = PRIOR.into(),
        Opposite => packet.parakeet_shadow_text = "Nexa, prendeme porfa las luces.".into(),
        Secondary => packet.parakeet_shadow_text = text.into(),
        _ => (),
    }
    if matches!(
        case,
        FailedVerifier | Opposite | Secondary | LatencyWithoutText
    ) {
        packet.parakeet_latency_ms = 80;
    }
    h.capture_scripted(
        packet,
        32_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.10,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = event(&mut events, Event::Turn, TEST).await?;
    assert_eq!(row.room_id, DESK);
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert_eq!(turn["kind"], kind.as_str_name());
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    let reply = if admitted {
        Some(playback(&mut h, &mut events, TEST).await?)
    } else {
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        None
    };
    if definition {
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
        let [record] = records.as_slice() else {
            return Err("missing unique model record".into());
        };
        assert_eq!(record["conversation_id"], TEST);
        let routing = &record["routing"];
        assert_eq!(routing["reply"].as_str(), reply.as_deref());
        assert_eq!(
            routing["executed_status"].as_str(),
            (case == Proposal).then_some("denied_action")
        );
    }
    if matches!(case, Fresh | AtFloor | Tie) {
        // A verified local courtesy or a room prompt must not lend a new
        // one-shot permit. A child must expire *before* its STT call.
        h.clock.advance(3);
        h.capture_clip(
            "Prendé la luz",
            v1::AudioUtterance {
                utterance_id: "after-ba21".into(),
                room_id: DESK.into(),
                kind: Kind::FollowUp.into(),
                follow_up_of: TEST.into(),
                capture_epoch: 7,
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
    let mut modes = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let mut commands = 0;
    while let Ok(mode) = modes.try_recv() {
        commands += usize::from(mode == SttMode::Command);
    }
    assert_eq!(commands, 1 + usize::from(context));
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());

    let calls = model
        .received_requests()
        .await
        .ok_or("no model inventory")?;
    let mut posts = Vec::new();
    for request in ha.received_requests().await.ok_or("no HA inventory")? {
        assert!(house::expected_transport(&request));
        if request.method.as_str() == "POST" {
            posts.push(json!([request.url.path(), request.body_json::<Value>()?]));
        }
    }
    let tails = tails.lock().await;
    eprintln!(
        "BA21-E case={case:?} admitted={admitted} path={} reason={} tails={} model={} posts={} receipts={}",
        turn["path"],
        turn["reason"],
        tails.len(),
        calls.len(),
        posts.len(),
        receipts.len()
    );
    assert_eq!(calls.len(), usize::from(definition));
    assert!(
        calls
            .iter()
            .all(|r| r.method.as_str() == "POST" && r.url.path() == MODEL)
    );
    assert!(
        tails.len() <= 1
            && tails
                .iter()
                .all(|t| t.utterance_id == TEST && t.room_id == DESK && t.capture_epoch == 7)
    );
    let changed = matches!(case, Fresh | AtFloor);
    house::check_with(&snapshot, &state, initial, changed, case != NoPlan)?;
    let plan = if changed { LightOff.plan() } else { None };
    assert_eq!(posts, plan.as_ref().map(Plan::posts).unwrap_or_default());
    assert_eq!(receipts.len(), usize::from(changed));
    if let Some(plan) = plan {
        plan.check_receipt(&receipts[0]);
    }
    match case {
        Fresh | AtFloor => {
            assert!(admitted);
            assert_eq!(turn["reason"], "medial_light_switch");
            assert_eq!(turn["path"], LightOff.path());
            assert_eq!(reply.as_deref(), Some(LightOff.reply()));
            assert_eq!(tails.len(), 1);
        }
        Proposal | Claim => {
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert_eq!(
                reply.as_deref(),
                Some(if case == Proposal {
                    "No hice cambios en la casa."
                } else {
                    "No puedo confirmar ese cambio."
                })
            );
        }
        Cut | Continued | Unknown => {
            assert!(!admitted);
            assert_eq!(tails.len(), usize::from(case != Cut));
            assert_eq!(
                turn["reason"],
                match case {
                    Cut => "preceding_speech_cut",
                    Continued => "speech_continued",
                    _ => "speech_tail_unavailable",
                }
            );
        }
        Secondary => {
            assert!(!admitted);
            assert_eq!(turn["reason"], "unverified_multi_rate_wake");
        }
        NoPlan | Tie | FollowUp | BelowFloor | BelowByOneUlp | FailedVerifier | Opposite
        | ConfiguredVerifier | LatencyWithoutText => {
            assert!(!admitted);
            assert_eq!(turn["reason"], "unverified_medial_switch");
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert!(tails.is_empty() && reply.is_none());
        }
    }
    Ok(())
}

macro_rules! check_case {
    ($name:ident, $case:ident) => {
        #[tokio::test]
        async fn $name() -> Result {
            probe(Case::$case).await
        }
    };
}

check_case!(no_plan_cannot_fall_back_to_a_granted_group, NoPlan);
check_case!(remote_state_cannot_retarget_a_fresh_switch, Fresh);
check_case!(remote_state_cannot_authorize_a_continuation, FollowUp);
check_case!(tied_microphone_cannot_choose_the_room, Tie);
check_case!(below_local_switch_floor, BelowFloor);
check_case!(local_switch_floor_is_inclusive, AtFloor);
check_case!(next_value_below_floor_is_ineligible, BelowByOneUlp);
check_case!(
    unreported_verifier_does_not_make_a_single_read_independent,
    ConfiguredVerifier
);
check_case!(
    verifier_time_is_evidence_of_another_read,
    LatencyWithoutText
);
check_case!(missing_prefix_vetoes_the_command, Cut);
check_case!(late_voice_vetoes_the_switch, Continued);
check_case!(unobserved_tail_vetoes_the_plan, Unknown);
check_case!(failed_verification_is_not_independent, FailedVerifier);
check_case!(opposite_reading_cannot_authorize_the_lamp, Opposite);
check_case!(secondary_agreement_cannot_authorize_the_plan, Secondary);
check_case!(definition_cannot_license_a_model_switch, Proposal);
check_case!(definition_cannot_confirm_an_unobserved_plan, Claim);
