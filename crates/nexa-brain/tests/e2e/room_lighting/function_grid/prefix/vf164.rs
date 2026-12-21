//! VF164. Inject the peer's final flags at the Brain boundary. The winner's
//! two strong, identical readings cannot speak for the missing clause.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Solo,
    ExplicitRoom,
    AskRoom,
    PeerCut,
    ChatCut,
}
use Case::*;

async fn probe(kind: Kind, goal: Goal, text: &str, case: Case) -> Result {
    let secondary = kind == Kind::MultiRateWake;
    // Exercise public retention in Legacy on the primary lamp pair. The
    // other fixtures also exercise the same boundary during private review.
    let legacy = kind == Kind::Command && goal == LightOff;
    let (mut h, ha, state) = house::setup_with_mode(
        goal,
        |cfg| {
            configure(cfg, goal, !secondary);
            if secondary {
                cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
                    room_id: DESK.into(),
                    verifier_model: "stt/verifier".into(),
                });
            }
        },
        !legacy,
    )
    .await?;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let cut = matches!(case, PeerCut | ChatCut);
    let clip = v1::AudioUtterance {
        kind: kind.into(),
        uncontested_wake: case == Solo,
        ambiguous_source: case != Solo,
        leading_speech_cut: cut,
        parakeet_shadow_text: text.into(),
        parakeet_latency_ms: 80,
        ..command(TEST, 0.80)
    };
    let turn = inject(&h, &mut events, clip, text).await?;
    let applied = matches!(case, Solo | ExplicitRoom);
    if cut {
        rejected(&turn, CUT);
        for key in ["transcript", "normalized"] {
            assert!(
                turn.get(key) == Some(&Value::Null),
                "{kind:?} {case:?} {key}"
            );
        }
        if case == ChatCut {
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
        }
        // Challenge the parent even though audiod would not arm it.
        no_child(&mut h, TEST).await?;
    } else {
        assert_eq!(turn["admitted"], true, "{kind:?} {case:?}");
        assert_eq!(turn["path"], goal.path());
        if legacy {
            assert!(turn["transcript"].as_str() == Some(text));
            let history = h
                .client
                .list_conversations(v1::ListConversationsRequest {
                    actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                    room_id: DESK.into(),
                    ..Default::default()
                })
                .await?
                .into_inner();
            let rows: Vec<Value> = serde_json::from_str(&history.payload_json)?;
            assert!(
                matches!(rows.as_slice(), [row] if row["conversation_id"] == TEST
                && row["routing"]["transcript"].as_str() == Some(text))
            );
        }
        if secondary {
            assert_eq!(turn["multi_rate_gate"], "matched");
        }
        if kind == Kind::RecoveredCommand {
            assert_eq!(turn["reason"], "recovered_room");
        }
        let reply = if case == AskRoom {
            assert_eq!(turn["reason"], "ask_explicit_room");
            "Repetí mi nombre y el pedido con la habitación."
        } else if goal == Dim {
            "En el escritorio, la luz está al 40 por ciento."
        } else {
            goal.reply()
        };
        playback(&mut h, &mut events, TEST, reply).await?;
    }
    house::check_with(&catalog(&mut h).await?, &state, goal, applied, goal != Dim)?;
    drop(events);
    // The fixture supplies Quiet if asked. A veto must precede that request
    // and leave no public history, receipt, model traffic or audio.
    let effects: &[Goal] = if applied { &[goal] } else { &[] };
    finish(h, ha, effects, if cut { &[] } else { &[TEST] }, 1).await
}

#[tokio::test]
async fn a_spoken_room_resolves_a_tie_but_never_restores_an_omitted_clause() -> Result {
    for kind in [Kind::Command, Kind::RecoveredCommand] {
        for case in [ExplicitRoom, PeerCut] {
            probe(kind, LightOff, "Nexa, apagá la luz del escritorio", case).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_paused_percentage_cannot_even_ask_for_the_room_after_a_peer_cut() -> Result {
    for case in [Solo, AskRoom, PeerCut] {
        probe(
            Kind::Command,
            Dim,
            "Nexa… poné la luz al 40 por ciento.",
            case,
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_paired_pause_cannot_restore_the_desk_plan() -> Result {
    for case in [Solo, PeerCut] {
        probe(
            Kind::MultiRateWake,
            RoomOff,
            "Nexa… apagá el escritorio.",
            case,
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_peer_cut_also_stops_a_conversational_route_before_inference() -> Result {
    // Keep the same lit desk as the primary switch control.
    probe(
        Kind::Command,
        LightOff,
        "Nexa, contame algo sobre trenes",
        ChatCut,
    )
    .await
}
