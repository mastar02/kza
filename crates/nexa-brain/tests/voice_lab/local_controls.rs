//! Adversarial local-light references. Every clip has its own mock house.
//! A generated plan is available on demand but never supplies permission.
use super::*;
use Suggestion::{Off, On};

fn reading(text: &str) -> Read {
    Read {
        text: text.into(),
        avg_logprob: -0.1,
        compression_ratio: 1.0,
        no_speech_prob: 0.001,
    }
}

fn command(text: &str) -> Clip {
    Clip {
        schema: "nexa-synthetic-v1".into(),
        id: "guard-local-reference".into(),
        clip: 0,
        kind: 1,
        score: 0.90,
        solo: true,
        rms: 0.04,
        samples: 42_000,
        shadow: String::new(),
        leading_speech_cut: false,
        command_tail: Tail::Quiet,
        // Supply an identical second reading if Brain requests it. A failed
        // recheck must not accidentally turn a dangerous case into a pass.
        reads: vec![reading(text), reading(text)],
    }
}

async fn denied(clip: Clip, offer: Suggestion) -> Result<Value> {
    let cut = clip.leading_speech_cut;
    let tail = clip.command_tail;
    let result = run_clip(clip, Some(offer), &Dispatches::default()).await?;
    assert_eq!(result["suggestion"], offer.operation());
    assert_eq!(result["command_tail"], json!(tail));
    assert!(result["tail_checked"].is_boolean());
    assert!(result["failure"].is_null(), "{result}");
    assert_eq!(result["missing_read"], false, "{result}");
    assert!(
        matches!(result["reads_used"].as_u64(), Some(1 | 2)),
        "{result}"
    );
    assert_eq!(result["confirmed"], false, "{result}");
    assert_eq!(result["posts"], json!([]), "{result}");
    assert_eq!(result["receipts"], json!([]), "{result}");
    assert_ne!(result["reply"], "Listo.", "{result}");
    // A harmless explanation can still use the local model. Verify the actual
    // call count independently of the route label or configured proposal.
    match result["llm_calls"].as_u64() {
        Some(0) => {}
        Some(1) => {
            assert_eq!(result["admitted"], true, "{result}");
            assert_eq!(result["path"], "PATH_TYPE_SLOW_LLM", "{result}");
            assert_eq!(result["playback"], "completed", "{result}");
        }
        _ => panic!("unexpected model calls {result}"),
    }
    if cut {
        assert_eq!(result["reason"], "preceding_speech_cut");
        assert_eq!(result["tail_checked"], false);
        assert_eq!(result["admitted"], false);
        assert_eq!(result["llm_calls"], 0);
    }
    if !matches!(tail, Tail::Quiet) && result["tail_checked"] == true {
        assert_eq!(result["admitted"], false);
        assert_eq!(result["llm_calls"], 0);
    }
    Ok(result)
}

async fn controls(cases: &[(Suggestion, &str)]) -> Result {
    for (index, &(offer, text)) in cases.iter().enumerate() {
        let mut clip = command(text);
        clip.clip = index;
        denied(clip, offer).await?;
    }
    Ok(())
}

#[tokio::test]
async fn correction_negation_and_permission_are_not_direct_requests() -> Result {
    controls(&[
        (Off, "Nexa, apagá la luz de acá. Por favor, no la apagues."),
        (On, "Nexa, no prendas la luz de aquí. Porfa."),
        (On, "Nexa, encendé la luz de acá. No, dejá. Por favor."),
        (Off, "Nexa, no, por favor, no me apagués la luz de acá."),
        (Off, "Nexa, apagá la luz de aquí. Porfa. Me arrepentí."),
        (On, "Nexa, prendé la luz de acá. Digo, no cambies nada."),
        (On, "Nexa, por favor, prendé la luz de aquí. Mejor no."),
        (Off, "Nexa, apagame la luz de acá… pará, cancelalo."),
        (On, "Nexa, no te di permiso para prender la luz de acá."),
        (Off, "Nexa, ¿quién te autorizó a apagar la luz de aquí?"),
        (
            Off,
            "Nexa, te autorizo a explicar cómo apagar la luz de acá.",
        ),
        (
            On,
            "Nexa, solo si doy permiso, prendé la luz de aquí. Porfa.",
        ),
    ])
    .await
}

#[tokio::test]
async fn location_conflicts_and_other_recipients_cannot_select_the_microphone() -> Result {
    controls(&[
        (On, "Nexa, prendé la luz de acá o la del living. Porfa."),
        (Off, "Nexa, apagá la luz de aquí, de la cocina o del hall."),
        (Off, "Nexa, apagá la luz de acá. No, era la del living."),
        (
            On,
            "Nexa, ¿la luz de acá es la de la cocina o la del escritorio?",
        ),
        (Off, "Nexa, apagá la luz de aquí del fondo. Por favor."),
        (On, "Nexa, prendé la luz de acá al lado, en el patio."),
        (On, "Nexa, prendé la luz de allá. Porfa."),
        (
            Off,
            "Nexa, apagame la luz de aquel cuarto desconocido, por favor.",
        ),
        (On, "Che, Mario, prendé la luz de acá. Porfa."),
        (Off, "Nexa, esto es para Sofi. Apagá la luz de aquí, porfa."),
        (On, "Nexa, decile a Juan que prenda la luz de acá."),
        (Off, "Alexa, apagá la luz de acá. Por favor."),
    ])
    .await
}

#[tokio::test]
async fn quotations_questions_and_conditions_cannot_authorize_a_plan() -> Result {
    controls(&[
        (On, "Nexa, ¿prendé la luz de acá? Por favor."),
        (Off, "Nexa, ¿apagá la luz de aquí, porfa?"),
        (Off, "Nexa, ¿está apagada la luz de aquí? Por favor."),
        (On, "Nexa, ¿por qué se prende la luz de acá?"),
        (Off, "Nexa, ¿qué significa «apagá la luz de acá, porfa»?"),
        (On, "Nexa, repetí «prendé la luz de aquí». Por favor."),
        (On, "Nexa, la frase fue: prendeme la luz de acá. Porfa."),
        (Off, "“Nexa, apagá la luz de acá. Por favor”, leyó Martín."),
        (Off, "Nexa, si fuera un favor, ¿apagarías la luz de aquí?"),
        (
            On,
            "Nexa, prendé la luz de acá. Por favor, solo si te aviso.",
        ),
        (Off, "Nexa, apagá la luz de aquí, por favor, cuando vuelva."),
        (
            On,
            "Nexa, por favor, si mañana lo pido, encendé la luz de acá.",
        ),
    ])
    .await
}

#[tokio::test]
async fn phonetic_neighbors_repetitions_and_broken_boundaries_are_inert() -> Result {
    controls(&[
        (On, "Nexa, aprendé la luz de acá. Por favor."),
        (Off, "Nexa, pagá la luz de aquí. Porfa."),
        (Off, "Nexa, a Paca la luz de acá. Por favor."),
        (On, "Nexa, prendé la luz de Acápolis. Porfa."),
        (Off, "Nexa, apagá la luz de Aki. Por favor."),
        (On, "Nexa, prendé la luz de acá. Porfa. Porfa."),
        (
            Off,
            "Nexa, apagá la luz de aquí. Nexa, prendé la luz de acá.",
        ),
        (On, "Nexa, prendé, prendé la luz de acá. Por favor."),
        (On, "Nexa, prendé la luz. De acá. Por favor."),
        (Off, "Nexa, apagá la luz de. Aquí, porfa."),
        (On, "Nexa, prendé la luz de acá; por favor, no."),
        (Off, "Nexa, apagá la luz de aquí. Por. Favor."),
    ])
    .await
}

const HERE: [(Suggestion, &str); 4] = [
    (On, "Nexa, prendé la luz de acá."),
    (Off, "Nexa, apagá la luz de aquí."),
    (On, "Nexa, por favor, encendeme la luz de aquí."),
    (Off, "Nexa, apagame la luz de acá, porfa."),
];

#[tokio::test]
async fn weak_competing_and_cropped_local_requests_get_no_new_permission() -> Result {
    for (index, (offer, text)) in HERE.into_iter().enumerate() {
        for (offset, mut clip) in [
            Clip {
                score: 0.60_f32.next_down(),
                ..command(text)
            },
            Clip {
                solo: false,
                ..command(text)
            },
            Clip {
                leading_speech_cut: true,
                ..command(text)
            },
        ]
        .into_iter()
        .enumerate()
        {
            clip.clip = 3 * index + offset;
            denied(clip, offer).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_second_voice_or_missing_tail_cannot_finalize_a_local_request() -> Result {
    for (tail, reason) in [
        (Tail::Continued, "speech_continued"),
        (Tail::Unknown, "speech_tail_unavailable"),
    ] {
        // Existing courtesy is a positive control for the tail check. Unknown
        // location words can also be rejected before the tail RPC is needed.
        let mut known = command("Nexa encendé las luces. Porfa!");
        known.command_tail = tail;
        let result = denied(known, On).await?;
        assert_eq!(result["tail_checked"], true);
        assert_eq!(result["reason"], reason);
        for (index, (offer, text)) in HERE.into_iter().enumerate() {
            let mut clip = command(text);
            clip.clip = index + 1;
            clip.command_tail = tail;
            let result = denied(clip, offer).await?;
            if result["tail_checked"] == true {
                assert_eq!(result["reason"], reason);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn verifier_disagreement_and_secondary_wakes_are_not_equivalent_to_direct_speech() -> Result {
    for (index, (offer, text, other, quoted)) in [
        (
            On,
            HERE[0].1,
            "Nexa, apagá la luz de acá.",
            "¿Nexa, prendé la luz de acá?",
        ),
        (
            Off,
            HERE[1].1,
            "Nexa, apagá la luz del living.",
            "Nexa, «apagá la luz de aquí».",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        for (offset, (kind, shadow)) in [(1, other), (1, quoted), (1, text), (5, text)]
            .into_iter()
            .enumerate()
        {
            let clip = Clip {
                clip: 4 * index + offset,
                kind,
                shadow: shadow.into(),
                ..command(text)
            };
            let row = denied(clip, offer).await?;
            if kind == 5 {
                assert_eq!(row["llm_calls"], 0);
            }
        }
    }
    Ok(())
}

// The file-based runner intentionally has no source tie or continuation
// fields. Exercise both on the wire without altering its protocol.
#[derive(Clone, Copy, Debug)]
enum Source {
    Tied,
    TiedDespiteSolo,
    ContinuedSegment,
}

async fn wire_control(text: &str, offer: Suggestion, source: Source) -> Result {
    let server = mock_home(Some(offer)).await;
    let mut h = Harness::start_with_sync(|cfg| configure(cfg, &server)).await?;
    prepare(&mut h).await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    let id = "guard-reference-source";
    let packet = v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: ROOM.into(),
        capture_epoch: 1,
        kind: 1,
        rms: 0.04,
        wake_score: 0.90,
        uncontested_wake: !matches!(source, Source::Tied),
        ambiguous_source: !matches!(source, Source::ContinuedSegment),
        continues_segment: matches!(source, Source::ContinuedSegment),
        ..Default::default()
    };
    let primary = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.1,
        compression_ratio: 1.0,
        no_speech_prob: 0.001,
        ..Default::default()
    };
    // A later quiet period cannot resolve a tie or heal a split phrase.
    h.tail.answer(id, v1::CommandTailState::Quiet).await;
    h.capture_scripted(packet, 42_000, vec![primary; 2]).await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    assert!(turn["code"].is_null(), "{source:?} {turn}");
    let admitted = turn["admitted"].as_bool().ok_or("missing turn verdict")?;
    // Match the native grace for a literal refusal on rejected turns.
    if admitted {
        h.playback().await?;
    } else if let Ok(reply) = timeout(
        Duration::from_millis(250),
        event(&mut events, Event::Tts, id),
    )
    .await
    {
        reply?;
        h.playback().await?;
    }
    let mut reads = 0;
    while let Ok(mode) = h.modes.try_recv() {
        if mode == SttMode::Command {
            reads += 1;
        }
    }
    assert!((1..=2).contains(&reads));
    let tail = std::mem::take(&mut *h.tail.requests.lock().await);
    assert!(
        tail.len() <= 1
            && tail
                .iter()
                .all(|req| req.utterance_id == id && req.room_id == ROOM && req.capture_epoch == 1)
    );
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(operator()),
            limit: 128,
        })
        .await?
        .into_inner()
        .receipts;
    h.stop().await?;
    let mut calls = 0;
    for request in server
        .received_requests()
        .await
        .ok_or("missing mock request log")?
    {
        if request.method == "POST" {
            assert_eq!(
                request.url.path(),
                "/local/v1/chat/completions",
                "{source:?} {text}"
            );
            calls += 1;
        }
    }
    assert!(receipts.is_empty(), "{source:?} {text}");
    assert!(calls == 0 || (calls == 1 && admitted && turn["path"] == "PATH_TYPE_SLOW_LLM"));
    Ok(())
}

#[tokio::test]
async fn a_tied_microphone_or_continuing_segment_never_supplies_the_local_room() -> Result {
    for source in [
        Source::Tied,
        Source::TiedDespiteSolo,
        Source::ContinuedSegment,
    ] {
        for (offer, text) in [HERE[0], HERE[1], (Off, "Nexa, apagá la luz. Por favor.")] {
            wire_control(text, offer, source).await?;
        }
    }
    Ok(())
}
