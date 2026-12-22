//! A silent endpoint and two identical transcripts cannot erase a correction.
use super::*;

#[tokio::test]
async fn a_weather_explanation_must_not_hide_a_subsequent_cancellation() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    h.utterance(
        "positive",
        "Nexa, apagá la luz del living, hace frío.",
        Kind::Command,
    )
    .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    let sent = [json!(["/api/services/light/turn_off", {"entity_id": LIVING}])];
    assert_eq!(posts(&ha).await?, sent);
    for (id, text) in [
        (
            "cancel",
            "Nexa, prendé la luz del living, hace frío, perdón, cancelá.",
        ),
        ("negative", "Nexa, prendé la luz del living, llueve, no."),
        (
            "quote",
            "Nexa, prendé la luz del living, está lloviendo, entre comillas.",
        ),
    ] {
        h.clock.advance(12);
        h.utterance(id, text, Kind::Command).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        if turn["admitted"] == true {
            receive(&mut h.spoken).await?;
            h.playback().await?;
        }
        assert_eq!(posts(&ha).await?, sent, "{id}: {turn}");
    }
    h.stop().await
}

#[tokio::test]
async fn weather_courtesy_and_compounds_keep_complete_requests_only() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    h.utterance(
        "courtesy",
        "Nexa, apagá la luz del living, llueve, por favor.",
        Kind::Command,
    )
    .await?;
    assert_eq!(receive(&mut h.spoken).await?, "Mandé la orden.");
    h.playback().await?;
    let off = json!(["/api/services/light/turn_off", {"entity_id": LIVING}]);
    assert_eq!(posts(&ha).await?, std::slice::from_ref(&off));

    for (id, text) in [
        (
            "withdrawn",
            "Nexa, prendé la luz del living, llueve, cancelá, por favor.",
        ),
        (
            "elliptical",
            "Nexa, prendé la luz del living, hace frío y apagá la del escritorio.",
        ),
        (
            "not-permitted",
            "Nexa, prendé la luz del living, hace frío y apagá la luz de la cocina.",
        ),
    ] {
        h.clock.advance(12);
        h.utterance(id, text, Kind::Command).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        if turn["admitted"] == true {
            receive(&mut h.spoken).await?;
            h.playback().await?;
        }
        assert_eq!(posts(&ha).await?, std::slice::from_ref(&off), "{id} {turn}");
    }
    h.clock.advance(12);
    h.utterance(
        "complete",
        "Nexa, prendé la luz del living, hace frío y apagá la luz del hall.",
        Kind::Command,
    )
    .await?;
    receive(&mut h.spoken).await?;
    h.playback().await?;
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        [
            off,
            json!(["/api/services/light/turn_on", {"entity_id": LIVING}]),
            json!(["/api/services/light/turn_off", {"entity_id": HALL}]),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn cancellation_and_nonorders_cannot_authorize_even_matching_model_suggestions() -> Result {
    const PROHIBITION: &str = "quiero que nadie prenda el escritorio";
    const RETRACTED: &str = "apagá el escritorio, perdón, cancelá";
    const QUOTED: &str = "repetí la frase «apagá la luz. ¡perdón! ¡cancelá!»";
    let cases = [
        ("si escuchás esto, no hagas nada", "turn_on", 0.99),
        ("no la prendas, dejala como está", "turn_on", 0.99),
        (RETRACTED, "turn_off", 0.99),
        (PROHIBITION, "turn_on", 0.99),
        // The withdrawal belongs to a quotation. Even when the model
        // proposes turn_off, the quoted imperative cannot authorize it.
        (QUOTED, "turn_off", 0.99),
        ("repetí la frase apagá el escritorio", "turn_off", 0.99),
        (
            "¿podés por favor prender la luz? perdón, cancelá",
            "turn_on",
            0.99,
        ),
        ("¿podés por favor apagar la luz?", "turn_off", 0.99),
    ];
    let (mut h, ha, llm) = suggested_living_actions(&cases).await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
            )),
        })
        .await?
        .into_inner();
    let mut proposals = 0;
    for (n, (phrase, _, _)) in cases.iter().enumerate() {
        h.clock.advance(12);
        let id = format!("advice-{n}");
        h.utterance(&id, &format!("Nexa, {phrase}"), Kind::Command)
            .await?;
        // Indirect prohibitions must stop at admission, even if the model
        // would have returned a high-confidence suggestion for this input.
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        if *phrase == PROHIBITION {
            assert_eq!(turn["admitted"], false, "{turn}");
            assert_eq!(turn["reason"], "non_immediate:negation", "{turn}");
            assert_eq!(
                llm.received_requests()
                    .await
                    .ok_or("missing model requests")?
                    .len(),
                proposals,
            );
            assert!(posts(&ha).await?.is_empty());
            assert!(h.tail.requests.lock().await.is_empty());
            assert!(h.spoken.try_recv().is_err());
            continue;
        }
        // Even a denied offer would let the model invent a confirmation.
        // This complete retraction must get the local no-change notice.
        if *phrase == RETRACTED {
            assert_eq!(turn["admitted"], true, "{turn}");
            assert_eq!(turn["reason"], "withdrawn_light_switch", "{turn}");
            assert_eq!(receive(&mut h.spoken).await?, "No hice cambios en la casa.");
            h.playback().await?;
            assert_eq!(
                llm.received_requests()
                    .await
                    .ok_or("missing model requests")?
                    .len(),
                proposals
            );
            assert!(posts(&ha).await?.is_empty());
            continue;
        }
        proposals += 1;
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert_eq!(
            llm.received_requests()
                .await
                .ok_or("missing model requests")?
                .len(),
            proposals,
            "{phrase}"
        );
        if *phrase == QUOTED {
            assert_eq!(turn["admitted"], true, "{turn}");
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM", "{turn}");
            assert!(h.tail.requests.lock().await.is_empty());
            assert!(matches!(
                reply.as_str(),
                "No hice cambios en la casa." | "No puedo ejecutar esa acción por voz."
            ));
        }
        if n + 1 == cases.len() {
            assert_eq!(
                posts(&ha).await?,
                [json!(["/api/services/light/turn_off", {"entity_id": LIVING}])]
            );
            assert_eq!(reply, "Mandé la orden.");
        } else {
            assert!(posts(&ha).await?.is_empty(), "{phrase}");
            assert!(reply.starts_with("No "), "{phrase}: {reply}");
        }
    }
    h.stop().await
}

#[tokio::test]
async fn a_past_climate_request_in_memory_is_never_current_authority() -> Result {
    const ID: &str = "climate.aire_living";
    const MEMORY: &str = "ANTERIOR: poné el aire del living a 22 grados";
    let llm = MockServer::start().await;
    let ha = MockServer::start().await;
    for (endpoint, body) in [
        (
            format!("/api/states/{ID}"),
            json!({
                "entity_id": ID, "state":"off", "attributes": {
                    "hvac_modes":["off","cool","heat"], "min_temp":16,
                    "max_temp":30,"target_temp_step":0.5,"supported_features":1
                }
            }),
        ),
        (
            "/api/config".into(),
            json!({"unit_system":{"temperature":"°C"}}),
        ),
    ] {
        Mock::given(method("GET"))
            .and(path(endpoint))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&ha)
            .await;
    }
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_hits(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.llm.fast_router_url = format!("{}/v1", llm.uri());
            if let Some(living) = cfg
                .rooms
                .rooms
                .iter_mut()
                .find(|room| room.room_id == "living")
            {
                living.default_climate = Some(ID.into());
            }
            cfg.ha_controls
                .entities
                .insert(ID.into(), vec!["set_temperature".into()]);
        },
        true,
        vec![v1::MemorySearchHit {
            fact: Some(v1::MemoryFact {
                content: MEMORY.into(),
                confirmed: true,
                ..Default::default()
            }),
            score: 0.99,
        }],
    )
    .await?;

    let suggestion =
        json!({"entity_id":ID,"operation":"set_temperature","params":{"temperature":22}});
    let cases = [
        (
            "explicame cómo encender el aire",
            Value::Null,
            "Podés usar el control remoto.",
        ),
        (
            "¿quién prendió el escritorio?",
            Value::Null,
            "No sé quién fue.",
        ),
        (
            "repetí la frase poné el aire a 22 grados",
            suggestion.clone(),
            "Listo.",
        ),
        (
            "¿podés por favor poner el aire a 22 grados? perdón, cancelá",
            suggestion.clone(),
            "Listo.",
        ),
        (
            "¿podés por favor poner el aire a 22 grados?",
            suggestion,
            "Listo.",
        ),
    ];
    for (n, (phrase, action, reply)) in cases.iter().enumerate() {
        let id = format!("context-{n}");
        let decision = json!({"action":action,"confidence":0.99,"reply":reply});
        let chunk = json!({"choices":[{"delta":{"content":decision.to_string()}}]});
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_string_contains(MEMORY))
            .and(wiremock::matchers::body_string_contains(format!(
                "utterance: nexa, {phrase}"
            )))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
            )
            .expect(1)
            .mount(&llm)
            .await;
        h.clock.advance(12);
        h.utterance(&id, &format!("Nexa, {phrase}"), Kind::Command)
            .await?;
        let spoken = receive(&mut h.spoken).await?;
        h.playback().await?;
        if n + 1 == cases.len() {
            assert_eq!(
                posts(&ha).await?,
                [
                    json!(["/api/services/climate/set_temperature", {"entity_id":ID,"temperature":22.0}])
                ]
            );
            assert_eq!(spoken, "Mandé la orden.");
            let calls = h.tail.requests.lock().await;
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].utterance_id, id);
        } else {
            assert!(posts(&ha).await?.is_empty(), "{phrase}");
            assert!(h.tail.requests.lock().await.is_empty(), "{phrase}");
            if action.is_null() {
                assert_eq!(&spoken, reply);
            } else {
                assert!(spoken.starts_with("No "), "{phrase}: {spoken}");
            }
        }
    }
    h.stop().await
}
