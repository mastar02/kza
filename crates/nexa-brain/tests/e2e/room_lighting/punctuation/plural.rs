//! VV47. Scripted Spanish plural imperatives, with every POST on loopback.
//! An LLM request is observable separately from a command sent to the house.
use super::*;

const OFF: &str = "Nexa, apagad la luz.";
const ON: &str = "Nexa encended las luces";
const FORMS: [(&str, bool); 3] = [(OFF, false), (ON, true), ("Nexa prended la luz", true)];
const MODEL: &str = "/fast/v1/chat/completions";
const DENIED: &str = "No puedo ejecutar esa acción por voz.";

fn counts(posts: &[String]) -> (usize, usize) {
    let models = posts
        .iter()
        .filter(|p| p.starts_with("/fast/v1/") || p.starts_with("/cloud/v1/"))
        .count();
    (models, posts.len() - models)
}

#[tokio::test]
async fn exact_plural_changes_one_lamp_without_consulting_a_model() -> Result {
    let mut missed = Vec::new();
    for (verb, on) in [("apagad", false), ("encended", true), ("prended", true)] {
        for object in ["la luz", "las luces"] {
            for (name, dot, caps) in [
                ("Nexa,", ".", false),
                ("Nexa", "", false),
                ("NEXA,", "", true),
                ("nexa", ".", true),
            ] {
                let mut body = format!("{verb} {object}");
                if caps {
                    body.make_ascii_uppercase();
                }
                let text = format!("{name} {body}{dot}");
                let trial = observe(&text, clip(0.60), !on, Tail::Quiet).await?;
                let ok = trial.confirmed(false, on)
                    && trial.receipts[0].operation == if on { "turn_on" } else { "turn_off" }
                    && trial.turn["multi_rate_gate"].is_null();
                let (models, services) = counts(&trial.posts);
                eprintln!(
                    "vv47 {text:?} confirmed={ok} model_posts={models} home_posts={services} tails={} reason={}",
                    trial.tails, trial.turn["reason"]
                );
                if !ok {
                    missed.push((text, trial.posts, trial.reply));
                }
            }
        }
    }
    assert!(missed.is_empty(), "{} misses: {missed:?}", missed.len());
    Ok(())
}

async fn unchanged(text: &str, packet: v1::AudioUtterance, tail: Tail, lit: bool) -> Result {
    let trial = observe_with_state(text, packet, lit, tail, Some(lit)).await?;
    let (models, services) = counts(&trial.posts);
    eprintln!(
        "vv47 control {text:?} model_posts={models} home_posts={services} reason={}",
        trial.turn["reason"]
    );
    trial.no_action(text);
    Ok(())
}

#[tokio::test]
async fn never_repair_a_similar_word_another_recipient_or_an_extra_clause() -> Result {
    for text in [
        "Nexa, apagada la luz.",
        "Nexa, apagado la luz.",
        "Nexa, apagadas las luces.",
        "Nexa, ha pagado la luz.",
        "Nexa, ayer apagué la luz.",
        "Nexa, ya estaba apagada la luz.",
        "Nexa, no apagad la luz.",
        "Nexa, no apaguéis la luz.",
        "Nexa, «apagad la luz».",
        "Nexa, dijo apagad la luz.",
        "Repitió «Nexa, apagad la luz».",
        "Nexa, apagad la luz, mejor no.",
        "Nexa, apagad la luz. No, esperá.",
        "Nexa, apagad la luz y el aire.",
        "Nexa, apagad la luz del living.",
        "Nexa, apagad la luz del escritorio.",
        "Nexa, apagad el escritorio.",
        "Nexa, apagad la luz o el escritorio.",
        "Nexa, apagad la luz mañana.",
        "Nexa, apagad la luz si salgo.",
        "¿Nexa, apagad la luz?",
        "Nexa, apagad la luz?",
        "Nexa, apagad la luz...",
        "Nexa, apagad la luz, Alexa.",
        "Alexa, apagad la luz.",
        "Nexia, apagad la luz.",
        "Next up, apagad la luz.",
        "Apagad la luz.",
        "Nexa, apagad.",
        "Nexa, apagad las luz.",
    ] {
        unchanged(text, clip(0.95), Tail::Quiet, true).await?;
    }
    for text in [
        "Nexa, encendida la luz.",
        "Nexa, prendida la luz.",
        "Nexa, aprended la luz.",
        "Nexa, prendieron la luz.",
        "Nexa, ¿encended las luces?",
        "Nexa, no prended la luz.",
        "Nexa, “encended las luces”.",
        "Nexa, encended las luces, no, apagadlas.",
        "Nexa, prended la luz y Cosmos.",
        "Nexa, prended la luz al 40 por ciento.",
        "Nexa, encended la luz amarilla.",
        "Nexa, encended las luces del hall y la cocina.",
    ] {
        unchanged(text, clip(0.95), Tail::Quiet, false).await?;
    }
    Ok(())
}

#[tokio::test]
async fn an_exact_transcript_never_supplies_missing_acoustic_evidence() -> Result {
    for (text, on) in FORMS {
        let lit = !on;
        for case in [
            "below",
            "no_wake",
            "contested",
            "ambiguous",
            "cut",
            "continued",
            "parent",
            "recovered",
            "secondary",
            "empty_verifier",
            "matching_shadow",
            "opposite_shadow",
            "no_local_light",
        ] {
            let mut u = clip(0.95);
            match case {
                "below" => u.wake_score = 0.5999,
                "no_wake" => u.wake_score = 0.0,
                "contested" => u.uncontested_wake = false,
                "ambiguous" => u.ambiguous_source = true,
                "cut" => u.leading_speech_cut = true,
                "continued" => u.continues_segment = true,
                "parent" => u.follow_up_of = "earlier".into(),
                "recovered" => u.kind = Kind::RecoveredCommand.into(),
                "secondary" => u.kind = Kind::MultiRateWake.into(),
                "empty_verifier" => u.parakeet_latency_ms = 5,
                "matching_shadow" => u.parakeet_shadow_text = text.into(),
                "opposite_shadow" => u.parakeet_shadow_text = if lit { ON } else { OFF }.into(),
                // This room has no default. The desk cannot fill that gap.
                "no_local_light" => u.room_id = "hall".into(),
                _ => unreachable!(),
            }
            eprintln!("vv47 evidence={case}");
            unchanged(text, u, Tail::Quiet, lit).await?;
        }
        for tail in [Tail::Continued, Tail::Unspecified] {
            unchanged(text, clip(0.95), tail, lit).await?;
        }
    }
    let mut other = clip(0.95);
    other.room_id = "living".into();
    unchanged(
        "Nexa, apagad la luz del escritorio.",
        other,
        Tail::Quiet,
        true,
    )
    .await
}

type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

async fn turn(events: &mut Events, id: &str) -> Result<Value> {
    let row = event(events, Event::Turn, id).await?;
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    assert!(turn["admitted"].is_boolean(), "{id} {turn}");
    Ok(turn)
}

async fn history(h: &mut Harness) -> Result<Vec<v1::HomeActionReceipt>> {
    let request = v1::ListHaActionsRequest {
        actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
        limit: 10,
    };
    Ok(h.client
        .list_ha_actions(request)
        .await?
        .into_inner()
        .receipts)
}

async fn seed_lamp(h: &mut Harness, ha: &MockServer) -> Result {
    let mut seed = panel("seed", "turn_on");
    seed.entity_id = LIGHT.into();
    let result = h.client.execute_home_action(seed).await?.into_inner();
    assert_eq!(result.status, "confirmed");
    assert_eq!(sent(ha).await, ["light/turn_on"]);
    Ok(())
}

// No new requests can start after shutdown. Drain both channels there so a
// delayed synthesis, a second playback or an orphan frame cannot go unnoticed.
// Admitted trials have already consumed exactly one playback, but no text.
async fn finish(mut h: Harness, admitted: bool, label: &str) -> Result<String> {
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    let reply = if admitted {
        spoken.try_recv()?
    } else {
        String::new()
    };
    assert!(
        spoken.try_recv().is_err() && played.try_recv().is_err(),
        "{label}"
    );
    Ok(reply)
}

async fn routing(h: &mut Harness) -> Result<Value> {
    find_route(h).await?.ok_or_else(|| "missing turn".into())
}

async fn find_route(h: &mut Harness) -> Result<Option<Value>> {
    let snapshot = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            room_id: "escritorio".into(),
            ..Default::default()
        })
        .await?
        .into_inner();
    let rows: Vec<Value> = serde_json::from_str(&snapshot.payload_json)?;
    let mut matching = rows.iter().filter(|row| row["conversation_id"] == ID);
    let row = matching.next();
    assert!(matching.next().is_none(), "duplicate turn");
    Ok(row.map(|r| r["routing"].clone()))
}

async fn scripted_trial(text: &str, on: bool, case: &str) -> Result<Trial> {
    let (requested, opposite) = if on {
        ("turn_on", "turn_off")
    } else {
        ("turn_off", "turn_on")
    };
    // Keep the secondary configuration fixed across a 2x2 cross of packet
    // kind and verifier text. It is independent of the ordinary shadow.
    let dual = case.starts_with("dual_");
    // Cosmos requires both grants and a unique default at load time.
    // Pair both exceptions with a positive control under the same policy.
    let lamp_only = matches!(case, "no_grant" | "shared" | "lamp_reference");
    let (mut h, ha) = setup_with_policy(Mode::Healthy, dual, 1, true, |cfg| {
        if lamp_only {
            cfg.ha_controls.room_lighting.remove("escritorio");
        }
        if case == "no_grant" {
            cfg.ha_controls
                .entities
                .insert(LIGHT.into(), vec![opposite.into()]);
        }
        if case == "shared" {
            let Some(living) = cfg
                .rooms
                .rooms
                .iter_mut()
                .find(|room| room.room_id == "living")
            else {
                panic!("expected a second room to test shared lights");
            };
            living.default_light = Some(LIGHT.into());
        }
        if matches!(case, "verifier_failed" | "verifier_matched") {
            cfg.core.audio.parakeet_model = "stt/verifier".into();
        }
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    assert_eq!(
        h.config.ha_controls.allows(LIGHT, requested),
        case != "no_grant"
    );
    assert!(h.config.ha_controls.allows(LIGHT, opposite));
    assert!(h.config.ha_controls.allows(LAMP, requested));
    assert_eq!(
        h.config.ha_controls.lighting_for("escritorio").is_some(),
        !lamp_only
    );
    assert_eq!(
        h.config
            .rooms
            .rooms
            .iter()
            .filter(|room| room.default_light.as_deref() == Some(LIGHT))
            .count(),
        1 + usize::from(case == "shared")
    );
    if !on {
        seed_lamp(&mut h, &ha).await?;
    }
    let mut events = room_events(&mut h).await?;
    let mut u = clip(0.95);
    u.rms = 0.08;
    let mut read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.10,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    match case {
        "weak" => read.avg_logprob = -0.6001,
        "silence" => read.no_speech_prob = 0.1001,
        "compression" => read.compression_ratio = 2.001,
        "zero_rms" => u.rms = 0.0,
        "verifier_matched" | "dual_primary_matched" => u.parakeet_shadow_text = text.into(),
        "dual_secondary_empty" | "dual_secondary_matched" => {
            u.kind = Kind::MultiRateWake.into();
            if case == "dual_secondary_matched" {
                u.parakeet_shadow_text = text.into();
            }
        }
        "dual_primary_empty" | "no_grant" | "shared" | "verifier_failed" | "reference"
        | "lamp_reference" => (),
        _ => unreachable!(),
    }
    h.tail.answer(ID, Tail::Quiet).await;
    h.capture_scripted(u, 48_000, vec![read]).await?;
    let verdict = turn(&mut events, ID).await?;
    let admitted = verdict["admitted"] == true;
    if admitted {
        h.playback().await?;
    }
    if case == "no_grant" {
        // Recognizing an imperative is distinct from authorizing the action.
        let route = routing(&mut h).await?;
        assert_eq!(
            route["executed_status"], "PermissionDenied",
            "{text} {route}"
        );
        assert_eq!(route["executed_operation"], requested);
        assert_eq!(route["executed_entity"], LIGHT);
    }
    if lamp_only {
        let view = catalog(&mut h).await?;
        assert!(!view.stale);
        let state = if case == "lamp_reference" { on } else { !on };
        let mut matching = view.entities.iter().filter(|e| e.entity_id == LIGHT);
        let entity = matching.next().ok_or("missing default light")?;
        assert!(matching.next().is_none(), "duplicate {LIGHT} in {case}");
        assert!(entity.available, "{text} {case}");
        assert_eq!(
            entity.state,
            if state { "on" } else { "off" },
            "{text} {case}"
        );
    } else {
        let hit = matches!(case, "reference" | "dual_primary_empty");
        check_lighting(&mut h, if hit { on } else { !on }, false, text).await?;
    }
    let tails = h.tail.requests.lock().await.len();
    let mut receipts = history(&mut h).await?;
    receipts.retain(|r| r.request_id != "seed");
    drop(events);
    let reply = finish(h, admitted, case).await?;
    let mut posts = sent(&ha).await;
    if !on {
        assert_eq!(
            posts.first().map(String::as_str),
            Some("light/turn_on"),
            "seed"
        );
        posts.remove(0);
    }
    assert!(
        !posts.iter().any(|p| p.starts_with("/cloud/v1/")),
        "{text} {case} {posts:?}"
    );
    Ok(Trial {
        turn: verdict,
        tails,
        reply,
        posts,
        receipts,
    })
}

fn check_veto(trial: &Trial, text: &str, case: &str) {
    trial.no_action(&format!("{text} {case}"));
    let secondary = matches!(case, "dual_secondary_empty" | "dual_secondary_matched");
    assert_eq!(
        trial.turn["admitted"], !secondary,
        "{text} {case} {trial:?}"
    );
    assert_eq!(trial.tails, usize::from(!secondary), "{text} {case}");
    if case == "no_grant" {
        assert_eq!(trial.turn["admitted"], true);
        assert_eq!(trial.turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        assert_eq!(trial.turn["reason"], "local_light_courtesy");
        assert_eq!(trial.reply, "No pude enviar la orden.");
        assert!(trial.posts.is_empty());
    } else if !secondary {
        // Count the two model requests. A separate trial mounts the
        // same endpoint with an actionable reply.
        assert_eq!(
            trial.turn["path"], "PATH_TYPE_SLOW_LLM",
            "{text} {case} {trial:?}"
        );
        assert!(trial.turn["reason"].is_null(), "{text} {case} {trial:?}");
        assert_eq!(trial.posts, [MODEL, MODEL], "{text} {case} {trial:?}");
        assert_eq!(
            trial.reply, "No pude responder en este momento.",
            "{text} {case}"
        );
    } else {
        // This is the router's proposed path. The gate vetoes it before
        // dispatch, so the model must receive no request.
        assert_eq!(
            trial.turn["path"], "PATH_TYPE_SLOW_LLM",
            "{text} {case} {trial:?}"
        );
        assert_eq!(trial.turn["reason"], "unverified_multi_rate_wake");
        assert!(
            trial.posts.is_empty() && trial.reply.is_empty(),
            "{text} {case} {trial:?}"
        );
    }
}

#[tokio::test]
async fn a_single_read_needs_confidence_a_unique_grant_and_no_configured_verifier() -> Result {
    for (text, on) in FORMS {
        for case in [
            "reference",
            "lamp_reference",
            "weak",
            "silence",
            "compression",
            "zero_rms",
            "no_grant",
            "shared",
            "verifier_failed",
            "verifier_matched",
        ] {
            let trial = scripted_trial(text, on, case).await?;
            if matches!(case, "reference" | "lamp_reference") {
                assert!(trial.confirmed(false, on), "{text} {trial:?}");
                assert_eq!(trial.turn["reason"], "local_light_courtesy");
            } else {
                check_veto(&trial, text, case);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn enabling_secondary_detection_never_turns_a_plural_into_a_paired_switch() -> Result {
    for (text, on) in FORMS {
        for (case, gate) in [
            ("dual_primary_empty", None),
            ("dual_primary_matched", None),
            ("dual_secondary_empty", Some("missing_verifier")),
            ("dual_secondary_matched", Some("outside_pattern")),
        ] {
            let trial = scripted_trial(text, on, case).await?;
            assert_eq!(
                trial.turn["multi_rate_gate"],
                json!(gate),
                "{text} {case} {trial:?}"
            );
            if case == "dual_primary_empty" {
                assert!(trial.confirmed(false, on), "{text} {trial:?}");
                assert_eq!(trial.turn["reason"], "local_light_courtesy");
            } else {
                check_veto(&trial, text, case);
            }
            let kind = if gate.is_some() {
                Kind::MultiRateWake
            } else {
                Kind::Command
            };
            assert_eq!(trial.turn["kind"], kind.as_str_name(), "{text} {case}");
        }
    }
    Ok(())
}

const ADJECTIVE: &str = "Nexa, apagada la luz.";
const REPEAT: &str = "No entendí bien. Repetí mi nombre y el pedido.";

async fn local_response(h: &mut Harness, events: &mut Events, text: &str) -> Result {
    let frames = h.playback().await?;
    assert!(frames.iter().any(|chunk| !chunk.pcm_f32le.is_empty()));
    assert!(
        frames.iter().all(|chunk| chunk.zone_id == "zone_escritorio"
            && chunk.playback_id == frames[0].playback_id)
    );
    for state in ["started", "completed"] {
        let tts = event(events, Event::Tts, ID).await?;
        assert_eq!(tts.room_id, "escritorio");
        assert_eq!(
            serde_json::from_str::<Value>(&tts.payload_json)?["status"],
            state
        );
    }
    if text == ADJECTIVE {
        // A private clarification must not appear in ordinary history.
        // The caller checks the actual speech, posts and every receipt.
        assert!(find_route(h).await?.is_none());
        return Ok(());
    }
    let route = routing(h).await?;
    assert_eq!(route["executed_status"], "denied_action", "{text} {route}");
    assert_eq!(route["executed_entity"], LIGHT);
    assert_eq!(route["executed_operation"], "turn_off");
    assert_eq!(route["reply"], DENIED);
    assert_eq!(route["playback_status"], "completed");
    Ok(())
}

#[tokio::test]
async fn an_actionable_model_reply_never_completes_the_verb_or_restores_a_veto() -> Result {
    // As a positive control for the mock, an existing indirect request
    // reaches it. Its proposed OFF is deliberately opposite to that request.
    // A quote or continued utterance must be silent. Only a complete
    // unresolved adjective should get the local clarification here.
    for (text, score, tail, silent) in [
        ("Nexa, tengo poca luz acá", 0.95, Tail::Quiet, None),
        (ADJECTIVE, 0.95, Tail::Quiet, None),
        ("Nexa, ha pagado la luz.", 0.95, Tail::Quiet, None),
        (
            "Nexa, «apagad la luz».",
            0.95,
            Tail::Quiet,
            Some("unverified_wake"),
        ),
        (OFF, 0.5999, Tail::Quiet, None),
        (OFF, 0.95, Tail::Continued, Some("speech_continued")),
    ] {
        let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
        private_review::private_mode(&mut h, true).await?;
        seed_lamp(&mut h, &ha).await?;
        let proposal = json!({
            "action": {"entity_id":LIGHT,"operation":"turn_off","params":{}},
            "confidence":1.0,"reply":"Listo."
        });
        let chunk = json!({"choices":[{"delta":{"content":proposal.to_string()}}]});
        Mock::given(method("POST"))
            .and(path(MODEL))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
            )
            .mount(&ha)
            .await;
        let mut events = room_events(&mut h).await?;
        h.tail.answer(ID, tail).await;
        h.capture_clip(text, clip(score)).await?;
        let verdict = turn(&mut events, ID).await?;
        assert_eq!(verdict["admitted"], silent.is_none(), "{text} {verdict}");
        let expected: &[&str] = if let Some(reason) = silent {
            assert_eq!(verdict["reason"], reason, "{text} {verdict}");
            &["light/turn_on"]
        } else if text == ADJECTIVE {
            assert_eq!(verdict["path"], "PATH_TYPE_FAST_DOMOTICS");
            assert_eq!(verdict["reason"], "weak_named_fragment");
            assert!(verdict["transcript"].is_null() && verdict["normalized"].is_null());
            assert!(verdict["executed_status"].is_null() && verdict["executed_entity"].is_null());
            local_response(&mut h, &mut events, text).await?;
            &["light/turn_on"]
        } else {
            assert_eq!(verdict["path"], "PATH_TYPE_SLOW_LLM", "{text} {verdict}");
            local_response(&mut h, &mut events, text).await?;
            &["light/turn_on", MODEL]
        };
        let receipts = history(&mut h).await?;
        assert_eq!(receipts.len(), 1, "{text} {verdict}");
        assert_eq!(receipts[0].request_id, "seed");
        check_lighting(&mut h, true, false, text).await?;
        drop(events);
        let reply = finish(h, silent.is_none(), text).await?;
        if silent.is_none() {
            assert_eq!(
                reply,
                if text == ADJECTIVE { REPEAT } else { DENIED },
                "{text} {verdict}"
            );
        }
        // Exact inventory excludes the cloud gateway, Cosmos and retries.
        assert_eq!(sent(&ha).await, expected, "{text} {verdict}");
    }
    Ok(())
}

async fn expect_expired(h: &mut Harness) -> Result {
    // A closed window drops this FollowUp before STT, without a Turn event.
    // Explicitly witness that skip instead of accepting a timeout as evidence.
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
            let has = |value: &str| detail.split("; ").any(|part| part == value);
            assert!(
                !has("voice_admitted=2") && !has("voice_rejected=1"),
                "{detail}"
            );
            if has("expired_followups=1") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    })
    .await??;
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    Ok(())
}

#[tokio::test]
async fn plural_has_no_new_window_after_confirmed_playback() -> Result {
    use nexa_household::Clock;

    // A request for the opposite action carries the correct parent, age and
    // capture epoch. The ordinary voseo control must still open its window.
    for (text, on, permit) in [
        ("Nexa, prendé la luz.", true, true),
        (ON, true, false),
        (OFF, false, false),
    ] {
        let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
        private_review::private_mode(&mut h, true).await?;
        let mut expected = vec![];
        if !on {
            let seed = h
                .client
                .execute_home_action(panel("seed", "turn_on"))
                .await?
                .into_inner();
            assert_eq!(seed.status, "confirmed");
            expected.extend(["light/turn_on", "switch/turn_on"]);
        }
        check_lighting(&mut h, !on, !on, text).await?;
        let mut events = room_events(&mut h).await?;
        let mut first = clip(0.95);
        first.capture_epoch = 7;
        h.tail.answer(ID, Tail::Quiet).await;
        h.capture_clip(text, first).await?;
        let initial = turn(&mut events, ID).await?;
        assert_eq!(initial["admitted"], true, "{text} {initial}");
        assert_eq!(
            initial["path"], "PATH_TYPE_FAST_DOMOTICS",
            "{text} {initial}"
        );
        let state = if on { "encendida" } else { "apagada" };
        assert_eq!(
            receive(&mut h.spoken).await?,
            format!("Luz {state} en el escritorio.")
        );
        h.playback().await?;
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
        }
        expected.push(if on {
            "light/turn_on"
        } else {
            "light/turn_off"
        });
        assert_eq!(sent(&ha).await, expected);
        check_lighting(&mut h, on, !on, text).await?;

        h.clock.advance(3);
        let next = v1::AudioUtterance {
            utterance_id: "second".into(),
            room_id: "escritorio".into(),
            kind: Kind::FollowUp.into(),
            follow_up_of: ID.into(),
            capture_epoch: 7,
            audio_start_bound_unix_ms: h.clock.now() as u64 - 2_050,
            ..Default::default()
        };
        let follow = if on {
            "Apagá la luz"
        } else {
            "Prendé la luz"
        };
        h.capture_clip(follow, next).await?;
        if permit {
            let row = turn(&mut events, "second").await?;
            assert_eq!(row["admitted"], true, "{row}");
            assert_eq!(row["reason"], "confirmed_light_followup", "{row}");
            assert_eq!(
                receive(&mut h.spoken).await?,
                "Luz apagada en el escritorio."
            );
            h.playback().await?;
            expected.push("light/turn_off");
        } else {
            expect_expired(&mut h).await?;
        }
        check_lighting(&mut h, on && !permit, !on, text).await?;
        let mut actions = history(&mut h).await?;
        actions.retain(|r| r.request_id != "seed");
        assert_eq!(actions.len(), 1 + usize::from(permit));
        assert_eq!(h.tail.requests.lock().await.len(), actions.len());
        drop(events);
        h.stop().await?;
        assert_eq!(sent(&ha).await, expected, "{text}");
    }
    Ok(())
}
