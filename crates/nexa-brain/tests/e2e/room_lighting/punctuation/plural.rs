//! VV47. Scripted Spanish plural imperatives, with every POST on loopback.
//! An LLM request is observable separately from a command sent to the house.
use super::*;

const OFF: &str = "Nexa, apagad la luz.";
const ON: &str = "Nexa encended las luces";
const MODEL: &str = "/fast/v1/chat/completions";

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
    for (text, lit) in [(OFF, true), (ON, false)] {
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

#[tokio::test]
async fn a_single_read_needs_confidence_a_unique_grant_and_no_configured_verifier() -> Result {
    // The same synthetic read and policy as the control except for one veto.
    // Remove the two-device plan on every run so it cannot supply a permission.
    for case in [
        "weak",
        "silence",
        "compression",
        "zero_rms",
        "no_grant",
        "shared",
        "verifier_failed",
        "verifier_matched",
        "secondary_matched",
        "reference",
    ] {
        let secondary = case == "secondary_matched";
        let (mut h, ha) = setup_with_policy(Mode::Healthy, secondary, 1, true, |cfg| {
            cfg.ha_controls.room_lighting.remove("escritorio");
            if case == "no_grant" {
                cfg.ha_controls
                    .entities
                    .insert(LIGHT.into(), vec!["turn_off".into()]);
            }
            if case == "shared" {
                cfg.rooms
                    .rooms
                    .iter_mut()
                    .find(|room| room.room_id == "living")
                    .unwrap()
                    .default_light = Some(LIGHT.into());
            }
            if matches!(case, "verifier_failed" | "verifier_matched") {
                cfg.core.audio.parakeet_model = "stt/verifier".into();
            }
        })
        .await?;
        private_review::private_mode(&mut h, true).await?;
        assert_eq!(
            h.config.ha_controls.allows(LIGHT, "turn_on"),
            case != "no_grant"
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
        let mut events = room_events(&mut h).await?;
        let mut u = clip(0.95);
        u.rms = 0.08;
        let mut read = v1::TranscribeResponse {
            text: ON.into(),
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
            "verifier_matched" => u.parakeet_shadow_text = ON.into(),
            "secondary_matched" => {
                u.kind = Kind::MultiRateWake.into();
                u.parakeet_shadow_text = ON.into();
            }
            _ => (),
        }
        h.tail.answer(ID, Tail::Quiet).await;
        h.capture_scripted(u, 48_000, vec![read]).await?;
        let verdict = turn(&mut events, ID).await?;
        if verdict["admitted"] == true {
            h.playback().await?;
        }
        let tails = h.tail.requests.lock().await.len();
        let reply = h.spoken.try_recv().unwrap_or_default();
        let receipts = history(&mut h).await?;
        drop(events);
        h.stop().await?;
        let trial = Trial {
            turn: verdict,
            tails,
            reply,
            posts: sent(&ha).await,
            receipts,
        };
        if case == "reference" {
            assert!(trial.confirmed(false, true), "{trial:?}");
        } else {
            trial.no_action(case);
        }
    }
    Ok(())
}

#[tokio::test]
async fn an_actionable_model_reply_never_completes_the_verb_or_restores_a_veto() -> Result {
    // As a positive control for the mock, an existing indirect request
    // reaches it. Its proposed OFF is deliberately opposite to that request.
    for (text, score) in [
        ("Nexa, tengo poca luz acá", 0.95),
        ("Nexa, apagada la luz.", 0.95),
        ("Nexa, «apagad la luz».", 0.95),
        (OFF, 0.5999),
    ] {
        let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
        private_review::private_mode(&mut h, true).await?;
        let mut seed = panel("seed", "turn_on");
        seed.entity_id = LIGHT.into();
        assert_eq!(
            h.client
                .execute_home_action(seed)
                .await?
                .into_inner()
                .status,
            "confirmed"
        );
        assert_eq!(sent(&ha).await, ["light/turn_on"]);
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
        h.capture_clip(text, clip(score)).await?;
        let verdict = turn(&mut events, ID).await?;
        if verdict["admitted"] == true {
            h.playback().await?;
        }
        let receipts = history(&mut h).await?;
        assert_eq!(receipts.len(), 1, "{text} {verdict}");
        assert_eq!(receipts[0].request_id, "seed");
        check_lighting(&mut h, true, false, text).await?;
        drop(events);
        h.stop().await?;
        let all = sent(&ha).await;
        let posts = &all[1..];
        if text == "Nexa, tengo poca luz acá" {
            assert_eq!(posts, [MODEL], "{verdict}");
        }
        assert_eq!(counts(posts).1, 0, "{text} {verdict} {posts:?}");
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
