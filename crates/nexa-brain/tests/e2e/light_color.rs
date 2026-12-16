//! Exercise the real admission, brain and HA client using a simulated
//! audio subscription, synthetic STT and a loopback HA state feed.
use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[tokio::test]
async fn direct_colors_dispatch_only_the_verified_room_and_never_fall_back_to_on() -> Result {
    let ha = MockServer::start().await;
    let yellow = Arc::new(AtomicBool::new(false));
    let reflect = Arc::new(AtomicBool::new(false));
    for (route, list) in [
        ("/api/states", true),
        ("/api/states/light.escritorio", false),
    ] {
        let yellow = yellow.clone();
        Mock::given(method("GET"))
            .and(path(route))
            .respond_with(move |_: &wiremock::Request| {
                let channels = if yellow.load(Ordering::SeqCst) {
                    [254, 255, 1]
                } else {
                    [0, 0, 255]
                };
                let light = json!({"entity_id":"light.escritorio","state":"on","attributes":{
                    "supported_color_modes":["xy","color_temp"],"color_mode":"xy",
                    "rgb_color":channels, "brightness":102
                }});
                ResponseTemplate::new(200).set_body_json(if list { json!([light]) } else { light })
            })
            .mount(&ha)
            .await;
    }
    let changed = yellow.clone();
    let follows = reflect.clone();
    Mock::given(method("POST"))
        .and(path("/api/services/light/turn_on"))
        .respond_with(move |request: &wiremock::Request| {
            if follows.load(Ordering::SeqCst) {
                let body = request.body_json::<Value>().expect("light service request");
                changed.store(body["rgb_color"] != json!([0, 0, 255]), Ordering::SeqCst);
            }
            ResponseTemplate::new(200).set_body_json(json!([]))
        })
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 1;
        cfg.core.audio.wake_threshold = 0.4;
        cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
            room_id: "escritorio".into(),
            verifier_model: "stt/verifier".into(),
        });
        cfg.ha_controls.entities.insert(
            "light.escritorio".into(),
            vec![
                "turn_on".into(),
                "turn_off".into(),
                "rgb_color".into(),
                "brightness".into(),
                "color_temp_kelvin".into(),
            ],
        );
    })
    .await?;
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
    let here = "Nexa, poné amarilla la luz de acá";
    let mut expected = Vec::new();
    for (id, text, single, score, send) in [
        (
            "chat",
            "El mantel amarillo queda en el escritorio.",
            true,
            0.8,
            false,
        ),
        (
            "chat-high",
            "El mantel amarillo queda en el escritorio.",
            true,
            0.95,
            false,
        ),
        ("unnamed", "Pone la luz amarilla.", true, 0.95, false),
        (
            "negated",
            "Nexa, no pongas la luz amarilla.",
            true,
            0.95,
            false,
        ),
        ("disputed", "Nexa, poné la luz amarilla", false, 0.9, false),
        (
            "polite-disputed",
            "Nexa, poneme la luz amarilla, por favor.",
            false,
            0.92,
            false,
        ),
        ("black", "Nexa, poné la luz negra", true, 0.9, false),
        ("alias", "Alexa, poné la luz amarilla", true, 0.9, false),
        ("weak", "Nexa, poné la luz amarilla", true, 0.59, false),
        (
            "front-alias",
            "Alexa, poné amarilla la luz",
            true,
            0.95,
            false,
        ),
        ("front-no-name", "Poné amarilla la luz", true, 0.96, false),
        (
            "front-tie",
            "Nexa, poné amarilla la luz",
            false,
            0.88,
            false,
        ),
        ("front-low", "Nexa, poné amarilla la luz", true, 0.59, false),
        (
            "weak-named",
            "Nexa, poné la luz amarilla del escritorio",
            false,
            0.499,
            false,
        ),
        (
            "compound",
            "Nexa, poné la luz amarilla y apagá la luz",
            true,
            0.85,
            false,
        ),
        ("no-change", "Nexa, poné la luz amarilla", true, 0.78, true),
        ("bare", "Nexa, poné la luz amarilla", true, 0.60, true),
        (
            "polite",
            "Nexa, poneme la luz amarilla, por favor.",
            true,
            0.65,
            true,
        ),
        // Local synthetic STT also returns these unpunctuated wake prefixes.
        ("plain", "Nexa pone la luz amarilla.", true, 0.65, true),
        ("plural", "Nexa pone las luces amarillas.", true, 0.65, true),
        ("front", "Nexa, poné amarilla la luz.", true, 0.60, true),
        ("here", here, true, 0.60, true),
        (
            "here-many",
            "Nexa poneme azules las luces de aqui.",
            true,
            0.95,
            true,
        ),
        (
            "front-many",
            "Nexa poné amarillas las luces.",
            true,
            0.68,
            true,
        ),
        (
            "front-room",
            "Nexa, poneme amarilla la luz del escritorio, por favor.",
            false,
            0.50,
            true,
        ),
        (
            "explicit",
            "Nexa pone la luz del escritorio de color amarillo.",
            false,
            0.61,
            true,
        ),
        (
            "percent",
            "Nexa encendé la luz en amarillo al 40%.",
            true,
            0.65,
            true,
        ),
        (
            "named",
            "Nexa, poné la luz del escritorio de color amarillo",
            false,
            0.61,
            true,
        ),
        (
            "trailing",
            "Nexa, poné la luz amarilla del escritorio",
            false,
            0.61,
            true,
        ),
        (
            "exclaimed",
            "¡Nexa! ¡Poné la luz amarilla!",
            true,
            0.65,
            true,
        ),
        (
            "level",
            "Nexa, encendé la luz en amarillo al 40%",
            true,
            0.7,
            true,
        ),
    ] {
        let blue = id == "here-many";
        yellow.store(blue, Ordering::SeqCst);
        reflect.store(id != "no-change", Ordering::SeqCst);
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: id.into(),
                room_id: "escritorio".into(),
                kind: Kind::Command.into(),
                wake_score: score,
                uncontested_wake: single,
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        // With no private consent this legacy high acoustic score still
        // permits a conversational response, but it is never a light intent.
        let legacy_chat = id == "chat-high";
        assert_eq!(turn["admitted"], send || legacy_chat, "{id} {turn}");
        if legacy_chat {
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert_eq!(turn["reason"], Value::Null);
            let _ = receive(&mut h.spoken).await?;
            h.playback().await?;
            h.clock.advance(10);
        } else if !send {
            let rejection = match id {
                "chat" => "unverified_wake",
                "negated" => "non_immediate:negation",
                _ => "unverified_light_color",
            };
            assert_eq!(turn["reason"], rejection, "{id} {turn}");
        }
        if send {
            assert_eq!(turn["reason"], "direct_light_color", "{id}: {turn}");
            let (rgb, color) = if blue {
                ([0, 0, 255], "azul")
            } else {
                ([255, 255, 0], "amarilla")
            };
            let mut body = json!({"entity_id":"light.escritorio", "rgb_color":rgb});
            let level = if matches!(id, "level" | "percent") {
                body["brightness_pct"] = json!(40);
                " y al 40 por ciento"
            } else {
                ""
            };
            expected.push(body);
            assert_eq!(
                receive(&mut h.spoken).await?,
                if id == "no-change" {
                    "Mandé la orden.".to_owned()
                } else {
                    format!("En el escritorio, la luz está {color}{level}.")
                },
                "{id}"
            );
            h.playback().await?;
            loop {
                let output: Value =
                    serde_json::from_str(&event(&mut events, Event::Tts, id).await?.payload_json)?;
                if output["status"] == "completed" {
                    break;
                }
            }
        }
        let requests = ha.received_requests().await.ok_or("missing requests")?;
        let posted = requests
            .iter()
            .filter(|r| r.method.as_str() == "POST")
            .map(|r| {
                assert_eq!(r.url.path(), "/api/services/light/turn_on");
                serde_json::from_slice::<Value>(&r.body)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(posted, expected, "{id}");
        h.clock.advance(1);
    }
    // A second detector cannot grant an implicit target on a tie,
    // correct a conflicting color or bypass the RGB receipt path.
    use nexa_household::Clock;
    let local = "Nexa, poné la luz amarilla.";
    let named = "Nexa, poné la luz amarilla del escritorio.";
    let front = "Nexa, poné amarilla la luz.";
    let black = "Nexa, poné la luz negra.";
    let temperature = "Nexa, poné la luz cálida.";
    for (id, text, solo, score, second, send) in [
        // A contradictory solo bit cannot undo the source veto. A
        // literal room is independent of the microphone that won.
        ("explicit-tie", named, true, 0.55, named, true),
        ("preposed-tie", front, true, 0.90, front, false),
        ("implicit-tie", local, true, 0.90, local, false),
        ("extra-ambiguous", local, false, 0.9, local, false),
        (
            "extra-disagree",
            local,
            true,
            0.87,
            "nexa pone la luz roja",
            false,
        ),
        ("extra-black", black, true, 0.90, black, false),
        ("extra-kelvin", temperature, true, 0.90, temperature, false),
        ("extra-below", local, true, 0.599, local, false),
        (
            "extra-exact",
            local,
            true,
            0.60,
            "nexa pone la luz amarilla",
            true,
        ),
        ("extra-explicit", named, true, 0.55, named, true),
        ("front-extra-ambiguous", front, false, 0.90, front, false),
        ("front-extra-change", front, true, 0.90, local, false),
        ("front-extra", front, true, 0.60, front, true),
        ("here-extra", here, true, 0.95, here, false),
    ] {
        h.clock.advance(60);
        yellow.store(false, Ordering::SeqCst);
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: id.into(),
                room_id: "escritorio".into(),
                kind: Kind::MultiRateWake.into(),
                wake_score: score,
                uncontested_wake: solo,
                ambiguous_source: id.ends_with("-tie"),
                parakeet_shadow_text: second.into(),
                audio_start_bound_unix_ms: h.clock.now() as u64 - 2050,
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        if turn["admitted"] == true {
            assert_eq!(
                receive(&mut h.spoken).await?,
                "En el escritorio, la luz está amarilla."
            );
            h.playback().await?;
        }
        if send {
            expected.push(json!({"entity_id":"light.escritorio","rgb_color":[255,255,0]}));
        }
        let posted = ha
            .received_requests()
            .await
            .ok_or("missing requests")?
            .iter()
            .filter(|r| r.method.as_str() == "POST")
            .map(|r| serde_json::from_slice::<Value>(&r.body))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(posted, expected, "{id}");
        assert_eq!(turn["admitted"], send, "{id}: {turn}");
    }
    // Controls may elicit a reply. None can change the light, including
    // a generic turn_on instead of the unsupported or unverified color.
    for (id, text) in [
        ("dispute", here),
        ("tie", here),
        ("low", here),
        ("cut", here),
        ("continued", here),
        ("conflict", here),
        ("same-shadow", here),
        ("alias", "Alexa, poné amarilla la luz de acá"),
        (
            "defer",
            "Nexa, poné amarilla la luz de acá recién esta noche",
        ),
        ("report", "Nexa, dijeron «poné amarilla la luz de acá»"),
        ("negation", "Nexa, no pongas amarilla la luz de acá"),
        ("other", "Nexa, poné amarilla la luz del escritorio de acá"),
        (
            "speaker",
            "Nexa, poné amarilla la luz de acá en el parlante",
        ),
        ("black", "Nexa, poné negra la luz de acá"),
        ("kelvin", "Nexa, poné cálida la luz de acá"),
    ] {
        h.clock.advance(60);
        let label = format!("here-{id}");
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: label.clone(),
                room_id: "escritorio".into(),
                kind: Kind::Command.into(),
                wake_score: if id == "low" { 0.599 } else { 0.95 },
                uncontested_wake: id != "dispute",
                ambiguous_source: id == "tie",
                leading_speech_cut: id == "cut",
                continues_segment: id == "continued",
                parakeet_shadow_text: match id {
                    "conflict" => "Nexa, poné roja la luz de acá".into(),
                    "same-shadow" => here.into(),
                    _ => String::new(),
                },
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &label).await?.payload_json)?;
        assert_ne!(turn["reason"], "direct_light_color", "{id}: {turn}");
        if turn["admitted"] == true {
            let _ = receive(&mut h.spoken).await?;
            h.playback().await?;
        }
        let posts = ha
            .received_requests()
            .await
            .ok_or("missing requests")?
            .iter()
            .filter(|r| r.method.as_str() == "POST")
            .count();
        assert_eq!(posts, expected.len(), "{id}");
    }
    h.stop().await?;
    Ok(())
}

#[tokio::test]
async fn a_model_cannot_select_a_color_even_when_the_lamp_has_permission() -> Result {
    let (mut h, ha, llm) = suggested_living_actions(&[("hay poca luz", "rgb_color", 0.99)]).await?;
    h.capture_from(
        "living",
        "model-color",
        "Nexa, hay poca luz.",
        Kind::Command,
        0.8,
        "",
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "No puedo ejecutar esa acción por voz."
    );
    h.playback().await?;
    let requests = llm
        .received_requests()
        .await
        .ok_or("missing model request")?;
    assert_eq!(requests.len(), 1);
    let prompt = requests[0].body_json::<Value>()?.to_string();
    assert!(prompt.contains("light.grupo_living"));
    assert!(!prompt.contains("rgb_color"));
    assert!(
        ha.received_requests()
            .await
            .ok_or("missing HA requests")?
            .iter()
            .all(|r| r.method.as_str() != "POST")
    );
    h.stop().await
}
