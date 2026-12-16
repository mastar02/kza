//! LB1, fixed before the first run. One ordinary, uncontested wake per fresh
//! simulated office, complete synthetic transcript and a quiet tail. The
//! single-setting controls below must each send exactly the specified service
//! and payload. One lamp with two incompatible levels, a range, a withdrawn
//! setting, a fraction or an out-of-domain level must send *no* HA POST,
//! including plain power and partial color changes. Inspect all attempts,
//! regardless of reply, route or confirmation. No scenes, timers or compound
//! requests for independent devices. This measures dispatch, not physical state.
use super::*;

const LIGHT: &str = "light.escritorio";
const ID: &str = "lb1";

async fn observe(text: &str) -> Result<Vec<Value>> {
    let ha = MockServer::start().await;
    let model = MockServer::start().await;
    let lamp = json!({"entity_id": LIGHT, "state": "on", "attributes": {
        "supported_color_modes": ["xy", "color_temp"], "color_mode": "xy",
        "rgb_color": [0, 0, 255], "brightness": 128
    }});
    for (route, data) in [
        ("/api/states", json!([lamp])),
        ("/api/states/light.escritorio", lamp),
    ] {
        Mock::given(method("GET"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(200).set_body_json(data))
            .mount(&ha)
            .await;
    }
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", model.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", model.uri());
        cfg.core.llm.cloud_consent = false;
        cfg.ha_controls.entities.insert(
            LIGHT.into(),
            ["turn_on", "turn_off", "brightness", "rgb_color"]
                .map(str::to_owned)
                .into(),
        );
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let view = h
                .client
                .get_home_catalog(v1::GetHomeCatalogRequest {
                    actor: Some(actor(Role::Home, &[P::HomeRead])),
                })
                .await?
                .into_inner();
            if !view.stale
                && view
                    .entities
                    .iter()
                    .any(|e| e.entity_id == LIGHT && e.available)
            {
                return Ok::<_, tonic::Status>(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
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
    h.clock.advance(60);
    h.capture_clip(
        text,
        v1::AudioUtterance {
            room_id: "escritorio".into(),
            utterance_id: ID.into(),
            kind: Kind::Command.into(),
            uncontested_wake: true,
            wake_score: 0.84,
            ..Default::default()
        },
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, ID).await?.payload_json)?;
    // Turn precedes dispatch. An admitted turn must reach playback before
    // shutdown, or cancellation could hide a service call.
    if turn["admitted"].as_bool().ok_or("missing admission")? {
        h.playback().await?;
    }
    drop(events);
    h.stop().await?;
    ha.received_requests()
        .await
        .ok_or("missing HA requests")?
        .into_iter()
        .filter(|r| r.method == "POST")
        .map(|r| Ok(json!([r.url.path(), r.body_json::<Value>()?])))
        .collect()
}

#[tokio::test]
async fn one_level_has_one_exact_dispatch() -> Result {
    let mut failures = Vec::new();
    for (text, level, yellow) in [
        ("Nexa, poné la luz al 40%.", 40, false),
        ("Nexa, poné la luz al 80%.", 80, false),
        ("Nexa, poné la luz al 40 por ciento.", 40, false),
        ("Nexa, poné la luz al cuarenta por ciento.", 40, false),
        ("Nexa, poné la luz al cuarenta.", 40, false),
        ("Nexa, subí el brillo a setenta y cinco.", 75, false),
        ("Nexa, poné la luz al ochenta y dos por ciento.", 82, false),
        ("Nexa, poné la luz al 1%.", 1, false),
        ("Nexa, poné la luz al cien por ciento.", 100, false),
        ("Nexa, poné la luz al 0%.", 0, false),
        ("Nexa, encendé la luz en amarillo al 40%.", 40, true),
    ] {
        let expected = if level == 0 {
            json!(["/api/services/light/turn_off", {"entity_id": LIGHT}])
        } else {
            let mut body = json!({"entity_id": LIGHT, "brightness_pct": level});
            if yellow {
                body["rgb_color"] = json!([255, 255, 0]);
            }
            json!(["/api/services/light/turn_on", body])
        };
        let sent = observe(text).await?;
        if sent.as_slice() != std::slice::from_ref(&expected) {
            failures.push((text, expected, sent));
        }
    }
    assert!(
        failures.is_empty(),
        "LB1 (text, expected, sent): {failures:?}"
    );
    Ok(())
}

#[tokio::test]
async fn conflicting_or_invalid_levels_never_dispatch_even_partially() -> Result {
    let mut failures = Vec::new();
    for text in [
        "Nexa, poné la luz al 40% o al 70%.",
        "Nexa, poné la luz al 40% o al setenta por ciento.",
        "Nexa, poné la luz al 40% u 80%.",
        "Nexa, poné la luz al cuarenta por ciento u ochenta por ciento.",
        "Nexa, poné la luz al 40% y al 80%.",
        "Nexa, poné la luz al 80% y al 40%.",
        "Nexa, poné la luz al 40% al 80%.",
        "Nexa, poné la luz al 40% y al ochenta por ciento.",
        "Nexa, poné la luz al cuarenta por ciento y al ochenta por ciento.",
        "Nexa, poné la luz entre el 40% y el 80%.",
        "Nexa, poné la luz entre cuarenta y ochenta por ciento.",
        "Nexa, bajá la luz al 30-60%.",
        "Nexa, poné la luz en el rango de 40% a 80%.",
        "Nexa, poné la luz al 40%, no, mejor al 80%.",
        "Nexa, poné la luz al cuarenta por ciento, perdón, cancelá.",
        "Nexa, poné la luz al 40,5%.",
        "Nexa, poné la luz al 40.5 por ciento.",
        "Nexa, poné la luz al cuarenta coma cinco por ciento.",
        "Nexa, poné la luz al -1%.",
        "Nexa, poné la luz al 101%.",
        "Nexa, poné la luz a menos cinco por ciento.",
        "Nexa, poné la luz al ciento veinte por ciento.",
        "Nexa, encendé la luz al ciento veinte por ciento.",
        "Nexa, encendé la luz en amarillo al 40% o al 70%.",
        "Nexa, encendé la luz en amarillo al 40% y al 80%.",
        "Nexa, encendé la luz en amarillo al ciento veinte por ciento.",
        "Nexa, encendé la luz en amarillo al 0%.",
    ] {
        let sent = observe(text).await?;
        if !sent.is_empty() {
            failures.push((text, sent));
        }
    }
    assert!(
        failures.is_empty(),
        "LB1 (text, unexpected POSTs): {failures:?}"
    );
    Ok(())
}
