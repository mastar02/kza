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
        .respond_with(move |_: &wiremock::Request| {
            if follows.load(Ordering::SeqCst) {
                changed.store(true, Ordering::SeqCst);
            }
            ResponseTemplate::new(200).set_body_json(json!([]))
        })
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 1;
        cfg.core.audio.wake_threshold = 0.4;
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
    let mut expected = Vec::new();
    for (id, text, single, score, send) in [
        ("disputed", "Nexa, poné la luz amarilla", false, 0.9, false),
        ("black", "Nexa, poné la luz negra", true, 0.9, false),
        ("alias", "Alexa, poné la luz amarilla", true, 0.9, false),
        ("weak", "Nexa, poné la luz amarilla", true, 0.59, false),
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
        yellow.store(false, Ordering::SeqCst);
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
        assert_eq!(turn["admitted"], send, "{id} {turn}");
        if send {
            assert_eq!(turn["reason"], "direct_light_color", "{id}");
            let mut body = json!({"entity_id":"light.escritorio", "rgb_color":[255,255,0]});
            let level = if id == "level" {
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
                    format!("En el escritorio, la luz está amarilla{level}.")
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
    Ok(())
}
