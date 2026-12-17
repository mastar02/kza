//! F53. Both lamps start and remain ON, so a bare power test would always
//! pass. The second lamp can match just one part of the requested adjustment.
use super::*;

const OTHER: &str = "light.fixture_b";
const ROUTE: &str = "/api/services/light/turn_on";

#[derive(Clone, Copy, PartialEq)]
enum Observation {
    Both,
    ColorOnly,
    BrightnessOnly,
    WhiteMode,
}

fn body(id: &str) -> Value {
    json!({"entity_id":id,"rgb_color":[255,255,0],"brightness_pct":40})
}

fn light(id: &str, mode: &str, color: [u8; 3], raw: u8) -> Value {
    json!({"entity_id":id, "state":"on", "attributes":{
        "supported_color_modes":["rgb","xy","color_temp"], "color_mode":mode,
        "rgb_color":color, "brightness":raw
    }})
}

async fn fixture(observed: Observation) -> Result<(Harness, MockServer)> {
    let ha = MockServer::start().await;
    let applied = Arc::new(AtomicU8::new(0));
    for (id, bit) in [(LAMP, 1), (OTHER, 2)] {
        let sent = applied.clone();
        Mock::given(method("POST"))
            .and(path(ROUTE))
            .and(body_json(body(id)))
            .respond_with(move |_: &wiremock::Request| {
                sent.fetch_or(bit, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .expect(1)
            .mount(&ha)
            .await;
    }
    Mock::given(method("GET"))
        .respond_with(move |req: &wiremock::Request| {
            let mask = applied.load(Ordering::SeqCst);
            let initial = |id| light(id, "rgb", [0, 0, 255], 255);
            let mut group = initial(LIGHT);
            group["attributes"]["entity_id"] = json!([LAMP, OTHER]);
            let first = if mask & 1 == 0 {
                initial(LAMP)
            } else {
                light(LAMP, "rgb", [255, 255, 0], 101)
            };
            let second = if mask & 2 == 0 {
                initial(OTHER)
            } else {
                match observed {
                    Observation::Both => light(OTHER, "xy", [252, 255, 3], 103),
                    Observation::ColorOnly => light(OTHER, "xy", [252, 255, 3], 104),
                    Observation::BrightnessOnly => light(OTHER, "xy", [251, 255, 3], 103),
                    Observation::WhiteMode => light(OTHER, "color_temp", [255, 255, 0], 102),
                }
            };
            let states = [group, first, second];
            let response = ResponseTemplate::new(200);
            if req.url.path() == "/api/states" {
                return response.set_body_json(states);
            }
            let target = req.url.path().strip_prefix("/api/states/");
            match states
                .into_iter()
                .find(|row| row["entity_id"].as_str() == target)
            {
                Some(row) => response.set_body_json(row),
                None => ResponseTemplate::new(404),
            }
        })
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 60;
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.llm.cloud_consent = false;
        for room in &mut cfg.rooms.rooms {
            if room.room_id == DESK {
                room.default_light = Some(LIGHT.into());
            }
        }
        let grants = &mut cfg.ha_controls;
        *grants = Default::default();
        for id in [LIGHT, LAMP, OTHER] {
            grants.entities.insert(
                id.into(),
                vec!["brightness".into(), "rgb_color".into(), "turn_off".into()],
            );
        }
        grants
            .groups
            .insert(LIGHT.into(), vec![LAMP.into(), OTHER.into()]);
    })
    .await?;
    ready(&mut h).await?;
    Ok((h, ha))
}

async fn exercise(observed: Observation) -> Result {
    let (mut h, ha) = fixture(observed).await?;
    let mut events = subscribe(&mut h).await?;
    h.clock.advance(60);
    let id = "rgb-level";
    h.capture_clip(
        "Nexa, encendé la luz en amarillo al 40%.",
        v1::AudioUtterance {
            room_id: DESK.into(),
            utterance_id: id.into(),
            kind: Kind::Command.into(),
            uncontested_wake: true,
            wake_score: 0.84,
            ..Default::default()
        },
    )
    .await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(turn["admitted"], true, "{turn}");
    assert_eq!(turn["path"], HOME);
    assert_eq!(turn["reason"], "direct_light_color");
    let complete = observed == Observation::Both;
    let answer = if complete {
        "En el escritorio, la luz está amarilla y al 40 por ciento."
    } else {
        "Mandé la orden."
    };
    assert_eq!(receive(&mut h.spoken).await?, answer);
    h.playback().await?;
    for expected in ["started", "completed"] {
        let tts: Value =
            serde_json::from_str(&event(&mut events, Event::Tts, id).await?.payload_json)?;
        assert_eq!(tts["status"], expected);
    }
    // An adjustment with color cannot grant an unnamed switch. Turn-off
    // itself is granted on both leaves so missing permissions cannot mask it.
    h.clock.advance(1);
    h.capture_clip(
        "Apagá la luz",
        v1::AudioUtterance {
            room_id: DESK.into(),
            utterance_id: "later".into(),
            kind: Kind::Command.into(),
            uncontested_wake: true,
            wake_score: 0.84,
            ..Default::default()
        },
    )
    .await?;
    let next: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, "later").await?.payload_json)?;
    assert_eq!(next["admitted"], false, "{next}");
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(receipts.len(), 1);
    let receipt = &receipts[0];
    let status = if complete { "confirmed" } else { "accepted" };
    assert_eq!(receipt.status, status);
    assert_eq!(receipt.entity_id, LIGHT);
    assert_eq!(receipt.operation, "rgb_color");
    assert_eq!(receipt.effects.len(), 2);
    for (effect, (target, expected)) in receipt
        .effects
        .iter()
        .zip([(LAMP, "confirmed"), (OTHER, status)])
    {
        assert_eq!(effect.entity_id, target);
        assert_eq!(effect.operation, "rgb_color");
        assert_eq!(effect.status, expected);
        verify_reread(&ha, target).await?;
    }
    // These very same readings drove the receipts. Native 101 and 103
    // round to 40, but 104 rounds to 41. A mixed level has no group value.
    let (second, group) = if observed == Observation::ColorOnly {
        (41, None)
    } else {
        (40, Some(40))
    };
    check_levels(
        &mut h,
        &[(LAMP, Some(40)), (OTHER, Some(second)), (LIGHT, group)],
    )
    .await?;
    assert!(h.spoken.is_empty() && h.queries.is_empty());
    drop(events);
    h.stop().await?;
    assert_eq!(
        posts(&ha).await?,
        [LAMP, OTHER].map(|id| json!([ROUTE, body(id)]))
    );
    Ok(())
}

#[tokio::test]
async fn f53_both_lamps_match_at_their_rounding_boundaries() -> Result {
    exercise(Observation::Both).await
}

#[tokio::test]
async fn f53_one_correct_color_with_wrong_level_is_not_complete() -> Result {
    exercise(Observation::ColorOnly).await
}

#[tokio::test]
async fn f53_one_correct_level_with_wrong_color_is_not_complete() -> Result {
    exercise(Observation::BrightnessOnly).await
}

#[tokio::test]
async fn f53_old_yellow_in_white_mode_is_not_complete() -> Result {
    exercise(Observation::WhiteMode).await
}
