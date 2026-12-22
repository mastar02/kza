//! Keep both targets live and permitted so a wrong-room write would succeed.
//! These are the two distinct group/member pairs used by HF91-S.
use super::*;

const HALL: &str = "light.grupo_hall";
const HALL_LAMP: &str = "light.fixture_hall";
const PAIRS: [(&str, &str, &str); 2] = [("hall", HALL, HALL_LAMP), ("escritorio", LIGHT, LAMP)];

async fn both_lit() -> Result<(Harness, MockServer, Arc<[AtomicBool; 2]>)> {
    let ha = MockServer::start().await;
    let lights = Arc::new([AtomicBool::new(true), AtomicBool::new(true)]);
    let current = lights.clone();
    Mock::given(method("GET"))
        .respond_with(move |req: &wiremock::Request| {
            let mut rows = Vec::new();
            for (i, (_, group, member)) in PAIRS.iter().enumerate() {
                let state = if current[i].load(Ordering::SeqCst) {
                    "on"
                } else {
                    "off"
                };
                rows.push(
                    json!({"entity_id":group,"state":state,"attributes":{"entity_id":[member]}}),
                );
                rows.push(json!({"entity_id":member,"state":state,"attributes":{}}));
            }
            let ok = ResponseTemplate::new(200);
            match req.url.path() {
                "/api/states" => ok.set_body_json(rows),
                path => rows
                    .into_iter()
                    .find(|v| path.strip_prefix("/api/states/") == v["entity_id"].as_str())
                    .map_or_else(|| ResponseTemplate::new(404), |v| ok.set_body_json(v)),
            }
        })
        .mount(&ha)
        .await;
    for (i, (_, _, member)) in PAIRS.iter().enumerate() {
        let current = lights.clone();
        Mock::given(method("POST"))
            .and(path("/api/services/light/turn_off"))
            .and(body_json(json!({"entity_id":member})))
            .respond_with(move |_: &wiremock::Request| {
                current[i].store(false, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .mount(&ha)
            .await;
    }
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.audio.wake_threshold = 0.4;
        let grants = &mut cfg.ha_controls;
        *grants = Default::default();
        for (key, group, member) in PAIRS {
            let room = cfg
                .rooms
                .rooms
                .iter_mut()
                .find(|room| room.room_id == key)
                .unwrap_or_else(|| panic!("no fixture microphone for {key}"));
            room.default_light = Some(group.into());
            for id in [group, member] {
                grants.entities.insert(id.into(), vec!["turn_off".into()]);
            }
            grants.groups.insert(group.into(), vec![member.into()]);
        }
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let snapshot = catalog(&mut h).await?;
            if !snapshot.stale {
                for (_, group, member) in PAIRS {
                    for id in [group, member] {
                        assert!(snapshot.entities.iter().any(|e| e.entity_id == id
                            && e.available
                            && e.state == "on"
                            && e.capabilities.iter().any(|op| op == "turn_off")));
                    }
                }
                return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    Ok((h, ha, lights))
}

#[tokio::test]
async fn clear_named_hall_and_mirrored_desk_winners_switch_only_their_own_lamp() -> Result {
    for (gain, target, reply) in [
        (2., 0, "Luz apagada en el hall."),
        (0.25, 1, "Luz apagada en el escritorio."),
    ] {
        let (room, group, member) = PAIRS[target];
        let (mut h, ha, lights) = both_lit().await?;
        let mut events = room_events(&mut h).await?;
        let id = competing_turn(&mut h, &mut events, gain, room, false, VOSEO).await?;
        reply_in(&mut h, &mut events, &id, room, reply).await?;
        finish(h, events, &ha, 1, &[("turn_off", group, member)]).await?;
        assert!(!lights[target].load(Ordering::SeqCst));
        assert!(lights[1 - target].load(Ordering::SeqCst));
    }
    Ok(())
}

#[tokio::test]
async fn unnamed_clear_and_tied_winners_stay_silent_even_with_both_lamps_permitted() -> Result {
    for (gain, winner, ambiguous) in [
        (2., "hall", false),
        (0.25, "escritorio", false),
        (1., "hall", true),
        (91. / 128., "escritorio", true),
    ] {
        let (mut h, ha, lights) = both_lit().await?;
        let mut events = room_events(&mut h).await?;
        competing_turn(&mut h, &mut events, gain, winner, ambiguous, UNNAMED).await?;
        finish(h, events, &ha, 0, &[]).await?;
        assert!(lights.iter().all(|l| l.load(Ordering::SeqCst)));
    }
    Ok(())
}
