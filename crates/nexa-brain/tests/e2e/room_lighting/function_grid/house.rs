//! A stateful HA double. Its service handlers stay identical across prompts.
//! Set initial state directly in the double, never through the command path.
use super::*;
use std::sync::Mutex;

pub(super) const LIVING: &str = "light.grupo_living";
pub(super) const AIR: &str = "climate.aire_living";
pub(super) const SCENE: &str = "scene.living_lectura";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct House {
    desk: bool,
    cosmos: bool,
    living: u8,
    yellow: bool,
    cool: bool,
}

fn power(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

impl House {
    fn initial(goal: Goal) -> Self {
        Self {
            desk: matches!(goal, LightOff | RoomOff | State),
            cosmos: matches!(goal, LightOff | RoomOff),
            living: if matches!(goal, Dim | Yellow) { 255 } else { 0 },
            yellow: false,
            cool: false,
        }
    }

    fn get(self, path: &str) -> ResponseTemplate {
        let rgb = if self.yellow {
            [255, 255, 0]
        } else {
            [0, 0, 255]
        };
        let rows = [
            json!({"entity_id":LIGHT,"state":power(self.desk),"attributes":{"entity_id":[LAMP]}}),
            json!({"entity_id":LAMP,"state":power(self.desk),"attributes":{}}),
            json!({"entity_id":EFFECT,"state":power(self.cosmos),"attributes":{}}),
            json!({"entity_id":LIVING,"state":power(self.living!=0),"attributes":{
                "supported_color_modes":["rgb"], "color_mode":"rgb", "rgb_color":rgb, "brightness":self.living
            }}),
            json!({"entity_id":AIR,"state":if self.cool {"cool"} else {"off"},"attributes":{
                "hvac_modes":["off","cool","heat"],"min_temp":16,"max_temp":30,
                "current_temperature":18.5,"target_temp_step":0.5,"supported_features":1
            }}),
            json!({"entity_id":SCENE,"state":"unknown","attributes":{"entity_id":[LIVING]}}),
            json!({"entity_id":"weather.fixture","state":"sunny","attributes":{"temperature":21,"humidity":55}}),
        ];
        let response = ResponseTemplate::new(200);
        match path {
            "/api/config" => response.set_body_json(json!({"unit_system":{"temperature":"°C"}})),
            "/api/states" => response.set_body_json(rows),
            path => rows
                .into_iter()
                .find(|e| path.strip_prefix("/api/states/") == e["entity_id"].as_str())
                .map_or_else(
                    || ResponseTemplate::new(404),
                    |row| response.set_body_json(row),
                ),
        }
    }

    fn post(&mut self, req: &wiremock::Request) -> ResponseTemplate {
        let Ok(args) = req.body_json::<Value>() else {
            return ResponseTemplate::new(400);
        };
        match (req.url.path(), args["entity_id"].as_str()) {
            ("/api/services/light/turn_on", Some(LAMP)) => self.desk = true,
            ("/api/services/light/turn_off", Some(LAMP)) => self.desk = false,
            ("/api/services/switch/turn_on", Some(EFFECT)) => self.cosmos = true,
            ("/api/services/switch/turn_off", Some(EFFECT)) => self.cosmos = false,
            ("/api/services/light/turn_on", Some(LIVING)) if args["brightness_pct"] == 40 => {
                self.living = 102;
            }
            ("/api/services/light/turn_on", Some(LIVING))
                if args["rgb_color"] == json!([255, 255, 0]) =>
            {
                self.yellow = true;
            }
            ("/api/services/climate/set_hvac_mode", Some(AIR)) if args["hvac_mode"] == "cool" => {
                self.cool = true;
            }
            _ => return ResponseTemplate::new(400),
        }
        ResponseTemplate::new(200).set_body_json(json!([]))
    }
}

type Shared = Arc<Mutex<House>>;

pub(super) fn check(
    snapshot: &v1::HomeCatalogSnapshot,
    state: &Shared,
    goal: Goal,
    after: bool,
) -> Result {
    let mut expected = House::initial(goal);
    if after {
        match goal {
            LightOn => expected.desk = true,
            LightOff => expected.desk = false,
            RoomOn | RoomOff => {
                expected.desk = goal == RoomOn;
                expected.cosmos = expected.desk;
            }
            Dim | Reading => expected.living = 102,
            Yellow => expected.yellow = true,
            Cool => expected.cool = true,
            State | Time | Weather | AskMode | AskScene | Unobserved => (),
        }
    }
    assert_eq!(*state.lock().map_err(|_| "poisoned house")?, expected);
    assert!(!snapshot.stale);
    for (id, value) in [
        (LIGHT, power(expected.desk)),
        (LAMP, power(expected.desk)),
        (EFFECT, power(expected.cosmos)),
        (LIVING, power(expected.living != 0)),
        (AIR, if expected.cool { "cool" } else { "off" }),
    ] {
        let Some(entity) = snapshot
            .entities
            .iter()
            .find(|e| e.entity_id == id && e.available)
        else {
            return Err(format!("missing fixture {id}").into());
        };
        assert_eq!(entity.state, value, "{goal:?} {id}");
        if id == LIVING && expected.living != 0 {
            let percent = if expected.living == 102 { 40 } else { 100 };
            assert_eq!(entity.brightness_pct, Some(percent));
        }
    }
    Ok(())
}

pub(super) async fn setup(goal: Goal) -> Result<(Harness, MockServer, Shared)> {
    let ha = MockServer::start().await;
    let state = Arc::new(Mutex::new(House::initial(goal)));
    let view = state.clone();
    Mock::given(method("GET"))
        .respond_with(move |req: &wiremock::Request| {
            view.lock()
                .map_or_else(|_| ResponseTemplate::new(500), |v| v.get(req.url.path()))
        })
        .mount(&ha)
        .await;
    let updates = state.clone();
    Mock::given(method("POST"))
        .respond_with(move |req: &wiremock::Request| {
            let Ok(mut next) = updates.lock() else {
                return ResponseTemplate::new(500);
            };
            if goal == Unobserved {
                // Return success, but the physical simulator never changes.
                let mut detached = *next;
                detached.post(req)
            } else {
                next.post(req)
            }
        })
        .mount(&ha)
        .await;
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 60;
        cfg.core.home_assistant.weather_entity = "weather.fixture".into();
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.llm.cloud_consent = false;
        for room in &mut cfg.rooms.rooms {
            match room.room_id.as_str() {
                "escritorio" => room.default_light = Some(LIGHT.into()),
                "living" => {
                    room.default_light = Some(LIVING.into());
                    room.default_climate = Some(AIR.into());
                }
                _ => (),
            }
        }
        let grants = &mut cfg.ha_controls;
        *grants = Default::default();
        for id in [LIGHT, LAMP, EFFECT] {
            grants
                .entities
                .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
        }
        grants.groups.insert(LIGHT.into(), vec![LAMP.into()]);
        grants.room_lighting.insert(
            "escritorio".into(),
            nexa_config::RoomLightingConfig {
                light_group: LIGHT.into(),
                cosmos_switch: EFFECT.into(),
            },
        );
        grants
            .entities
            .insert(LIVING.into(), vec!["brightness".into(), "rgb_color".into()]);
        grants
            .entities
            .insert(AIR.into(), vec!["set_hvac_mode".into()]);
        grants
            .entities
            .insert(SCENE.into(), vec!["activate_scene".into()]);
        grants.scenes.insert(
            SCENE.into(),
            vec![nexa_config::SceneEffectConfig {
                entity_id: LIVING.into(),
                operation: "brightness".into(),
                brightness_pct: Some(40),
                brightness: None,
                color_temp_kelvin: None,
            }],
        );
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    let before = tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let current = catalog(&mut h).await?;
            if !current.stale {
                return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(current);
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    check(&before, &state, goal, false)?;
    Ok((h, ha, state))
}
