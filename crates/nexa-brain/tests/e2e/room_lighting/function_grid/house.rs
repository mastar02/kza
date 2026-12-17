//! A stateful HA double. Its service handlers stay identical across prompts.
//! Set initial state directly in the double, never through the command path.
use super::*;
use std::sync::Mutex;

pub(super) const LIVING: &str = "light.grupo_living";
pub(super) const AIR: &str = "climate.aire_living";
pub(super) const SCENE: &str = "scene.living_lectura";
pub(super) const SECOND: &str = "light.fixture_second";

// Both model endpoints share the double's address. Reject any unexpected
// method, path or query without logging its URL, headers or payload.
pub(super) fn expected_transport(r: &wiremock::Request) -> bool {
    if r.url.query().is_some() {
        return false;
    }
    match (r.method.as_str(), r.url.path()) {
        ("GET", "/api/config" | "/api/states" | "/api/websocket") => true,
        ("GET", path) => path.strip_prefix("/api/states/").is_some_and(|id| {
            matches!(
                id,
                LIGHT | LAMP | SECOND | EFFECT | LIVING | AIR | SCENE | "weather.fixture"
            )
        }),
        ("POST", path) => path.strip_prefix("/api/services/").is_some_and(|service| {
            matches!(
                service,
                "light/turn_on"
                    | "light/turn_off"
                    | "switch/turn_on"
                    | "switch/turn_off"
                    | "climate/set_hvac_mode"
            )
        }),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct House {
    desk: bool,
    second: Option<bool>,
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
            desk: matches!(
                goal,
                LightOff | RoomOff | State | RejectStop | UnobservedStop
            ),
            second: match goal {
                RejectSecond | UnobservedSecond => Some(false),
                RejectStop | UnobservedStop => Some(true),
                _ => None,
            },
            cosmos: matches!(goal, LightOff | RoomOff | RejectStop | UnobservedStop),
            living: if matches!(goal, Dim | Yellow) { 255 } else { 0 },
            yellow: false,
            cool: false,
        }
    }

    fn members(self) -> Vec<&'static str> {
        let mut members = vec![LAMP];
        if self.second.is_some() {
            members.push(SECOND);
        }
        members
    }

    fn get(self, path: &str) -> ResponseTemplate {
        let rgb = if self.yellow {
            [255, 255, 0]
        } else {
            [0, 0, 255]
        };
        let mut rows = vec![
            json!({"entity_id":LIGHT,"state":power(self.desk || self.second == Some(true)),"attributes":{"entity_id":self.members()}}),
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
        if let Some(on) = self.second {
            rows.push(json!({"entity_id":SECOND,"state":power(on),"attributes":{}}));
        }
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

    fn post(
        &mut self,
        req: &wiremock::Request,
        fault: Option<(&str, &str, u16)>,
    ) -> ResponseTemplate {
        let Ok(args) = req.body_json::<Value>() else {
            return ResponseTemplate::new(400);
        };
        // The affected device never changes, even when its service accepts.
        if let Some((target, path, status)) = fault
            && req.url.path() == path
            && args == json!({"entity_id":target})
        {
            return ResponseTemplate::new(status).set_body_json(json!([]));
        }
        match (req.url.path(), args["entity_id"].as_str()) {
            ("/api/services/light/turn_on", Some(LAMP)) => self.desk = true,
            ("/api/services/light/turn_off", Some(LAMP)) => self.desk = false,
            ("/api/services/light/turn_on", Some(SECOND)) if self.second.is_some() => {
                self.second = Some(true)
            }
            ("/api/services/light/turn_off", Some(SECOND)) if self.second.is_some() => {
                self.second = Some(false)
            }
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

// Measure the simulated devices themselves, independently of the receipts,
// the requests log and the (possibly stale) catalog.
pub(super) fn lamps_off_with_cosmos_active(state: &Shared) -> Result<bool> {
    let actual = state.lock().map_err(|_| "poisoned house")?;
    Ok(actual.cosmos && !actual.desk && actual.second == Some(false))
}

pub(super) fn check(
    snapshot: &v1::HomeCatalogSnapshot,
    state: &Shared,
    goal: Goal,
    after: bool,
) -> Result {
    check_with(snapshot, state, goal, after, true)
}

pub(super) fn check_with(
    snapshot: &v1::HomeCatalogSnapshot,
    state: &Shared,
    goal: Goal,
    after: bool,
    virtual_room: bool,
) -> Result {
    let mut expected = House::initial(goal);
    if after {
        match goal {
            LightOn | RejectSecond | UnobservedSecond => expected.desk = true,
            LightOff => expected.desk = false,
            RoomOn | RoomOff => {
                expected.desk = goal != RoomOff;
                expected.cosmos = expected.desk;
            }
            Dim | Reading => expected.living = 102,
            Yellow => expected.yellow = true,
            Cool => expected.cool = true,
            State | Time | Weather | AskMode | AskScene | Unobserved | RejectStop
            | UnobservedStop => (),
        }
    }
    assert_eq!(*state.lock().map_err(|_| "poisoned house")?, expected);
    assert!(!snapshot.stale);
    // Without WS, a failed plan leaves the first lamp's accepted change
    // unobserved. With two differing point reads the group is unknown.
    let observed_desk = expected.desk && !(after && goal == RejectSecond);
    let mixed = after && goal == UnobservedSecond;
    let mut states = vec![
        (
            LIGHT,
            if mixed {
                "unknown"
            } else {
                power(observed_desk)
            },
        ),
        (LAMP, power(observed_desk)),
        (EFFECT, power(expected.cosmos)),
        (LIVING, power(expected.living != 0)),
        (AIR, if expected.cool { "cool" } else { "off" }),
    ];
    if let Some(second) = expected.second {
        states.push((SECOND, power(second)));
    }
    // The virtual room compares all observed leaves, including Cosmos.
    // It can be mixed even when HA's group display is indeterminate.
    let room =
        if observed_desk == expected.cosmos && expected.second.is_none_or(|s| s == observed_desk) {
            power(observed_desk)
        } else {
            "mixed"
        };
    if virtual_room {
        states.push((ROOM, room));
    } else {
        assert!(!snapshot.entities.iter().any(|e| e.entity_id == ROOM));
    }
    for (id, value) in states {
        let Some(entity) = snapshot.entities.iter().find(|e| e.entity_id == id) else {
            return Err(format!("missing fixture {id}").into());
        };
        assert_eq!(entity.state, value, "{goal:?} {id}");
        assert_eq!(entity.available, value != "unknown", "{goal:?} {id}");
        if id == LIVING && expected.living != 0 {
            let percent = if expected.living == 102 { 40 } else { 100 };
            assert_eq!(entity.brightness_pct, Some(percent));
        }
    }
    Ok(())
}

pub(super) async fn setup(goal: Goal) -> Result<(Harness, MockServer, Shared)> {
    setup_with(goal, |_| {}).await
}

pub(super) async fn setup_with(
    goal: Goal,
    change: impl FnOnce(&mut nexa_config::LoadedBundle),
) -> Result<(Harness, MockServer, Shared)> {
    setup_with_mode(goal, change, true).await
}

pub(super) async fn setup_with_mode(
    goal: Goal,
    change: impl FnOnce(&mut nexa_config::LoadedBundle),
    private: bool,
) -> Result<(Harness, MockServer, Shared)> {
    let ha = MockServer::start().await;
    let initial = House::initial(goal);
    let state = Arc::new(Mutex::new(initial));
    let view = state.clone();
    Mock::given(method("GET"))
        .respond_with(move |req: &wiremock::Request| {
            view.lock()
                .map_or_else(|_| ResponseTemplate::new(500), |v| v.get(req.url.path()))
        })
        .mount(&ha)
        .await;
    let updates = state.clone();
    let fault = match goal {
        Unobserved => Some((LAMP, "/api/services/light/turn_on", 200)),
        RejectSecond => Some((SECOND, "/api/services/light/turn_on", 400)),
        RejectStop => Some((EFFECT, "/api/services/switch/turn_off", 400)),
        UnobservedSecond => Some((SECOND, "/api/services/light/turn_on", 200)),
        UnobservedStop => Some((EFFECT, "/api/services/switch/turn_off", 200)),
        _ => None,
    };
    Mock::given(method("POST"))
        .respond_with(move |req: &wiremock::Request| {
            let Ok(mut next) = updates.lock() else {
                return ResponseTemplate::new(500);
            };
            next.post(req, fault)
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
        let members = initial.members();
        for id in [LIGHT, EFFECT].into_iter().chain(members.iter().copied()) {
            grants
                .entities
                .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
        }
        grants.groups.insert(
            LIGHT.into(),
            members.into_iter().map(String::from).collect(),
        );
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
        change(cfg);
    })
    .await?;
    // A fresh fixture starts in Legacy. Pausing private review would select Guests.
    if private {
        private_review::private_mode(&mut h, true).await?;
    }
    let before = tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let current = catalog(&mut h).await?;
            if !current.stale {
                return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(current);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    check_with(
        &before,
        &state,
        goal,
        false,
        h.config.ha_controls.lighting_for("escritorio").is_some(),
    )?;
    Ok((h, ha, state))
}
