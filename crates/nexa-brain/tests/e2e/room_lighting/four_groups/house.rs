//! Independent simulated devices. Only member and Cosmos POSTs can move them.
use super::*;
use std::sync::Mutex;

const BLUE: [u8; 3] = [0, 0, 255];
const YELLOW: [u8; 3] = [255, 255, 0];
const GRANTS: [&str; 4] = ["turn_on", "turn_off", "brightness", "rgb_color"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lamp {
    on: bool,
    level: u8,
    color: [u8; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct House {
    lamps: [Lamp; 4],
    cosmos: bool,
}

fn power(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

impl House {
    pub(super) fn initial(goal: Goal, target: usize, initial: Initial) -> Self {
        let mut house = Self {
            lamps: [Lamp {
                on: !matches!(goal, On | RoomOn | State),
                level: 255,
                color: BLUE,
            }; 4],
            cosmos: !matches!(goal, On | RoomOn),
        };
        if initial != Initial::Standard {
            assert!(target == DESK && matches!(goal, RoomOn | RoomOff));
            house.lamps[DESK].on = initial == Initial::LampOnly;
            house.cosmos = initial == Initial::CosmosOnly;
        }
        if goal == State {
            // Only this room can truthfully answer "on at 40 percent".
            house.lamps[target].on = true;
            house.lamps[target].level = 102;
        }
        house
    }

    pub(super) fn expected(mut self, goal: Goal, target: usize) -> Self {
        match goal {
            On | RoomOn => self.lamps[target].on = true,
            Off | RoomOff => self.lamps[target].on = false,
            Dim => self.lamps[target].level = 102,
            Yellow => self.lamps[target].color = YELLOW,
            State | Payment | Quote | Negation => (),
        }
        if matches!(goal, RoomOn | RoomOff) {
            self.cosmos = goal == RoomOn;
        }
        self
    }

    fn get(self, route: &str) -> ResponseTemplate {
        let mut rows =
            vec![json!({"entity_id": EFFECT,"state":power(self.cosmos),"attributes":{}})];
        for (room, lamp) in ROOMS.iter().zip(self.lamps) {
            let mut attrs = json!({
                "supported_color_modes":["rgb"], "color_mode":"rgb",
                "rgb_color":lamp.color,"brightness":lamp.level
            });
            rows.push(json!({"entity_id":room.leaf,"state":power(lamp.on),"attributes":attrs}));
            attrs["entity_id"] = json!([room.leaf]);
            rows.push(json!({"entity_id":room.group,"state":power(lamp.on),"attributes":attrs}));
        }
        let response = ResponseTemplate::new(200);
        match route {
            "/api/config" => response.set_body_json(json!({"unit_system":{"temperature":"°C"}})),
            "/api/states" => response.set_body_json(rows),
            path => rows
                .into_iter()
                .find(|e| path.strip_prefix("/api/states/") == e["entity_id"].as_str())
                .map_or_else(|| ResponseTemplate::new(404), |e| response.set_body_json(e)),
        }
    }

    fn apply(&mut self, req: &wiremock::Request) -> Option<()> {
        let body = req.body_json::<Value>().ok()?;
        let id = body["entity_id"].as_str()?;
        let plain = body == json!({"entity_id":id});
        let path = req.url.path();
        if id == EFFECT && plain {
            self.cosmos = match path {
                "/api/services/switch/turn_on" => true,
                "/api/services/switch/turn_off" => false,
                _ => return None,
            };
        } else {
            let lamp = &mut self.lamps[ROOMS.iter().position(|r| r.leaf == id)?];
            match path {
                "/api/services/light/turn_off" if plain => lamp.on = false,
                "/api/services/light/turn_on" => {
                    if body == json!({"entity_id":id,"rgb_color":YELLOW}) {
                        lamp.color = YELLOW;
                    } else if body == json!({"entity_id":id,"brightness_pct":40}) {
                        lamp.level = 102;
                    } else if !plain {
                        return None;
                    }
                    lamp.on = true;
                }
                _ => return None,
            }
        }
        Some(())
    }

    pub(super) fn check(self, snapshot: &v1::HomeCatalogSnapshot) -> Result {
        assert!(!snapshot.stale);
        let find = |id: &str| {
            snapshot
                .entities
                .iter()
                .find(|e| e.entity_id == id && e.available)
                .ok_or_else(|| format!("missing available fixture {id}"))
        };
        for (room, lamp) in ROOMS.iter().zip(self.lamps) {
            let configured = snapshot
                .rooms
                .iter()
                .find(|r| r.room_id == room.key)
                .ok_or("missing fixture room")?;
            assert_eq!(configured.default_light, room.group);
            for id in [room.group, room.leaf] {
                let entity = find(id)?;
                assert_eq!(entity.state, power(lamp.on), "{id}");
                for op in GRANTS {
                    assert!(entity.capabilities.iter().any(|c| c == op), "{id} {op}");
                }
                if lamp.on {
                    assert_eq!(
                        entity.brightness_pct,
                        Some(if lamp.level == 102 { 40 } else { 100 }),
                        "{id}"
                    );
                }
            }
        }
        assert_eq!(find(EFFECT)?.state, power(self.cosmos));
        let desk = self.lamps[DESK].on;
        let state = if desk == self.cosmos {
            power(desk)
        } else {
            "mixed"
        };
        assert_eq!(find(ROOM)?.state, state);
        assert_eq!(
            snapshot
                .entities
                .iter()
                .filter(|e| e.entity_id.starts_with("nexa_room."))
                .count(),
            1
        );
        Ok(())
    }
}

pub(super) async fn open(initial: House) -> Result<(Harness, MockServer, Arc<Mutex<House>>)> {
    let ha = MockServer::start().await;
    let state = Arc::new(Mutex::new(initial));
    let get = state.clone();
    Mock::given(method("GET"))
        .respond_with(move |req: &wiremock::Request| {
            get.lock()
                .map_or_else(|_| ResponseTemplate::new(500), |s| s.get(req.url.path()))
        })
        .mount(&ha)
        .await;
    let set = state.clone();
    Mock::given(method("POST"))
        .respond_with(move |req: &wiremock::Request| {
            if set.lock().ok().and_then(|mut s| s.apply(req)).is_some() {
                ResponseTemplate::new(200).set_body_json(json!([]))
            } else {
                ResponseTemplate::new(400)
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
        let grants = &mut cfg.ha_controls;
        *grants = Default::default();
        for room in ROOMS {
            if let Some(configured) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == room.key) {
                configured.default_light = Some(room.group.into());
            }
            for id in [room.group, room.leaf] {
                grants
                    .entities
                    .insert(id.into(), GRANTS.map(String::from).to_vec());
            }
            grants
                .groups
                .insert(room.group.into(), vec![room.leaf.into()]);
        }
        grants
            .entities
            .insert(EFFECT.into(), vec!["turn_on".into(), "turn_off".into()]);
        grants.room_lighting.insert(
            "escritorio".into(),
            nexa_config::RoomLightingConfig {
                light_group: LIGHT.into(),
                cosmos_switch: EFFECT.into(),
            },
        );
    })
    .await?;
    private_review::private_mode(&mut h, true).await?;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let snapshot = catalog(&mut h).await?;
            if !snapshot.stale {
                return initial.check(&snapshot);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    Ok((h, ha, state))
}
