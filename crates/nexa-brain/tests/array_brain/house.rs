//! Four disjoint lamp groups and a two-effect desk plan, only on loopback.
use super::*;
use nexa_config::{LoadedBundle, RoomLightingConfig};
use std::sync::{Arc, Mutex, PoisonError};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

#[path = "audit.rs"]
mod audit;
pub(super) use audit::Audit;

const COSMOS: &str = "switch.escritorio_cosmos";

fn group(room: &str) -> String {
    format!("light.grupo_{room}")
}

fn leaf(room: &str) -> String {
    format!("light.fixture_{room}")
}

#[derive(Clone, Copy, PartialEq)]
struct Lamp {
    on: bool,
    brightness: u8,
    rgb: [u8; 3],
}

#[derive(PartialEq, Clone)]
struct House {
    lamps: [Lamp; 4],
    cosmos: bool,
}

impl House {
    fn new(on: bool) -> Self {
        let lamp = Lamp {
            on,
            brightness: 255,
            rgb: [0, 0, 255],
        };
        Self {
            lamps: [lamp; 4],
            cosmos: on,
        }
    }

    fn snapshot(&self) -> Vec<Value> {
        let state = |on| if on { "on" } else { "off" };
        let mut rows = vec![json!({
            "entity_id": COSMOS, "state": state(self.cosmos), "attributes": {}
        })];
        for (room, lamp) in ROOMS.into_iter().zip(self.lamps) {
            let mut attrs = json!({
                "supported_color_modes": ["rgb"], "color_mode": "rgb",
                "rgb_color": lamp.rgb, "brightness": lamp.brightness
            });
            rows.push(json!({"entity_id":leaf(room),"state":state(lamp.on),"attributes":attrs}));
            attrs["entity_id"] = json!([leaf(room)]);
            rows.push(json!({"entity_id":group(room),"state":state(lamp.on),"attributes":attrs}));
        }
        rows
    }

    fn apply(&mut self, path: &str, body: &Value) -> Option<()> {
        let id = body["entity_id"].as_str()?;
        let fields = body.as_object()?;
        if id == COSMOS && fields.len() == 1 {
            self.cosmos = match path {
                "switch/turn_off" => false,
                "switch/turn_on" => true,
                _ => return None,
            };
            return Some(());
        }
        let lamp = self
            .lamps
            .get_mut(ROOMS.iter().position(|room| leaf(room) == id)?)?;
        let mut next = *lamp;
        match path {
            "light/turn_off" if fields.len() == 1 => next.on = false,
            "light/turn_on" => {
                next.on = true;
                for (field, value) in fields {
                    match field.as_str() {
                        "entity_id" => (),
                        "brightness_pct" => {
                            let pct = value.as_u64().filter(|p| (1..=100).contains(p))?;
                            next.brightness = u8::try_from((255 * pct + 50) / 100).ok()?;
                        }
                        "rgb_color" => next.rgb = serde_json::from_value(value.clone()).ok()?,
                        _ => return None,
                    }
                }
            }
            _ => return None,
        }
        *lamp = next;
        Some(())
    }
}

pub(super) struct Fixture {
    server: MockServer,
    client: reqwest::Client,
    initial_on: bool,
}

impl Fixture {
    pub(super) async fn new(initial_on: bool) -> Result<Self> {
        let server = MockServer::start().await;
        if !server.address().ip().is_loopback() {
            return Err("expected local fixture server".into());
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(2))
            .build()?;
        let house = Arc::new(Mutex::new(House::new(initial_on)));
        let view = Arc::clone(&house);
        Mock::given(method("GET"))
            .respond_with(move |r: &wiremock::Request| {
                let rows = view
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .snapshot();
                let body = match r.url.path() {
                    "/api/config" => json!({"unit_system":{"temperature":"°C"}}),
                    "/api/states" => json!(rows),
                    path => {
                        let Some(row) = rows.into_iter().find(|row| {
                            path.strip_prefix("/api/states/") == row["entity_id"].as_str()
                        }) else {
                            return ResponseTemplate::new(404);
                        };
                        row
                    }
                };
                ResponseTemplate::new(200).set_body_json(body)
            })
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(move |r: &wiremock::Request| {
                let Some(service) = r.url.path().strip_prefix("/api/services/") else {
                    return ResponseTemplate::new(503);
                };
                let mut data = house.lock().unwrap_or_else(PoisonError::into_inner);
                if r.body_json::<Value>()
                    .ok()
                    .and_then(|b| data.apply(service, &b))
                    .is_some()
                {
                    ResponseTemplate::new(200).set_body_json(json!([]))
                } else {
                    ResponseTemplate::new(400)
                }
            })
            .mount(&server)
            .await;
        Ok(Self {
            server,
            client,
            initial_on,
        })
    }

    pub(super) fn configure(&self, cfg: &mut LoadedBundle) {
        let base = self.server.uri();
        cfg.core.home_assistant.url = base.clone();
        cfg.core.home_assistant.full_refresh_interval_s = 1;
        cfg.core.llm.cloud_consent = false;
        cfg.core.llm.cloud_gateway_url = format!("{base}/cloud/v1");
        cfg.core.llm.fast_router_url = format!("{base}/local/v1");
        cfg.core.memory.ambient_enabled = true;
        let policy = &mut cfg.ha_controls;
        *policy = Default::default();
        for room in &mut cfg.rooms.rooms {
            let id = room.room_id.as_str();
            room.default_light = Some(group(id));
            room.default_climate = None;
            policy.groups.insert(group(id), vec![leaf(id)]);
            for target in [group(id), leaf(id)] {
                policy.entities.insert(
                    target,
                    ["turn_on", "turn_off", "brightness", "rgb_color"]
                        .map(String::from)
                        .into(),
                );
            }
        }
        policy
            .entities
            .insert(COSMOS.into(), vec!["turn_on".into(), "turn_off".into()]);
        policy.room_lighting.insert(
            "escritorio".into(),
            RoomLightingConfig {
                light_group: group("escritorio"),
                cosmos_switch: COSMOS.into(),
            },
        );
    }
}
