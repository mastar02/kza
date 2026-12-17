//! Home Assistant grants, typed operation translation, state and receipts.

#![allow(
    clippy::result_large_err,
    reason = "Tonic status carries gRPC metadata and codes across this boundary"
)]

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use nexa_ha::{
    ActionRequest, ActionStatus, Brightness, EffectIntent, HvacMode, Operation, authorize_action,
};
use nexa_household::HomeAction;
use nexa_nlu::{
    grammar,
    normalize::words,
    world::{self, CurrentWeather, ForecastEntry, WeatherHorizon},
};
use nexa_proto::v1::{HomeActionReceipt, HomeCatalogSnapshot, HomeEntity, HomeRoom, LiveEventKind};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::time::Instant;
use tonic::Status;

use crate::{Brain, HomeDependencies, unsigned};

mod confirmation;
pub(crate) use confirmation::confirmed as confirmed_effect;
mod hints;
mod query;
mod room_lighting;

#[derive(Debug)]
pub(crate) struct Home {
    pub(crate) deps: Option<HomeDependencies>,
}

impl Home {
    pub(crate) fn new(deps: Option<HomeDependencies>) -> Self {
        Self { deps }
    }

    pub(crate) fn history(&self, limit: usize) -> Vec<HomeActionReceipt> {
        let Some(deps) = &self.deps else {
            return Vec::new();
        };
        deps.control
            .recent(limit.min(128))
            .iter()
            .map(|r| receipt(r))
            .collect()
    }
}

pub(crate) fn typed_operation(
    name: &str,
    params: &HashMap<String, String>,
) -> Result<Operation, Status> {
    let bad = || Status::invalid_argument("invalid HA parameters");
    let param = |key: &str| params.get(key).ok_or_else(bad);
    let byte = |key: &str| param(key)?.parse::<u8>().map_err(|_| bad());
    let brightness = || byte("brightness_pct").map(Brightness::Percent);
    let op = match (name, params.len()) {
        ("turn_on", 0) => Operation::TurnOn,
        ("turn_off", 0) => Operation::TurnOff,
        ("activate_scene", 0) => Operation::ActivateScene,
        ("open_cover", 0) => Operation::OpenCover,
        ("close_cover", 0) => Operation::CloseCover,
        ("stop_cover", 0) => Operation::StopCover,
        ("set_cover_position", 1) => Operation::SetCoverPosition {
            position: byte("position")?,
        },
        ("set_temperature", 1) => {
            let temperature: f64 = param("temperature")?.parse().map_err(|_| bad())?;
            if !temperature.is_finite() {
                return Err(bad());
            }
            Operation::SetTemperature { temperature }
        }
        ("set_hvac_mode", 1) => Operation::SetHvacMode {
            hvac_mode: serde_json::from_value(json!(param("hvac_mode")?)).map_err(|_| bad())?,
        },
        ("brightness", 1) => Operation::Brightness {
            brightness: brightness()?,
        },
        ("rgb_color", 1 | 2) => {
            let rgb_color =
                serde_json::from_str::<[u8; 3]>(param("rgb_color")?).map_err(|_| bad())?;
            let brightness = (params.len() == 2).then(brightness).transpose()?;
            if rgb_color == [0; 3] || matches!(brightness, Some(Brightness::Percent(0 | 101..))) {
                return Err(bad());
            }
            Operation::RgbColor {
                rgb_color,
                brightness,
            }
        }
        ("color_temp_kelvin", 1 | 2) => Operation::ColorTempKelvin {
            color_temp_kelvin: param("color_temp_kelvin")?.parse().map_err(|_| bad())?,
            brightness: if params.len() == 2 {
                Some(brightness()?)
            } else {
                None
            },
        },
        _ => return Err(bad()),
    };
    Ok(op)
}

pub(crate) fn scheduled_action(action: &HomeAction) -> Result<EffectIntent, Status> {
    if action.entity_id.starts_with("nexa_room.") {
        return Err(Status::permission_denied(
            "room lighting requires a direct request",
        ));
    }
    let service = if let Some((domain, operation)) = action.service.split_once('.') {
        if action
            .entity_id
            .split_once('.')
            .map(|(entity_domain, _)| entity_domain)
            != Some(domain)
        {
            return Err(Status::invalid_argument(
                "scheduled service does not match the entity domain",
            ));
        }
        operation
    } else {
        &action.service
    };
    if service == "rgb_color" {
        return Err(Status::permission_denied("color requires a direct request"));
    }
    let params = action
        .data
        .iter()
        .map(|(key, value)| {
            let value = match value {
                Value::String(text) => text.clone(),
                Value::Number(number) => number.to_string(),
                _ => {
                    return Err(Status::invalid_argument(
                        "invalid scheduled action parameters",
                    ));
                }
            };
            Ok((key.clone(), value))
        })
        .collect::<Result<HashMap<_, _>, _>>()?;
    Ok(EffectIntent {
        entity_id: action.entity_id.clone(),
        operation: typed_operation(service, &params)?,
    })
}

/// Voice and the panel must describe the same observable outcome.
pub(crate) fn action_reply(result: &Result<HomeActionReceipt, Status>) -> String {
    match result
        .as_ref()
        .map(|r| (r.status.as_str(), r.detail.as_str()))
    {
        Ok(("confirmed", _)) => "Listo.",
        Ok(("accepted", _)) => "Mandé la orden.",
        Ok(("not_sent", "AccessDenied") | ("rejected", "401" | "403")) => {
            "Home Assistant me denegó el acceso."
        }
        Ok(("not_sent", "Unavailable")) => "Ese dispositivo no está disponible.",
        Ok(("not_sent", "Capability(WholeDegreesRequired)")) => {
            "No envié la orden. Para este aire, pedime grados enteros."
        }
        Ok(("not_sent", "Capability(Unsupported)")) => {
            "No pude verificar que el dispositivo admita ese ajuste."
        }
        Ok(("not_sent", "CircuitOpen")) => "Home Assistant no responde. No envié la orden.",
        Ok(("not_sent", "StateUnverified")) => "No pude verificar el estado. No envié la orden.",
        Ok(("partial", _)) => "La orden quedó incompleta. Revisá el estado antes de repetirla.",
        Ok(("uncertain", _)) => "No pude confirmar la orden.",
        _ => "No pude enviar la orden.",
    }
    .into()
}

fn status_fields(status: ActionStatus) -> (&'static str, String) {
    match status {
        ActionStatus::InProgress => ("in_progress", String::new()),
        ActionStatus::NotSent(reason) => ("not_sent", format!("{reason:?}")),
        ActionStatus::Accepted => ("accepted", String::new()),
        ActionStatus::Confirmed => ("confirmed", String::new()),
        ActionStatus::Rejected(code) => ("rejected", code.to_string()),
        ActionStatus::Uncertain => ("uncertain", String::new()),
        ActionStatus::Partial => ("partial", String::new()),
    }
}

fn receipt(value: &nexa_ha::ActionReceipt) -> HomeActionReceipt {
    let (status, detail) = status_fields(value.status);
    HomeActionReceipt {
        request_id: value.request_id.clone(),
        entity_id: value.entity_id.clone(),
        operation: value.operation.into(),
        status: status.into(),
        detail,
        completed_at_unix_ms: value.completed_at_unix_ms,
        effects: value
            .effects
            .iter()
            .map(|effect| {
                let (status, detail) = status_fields(effect.status);
                nexa_proto::v1::HomeEffectReceipt {
                    entity_id: effect.entity_id.clone(),
                    operation: effect.operation.into(),
                    status: status.into(),
                    detail,
                }
            })
            .collect(),
    }
}

fn control_status(error: nexa_ha::ControlError) -> Status {
    match error {
        nexa_ha::ControlError::InvalidRequestId => {
            Status::invalid_argument("invalid action request ID")
        }
        nexa_ha::ControlError::IdempotencyConflict => {
            Status::already_exists("action request ID already used")
        }
        nexa_ha::ControlError::ExecutionInterrupted => {
            Status::unavailable("action outcome unavailable")
        }
    }
}

/// The origin comes from the caller, never from user text or a request ID.
#[derive(Debug, Clone, Copy)]
pub(crate) enum HomeOrigin {
    Panel,
    DirectVoice,
    DirectColor,
    LanguageModel,
    Scheduled,
}

#[derive(Clone, Copy)]
pub(crate) enum VoiceOrigin {
    Command,
    VerifiedColor,
    Model(f32),
}

impl Brain {
    fn submit_home(
        &self,
        request_id: String,
        action: EffectIntent,
        origin: HomeOrigin,
    ) -> Result<nexa_ha::PendingReceipt, Status> {
        if matches!(action.operation, Operation::RgbColor { .. })
            && !matches!(origin, HomeOrigin::Panel | HomeOrigin::DirectColor)
        {
            return Err(Status::permission_denied("color requires a direct request"));
        }
        // Virtual roots are deliberately outside the raw HA allowlist.
        // New call sites must state the origin at this single submission gate.
        if action.entity_id.starts_with("nexa_room.") {
            if !self.lighting_granted(&action, origin) {
                return Err(Status::permission_denied(
                    "room lighting requires an authorized direct request",
                ));
            }
        } else {
            self.allow_home(&action)?;
        }
        let deps = self
            .home
            .deps
            .as_ref()
            .ok_or_else(|| Status::unavailable("Home Assistant unavailable"))?;
        let clock = Arc::clone(&self.clock);
        deps.control
            .submit_with_clock(ActionRequest { request_id, action }, move || {
                unsigned(clock.now())
            })
            .map_err(control_status)
    }

    pub(crate) async fn execute_home(
        &self,
        request_id: String,
        action: EffectIntent,
        origin: HomeOrigin,
    ) -> Result<HomeActionReceipt, Status> {
        let received = self
            .submit_home(request_id, action, origin)?
            .wait()
            .await
            .map_err(control_status)?;
        Ok(receipt(&received))
    }

    /// Only receipt observation survives a barge-in. The original turn must still
    /// authorize and submit the action itself, and no detached task can speak.
    pub(crate) async fn execute_voice_home(
        &self,
        conversation: &str,
        action: &EffectIntent,
        source: VoiceOrigin,
    ) -> Result<HomeActionReceipt, Status> {
        self.submit_voice_home(conversation, action, source, None)?
            .await
    }

    /// Complete authorization and queue submission synchronously. Only
    /// the independent receipt observer can outlive the voice turn.
    pub(crate) fn submit_voice_home(
        &self,
        conversation: &str,
        action: &EffectIntent,
        source: VoiceOrigin,
        observed: Option<nexa_llm::CancellationToken>,
    ) -> Result<
        impl Future<Output = Result<HomeActionReceipt, Status>> + Send + 'static + use<>,
        Status,
    > {
        let (prefix, origin, confidence) = match source {
            VoiceOrigin::Model(value) => ("llm-voice", HomeOrigin::LanguageModel, Some(value)),
            VoiceOrigin::Command => ("voice", HomeOrigin::DirectVoice, None),
            VoiceOrigin::VerifiedColor => ("voice", HomeOrigin::DirectColor, None),
        };
        let observation = observed.map(nexa_llm::CancellationToken::drop_guard);
        let pending = self.submit_home(crate::id(prefix), action.clone(), origin)?;
        let events = self.events.clone();
        let conversation = conversation.to_owned();
        let observer = tokio::spawn(async move {
            // Also release waiting state queries on a failed receipt,
            // cancellation of this task, or shutdown.
            let _observation = observation;
            let received = pending.wait().await.map_err(control_status)?;
            let result = receipt(&received);
            let mut patch = json!({
                "executed_entity": result.entity_id,
                "executed_operation": result.operation,
                "executed_status": result.status,
                "executed_detail": result.detail,
                "executed_at_unix_ms": result.completed_at_unix_ms,
            });
            if let Some(value) = confidence {
                patch["llm_confidence"] = json!(value);
            }
            events.update_turn(&conversation, patch);
            Ok(result)
        });
        Ok(async move {
            observer
                .await
                .map_err(|_| Status::unavailable("action outcome unavailable"))?
        })
    }

    pub(crate) fn allow_home(&self, action: &EffectIntent) -> Result<(), Status> {
        authorize_action(
            &self.config.ha_controls,
            &action.entity_id,
            action.operation.name(),
        )
        .map_err(|_| {
            Status::permission_denied("home action is outside the reviewed control policy")
        })
    }

    pub(crate) fn home_receipt(&self, id: &str) -> Option<HomeActionReceipt> {
        self.home
            .deps
            .as_ref()?
            .control
            .lookup(id)
            .map(|value| receipt(&value))
    }

    pub(crate) fn catalog(&self) -> HomeCatalogSnapshot {
        let frame = self.home.deps.as_ref().map(|home| home.client.frame());
        let instant = Instant::now();
        let now_ms = self.now();
        build_catalog_from_frame(
            &self.config.rooms,
            &self.config.ha_controls,
            frame.as_deref(),
            instant,
            now_ms,
        )
    }

    pub(crate) async fn run_home_events(&self) {
        let Some(home) = &self.home.deps else { return };
        let mut tick = tokio::time::interval(std::time::Duration::from_millis(500));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut previous = HashMap::new();
        let mut sync = std::pin::pin!(home.client.run_state_sync());
        loop {
            tokio::select! {
                _ = self.shutdown.cancelled() => return,
                result = &mut sync => {
                    if result.is_err() { tracing::warn!("Home Assistant state synchronization stopped"); }
                    return;
                }
                _ = tick.tick() => {
                    for entity in self.catalog().entities {
                        let current = (entity.state.clone(), entity.available);
                        if previous.get(&entity.entity_id) != Some(&current) {
                            previous.insert(entity.entity_id.clone(), current);
                            self.event(LiveEventKind::HaState, &entity.room_id, "", json!({
                                "entity_id": entity.entity_id, "state": entity.state, "available": entity.available
                            }));
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn resolve_voice_action(
        &self,
        command: &grammar::HomeCommand,
        source_room: &str,
    ) -> Option<EffectIntent> {
        use grammar::{Domain as D, Operation as O};
        let slots = &command.slots;
        let operation = match command.operation {
            O::On | O::SetLight if command.domain == D::Light && slots.rgb_color.is_some() => {
                if slots.color_temp_kelvin.is_some()
                    || slots.rgb_color == Some([0; 3])
                    || command.room_only
                {
                    return None;
                }
                Operation::RgbColor {
                    rgb_color: slots.rgb_color?,
                    brightness: slots.brightness_pct.map(Brightness::Percent),
                }
            }
            _ if slots.rgb_color.is_some() => return None,
            O::On if command.domain == D::Light && slots.color_temp_kelvin.is_some() => {
                Operation::ColorTempKelvin {
                    color_temp_kelvin: slots.color_temp_kelvin?.into(),
                    brightness: slots.brightness_pct.map(Brightness::Percent),
                }
            }
            O::On if command.domain == D::Light && slots.brightness_pct.is_some() => {
                Operation::Brightness {
                    brightness: Brightness::Percent(slots.brightness_pct?),
                }
            }
            O::On => Operation::TurnOn,
            O::Off => Operation::TurnOff,
            O::SetLight if slots.color_temp_kelvin.is_some() => Operation::ColorTempKelvin {
                color_temp_kelvin: slots.color_temp_kelvin?.into(),
                brightness: slots.brightness_pct.map(Brightness::Percent),
            },
            O::SetLight => Operation::Brightness {
                brightness: Brightness::Percent(slots.brightness_pct?),
            },
            O::SetTemperature => Operation::SetTemperature {
                temperature: slots.temperature?,
            },
            O::SetHvacMode => Operation::SetHvacMode {
                hvac_mode: match slots.hvac_mode? {
                    grammar::HvacMode::Off => HvacMode::Off,
                    grammar::HvacMode::Cool => HvacMode::Cool,
                    grammar::HvacMode::Heat => HvacMode::Heat,
                    grammar::HvacMode::Dry => HvacMode::Dry,
                    grammar::HvacMode::FanOnly => HvacMode::FanOnly,
                    grammar::HvacMode::Auto => HvacMode::Auto,
                },
            },
            O::OpenCover => Operation::OpenCover,
            O::CloseCover => Operation::CloseCover,
            O::StopCover => Operation::StopCover,
            O::SetCoverPosition => Operation::SetCoverPosition {
                position: slots.position?,
            },
            O::ActivateScene => Operation::ActivateScene,
            O::MediaPlay | O::MediaPause | O::MediaNext => return None,
        };
        let prefix = match command.domain {
            D::Light => "light",
            D::Climate => "climate",
            D::Cover => "cover",
            D::Scene => "scene",
            D::Fan | D::MediaPlayer => return None,
        };
        let room = if command.domain == D::Scene {
            source_room
        } else {
            command.room.as_deref()?
        };
        let target = words(&command.target);
        let target_id = format!("{prefix}.{}", target.replace(' ', "_"));
        let name = [
            "de la ", "de el ", "del ", "de ", "en la ", "en el ", "en ", "a la ", "al ",
        ]
        .iter()
        .find_map(|prefix| target.strip_prefix(prefix))
        .unwrap_or(&target);
        let room_target =
            target.is_empty() || grammar::canonical_room(name) == Some(room) || name == words(room);
        // A grammar alias may also be a distinct configured microphone or
        // spoken room. Do not let "oficina" select another room's default
        // or expand its Cosmos plan. Never substitute a new destination.
        let alias = if target.is_empty() { source_room } else { name };
        if command.domain != D::Scene
            && room_target
            && alias != room
            && grammar::canonical_room(&words(alias)) == Some(room)
            && let Some(actual) = self.configured_room(alias)
            && (self
                .configured_room(room)
                .is_none_or(|r| r.room_id != actual.room_id)
                || self.room_device(command.domain, &actual.room_id)
                    != self.room_device(command.domain, room))
        {
            return None;
        }
        if self.is_room_lighting(command) {
            let action = EffectIntent {
                entity_id: format!("nexa_room.{room}"),
                operation,
            };
            return self
                .lighting_granted(&action, HomeOrigin::DirectVoice)
                .then_some(action);
        }
        // In this installation the bare desk means the group and Cosmos.
        // Losing the explicit binding cannot turn that request into one
        // for only the default lamp, even if both leaves are still granted.
        if command.room_only && room == "escritorio" {
            return None;
        }
        let entity_id = if command.domain == D::Scene {
            let id = scene_target(&self.config.ha_controls, &target, source_room)?;
            // A restricted scene carries its spoken room. An unrelated
            // global slug that happens to spell the whole phrase is unsafe.
            if let Some(expected) = command.room.as_deref()
                && !scene_matches_room(&id, expected)
            {
                return None;
            }
            id
        } else if !room_target {
            target_id
        } else {
            let id = self.room_device(command.domain, room)?;
            if command.domain == D::Light && self.shared_room_default(D::Light, room, &id) {
                return None;
            }
            id
        };
        Some(EffectIntent {
            entity_id,
            operation,
        })
    }

    fn configured_room(&self, room: &str) -> Option<&nexa_config::RoomDefinition> {
        let rooms = &self.config.rooms.rooms;
        rooms
            .iter()
            .find(|candidate| candidate.room_id == room)
            .or_else(|| {
                rooms
                    .iter()
                    .find(|candidate| words(&candidate.name) == words(room))
            })
    }

    /// The spoken location list is not an inventory. Include configured rooms
    /// outside it and defaults inferred without a microphone. An alias for the
    /// same configured room is not another destination.
    fn shared_room_default(&self, domain: grammar::Domain, room: &str, entity: &str) -> bool {
        self.default_elsewhere(domain, [room], entity)
    }

    /// A single-room command must still fail closed on any shared default.
    /// A compound can prove it explicitly addressed *both* owners of a
    /// light, but never an inferred owner, alias or hidden third room.
    pub(crate) fn lamp_with_two_owners(&self, first: &str, second: &str) -> Option<&str> {
        if first == second {
            return None;
        }
        let explicit = |id: &str| {
            self.configured_room(id)
                .filter(|r| r.room_id == id)?
                .default_light
                .as_deref()
        };
        let entity = explicit(first)?;
        (entity.starts_with("light.")
            && entity == explicit(second)?
            && !self.default_elsewhere(grammar::Domain::Light, [first, second], entity))
        .then_some(entity)
    }

    fn default_elsewhere<const N: usize>(
        &self,
        domain: grammar::Domain,
        rooms: [&str; N],
        entity: &str,
    ) -> bool {
        let identity = |key: &str| self.configured_room(key).map(|r| r.room_id.as_str());
        let owners = rooms.map(|room| identity(room).unwrap_or(room));
        self.config
            .rooms
            .rooms
            .iter()
            .map(|r| r.room_id.as_str())
            .chain(hints::LOCATIONS.iter().map(|&(key, _)| key))
            .any(|other| {
                !owners.contains(&identity(other).unwrap_or(other))
                    && self.room_device(domain, other).as_deref() == Some(entity)
            })
    }

    /// Queries and actions must resolve the same room default, even without a microphone there.
    fn room_device(&self, domain: grammar::Domain, room: &str) -> Option<String> {
        use grammar::Domain;
        let configured = self.configured_room(room);
        let slug = words(room).replace(' ', "_");
        let (explicit, preferred, fallback) = match domain {
            Domain::Light => (
                configured.and_then(|r| r.default_light.as_ref()),
                format!("light.grupo_{slug}"),
                format!("light.{slug}"),
            ),
            Domain::Climate => (
                configured.and_then(|r| r.default_climate.as_ref()),
                format!("climate.aire_{slug}"),
                format!("climate.{slug}"),
            ),
            Domain::Cover => return Some(format!("cover.{slug}")),
            _ => return None,
        };
        Some(explicit.cloned().unwrap_or_else(|| {
            if self.config.ha_controls.entities.contains_key(&preferred) {
                preferred
            } else {
                fallback
            }
        }))
    }

    pub(crate) async fn weather(&self, horizon: WeatherHorizon) -> String {
        if let Some(text) = world::weather_refusal(horizon) {
            return text.into();
        }
        let Some(home) = &self.home.deps else {
            return world::describe_current(None);
        };
        let entity = &self.config.core.home_assistant.weather_entity;
        let frame = home.client.frame();
        if frame.access_denied() {
            return "Home Assistant me denegó el acceso al clima.".into();
        }
        if horizon == WeatherHorizon::Current {
            return world::describe_current(frame.entity(entity, Instant::now()).ok().map(
                |state| {
                    CurrentWeather {
                        condition: Some(state.state()),
                        temperature: state
                            .attributes()
                            .get("temperature")
                            .and_then(Value::as_f64),
                        humidity: state.attributes().get("humidity").and_then(Value::as_f64),
                    }
                },
            ));
        }
        let WeatherHorizon::Forecast(horizon) = horizon else {
            return world::describe_current(None);
        };
        let entries: Vec<ForecastRow> = home
            .client
            .daily_forecast()
            .await
            .ok()
            .and_then(|rows| serde_json::from_value(rows).ok())
            .unwrap_or_default();
        let today = self.local_now().date_naive();
        world::describe_forecast(
            &entries.iter().map(ForecastRow::borrow).collect::<Vec<_>>(),
            &horizon.spoken(today),
            horizon.date(today),
            &self.timezone,
        )
        .text
    }

    pub(crate) fn local_now(&self) -> chrono::DateTime<chrono_tz::Tz> {
        chrono::DateTime::from_timestamp_millis(self.clock.now())
            .unwrap_or_default()
            .with_timezone(&self.timezone)
    }
}

#[derive(Deserialize)]
struct ForecastRow {
    datetime: Option<String>,
    condition: Option<String>,
    templow: Option<f64>,
    temperature: Option<f64>,
}

impl ForecastRow {
    fn borrow(&self) -> ForecastEntry<'_> {
        ForecastEntry {
            datetime: self.datetime.as_deref(),
            condition: self.condition.as_deref(),
            low: self.templow,
            high: self.temperature,
        }
    }
}

fn spoken_scene_key(key: &str) -> std::borrow::Cow<'_, str> {
    if key == "manana" {
        return "matutina".into();
    }
    if let Some(prefix) = key.strip_suffix("_manana") {
        return format!("{prefix}_matutina").into();
    }
    key.into()
}

fn scene_matches_room(id: &str, expected: &str) -> bool {
    id.strip_prefix("scene.")
        .and_then(|key| key.split_once('_'))
        .is_some_and(|(prefix, _)| grammar::canonical_room(prefix).unwrap_or(prefix) == expected)
}

/// Only unique reviewed names and room-qualified variants are addressable by voice.
/// An explicit location cannot fall back to the room where the user spoke.
fn scene_target(
    policy: &nexa_config::HaControlPolicyConfig,
    target: &str,
    source: &str,
) -> Option<String> {
    let qualified = grammar::split_scene_qualifier(target);
    let local = match qualified {
        Some((name, alias)) => grammar::canonical_room(alias).map(|room| (room, name)),
        None => Some((grammar::canonical_room(source).unwrap_or(source), target)),
    };
    let exact = target.replace(' ', "_");
    let global = target
        .strip_prefix("general ")
        .map(|name| name.replace(' ', "_"));
    let scoped = local.map(|(room, name)| (room, name.replace(' ', "_")));
    let mut matches = policy.scenes.keys().filter(|id| {
        let Some(key) = id.strip_prefix("scene.") else {
            return false;
        };
        // Keep "mañana" reserved for deferred requests in the router.
        let spoken = spoken_scene_key(key);
        let key = spoken.as_ref();
        let local_match = global.is_none()
            && scoped.as_ref().is_some_and(|(room, name)| {
                key.split_once('_').is_some_and(|(prefix, suffix)| {
                    grammar::canonical_room(prefix).unwrap_or(prefix) == *room && suffix == name
                })
            });
        (key == exact || global.as_deref() == Some(key) || local_match)
            && policy.allows(id, "activate_scene")
    });
    let unique = matches.next()?;
    matches.next().is_none().then(|| unique.clone())
}

struct RoomBuilder {
    room_id: String,
    name: String,
    entity_ids: Vec<String>,
    default_light: String,
    default_climate: String,
    aliases: Vec<String>,
}

const EXTRA_ROOMS: &[(&str, &str, &[&str])] = &[
    (
        "dormitorio",
        "Dormitorio",
        &[
            "dormitorio",
            "cuarto",
            "habitacion",
            "pieza",
            "bedroom",
            "velador",
        ],
    ),
    (
        "bano",
        "Baño",
        &["bano", "banio", "bathroom", "ducha", "toilet"],
    ),
    ("balcon", "Balcón", &["balcon", "terraza", "exterior"]),
    (
        "lavadero",
        "Lavadero",
        &["lavadero", "lavanderia", "laundry"],
    ),
    ("escalera", "Escalera", &["escalera", "escaleras", "stairs"]),
    (
        "pasillo",
        "Pasillo",
        &["pasillo", "corredor", "hall", "recibidor"],
    ),
];

fn configured_room_aliases(room_id: &str, name: &str) -> Vec<String> {
    let mut aliases = Vec::new();
    for raw in [room_id, name] {
        let normalized = words(raw).replace('_', " ");
        for part in normalized.split_whitespace() {
            if !part.is_empty() && !aliases.iter().any(|existing| existing == part) {
                aliases.push(part.to_owned());
            }
        }
    }
    let extra: &[&str] = match room_id {
        "living" => &["living", "sala", "comedor", "estar", "tv"],
        "cocina" => &["cocina", "kitchen", "mesada", "isla", "desayunador"],
        "escritorio" => &["escritorio", "estudio", "oficina", "office", "pc"],
        "hall" => &["hall", "pasillo", "recibidor", "entrada"],
        "dormitorio" | "cuarto" => &["dormitorio", "cuarto", "habitacion", "pieza", "velador"],
        "bano" => &["bano", "banio", "ducha", "bathroom"],
        "balcon" => &["balcon", "terraza", "exterior"],
        "lavadero" => &["lavadero", "lavanderia"],
        "escalera" => &["escalera", "escaleras"],
        _ => &[],
    };
    for alias in extra {
        if !aliases.iter().any(|existing| existing == alias) {
            aliases.push((*alias).to_owned());
        }
    }
    aliases
}

fn entity_tokens(entity_id: &str, friendly_name: &str) -> Vec<String> {
    let object = entity_id.split_once('.').map_or(entity_id, |(_, obj)| obj);
    let combined = format!("{object} {friendly_name}");
    words(&combined)
        .replace('_', " ")
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

fn matches_aliases(tokens: &[String], aliases: &[&str]) -> bool {
    tokens.iter().any(|token| aliases.contains(&token.as_str()))
}

fn as_u32_rounded(value: &Value) -> Option<u32> {
    value
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .or_else(|| {
            value
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|v| v.round() as u32)
        })
}

fn mireds_to_kelvin(value: &Value) -> Option<u32> {
    value
        .as_f64()
        .filter(|m| m.is_finite() && *m > 0.0)
        .map(|m| (1_000_000.0 / m).round() as u32)
}

struct EntityAttrs {
    brightness_pct: Option<u32>,
    color_temp_kelvin: Option<u32>,
    color_temp_min: Option<u32>,
    color_temp_max: Option<u32>,
    temperature: Option<f64>,
    current_temperature: Option<f64>,
    current_humidity: Option<f64>,
    hvac_action: String,
    hvac_modes: Vec<String>,
    temperature_min: Option<f64>,
    temperature_max: Option<f64>,
    temperature_step: Option<f64>,
    position: Option<u32>,
}

fn extract_entity_attrs(
    domain: &str,
    capabilities: &[String],
    state: Option<&nexa_ha::EntityState>,
) -> EntityAttrs {
    let Some(attrs) = state.map(nexa_ha::EntityState::attributes) else {
        return EntityAttrs {
            brightness_pct: None,
            color_temp_kelvin: None,
            color_temp_min: capabilities
                .iter()
                .any(|c| c == "color_temp_kelvin")
                .then_some(2200),
            color_temp_max: capabilities
                .iter()
                .any(|c| c == "color_temp_kelvin")
                .then_some(6500),
            temperature: None,
            current_temperature: None,
            current_humidity: None,
            hvac_action: String::new(),
            hvac_modes: Vec::new(),
            temperature_min: None,
            temperature_max: None,
            temperature_step: None,
            position: None,
        };
    };

    let brightness_pct = match (domain, attrs.get("brightness")) {
        // Match nexa_ha::Operation::observed. A conflicting percentage
        // cannot override a native byte or hide a malformed observation.
        ("light", Some(native)) => native
            .as_u64()
            .and_then(|v| u8::try_from(v).ok())
            .map(|raw| (u32::from(raw) * 100 + 127) / 255),
        // Display-only compatibility for lights that omit the raw level.
        ("light", None) => attrs
            .get("brightness_pct")
            .and_then(Value::as_f64)
            .filter(|pct| (0.0..=100.0).contains(pct))
            .map(|pct| pct.round() as u32),
        (_, native) => attrs
            .get("brightness_pct")
            .and_then(as_u32_rounded)
            .map(|v| v.min(100))
            .or_else(|| {
                native
                    .and_then(Value::as_f64)
                    .map(|b| ((b * 100.0) / 255.0).round().clamp(0.0, 100.0) as u32)
            }),
    };

    let color_temp_kelvin = attrs
        .get("color_temp_kelvin")
        .and_then(as_u32_rounded)
        .or_else(|| attrs.get("color_temp").and_then(mireds_to_kelvin));

    let mut color_temp_min = attrs
        .get("min_color_temp_kelvin")
        .and_then(as_u32_rounded)
        .or_else(|| attrs.get("max_mireds").and_then(mireds_to_kelvin));
    let mut color_temp_max = attrs
        .get("max_color_temp_kelvin")
        .and_then(as_u32_rounded)
        .or_else(|| attrs.get("min_mireds").and_then(mireds_to_kelvin));
    if capabilities.iter().any(|c| c == "color_temp_kelvin") {
        color_temp_min.get_or_insert(2200);
        color_temp_max.get_or_insert(6500);
    }

    let temperature = attrs.get("temperature").and_then(Value::as_f64);
    let current_temperature = attrs.get("current_temperature").and_then(Value::as_f64);
    let current_humidity = attrs.get("current_humidity").and_then(Value::as_f64);
    let hvac_action = attrs
        .get("hvac_action")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let hvac_modes = attrs
        .get("hvac_modes")
        .and_then(Value::as_array)
        .map(|modes| {
            modes
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let temperature_min = attrs.get("min_temp").and_then(Value::as_f64);
    let temperature_max = attrs.get("max_temp").and_then(Value::as_f64);
    let temperature_step = attrs
        .get("target_temp_step")
        .and_then(Value::as_f64)
        .filter(|step| step.is_finite() && *step > 0.0)
        .or_else(|| {
            if domain == "climate" && temperature_min.is_some() && temperature_max.is_some() {
                Some(1.0)
            } else {
                None
            }
        });
    let position = attrs
        .get("current_position")
        .and_then(as_u32_rounded)
        .map(|v| v.min(100));

    EntityAttrs {
        brightness_pct,
        color_temp_kelvin,
        color_temp_min,
        color_temp_max,
        temperature,
        current_temperature,
        current_humidity,
        hvac_action,
        hvac_modes,
        temperature_min,
        temperature_max,
        temperature_step,
        position,
    }
}

pub(crate) fn sync_issue(frame: Option<&nexa_ha::StateFrame>, now: Instant) -> &'static str {
    let Some(frame) = frame else {
        return "disabled";
    };
    if let Some(issue) = frame.refresh_failure() {
        return issue.code();
    }
    if frame.snapshot_age(now).is_none() {
        "starting"
    } else if !frame.snapshot_is_fresh(now) {
        "stale"
    } else {
        ""
    }
}

pub(crate) fn build_catalog_from_frame(
    rooms_cfg: &nexa_config::RoomsConfig,
    controls: &nexa_config::HaControlPolicyConfig,
    frame: Option<&nexa_ha::StateFrame>,
    instant: Instant,
    now_ms: u64,
) -> HomeCatalogSnapshot {
    let mut room_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut builders: Vec<RoomBuilder> = Vec::new();
    let mut entries: BTreeMap<String, String> = BTreeMap::new();

    for room in &rooms_cfg.rooms {
        let mut ids = Vec::new();
        for id in room.default_light.iter().chain(room.default_climate.iter()) {
            entries.insert(id.clone(), room.room_id.clone());
            if !ids.contains(id) {
                ids.push(id.clone());
            }
        }
        let idx = builders.len();
        room_map.insert(room.room_id.clone(), idx);
        let mut aliases = configured_room_aliases(&room.room_id, &room.name);
        // The configured Hall group can use HA's "escalera" prefix. Only extend
        // room membership when the explicit group and the voice aliases agree.
        if let Some(name) = room
            .default_light
            .as_deref()
            .and_then(|id| id.strip_prefix("light.grupo_"))
            && grammar::canonical_room(name) == Some(room.room_id.as_str())
            && !aliases.iter().any(|alias| alias == name)
        {
            aliases.push(name.to_owned());
        }
        builders.push(RoomBuilder {
            room_id: room.room_id.clone(),
            name: room.name.clone(),
            entity_ids: ids,
            default_light: room.default_light.clone().unwrap_or_default(),
            default_climate: room.default_climate.clone().unwrap_or_default(),
            aliases,
        });
    }

    for id in controls.entities.keys() {
        entries.entry(id.clone()).or_default();
    }

    let issue = sync_issue(frame, instant);
    let age = frame.and_then(|f| f.snapshot_age(instant));
    let frame_fresh = frame.is_some_and(|f| f.snapshot_is_fresh(instant));
    let snapshot_age_ms = age.map(|a| u64::try_from(a.as_millis()).unwrap_or(u64::MAX));
    let valid_for_ms = frame
        .and_then(|f| f.max_staleness().checked_sub(age?))
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    let failures = frame.map_or(0, nexa_ha::StateFrame::consecutive_failures);
    let frame = frame.filter(|f| !f.access_denied());
    let mut observed_count = 0usize;
    let mut max_reported_at = 0u64;

    let catalog_policy = nexa_ha::ControlPolicy::new(controls.clone()).with_effects(
        HashMap::new(),
        nexa_ha::ControlPolicy::reviewed_groups(controls),
    );
    let mut entities: Vec<HomeEntity> = entries
        .into_iter()
        .map(|(id, mut room_id)| {
            let state = frame.and_then(|f| f.entity(&id, instant).ok());
            if state.is_some() {
                observed_count += 1;
            }
            let at = state
                .and_then(nexa_ha::EntityState::reported_at)
                .map_or(0, |time| unsigned(time.timestamp_millis()));
            max_reported_at = max_reported_at.max(at);

            let domain = id
                .split_once('.')
                .map_or("", |(domain, _)| domain)
                .to_owned();
            let friendly_name = state
                .and_then(|s| s.attributes().get("friendly_name"))
                .and_then(Value::as_str)
                .unwrap_or(&id)
                .to_owned();
            let mut capabilities = controls.entities.get(&id).cloned().unwrap_or_default();
            capabilities.retain(|op| {
                op != "rgb_color"
                    || frame.is_some_and(|f| catalog_policy.offers_rgb(&id, f, instant))
            });

            if room_id.is_empty() {
                let tokens = entity_tokens(&id, &friendly_name);
                if let Some(configured) = builders.iter_mut().find(|room| {
                    let alias_refs: Vec<&str> = room.aliases.iter().map(String::as_str).collect();
                    matches_aliases(&tokens, &alias_refs)
                }) {
                    room_id = configured.room_id.clone();
                    if !configured.entity_ids.contains(&id) {
                        configured.entity_ids.push(id.clone());
                    }
                    if configured.default_light.is_empty() && domain == "light" {
                        configured.default_light = id.clone();
                    } else if configured.default_climate.is_empty() && domain == "climate" {
                        configured.default_climate = id.clone();
                    }
                } else if let Some(&(extra_id, extra_name, extra_aliases)) = EXTRA_ROOMS
                    .iter()
                    .find(|&&(_, _, aliases)| matches_aliases(&tokens, aliases))
                {
                    room_id = extra_id.to_owned();
                    let idx = if let Some(&idx) = room_map.get(extra_id) {
                        idx
                    } else {
                        let idx = builders.len();
                        room_map.insert(extra_id.to_owned(), idx);
                        builders.push(RoomBuilder {
                            room_id: extra_id.to_owned(),
                            name: extra_name.to_owned(),
                            entity_ids: Vec::new(),
                            default_light: String::new(),
                            default_climate: String::new(),
                            aliases: extra_aliases.iter().map(|s| (*s).to_owned()).collect(),
                        });
                        idx
                    };
                    let target = &mut builders[idx];
                    if !target.entity_ids.contains(&id) {
                        target.entity_ids.push(id.clone());
                    }
                    if target.default_light.is_empty() && domain == "light" {
                        target.default_light = id.clone();
                    } else if target.default_climate.is_empty() && domain == "climate" {
                        target.default_climate = id.clone();
                    }
                }
            }

            let available = if domain == "scene" {
                state.is_some_and(|s| s.state() != "unavailable")
            } else {
                state.is_some_and(|s| !matches!(s.state(), "unavailable" | "unknown"))
            };
            let attrs = extract_entity_attrs(&domain, &capabilities, state);

            HomeEntity {
                entity_id: id,
                domain,
                room_id,
                friendly_name,
                state: state.map_or("unknown", nexa_ha::EntityState::state).into(),
                available,
                capabilities,
                observed_at_unix_ms: if frame_fresh && state.is_some() {
                    now_ms
                } else {
                    at
                },
                brightness_pct: attrs.brightness_pct,
                color_temp_kelvin: attrs.color_temp_kelvin,
                color_temp_min: attrs.color_temp_min,
                color_temp_max: attrs.color_temp_max,
                temperature: attrs.temperature,
                current_temperature: attrs.current_temperature,
                current_humidity: attrs.current_humidity,
                hvac_action: attrs.hvac_action,
                hvac_modes: attrs.hvac_modes,
                temperature_min: attrs.temperature_min,
                temperature_max: attrs.temperature_max,
                temperature_step: attrs.temperature_step,
                position: attrs.position,
                voice_example: None,
            }
        })
        .collect();

    let entity_index: HashMap<String, usize> = entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.entity_id.clone(), i))
        .collect();

    if let Some(frame) = frame.filter(|_| frame_fresh) {
        for (id, members) in &controls.groups {
            let Some(&index) = entity_index.get(id) else {
                continue;
            };
            let view = catalog_policy.light_group_view(id, frame, instant);
            room_lighting::project_group(&mut entities, &entity_index, index, members, view);
        }
    }

    let rooms = builders
        .into_iter()
        .map(|mut room| {
            // Use the same preferred group as voice for inferred rooms. Never
            // replace an explicit room default with a group or an individual bulb.
            let explicit = rooms_cfg.rooms.iter().find(|r| r.room_id == room.room_id);
            let canonical = grammar::canonical_room(&room.room_id).unwrap_or(&room.room_id);
            let group = format!("light.grupo_{canonical}");
            if explicit.is_none_or(|r| r.default_light.is_none())
                && room.entity_ids.contains(&group)
            {
                room.default_light = group;
            }
            let climate = format!("climate.aire_{canonical}");
            if explicit.is_none_or(|r| r.default_climate.is_none())
                && room.entity_ids.contains(&climate)
            {
                room.default_climate = climate;
            }
            let mut current_temperature = None;
            let mut current_humidity = None;
            let ordered_ids: Vec<&str> = (!room.default_climate.is_empty())
                .then_some(room.default_climate.as_str())
                .into_iter()
                .chain(room.entity_ids.iter().map(String::as_str))
                .collect();
            for id in ordered_ids {
                if let Some(entity) = entity_index.get(id).map(|&i| &entities[i]) {
                    if current_temperature.is_none() {
                        current_temperature = entity.current_temperature;
                    }
                    if current_humidity.is_none() {
                        current_humidity = entity.current_humidity;
                    }
                }
            }
            HomeRoom {
                room_id: room.room_id,
                name: room.name,
                entity_ids: room.entity_ids,
                default_light: room.default_light,
                default_climate: room.default_climate,
                current_temperature,
                current_humidity,
            }
        })
        .collect();

    let stale = entities.is_empty() || !frame_fresh || observed_count == 0;
    let catalog_observed_at = if !stale {
        now_ms
    } else {
        snapshot_age_ms.map_or(max_reported_at, |age| now_ms.saturating_sub(age))
    };
    // Sort entities cleanly inside the response for UI predictability.
    entities.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));

    HomeCatalogSnapshot {
        observed_at_unix_ms: catalog_observed_at,
        sync_issue: issue.into(),
        snapshot_age_ms,
        valid_for_ms: if stale { Some(0) } else { valid_for_ms },
        consecutive_failures: failures,
        stale,
        rooms,
        entities,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_config::{HaControlPolicyConfig, RoomDefinition, RoomsConfig, XvfTuning};
    use nexa_ha::StateFrame;
    use std::time::Duration;

    #[test]
    fn f53_display_matches_native_rounding_and_rejects_invalid_values()
    -> Result<(), serde_json::Error> {
        let project = |attrs: Value| -> Result<Option<u32>, serde_json::Error> {
            let state = serde_json::from_value(json!({
                "entity_id":"light.fixture", "state":"on", "attributes":attrs
            }))?;
            Ok(extract_entity_attrs("light", &[], Some(&state)).brightness_pct)
        };
        for native in 0..=u8::MAX {
            let expected = (100.0 * f64::from(native) / 255.0).round() as u32;
            assert_eq!(
                project(json!({"brightness":native,"brightness_pct":99}))?,
                Some(expected),
                "{native}"
            );
        }
        for raw in [
            json!(-1),
            json!(256),
            // Match the u8 deserializer used for action observations.
            json!(102.0),
            json!(102.4),
            json!("102"),
            json!(null),
            json!(true),
        ] {
            assert_eq!(
                project(json!({"brightness":raw, "brightness_pct":40}))?,
                None
            );
        }
        for alias in [
            json!(-1),
            json!(100.1),
            json!(150),
            json!("40"),
            json!(null),
            json!(true),
        ] {
            assert_eq!(project(json!({"brightness_pct":alias}))?, None);
        }
        assert_eq!(project(json!({}))?, None);
        assert_eq!(project(json!({"brightness_pct":0}))?, Some(0));
        assert_eq!(project(json!({"brightness_pct":100}))?, Some(100));
        assert_eq!(project(json!({"brightness_pct":39.6}))?, Some(40));
        assert_eq!(
            project(json!({"brightness":102,"brightness_pct":"bad"}))?,
            Some(40)
        );
        Ok(())
    }

    #[test]
    fn a_room_qualified_recovery_cannot_activate_a_global_scene_with_a_similar_slug() {
        assert!(scene_matches_room("scene.living_lectura", "living"));
        assert!(scene_matches_room("scene.sala_lectura", "living"));
        assert!(!scene_matches_room("scene.lectura_del_living", "living"));
        assert!(!scene_matches_room("scene.cocina_lectura", "living"));
    }

    #[test]
    fn scene_names_need_one_reviewed_target_and_respect_the_spoken_room() {
        let mut policy = HaControlPolicyConfig::default();
        for id in [
            "scene.cocina_lectura",
            "scene.living_lectura",
            "scene.cine",
            "scene.living_cine",
            "scene.escalera_noche",
            "scene.escalera_manana",
            "scene.manana",
        ] {
            policy
                .entities
                .insert(id.into(), vec!["activate_scene".into()]);
            policy.scenes.insert(id.into(), vec![]);
        }
        assert_eq!(
            scene_target(&policy, "lectura", "living").as_deref(),
            Some("scene.living_lectura")
        );
        assert_eq!(
            scene_target(&policy, "lectura en la cocina", "living").as_deref(),
            Some("scene.cocina_lectura")
        );
        assert_eq!(
            scene_target(&policy, "lectura de la sala", "cocina").as_deref(),
            Some("scene.living_lectura")
        );
        assert!(scene_target(&policy, "lectura del patio", "living").is_none());
        assert!(scene_target(&policy, "lectura", "hall").is_none());
        assert!(scene_target(&policy, "cine", "living").is_none());
        assert_eq!(
            scene_target(&policy, "living cine", "living").as_deref(),
            Some("scene.living_cine")
        );
        for (name, room, id) in [
            ("noche", "hall", "scene.escalera_noche"),
            ("noche del hall", "living", "scene.escalera_noche"),
            ("noche de la escalera", "living", "scene.escalera_noche"),
            ("general cine", "living", "scene.cine"),
            ("matutina de la escalera", "living", "scene.escalera_manana"),
            ("general matutina", "hall", "scene.manana"),
        ] {
            assert_eq!(scene_target(&policy, name, room).as_deref(), Some(id));
        }
        assert!(scene_target(&policy, "manana", "hall").is_none());
        assert!(scene_target(&policy, "matutina", "hall").is_none());
        assert!(scene_target(&policy, "noche en el living", "hall").is_none());
        policy.scenes.insert("scene.hall_noche".into(), vec![]);
        policy
            .entities
            .insert("scene.hall_noche".into(), vec!["activate_scene".into()]);
        assert!(scene_target(&policy, "noche", "hall").is_none());
        policy.entities.remove("scene.cocina_lectura");
        assert!(scene_target(&policy, "lectura", "cocina").is_none());
    }

    #[test]
    fn voice_describes_the_receipt_instead_of_predicting_success() {
        for (status, detail, expected) in [
            ("confirmed", "", "Listo."),
            ("accepted", "", "Mandé la orden."),
            (
                "not_sent",
                "AccessDenied",
                "Home Assistant me denegó el acceso.",
            ),
            ("rejected", "403", "Home Assistant me denegó el acceso."),
            (
                "not_sent",
                "Capability(WholeDegreesRequired)",
                "No envié la orden. Para este aire, pedime grados enteros.",
            ),
            (
                "not_sent",
                "Capability(Unsupported)",
                "No pude verificar que el dispositivo admita ese ajuste.",
            ),
            (
                "not_sent",
                "CircuitOpen",
                "Home Assistant no responde. No envié la orden.",
            ),
            (
                "not_sent",
                "StateUnverified",
                "No pude verificar el estado. No envié la orden.",
            ),
            ("uncertain", "", "No pude confirmar la orden."),
        ] {
            assert_eq!(
                action_reply(&Ok(HomeActionReceipt {
                    status: status.into(),
                    detail: detail.into(),
                    ..Default::default()
                })),
                expected
            );
        }
    }

    fn tuning() -> XvfTuning {
        XvfTuning {
            pp_agc_max_gain: 1.0,
            pp_attns_mode: 0,
            pp_attns_slope: 0.5,
            pp_min_nn: 0.51,
        }
    }

    fn room(
        room_id: &str,
        name: &str,
        default_light: Option<&str>,
        default_climate: Option<&str>,
    ) -> RoomDefinition {
        RoomDefinition {
            room_id: room_id.into(),
            name: name.into(),
            mic_usb_port: None,
            mic_serial: None,
            mic_channel: 0,
            ma1260_zone: 1,
            default_light: default_light.map(str::to_owned),
            default_climate: default_climate.map(str::to_owned),
            xvf_tuning: tuning(),
        }
    }

    #[test]
    fn panel_matches_voice_groups_in_inferred_rooms_and_preserves_explicit_defaults() {
        let config = RoomsConfig {
            rooms: vec![
                room("hall", "Hall", Some("light.grupo_escalera"), None),
                room("living", "Living", Some("light.living"), None),
            ],
        };
        let mut policy = HaControlPolicyConfig::default();
        for id in [
            "light.grupo_escalera",
            "light.escalera",
            "light.cuarto",
            "light.grupo_cuarto",
            "light.grupo_living",
            "light.living",
        ] {
            policy.entities.insert(id.into(), vec!["turn_on".into()]);
        }
        policy
            .entities
            .insert("scene.escalera_noche".into(), vec!["activate_scene".into()]);
        let snapshot = build_catalog_from_frame(&config, &policy, None, Instant::now(), 0);
        let get = |id| snapshot.rooms.iter().find(|r| r.room_id == id);
        assert!(get("escalera").is_none());
        assert!(
            get("hall").is_some_and(|r| r.entity_ids.iter().any(|id| id == "scene.escalera_noche"))
        );
        assert!(get("dormitorio").is_some_and(|r| r.default_light == "light.grupo_cuarto"));
        assert!(get("living").is_some_and(|r| r.default_light == "light.living"));
    }

    #[test]
    fn catalog_reports_fresh_snapshot_attributes_scenes_and_extra_rooms() {
        let rooms_cfg = RoomsConfig {
            rooms: vec![
                room(
                    "living",
                    "Living",
                    Some("light.living_techo"),
                    Some("climate.aire_living"),
                ),
                room("cocina", "Cocina", Some("light.cocina"), None),
            ],
        };
        let mut entities = HashMap::new();
        entities.insert(
            "light.living_techo".into(),
            vec![
                "turn_on".into(),
                "turn_off".into(),
                "brightness".into(),
                "color_temp_kelvin".into(),
            ],
        );
        entities.insert(
            "climate.aire_living".into(),
            vec![
                "turn_on".into(),
                "turn_off".into(),
                "set_temperature".into(),
                "set_hvac_mode".into(),
            ],
        );
        entities.insert(
            "light.cocina".into(),
            vec!["turn_on".into(), "turn_off".into()],
        );
        entities.insert(
            "light.dormitorio_velador".into(),
            vec!["turn_on".into(), "turn_off".into()],
        );
        entities.insert(
            "switch.bano_extractor".into(),
            vec!["turn_on".into(), "turn_off".into()],
        );
        entities.insert(
            "light.balcon".into(),
            vec!["turn_on".into(), "turn_off".into()],
        );
        entities.insert("scene.living_cine".into(), vec!["activate_scene".into()]);
        entities.insert("light.offline_optional".into(), vec!["turn_on".into()]);
        let controls = HaControlPolicyConfig {
            entities,
            ..Default::default()
        };

        let now = Instant::now();
        let wall_now = 1_800_000_000_000_u64;
        // Old last_updated timestamp from hours ago MUST NOT make fresh snapshot stale.
        let stale_reported = "2026-11-26T00:00:00Z";
        let frame = StateFrame::test_snapshot(
            Duration::from_secs(30),
            now,
            &[
                json!({
                    "entity_id": "light.living_techo",
                    "state": "on",
                    "last_reported": stale_reported,
                    "attributes": {
                        "friendly_name": "Luz Living",
                        "brightness": 128,
                        "color_temp_kelvin": 3000,
                        "min_color_temp_kelvin": 2000,
                        "max_color_temp_kelvin": 6500
                    }
                }),
                json!({
                    "entity_id": "climate.aire_living",
                    "state": "cool",
                    "last_reported": stale_reported,
                    "attributes": {
                        "friendly_name": "Aire Living",
                        "temperature": 23.0,
                        "current_temperature": 25.5,
                        "current_humidity": 48.0,
                        "hvac_action": "cooling",
                        "hvac_modes": ["off", "cool", "heat"],
                        "min_temp": 16.0,
                        "max_temp": 30.0,
                        "target_temp_step": 1.0
                    }
                }),
                json!({
                    "entity_id": "light.cocina",
                    "state": "off",
                    "attributes": { "friendly_name": "Cocina" }
                }),
                json!({
                    "entity_id": "light.dormitorio_velador",
                    "state": "on",
                    "attributes": { "friendly_name": "Velador Cuarto", "brightness_pct": 60 }
                }),
                json!({
                    "entity_id": "switch.bano_extractor",
                    "state": "off",
                    "attributes": { "friendly_name": "Extractor Baño" }
                }),
                json!({
                    "entity_id": "light.balcon",
                    "state": "off",
                    "attributes": { "friendly_name": "Balcón" }
                }),
                json!({
                    "entity_id": "scene.living_cine",
                    "state": "unknown",
                    "attributes": { "friendly_name": "Living Cine" }
                }),
            ],
        );

        let snap = build_catalog_from_frame(&rooms_cfg, &controls, Some(&frame), now, wall_now);
        assert!(!snap.stale);
        assert_eq!(snap.observed_at_unix_ms, wall_now);
        assert_eq!(snap.snapshot_age_ms, Some(0));
        assert_eq!(snap.valid_for_ms, Some(30_000));
        let aged = |seconds| {
            build_catalog_from_frame(
                &rooms_cfg,
                &controls,
                Some(&frame),
                now + Duration::from_secs(seconds),
                wall_now + seconds * 1000,
            )
        };
        assert_eq!(aged(29).valid_for_ms, Some(1000));
        assert!(aged(30).stale);
        assert_eq!(aged(30).sync_issue, "stale");
        assert_eq!(aged(30).observed_at_unix_ms, wall_now);

        let room_ids: Vec<_> = snap.rooms.iter().map(|r| r.room_id.as_str()).collect();
        assert!(room_ids.contains(&"living"));
        assert!(room_ids.contains(&"cocina"));
        assert!(room_ids.contains(&"dormitorio"));
        assert!(room_ids.contains(&"bano"));
        assert!(room_ids.contains(&"balcon"));

        let living = snap.rooms.iter().find(|r| r.room_id == "living").unwrap();
        assert_eq!(living.current_temperature, Some(25.5));
        assert_eq!(living.current_humidity, Some(48.0));
        assert!(living.entity_ids.contains(&"scene.living_cine".into()));

        let light = snap
            .entities
            .iter()
            .find(|e| e.entity_id == "light.living_techo")
            .unwrap();
        assert_eq!(light.brightness_pct, Some(50));
        assert_eq!(light.color_temp_kelvin, Some(3000));
        assert_eq!(light.color_temp_min, Some(2000));
        assert_eq!(light.color_temp_max, Some(6500));
        assert!(light.available);

        let scene = snap
            .entities
            .iter()
            .find(|e| e.entity_id == "scene.living_cine")
            .unwrap();
        assert!(scene.available);

        let missing = snap
            .entities
            .iter()
            .find(|e| e.entity_id == "light.offline_optional")
            .unwrap();
        assert!(!missing.available);
    }
}
