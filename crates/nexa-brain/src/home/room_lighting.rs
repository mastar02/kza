//! Optional, reviewed room lighting. Only the panel exposes a virtual root.
//! The LLM, schedules and raw HA entity lists never receive that capability.

use super::{Brain, action_reply, confirmed_effect, hints};
use nexa_ha::{EffectIntent, Operation, StateFrame};
use nexa_nlu::{
    grammar::{self, HomeCommand},
    normalize::words,
    router_engine::{Route, RoutedTurn},
};
use nexa_proto::v1::{HomeActionReceipt, HomeCatalogSnapshot, HomeEntity};
use tokio::time::Instant;
use tonic::Status;

fn location(room: &str) -> Option<&'static str> {
    hints::LOCATIONS
        .iter()
        .find(|(id, _)| *id == room)
        .map(|(_, location)| *location)
}

impl Brain {
    pub(crate) fn is_room_lighting(&self, command: &HomeCommand) -> bool {
        command.room_only
            && command.domain == grammar::Domain::Light
            && command
                .room
                .as_deref()
                .is_some_and(|id| self.config.ha_controls.room_lighting.contains_key(id))
    }

    /// Do not promote an elision, a follow-up, a plan proposed by a model or
    /// a compound command to a multi-device action.
    pub(crate) fn room_lighting_utterance(&self, turn: &RoutedTurn) -> Option<bool> {
        let cmd = match &turn.route {
            Route::Domotics(c) if self.is_room_lighting(c) => c,
            Route::Compound(c)
                if c.parts
                    .iter()
                    .filter_map(|p| p.command.as_ref())
                    .any(|cmd| self.is_room_lighting(cmd)) =>
            {
                return Some(false);
            }
            _ => return None,
        };
        let text = &turn.decision.normalized_text;
        let target = cmd.room.as_deref()?;
        let Some(place) = location(target) else {
            return Some(false);
        };
        let Some(body) = text
            .strip_prefix("next up, ")
            .or_else(|| text.strip_prefix("nexa, "))
            .or_else(|| text.strip_prefix("nexa "))
        else {
            return Some(false);
        };
        let op = match cmd.operation {
            grammar::Operation::On => &["prende", "encende", "enciende"][..],
            grammar::Operation::Off => &["apaga"][..],
            _ => return Some(false),
        };
        let bare = body.trim_start_matches('¡').trim_end_matches(['.', '!']);
        let folded = nexa_nlu::normalize::fold(bare);
        Some(
            op.iter()
                .any(|verb| folded == format!("{verb} {}", words(place))),
        )
    }

    pub(super) fn lighting_granted(&self, action: &EffectIntent) -> bool {
        matches!(action.operation, Operation::TurnOn | Operation::TurnOff)
            && action
                .entity_id
                .strip_prefix("nexa_room.")
                .is_some_and(|id| {
                    self.config
                        .ha_controls
                        .lighting_for(id)
                        .is_some_and(|pair| {
                            self.configured_room(id)
                                .and_then(|r| r.default_light.as_ref())
                                == Some(&pair.light_group)
                        })
                })
    }

    pub(super) fn room_lighting_reply(
        &self,
        action: &EffectIntent,
        result: &Result<HomeActionReceipt, Status>,
    ) -> String {
        let Ok(receipt) = result else {
            return action_reply(result);
        };
        let Some(room) = action.entity_id.strip_prefix("nexa_room.") else {
            return action_reply(result);
        };
        let Some(pair) = self.config.ha_controls.lighting_for(room) else {
            return "No pude verificar el grupo de luces.".into();
        };
        let members = &self.config.ha_controls.groups[&pair.light_group];
        let received = |id: &str| {
            receipt.effects.iter().any(|e| {
                e.entity_id == id
                    && e.operation == action.operation.name()
                    && e.status == "confirmed"
            })
        };
        let lights = members.iter().all(|id| received(id));
        let effect = received(&pair.cosmos_switch);
        let place = location(room).unwrap_or("la habitación");
        if receipt.status == "confirmed" {
            if !confirmed_effect(action, receipt)
                || !lights
                || !effect
                || receipt.effects.len() != members.len() + 1
            {
                return "No pude confirmar toda la iluminación.".into();
            }
            return if action.operation == Operation::TurnOn {
                format!("Luces encendidas y Cosmos activado en {place}.")
            } else {
                format!("Cosmos detenido y luces apagadas en {place}.")
            };
        }
        if matches!(receipt.status.as_str(), "partial" | "accepted") {
            return match (lights, effect) {
                (true, false) => "Confirmé el cambio de las luces. No pude confirmar Cosmos.",
                (false, true) => "Confirmé el cambio de Cosmos. No pude confirmar todas las luces.",
                _ => "No pude confirmar todo el pedido. Revisá el panel antes de repetirlo.",
            }
            .into();
        }
        action_reply(result)
    }

    /// Add an aggregate only to the authenticated panel. Use the same frame
    /// as the ordinary devices and refuse stale, missing or changed members.
    pub(super) fn add_room_lighting(
        &self,
        catalog: &mut HomeCatalogSnapshot,
        frame: Option<&StateFrame>,
        instant: Instant,
    ) {
        let controls = &self.config.ha_controls;
        for room in &mut catalog.rooms {
            let Some(pair) = controls.lighting_for(&room.room_id) else {
                continue;
            };
            if pair.light_group != room.default_light {
                continue;
            }
            let members = &controls.groups[&pair.light_group];
            let current = |id: &str| frame?.entity(id, instant).ok();
            let same_members = current(&pair.light_group).is_some_and(|s| {
                matches!(s.state(), "on" | "off")
                    && s.attributes()
                        .get("entity_id")
                        .and_then(|v| v.as_array())
                        .is_some_and(|list| {
                            list.len() == members.len()
                                && members
                                    .iter()
                                    .all(|m| list.iter().any(|v| v.as_str() == Some(m)))
                        })
            });
            let mut on = 0;
            let mut off = 0;
            for id in members.iter().chain([&pair.cosmos_switch]) {
                match current(id).map(|s| s.state()) {
                    Some("on") => on += 1,
                    Some("off") => off += 1,
                    _ => (),
                }
            }
            let available = !catalog.stale && same_members && on + off == members.len() + 1;
            let state = if !available {
                "unknown"
            } else if off == 0 {
                "on"
            } else if on == 0 {
                "off"
            } else {
                "mixed"
            };
            let id = format!("nexa_room.{}", room.room_id);
            room.entity_ids.insert(0, id.clone());
            catalog.entities.push(HomeEntity {
                entity_id: id,
                domain: "nexa_room".into(),
                room_id: room.room_id.clone(),
                friendly_name: format!("{} · Luces y Cosmos", room.name),
                state: state.into(),
                available,
                capabilities: vec!["turn_on".into(), "turn_off".into()],
                observed_at_unix_ms: catalog.observed_at_unix_ms,
                ..Default::default()
            });
        }
    }
}
