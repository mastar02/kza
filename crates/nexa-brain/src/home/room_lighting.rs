//! Optional, reviewed room lighting. Only the panel exposes a virtual root.
//! The LLM, schedules and raw HA entity lists never receive that capability.

use super::{Brain, HomeOrigin, action_reply, confirmed_effect, hints};
use nexa_ha::{EffectIntent, LightGroupView, Operation, StateFrame};
use nexa_nlu::{
    grammar::{self, HomeCommand},
    normalize::{without_terminal_courtesy, words},
    router_engine::{Route, RoutedTurn},
};
use nexa_proto::v1::{
    AudioUtterance, HomeActionReceipt, HomeCatalogSnapshot, HomeEntity, PathType, UtteranceKind,
};
use tokio::time::Instant;
use tonic::Status;

mod medial;

/// Only the display state changes. Keep the parent's metadata, limits and
/// grants. Never report its old dimmer/temperature after a member update.
pub(super) fn project_group(
    entities: &mut [HomeEntity],
    index: &std::collections::HashMap<String, usize>,
    parent: usize,
    members: &[String],
    view: LightGroupView,
) {
    let state = match view {
        LightGroupView::Reported => return,
        LightGroupView::Unknown => "unknown",
        LightGroupView::On => "on",
        LightGroupView::Off => "off",
    };
    let common = |read: fn(&HomeEntity) -> Option<u32>| {
        if view != LightGroupView::On {
            return None;
        }
        let mut values = members.iter().map(|id| read(&entities[*index.get(id)?]));
        let first = values.next()??;
        values.all(|v| v == Some(first)).then_some(first)
    };
    let brightness = common(|e| e.brightness_pct);
    let color_temp = common(|e| e.color_temp_kelvin);
    let group = &mut entities[parent];
    group.state = state.into();
    group.available = view != LightGroupView::Unknown;
    group.brightness_pct = brightness;
    group.color_temp_kelvin = color_temp;
}

fn location(room: &str) -> Option<&'static str> {
    hints::LOCATIONS
        .iter()
        .find(|(id, _)| *id == room)
        .map(|(_, location)| *location)
}

const FINISHED_ROOM: &str = "finished_room_off";

fn room_switch(verb: &str) -> Option<grammar::Operation> {
    match verb {
        "prende" | "prendé" | "prendeme" | "préndeme" | "encende" | "encendé" | "encendeme"
        | "encéndeme" | "enciende" => Some(grammar::Operation::On),
        "apaga" | "apagá" | "apagame" | "apágame" => Some(grammar::Operation::Off),
        _ => None,
    }
}

/// Recognize the complete statement, including both separators and the
/// first-person past tense. "Termine" without the accent is ambiguous.
fn finished_request<'a>(text: &'a str, place: &str) -> Option<&'a str> {
    let body = text.strip_prefix("nexa, ")?;
    let (core, tail) = body.split_once(", ")?;
    let (verb, target) = core.split_once(' ')?;
    let (polite, reason) = tail.split_once(", ")?;
    let (link, completion) = reason.strip_suffix('.').unwrap_or(reason).split_once(' ')?;
    (matches!(verb, "apagá" | "apagame")
        && target == place
        && matches!(polite, "porfa" | "por favor")
        && matches!(link, "que" | "porque")
        && matches!(completion, "ya terminé" | "ya terminé de trabajar"))
    .then_some(core)
}

fn names_location(phrase: &str, place: &str) -> bool {
    phrase.strip_prefix("en ") == Some(place) || phrase == hints::of_room(place)
}

impl Brain {
    /// Require the full local name and article, never a room alias. The
    /// caller still passes the original destination to the device grammar.
    pub(crate) fn names_source_room(phrase: &str, room: &str) -> bool {
        location(room).is_some_and(|place| names_location(phrase, place))
    }

    /// Syntax for a withdrawal only. Matching a known location neither
    /// resolves a physical device nor grants access from the speaking room.
    pub(crate) fn names_light_location(phrase: &str) -> bool {
        hints::LOCATIONS
            .iter()
            .any(|&(_, place)| names_location(phrase, place))
    }

    /// A room can be the whole correction ("¿el living?") or qualify
    /// a repeated object ("¿la del living?"). Only veto a generated
    /// answer here. Do not resolve a room or grant an action.
    pub(crate) fn questions_light_destination(phrase: &str) -> bool {
        hints::LOCATIONS.iter().any(|&(_, place)| {
            phrase == place
                || names_location(phrase, place)
                || ["el ", "los ", "la ", "las ", "la luz ", "las luces "]
                    .into_iter()
                    .any(|noun| {
                        phrase
                            .strip_prefix(noun)
                            .is_some_and(|tail| names_location(tail, place))
                    })
        })
    }

    /// Permit a single closing courtesy or immediate-time qualifier on a
    /// primary, room-local imperative. Never remove them in a proposal from
    /// the model, a follow-up, a second room or a partially heard command.
    fn plan_closing<'a>(
        &self,
        u: &AudioUtterance,
        text: &'a str,
    ) -> Option<(&'a str, grammar::Operation)> {
        if u.kind() != UtteranceKind::Command
            || !self.config.core.audio.parakeet_model.is_empty()
            || !u.parakeet_shadow_text.is_empty()
            || u.parakeet_latency_ms != 0
            || !(0.60..=1.0).contains(&u.wake_score)
            || !u.uncontested_wake
            || u.ambiguous_source
            || u.continues_segment
            || u.leading_speech_cut
            || !u.follow_up_of.is_empty()
        {
            return None;
        }
        let body = text
            .strip_prefix("nexa, ")
            .or_else(|| text.strip_prefix("nexa "))?;
        let end = body.strip_suffix(['.', '!']).unwrap_or(body);
        let core = end
            .strip_suffix(", gracias")
            .or_else(|| end.strip_suffix(" ahora"))?;
        let (verb, target) = core.split_once(' ')?;
        (target == location(&u.room_id)?).then_some((core, room_switch(verb)?))
    }

    /// Only reconsider an unclaimed, independently admitted direct request.
    /// Keep the full transcript for the final room check and all downstream vetoes.
    pub(crate) fn route_room_closing(&self, u: &AudioUtterance, turn: &mut RoutedTurn) {
        let room = u.room_id.as_str();
        if matches!(turn.route, Route::SlowLlm)
            && u.kind() == UtteranceKind::Command
            && u.uncontested_wake
            && (0.50..=1.0).contains(&u.wake_score)
            && !u.continues_segment
            && !u.leading_speech_cut
            && u.follow_up_of.is_empty()
            && u.parakeet_shadow_text.is_empty()
            && let Some(place) = location(room)
            && let Some((core, operation, reason)) =
                finished_request(&turn.decision.normalized_text, place)
                    .map(|core| (core, grammar::Operation::Off, FINISHED_ROOM))
                    .or_else(|| {
                        self.plan_closing(u, &turn.decision.normalized_text)
                            .map(|(core, operation)| (core, operation, "direct_room_closing"))
                    })
            && let grammar::GrammarMatch::Command(cmd) =
                grammar::CommandGrammar::default().parse(core, Some(room))
            && self.is_room_lighting(&cmd)
            && cmd.operation == operation
            && cmd.room.as_deref() == Some(room)
        {
            turn.earcon_eligible = false;
            turn.route = Route::Domotics(cmd);
            turn.decision.path = PathType::FastDomotics;
            turn.decision.reason = Some(reason.into());
        }
    }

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
        // STT may omit the space after one separator. Keep punctuation
        // inside the command intact and the split-name spelling exact.
        let ordinary_body = text
            .strip_prefix("nexa")
            .and_then(|tail| tail.strip_prefix([' ', ',', '.']));
        let Some(body) = ordinary_body
            .or_else(|| text.strip_prefix("¡nexa!"))
            .or_else(|| text.strip_prefix("nexa!"))
            .map(|body| body.strip_prefix(' ').unwrap_or(body))
            .or_else(|| text.strip_prefix("next up, "))
        else {
            return Some(false);
        };
        // Courtesy is only for a direct ordinary "Nexa" address. Keep the
        // split and exclaimed wake exceptions on their original grammar.
        let ordinary = ordinary_body.is_some();
        let body = if turn.decision.reason.as_deref() == Some(FINISHED_ROOM) {
            let Some(core) = finished_request(text, place) else {
                return Some(false);
            };
            core
        } else if ordinary {
            without_terminal_courtesy(body)
        } else {
            body
        };
        let op = match cmd.operation {
            grammar::Operation::On if ordinary => {
                &["prende", "prendeme", "encende", "encendeme", "enciende"][..]
            }
            grammar::Operation::On => &["prende", "encende", "enciende"][..],
            grammar::Operation::Off if ordinary => &["apaga", "apagame"][..],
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

    /// A single courtesy may flank a complete imperative. Never infer the
    /// verb, article or room from the route or from the other recognizer.
    pub(crate) fn courteous_room_form(&self, u: &AudioUtterance, turn: &RoutedTurn) -> bool {
        let room = u.room_id.as_str();
        let Route::Domotics(command) = &turn.route else {
            return false;
        };
        if !u.uncontested_wake
            || u.ambiguous_source
            || u.leading_speech_cut
            || u.continues_segment
            || !u.follow_up_of.is_empty()
            || !(0.60..=1.0).contains(&u.wake_score)
            || !turn.acceptance.accept
            || turn.acceptance.refusal_only
            || turn.acceptance.ring_stop
            || turn.requires_veto
            || turn.decision.path != PathType::FastDomotics
            || !self.is_room_lighting(command)
            || command.room.as_deref() != Some(room)
            || command.slots != grammar::Slots::default()
        {
            return false;
        }
        let text = &turn.decision.normalized_text;
        let Some(body) = text
            .strip_prefix("nexa, ")
            .or_else(|| text.strip_prefix("nexa "))
        else {
            return false;
        };
        let end = body.strip_suffix(['.', '!']).unwrap_or(body);
        let leading = ["por favor, ", "por favor ", "porfa, ", "porfa "]
            .into_iter()
            .find_map(|prefix| end.strip_prefix(prefix));
        let core = leading
            .or_else(|| self.plan_closing(u, text).map(|(core, _)| core))
            .unwrap_or_else(|| without_terminal_courtesy(body));
        if core == body {
            return false;
        }
        let Some((verb, target)) = core.split_once(' ') else {
            return false;
        };
        // A leading courtesy and an attached pronoun are admitted for a
        // named lamp only. Do not extend that shortcut to the room plan.
        location(room) == Some(target)
            && !(leading.is_some() && verb.ends_with("me"))
            && room_switch(verb) == Some(command.operation)
            && self.resolve_voice_action(command, room).is_some()
    }

    pub(super) fn lighting_granted(&self, action: &EffectIntent, origin: HomeOrigin) -> bool {
        matches!(origin, HomeOrigin::Panel | HomeOrigin::DirectVoice)
            && matches!(action.operation, Operation::TurnOn | Operation::TurnOff)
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
                                && (matches!(origin, HomeOrigin::Panel)
                                    || !self.shared_room_default(
                                        grammar::Domain::Light,
                                        id,
                                        &pair.light_group,
                                    ))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_verb_alone_licenses_neither_a_prefix_nor_a_shared_stem() {
        for text in [
            "aprende",
            "apagar",
            "apaga,",
            "¡encendé",
            "apagáme",
            "sí",
            "apagad",
            "encendería",
        ] {
            assert_eq!(room_switch(text), None, "{text}");
        }
        assert_eq!(room_switch("encendeme"), Some(grammar::Operation::On));
        assert_eq!(room_switch("apagame"), Some(grammar::Operation::Off));
    }

    #[test]
    fn display_keeps_only_common_values_and_never_changes_the_group_grants() {
        let mut rows = vec![
            HomeEntity {
                brightness_pct: Some(95),
                color_temp_kelvin: Some(6500),
                capabilities: vec!["turn_on".into()],
                ..Default::default()
            },
            HomeEntity {
                brightness_pct: Some(40),
                color_temp_kelvin: Some(3000),
                ..Default::default()
            },
            HomeEntity {
                brightness_pct: Some(40),
                color_temp_kelvin: Some(4000),
                ..Default::default()
            },
        ];
        let members = ["light.a".into(), "light.b".into()];
        let index = std::collections::HashMap::from([("light.a".into(), 1), ("light.b".into(), 2)]);
        project_group(&mut rows, &index, 0, &members, LightGroupView::On);
        assert_eq!(rows[0].brightness_pct, Some(40));
        assert_eq!(rows[0].color_temp_kelvin, None);
        assert_eq!(rows[0].capabilities, vec!["turn_on"]);
        assert!(rows[0].available);
        rows[2].brightness_pct = None;
        project_group(&mut rows, &index, 0, &members, LightGroupView::On);
        assert_eq!(rows[0].brightness_pct, None);
        project_group(&mut rows, &index, 0, &members, LightGroupView::Unknown);
        assert_eq!(rows[0].state, "unknown");
        assert!(!rows[0].available);
    }

    use crate::{
        Dependencies,
        clients::{UdsAudio, UdsMl, channel},
        home::{HomeOrigin, VoiceOrigin, scheduled_action},
    };
    use nexa_config::{
        HaControlPolicyConfig, LoadedBundle, NexaConfig, RoomLightingConfig, RoomsConfig,
    };
    use nexa_proto::v1::{
        HomeEffectReceipt, audio_service_client::AudioServiceClient,
        ml_service_client::MlServiceClient,
    };
    use std::sync::Arc;
    use tonic::Code;

    #[tokio::test]
    async fn only_control_panel_and_direct_speech_pass_the_final_room_gate()
    -> Result<(), crate::BrainError> {
        let dir = tempfile::tempdir_in("/tmp")?;
        let mut core =
            NexaConfig::from_toml_str(include_str!("../../../../config/nexa/nexa.toml"))?;
        core.paths.data_dir = dir.path().join("data");
        core.paths.runtime_dir = dir.path().join("run");
        core.paths.secrets_dir = dir.path().join("secrets");
        let rooms = RoomsConfig::load_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../config/nexa/rooms.example.toml"
        ))?;
        let mut ha_controls = HaControlPolicyConfig::default();
        let group = "light.grupo_living";
        let effect = "switch.living_cosmos";
        let leaf = "light.bulb";
        for id in [leaf, effect, group] {
            ha_controls
                .entities
                .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
        }
        for id in [group, leaf] {
            ha_controls
                .entities
                .entry(id.into())
                .or_default()
                .push("rgb_color".into());
        }
        ha_controls.groups.insert(group.into(), vec![leaf.into()]);
        ha_controls.room_lighting.insert(
            "living".into(),
            RoomLightingConfig {
                light_group: group.into(),
                cosmos_switch: effect.into(),
            },
        );
        ha_controls.validate()?;
        ha_controls.validate_room_lighting(&rooms)?;
        let channel = channel(&dir.path().join("unused.sock"));
        let brain = Brain::open(
            LoadedBundle {
                core,
                rooms,
                ha_controls,
            },
            Dependencies {
                audio: Arc::new(UdsAudio(AudioServiceClient::new(channel.clone()))),
                ml: Arc::new(UdsMl(MlServiceClient::new(channel))),
                memory: None,
                home: None,
                clock: Arc::new(nexa_household::SystemClock::default()),
            },
        )
        .await?;
        let mut turn = brain.router.route(
            "Nexa. Prendé el living.",
            nexa_nlu::router_engine::RouteContext {
                source_room: Some("living"),
                acoustic_wake: true,
                wake_score: 0.91,
                rms: 0.04,
                ..Default::default()
            },
        );
        assert_eq!(brain.room_lighting_utterance(&turn), Some(true));
        // Even if an upstream parser supplies a valid typed command,
        // a second sentence, a question or a near name cannot authorize it.
        for text in [
            "next up. prende el living.",
            "nexa... prende el living.",
            "nexa. ¿prende el living?",
            "nexa. no. prende el living.",
            "nexa. apaga el living.",
            "nexa. prende el living. despues apaga el aire.",
            "nexa. prende el escritorio.",
            "nexa. aprende el living.",
            "nexa, aprendé el living, por favor.",
            "nexa, ¿prendeme el living, por favor?",
            "nexa, no prendeme el living, por favor.",
            "nexa, prendeme el living. por favor.",
            "nexa, prendeme el living, por favor, y la cocina.",
            "next up, prendeme el living.",
            "next up, prende el living, por favor.",
            "¡nexa! prendeme el living, por favor.",
        ] {
            turn.decision.normalized_text = text.into();
            assert_eq!(brain.room_lighting_utterance(&turn), Some(false), "{text}");
        }
        // A stale classification cannot hide a different operation or
        // destination, or turn a longer utterance into a room command.
        turn.decision.reason = Some(FINISHED_ROOM.into());
        turn.decision.normalized_text =
            "nexa, apagá el living, por favor, porque ya terminé".into();
        assert_eq!(brain.room_lighting_utterance(&turn), Some(false));
        if let Route::Domotics(command) = &mut turn.route {
            command.operation = grammar::Operation::Off;
        }
        assert_eq!(brain.room_lighting_utterance(&turn), Some(true));
        turn.decision.reason = None;
        assert_eq!(brain.room_lighting_utterance(&turn), Some(false));
        turn.decision.reason = Some(FINISHED_ROOM.into());
        for text in [
            "nexa, apagá el escritorio, por favor, porque ya terminé",
            "nexa, apagá el living, por favor, porque ya terminé, no, pará",
            "nexa, apagá el living, por favor, porque ya terminé mañana",
        ] {
            turn.decision.normalized_text = text.into();
            assert_eq!(brain.room_lighting_utterance(&turn), Some(false), "{text}");
        }
        let action = EffectIntent {
            entity_id: "nexa_room.living".into(),
            operation: Operation::TurnOn,
        };
        let job = nexa_household::HomeAction {
            entity_id: action.entity_id.clone(),
            service: "turn_on".into(),
            data: Default::default(),
        };
        assert!(scheduled_action(&job).is_err());
        assert!(brain.allow_home(&action).is_err());
        // No HA dependency. Only authorized callers may reach that check.
        for (origin, code) in [
            (HomeOrigin::DirectColor, Code::PermissionDenied),
            (HomeOrigin::Scheduled, Code::PermissionDenied),
            (HomeOrigin::LanguageModel, Code::PermissionDenied),
            (HomeOrigin::Panel, Code::Unavailable),
            (HomeOrigin::DirectVoice, Code::Unavailable),
        ] {
            assert_eq!(
                brain
                    .execute_home("panel-claim".into(), action.clone(), origin)
                    .await
                    .err()
                    .map(|e| e.code()),
                Some(code)
            );
        }
        assert_eq!(
            brain
                .execute_voice_home("direct", &action, VoiceOrigin::Model(1.0))
                .await
                .err()
                .map(|e| e.code()),
            Some(Code::PermissionDenied)
        );
        // A real color grant is still restricted to verified voice or panel.
        let color = EffectIntent {
            entity_id: leaf.into(),
            operation: Operation::RgbColor {
                rgb_color: [255, 255, 0],
                brightness: None,
            },
        };
        for service in ["rgb_color", "light.rgb_color"] {
            let job = nexa_household::HomeAction {
                entity_id: leaf.into(),
                service: service.into(),
                data: Default::default(),
            };
            assert_eq!(
                scheduled_action(&job).err().map(|e| e.code()),
                Some(Code::PermissionDenied)
            );
        }
        for (origin, code) in [
            (HomeOrigin::DirectVoice, Code::PermissionDenied),
            (HomeOrigin::Scheduled, Code::PermissionDenied),
            (HomeOrigin::LanguageModel, Code::PermissionDenied),
            (HomeOrigin::Panel, Code::Unavailable),
            (HomeOrigin::DirectColor, Code::Unavailable),
        ] {
            assert_eq!(
                brain
                    .execute_home("color".into(), color.clone(), origin)
                    .await
                    .err()
                    .map(|e| e.code()),
                Some(code)
            );
        }
        let mut result = HomeActionReceipt {
            entity_id: action.entity_id.clone(),
            operation: "turn_on".into(),
            status: "confirmed".into(),
            effects: vec![HomeEffectReceipt {
                entity_id: leaf.into(),
                operation: "turn_on".into(),
                status: "confirmed".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(
            brain.voice_action_reply(&action, &Ok(result.clone())),
            "No pude confirmar toda la iluminación."
        );
        result.status = "partial".into();
        assert_eq!(
            brain.voice_action_reply(&action, &Ok(result)),
            "Confirmé el cambio de las luces. No pude confirmar Cosmos."
        );
        Ok(())
    }
}
