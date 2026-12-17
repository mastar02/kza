//! Describe the confirmed effect, never the source microphone or a model's guess.
use super::{action_reply, hints};
use crate::Brain;
use nexa_ha::{Brightness as Level, EffectIntent, HvacMode, Operation};
use nexa_nlu::{grammar::Domain, normalize::words};
use nexa_proto::v1::HomeActionReceipt;
use tonic::Status;

impl Brain {
    pub(crate) fn voice_action_reply(
        &self,
        action: &EffectIntent,
        result: &Result<HomeActionReceipt, Status>,
    ) -> String {
        if action.entity_id.starts_with("nexa_room.") {
            return self.room_lighting_reply(action, result);
        }
        if let Ok(receipt) = result
            && receipt.status == "confirmed"
        {
            if !confirmed(action, receipt) {
                return "No pude confirmar la orden.".into();
            }
            if action.operation == Operation::ActivateScene {
                return "Escena confirmada.".into();
            }
            let domain = match action.entity_id.split_once('.') {
                Some(("light", _)) => Domain::Light,
                Some(("climate", _)) => Domain::Climate,
                _ => return action_reply(result),
            };
            // Reuse the same default-device lookup as state questions. Never
            // speak a display name, a raw slug or an ambiguous room.
            if let Some((room, location)) = self.unique_destination(domain, &action.entity_id) {
                let configured = self.configured_room(room);
                let spoken = spoken_location(room, configured.map(|r| r.name.as_str()), location);
                if let Some(reply) = describe(domain, spoken, &action.operation) {
                    return reply;
                }
            }
        }
        action_reply(result)
    }

    pub(crate) fn local_light_switch(&self, action: &EffectIntent, room: &str) -> bool {
        matches!(action.operation, Operation::TurnOn | Operation::TurnOff)
            && self.unique_light(action, room)
    }

    pub(crate) fn local_light_adjustment(&self, action: &EffectIntent, room: &str) -> bool {
        matches!(
            action.operation,
            Operation::Brightness { .. } | Operation::ColorTempKelvin { .. }
        ) && self.unique_light(action, room)
    }

    pub(crate) fn unique_light(&self, action: &EffectIntent, room: &str) -> bool {
        action.entity_id.starts_with("light.")
            && self
                .unique_destination(Domain::Light, &action.entity_id)
                .is_some_and(|(destination, _)| destination == room)
    }

    fn unique_destination(
        &self,
        domain: Domain,
        entity: &str,
    ) -> Option<(&'static str, &'static str)> {
        let mut matches = hints::LOCATIONS
            .iter()
            .copied()
            .filter(|&(room, _)| self.room_device(domain, room).as_deref() == Some(entity));
        let first = matches.next()?;
        (matches.next().is_none() && !self.shared_room_default(domain, first.0, entity))
            .then_some(first)
    }
}

// "hall" is also the internal key for the stairway. Only a reviewed
// literal can change the label, never arbitrary text from the configuration.
fn spoken_location<'a>(room: &str, name: Option<&str>, fallback: &'a str) -> &'a str {
    if room == "hall" && name.is_some_and(|name| words(name) == "escalera") {
        "la escalera"
    } else {
        fallback
    }
}

pub(crate) fn confirmed(action: &EffectIntent, receipt: &HomeActionReceipt) -> bool {
    receipt.status == "confirmed"
        && receipt.entity_id == action.entity_id
        && receipt.operation == action.operation.name()
        && !receipt.effects.is_empty()
        && receipt
            .effects
            .iter()
            .all(|effect| effect.status == "confirmed")
}

fn describe(domain: Domain, location: &str, operation: &Operation) -> Option<String> {
    use Operation::*;
    let text = match (domain, operation) {
        (Domain::Light, TurnOn) => format!("Luz encendida en {location}."),
        (
            Domain::Light,
            TurnOff
            | Brightness {
                brightness: Level::Percent(0),
            },
        ) => {
            format!("Luz apagada en {location}.")
        }
        (
            Domain::Light,
            Brightness {
                brightness: Level::Percent(level),
            },
        ) => {
            format!("En {location}, la luz está al {level} por ciento.")
        }
        (
            Domain::Light,
            RgbColor {
                rgb_color,
                brightness,
            },
        ) => {
            let color = nexa_nlu::grammar::spoken_light_color(*rgb_color)?;
            let level = match brightness {
                Some(Level::Percent(value)) => format!(" y al {value} por ciento"),
                None => String::new(),
                _ => return None,
            };
            format!("En {location}, la luz está {color}{level}.")
        }
        (
            Domain::Light,
            ColorTempKelvin {
                color_temp_kelvin,
                brightness,
            },
        ) => {
            let level = match brightness {
                Some(Level::Percent(value)) => format!(" y al {value} por ciento"),
                None => String::new(),
                _ => return None,
            };
            format!("En {location}, la luz está a {color_temp_kelvin} kelvin{level}.")
        }
        (
            Domain::Climate,
            TurnOff
            | SetHvacMode {
                hvac_mode: HvacMode::Off,
            },
        ) => {
            format!("El aire {} está apagado.", hints::of_room(location))
        }
        (Domain::Climate, SetHvacMode { hvac_mode }) => {
            let mode = match hvac_mode {
                HvacMode::Cool => "frío",
                HvacMode::Heat => "calor",
                HvacMode::Dry => "deshumidificación",
                HvacMode::FanOnly => "ventilación",
                HvacMode::Auto | HvacMode::HeatCool => "automático",
                HvacMode::Off => return None,
            };
            format!("El aire {} está en modo {mode}.", hints::of_room(location))
        }
        (Domain::Climate, SetTemperature { temperature }) => {
            // Target, never the measured ambient temperature or compressor state.
            let degrees = temperature.to_string().replace('.', " coma ");
            format!(
                "El aire {} quedó configurado a {degrees} grados.",
                hints::of_room(location)
            )
        }
        _ => return None,
    };
    Some(text)
}

#[cfg(test)]
mod shared_defaults;

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_proto::v1::HomeEffectReceipt;

    #[tokio::test]
    async fn spoken_receipts_use_one_matching_destination_and_all_effects()
    -> Result<(), crate::BrainError> {
        use crate::{
            Dependencies,
            clients::{UdsAudio, UdsMl, channel},
        };
        use nexa_config::{LoadedBundle, NexaConfig, RoomsConfig};
        use nexa_household::SystemClock;
        use nexa_proto::v1::{
            audio_service_client::AudioServiceClient, ml_service_client::MlServiceClient,
        };
        use std::sync::Arc;

        let dir = tempfile::tempdir_in("/tmp")?;
        let mut core =
            NexaConfig::from_toml_str(include_str!("../../../../config/nexa/nexa.toml"))?;
        core.paths.data_dir = dir.path().join("data");
        core.paths.runtime_dir = dir.path().join("run");
        core.paths.secrets_dir = dir.path().join("secrets");
        let mut rooms = RoomsConfig::load_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../config/nexa/rooms.example.toml"
        ))?;
        for room in &mut rooms.rooms {
            match room.room_id.as_str() {
                "cocina" | "living" => {
                    // A display alias must never hide an exact room ID.
                    if room.room_id == "living" {
                        room.name = "Escritorio".into();
                    }
                    room.default_light = Some("light.shared".into());
                }
                "hall" => {
                    room.name = "Escalera".into();
                    room.default_light = Some("light.stairs".into());
                }
                "escritorio" => room.default_climate = Some("climate.office".into()),
                _ => {}
            }
        }
        let channel = channel(&dir.path().join("unused.sock"));
        let brain = Brain::open(
            LoadedBundle {
                core,
                rooms,
                ha_controls: Default::default(),
            },
            Dependencies {
                audio: Arc::new(UdsAudio(AudioServiceClient::new(channel.clone()))),
                ml: Arc::new(UdsMl(MlServiceClient::new(channel))),
                memory: None,
                home: None,
                clock: Arc::new(SystemClock::default()),
            },
        )
        .await?;
        for (entity, operation, expected) in [
            ("light.shared", Operation::TurnOn, "Listo."),
            (
                "light.stairs",
                Operation::TurnOff,
                "Luz apagada en la escalera.",
            ),
            (
                "climate.office",
                Operation::TurnOff,
                "El aire del escritorio está apagado.",
            ),
            ("scene.cine", Operation::ActivateScene, "Escena confirmada."),
        ] {
            let action = EffectIntent {
                entity_id: entity.into(),
                operation,
            };
            let mut receipt = HomeActionReceipt {
                entity_id: action.entity_id.clone(),
                operation: action.operation.name().into(),
                status: "confirmed".into(),
                effects: vec![HomeEffectReceipt {
                    status: "confirmed".into(),
                    ..Default::default()
                }],
                ..Default::default()
            };
            assert_eq!(
                brain.voice_action_reply(&action, &Ok(receipt.clone())),
                expected
            );
            let reply = |r: &HomeActionReceipt| brain.voice_action_reply(&action, &Ok(r.clone()));
            let unknown = "No pude confirmar la orden.";
            receipt.effects.push(receipt.effects[0].clone());
            assert_eq!(reply(&receipt), expected);
            receipt.effects[1].status = "accepted".into();
            assert_eq!(reply(&receipt), unknown);
            receipt.effects.pop();
            receipt.operation = "different".into();
            assert_eq!(reply(&receipt), unknown);
            receipt.operation = action.operation.name().into();
            receipt.entity_id = "light.other".into();
            assert_eq!(reply(&receipt), unknown);
            receipt.entity_id = action.entity_id.clone();
            receipt.effects.clear();
            assert_eq!(reply(&receipt), unknown);
            assert_eq!(
                brain.local_light_switch(&action, "hall"),
                entity == "light.stairs"
            );
            assert!(!brain.local_light_switch(&action, "living"));
        }
        for operation in [
            Operation::Brightness {
                brightness: Level::Percent(50),
            },
            Operation::ColorTempKelvin {
                color_temp_kelvin: 3200,
                brightness: None,
            },
        ] {
            let action = EffectIntent {
                entity_id: "light.stairs".into(),
                operation,
            };
            assert!(brain.local_light_adjustment(&action, "hall"));
            assert!(!brain.local_light_adjustment(&action, "living"));
            assert!(!brain.local_light_switch(&action, "hall"));
            let shared = EffectIntent {
                entity_id: "light.shared".into(),
                ..action
            };
            assert!(!brain.local_light_adjustment(&shared, "living"));
            assert!(!brain.local_light_adjustment(&shared, "cocina"));
        }
        let color = EffectIntent {
            entity_id: "light.stairs".into(),
            operation: Operation::RgbColor {
                rgb_color: [255, 255, 0],
                brightness: None,
            },
        };
        assert!(!brain.local_light_adjustment(&color, "hall"));
        brain.shutdown();
        Ok(())
    }

    #[test]
    fn only_the_configured_stairway_alias_changes_the_spoken_location() {
        let hall = |name| spoken_location("hall", Some(name), "el hall");
        assert_eq!(hall("Escalera"), "la escalera");
        assert_eq!(hall("Hall"), "el hall");
        assert_eq!(hall("Escalera, encendé todo"), "el hall");
        assert_eq!(
            spoken_location("living", Some("Escalera"), "el living"),
            "el living"
        );
    }

    #[test]
    fn only_a_matching_fully_confirmed_receipt_qualifies() {
        let action = EffectIntent {
            entity_id: "light.grupo_escritorio".into(),
            operation: Operation::TurnOn,
        };
        let mut receipt = HomeActionReceipt {
            entity_id: action.entity_id.clone(),
            operation: "turn_on".into(),
            status: "confirmed".into(),
            ..Default::default()
        };
        assert!(!confirmed(&action, &receipt));
        receipt.effects.push(HomeEffectReceipt {
            entity_id: "light.una".into(),
            status: "confirmed".into(),
            ..Default::default()
        });
        assert!(confirmed(&action, &receipt));
        for status in ["accepted", "partial", "not_sent", "uncertain", "rejected"] {
            receipt.status = status.into();
            assert!(!confirmed(&action, &receipt));
        }
        receipt.status = "confirmed".into();
        receipt.operation = "turn_off".into();
        assert!(!confirmed(&action, &receipt));
        receipt.operation = "turn_on".into();
        receipt.entity_id = "light.grupo_living".into();
        assert!(!confirmed(&action, &receipt));
        receipt.entity_id = action.entity_id.clone();
        receipt.effects.push(HomeEffectReceipt {
            entity_id: "light.otra".into(),
            status: "accepted".into(),
            ..Default::default()
        });
        assert!(!confirmed(&action, &receipt));
    }

    #[test]
    fn settings_are_not_measurements_or_claims_of_causality() {
        use Operation::*;
        let light = |op| describe(Domain::Light, "la cocina", &op);
        let air = |op| describe(Domain::Climate, "el living", &op);
        for (op, result) in [
            (TurnOn, "Luz encendida en la cocina."),
            (TurnOff, "Luz apagada en la cocina."),
            (
                Brightness {
                    brightness: Level::Percent(0),
                },
                "Luz apagada en la cocina.",
            ),
            (
                Brightness {
                    brightness: Level::Percent(40),
                },
                "En la cocina, la luz está al 40 por ciento.",
            ),
            (
                ColorTempKelvin {
                    color_temp_kelvin: 3200,
                    brightness: Some(Level::Percent(55)),
                },
                "En la cocina, la luz está a 3200 kelvin y al 55 por ciento.",
            ),
        ] {
            assert_eq!(light(op).as_deref(), Some(result));
        }
        for (op, result) in [
            (TurnOff, "El aire del living está apagado."),
            (
                SetTemperature { temperature: 22.5 },
                "El aire del living quedó configurado a 22 coma 5 grados.",
            ),
            (
                SetHvacMode {
                    hvac_mode: HvacMode::Off,
                },
                "El aire del living está apagado.",
            ),
            (
                SetHvacMode {
                    hvac_mode: HvacMode::Cool,
                },
                "El aire del living está en modo frío.",
            ),
        ] {
            assert_eq!(air(op).as_deref(), Some(result));
        }
        assert!(light(SetTemperature { temperature: 20. }).is_none());
        assert!(air(TurnOn).is_none());
        assert!(
            air(Brightness {
                brightness: Level::Percent(55)
            })
            .is_none()
        );
    }
}
