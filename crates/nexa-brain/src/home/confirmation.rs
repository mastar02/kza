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
            let mut matches = hints::LOCATIONS.iter().filter_map(|&(room, location)| {
                (self.room_device(domain, room).as_deref() == Some(action.entity_id.as_str()))
                    .then_some((room, location))
            });
            if let Some((room, location)) = matches.next()
                && matches.next().is_none()
            {
                let configured = self.config.rooms.rooms.iter().find(|r| r.room_id == room);
                let spoken = spoken_location(room, configured.map(|r| r.name.as_str()), location);
                if let Some(reply) = describe(domain, spoken, &action.operation) {
                    return reply;
                }
            }
        }
        action_reply(result)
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

fn confirmed(action: &EffectIntent, receipt: &HomeActionReceipt) -> bool {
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
mod tests {
    use super::*;
    use nexa_proto::v1::HomeEffectReceipt;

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
