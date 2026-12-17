use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};
use thiserror::Error;

use crate::state::{EntityState, domain};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Brightness {
    Percent(u8),
    Raw(u8),
}

impl Brightness {
    fn value(self) -> u8 {
        match self {
            Self::Percent(value) | Self::Raw(value) => value,
        }
    }

    fn insert(self, body: &mut Map<String, Value>) {
        let key = match self {
            Self::Percent(_) => "brightness_pct",
            Self::Raw(_) => "brightness",
        };
        body.insert(key.into(), json!(self.value()));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HvacMode {
    Off,
    Cool,
    Heat,
    HeatCool,
    Auto,
    Dry,
    FanOnly,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "parameters",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Operation {
    TurnOn,
    TurnOff,
    ActivateScene,
    Brightness {
        brightness: Brightness,
    },
    RgbColor {
        rgb_color: [u8; 3],
        brightness: Option<Brightness>,
    },
    ColorTempKelvin {
        color_temp_kelvin: u32,
        brightness: Option<Brightness>,
    },
    SetTemperature {
        temperature: f64,
    },
    SetHvacMode {
        hvac_mode: HvacMode,
    },
    OpenCover,
    CloseCover,
    StopCover,
    SetCoverPosition {
        position: u8,
    },
}

impl From<nexa_config::SceneBrightness> for Brightness {
    fn from(value: nexa_config::SceneBrightness) -> Self {
        match value {
            nexa_config::SceneBrightness::Percent(pct) => Self::Percent(pct),
            nexa_config::SceneBrightness::Raw(raw) => Self::Raw(raw),
        }
    }
}

impl From<nexa_config::SceneOperation> for Operation {
    fn from(value: nexa_config::SceneOperation) -> Self {
        use nexa_config::SceneOperation;
        match value {
            SceneOperation::TurnOn => Self::TurnOn,
            SceneOperation::TurnOff => Self::TurnOff,
            SceneOperation::Brightness(value) => Self::Brightness {
                brightness: value.into(),
            },
            SceneOperation::ColorTempKelvin {
                color_temp_kelvin,
                brightness,
            } => Self::ColorTempKelvin {
                color_temp_kelvin,
                brightness: brightness.map(Into::into),
            },
        }
    }
}

impl Operation {
    pub fn name(&self) -> &'static str {
        match self {
            Self::TurnOn => "turn_on",
            Self::TurnOff => "turn_off",
            Self::ActivateScene => "activate_scene",
            Self::Brightness { .. } => "brightness",
            Self::ColorTempKelvin { .. } => "color_temp_kelvin",
            Self::RgbColor { .. } => "rgb_color",
            Self::SetTemperature { .. } => "set_temperature",
            Self::SetHvacMode { .. } => "set_hvac_mode",
            Self::OpenCover => "open_cover",
            Self::CloseCover => "close_cover",
            Self::StopCover => "stop_cover",
            Self::SetCoverPosition { .. } => "set_cover_position",
        }
    }

    pub(crate) fn same_body(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::SetTemperature { temperature: left },
                Self::SetTemperature { temperature: right },
            ) => left.to_bits() == right.to_bits(),
            _ => self == other,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), OperationError> {
        let valid = match self {
            Self::Brightness {
                brightness: Brightness::Percent(value),
            } => *value <= 100,
            Self::ColorTempKelvin {
                color_temp_kelvin,
                brightness,
            } => {
                *color_temp_kelvin > 0
                    && match brightness {
                        None => true,
                        Some(Brightness::Percent(value)) => (1..=100).contains(value),
                        Some(Brightness::Raw(value)) => *value > 0,
                    }
            }
            Self::RgbColor {
                rgb_color,
                brightness,
            } => {
                *rgb_color != [0; 3]
                    && match brightness {
                        Some(Brightness::Percent(value)) => (1..=100).contains(value),
                        Some(Brightness::Raw(value)) => *value > 0,
                        None => true,
                    }
            }
            Self::SetTemperature { temperature } => temperature.is_finite(),
            Self::SetCoverPosition { position } => *position <= 100,
            _ => true,
        };
        valid.then_some(()).ok_or(OperationError::InvalidParameters)
    }

    /// Check observed capabilities after grants and parameter shape have been verified.
    pub(crate) fn validate_leaf(
        &self,
        state: &EntityState,
        celsius: bool,
    ) -> Result<(), OperationError> {
        let attrs = state.attributes();
        if attrs
            .get("entity_id")
            .is_some_and(|members| !members.is_null())
        {
            return Err(OperationError::UnreviewedGroup);
        }
        let current = state.state();
        let state_supported = current == "unknown"
            || match domain(state.entity_id()) {
                Some("light" | "switch") => matches!(current, "on" | "off"),
                Some("climate") => matches!(
                    current,
                    "off" | "cool" | "heat" | "heat_cool" | "auto" | "dry" | "fan_only"
                ),
                Some("cover") => matches!(current, "open" | "closed" | "opening" | "closing"),
                _ => false,
            };
        if !state_supported {
            return Err(OperationError::Unsupported);
        }
        let features = match attrs.get("supported_features") {
            Some(value) => value.as_u64().ok_or(OperationError::Unsupported)?,
            None => 0,
        };
        let parsed = |name| attrs.get(name).and_then(Value::as_f64);
        let mode = |candidate| {
            attrs
                .get("supported_color_modes")
                .and_then(Value::as_array)
                .is_some_and(|modes| modes.iter().any(|value| value.as_str() == Some(candidate)))
        };
        let dimmable = || {
            [
                "brightness",
                "color_temp",
                "hs",
                "xy",
                "rgb",
                "rgbw",
                "rgbww",
                "white",
            ]
            .into_iter()
            .any(mode)
        };
        let flags = match self {
            Self::OpenCover => 1,
            Self::CloseCover => 2,
            Self::SetCoverPosition { .. } => 4,
            Self::StopCover => 8,
            _ => 0,
        };
        let valid = match self {
            Self::TurnOn | Self::TurnOff => true,
            Self::Brightness { .. } => dimmable(),
            Self::RgbColor { .. } => supports_rgb(state),
            Self::ColorTempKelvin {
                color_temp_kelvin, ..
            } => {
                mode("color_temp")
                    && matches!((parsed("min_color_temp_kelvin"), parsed("max_color_temp_kelvin")),
                        (Some(low), Some(high)) if low > 0.0 && (low..=high).contains(&f64::from(*color_temp_kelvin)))
            }
            Self::SetHvacMode { hvac_mode } => attribute::<Vec<HvacMode>>(attrs, "hvac_modes")
                .is_some_and(|modes| modes.contains(hvac_mode)),
            Self::SetTemperature { temperature } => {
                let verified_unit = celsius
                    && attrs
                        .get("temperature_unit")
                        .is_none_or(|unit| unit == "°C");
                let (Some(low), Some(high)) = (parsed("min_temp"), parsed("max_temp")) else {
                    return Err(OperationError::Unsupported);
                };
                if features & 1 == 0
                    || !verified_unit
                    || !(low..=high).contains(temperature)
                    || attribute::<Vec<HvacMode>>(attrs, "hvac_modes")
                        .is_none_or(|modes| modes.is_empty())
                {
                    return Err(OperationError::Unsupported);
                }
                match attrs.get("target_temp_step") {
                    Some(step) => step.as_f64().is_some_and(|step| {
                        let steps = (temperature - low) / step;
                        step > 0.0 && (steps - steps.round()).abs() <= 1e-7
                    }),
                    // No advertised step: keep the whole-degree fallback, never round a request.
                    None if temperature.fract() != 0.0 => {
                        return Err(OperationError::WholeDegreesRequired);
                    }
                    None => true,
                }
            }
            Self::OpenCover
            | Self::CloseCover
            | Self::StopCover
            | Self::SetCoverPosition { .. } => {
                features & flags != 0
                    && matches!(
                        attrs.get("device_class").and_then(Value::as_str),
                        Some("blind" | "curtain" | "shade" | "shutter")
                    )
            }
            Self::ActivateScene => false,
        };
        valid.then_some(()).ok_or(OperationError::Unsupported)
    }

    /// Check HA's observed state, never infer a physical effect from HTTP success.
    pub(crate) fn observed(&self, state: &EntityState) -> bool {
        let current = state.state();
        if matches!(current, "" | "unavailable" | "unknown") {
            return false;
        }
        let attrs = state.attributes();
        let brightness_matches = |value: Brightness| {
            let Some(raw) = attribute::<u8>(attrs, "brightness") else {
                return false;
            };
            match value {
                Brightness::Raw(expected) => raw == expected,
                Brightness::Percent(expected) => {
                    (u32::from(raw) * 100 + 127) / 255 == u32::from(expected)
                }
            }
        };
        match self {
            Self::TurnOn => current == "on",
            Self::TurnOff => current == "off",
            Self::Brightness { brightness } if brightness.value() == 0 => current == "off",
            Self::Brightness { brightness } => current == "on" && brightness_matches(*brightness),
            Self::RgbColor {
                rgb_color,
                brightness,
            } => {
                current == "on"
                    && supports_rgb(state)
                    && attrs
                        .get("color_mode")
                        .and_then(Value::as_str)
                        .is_some_and(|mode| {
                            if !rgb_mode(mode)
                                || !attrs
                                    .get("supported_color_modes")
                                    .and_then(Value::as_array)
                                    .is_some_and(|modes| {
                                        modes.iter().any(|m| m.as_str() == Some(mode))
                                    })
                            {
                                return false;
                            }
                            // Allow small rounding after a color-space conversion.
                            let tolerance = if mode == "rgb" { 0 } else { 3 };
                            attribute::<[u8; 3]>(attrs, "rgb_color").is_some_and(|seen| {
                                seen != [0; 3]
                                    && seen
                                        .iter()
                                        .zip(rgb_color)
                                        .all(|(a, b)| a.abs_diff(*b) <= tolerance)
                            })
                        })
                    && brightness.is_none_or(brightness_matches)
            }
            Self::ColorTempKelvin {
                color_temp_kelvin,
                brightness,
            } => {
                current == "on"
                    && attribute::<u32>(attrs, "color_temp_kelvin") == Some(*color_temp_kelvin)
                    && brightness.is_none_or(brightness_matches)
            }
            Self::SetTemperature { temperature } => attribute::<f64>(attrs, "temperature")
                .is_some_and(|value| (value - temperature).abs() < 1e-6),
            Self::SetHvacMode { hvac_mode } => json!(hvac_mode).as_str() == Some(current),
            Self::OpenCover => current == "open",
            Self::CloseCover => current == "closed",
            Self::SetCoverPosition { position } => {
                attribute::<u8>(attrs, "current_position") == Some(*position)
            }
            // Scenes expand to reviewed leaves. A stopped motor has no unique end state.
            Self::ActivateScene | Self::StopCover => false,
        }
    }

    pub(crate) fn service(&self, entity_id: &str) -> (&'static str, Map<String, Value>) {
        let mut body = Map::from_iter([("entity_id".into(), json!(entity_id))]);
        let service = match self {
            Self::Brightness { brightness } if brightness.value() == 0 => "turn_off",
            Self::Brightness { brightness } => {
                brightness.insert(&mut body);
                "turn_on"
            }
            Self::ColorTempKelvin {
                color_temp_kelvin,
                brightness,
            } => {
                body.insert("color_temp_kelvin".into(), json!(color_temp_kelvin));
                if let Some(brightness) = brightness {
                    brightness.insert(&mut body);
                }
                "turn_on"
            }
            Self::RgbColor {
                rgb_color,
                brightness,
            } => {
                body.insert("rgb_color".into(), json!(rgb_color));
                if let Some(value) = brightness {
                    value.insert(&mut body);
                }
                "turn_on"
            }
            Self::SetTemperature { temperature } => {
                body.insert("temperature".into(), json!(temperature));
                self.name()
            }
            Self::SetHvacMode { hvac_mode } => {
                body.insert("hvac_mode".into(), json!(hvac_mode));
                self.name()
            }
            Self::SetCoverPosition { position } => {
                body.insert("position".into(), json!(position));
                self.name()
            }
            other => other.name(),
        };
        (service, body)
    }
}

fn rgb_mode(value: &str) -> bool {
    matches!(value, "hs" | "xy" | "rgb" | "rgbw" | "rgbww")
}

/// Requires a live light with an advertised chromatic mode. Check this
/// independently on each reviewed group and each of its leaves.
pub(crate) fn supports_rgb(state: &EntityState) -> bool {
    domain(state.entity_id()) == Some("light")
        && matches!(state.state(), "on" | "off")
        && state
            .attributes()
            .get("supported_color_modes")
            .and_then(Value::as_array)
            .is_some_and(|modes| {
                modes.iter().all(Value::is_string)
                    && modes.iter().any(|m| m.as_str().is_some_and(rgb_mode))
            })
}

fn attribute<T: DeserializeOwned>(attrs: &Map<String, Value>, key: &str) -> Option<T> {
    T::deserialize(attrs.get(key)?).ok()
}

#[derive(Debug, Clone, Copy, Error, PartialEq, Eq)]
pub enum OperationError {
    #[error("invalid operation parameters")]
    InvalidParameters,
    #[error("operation exceeds observed Home Assistant capabilities")]
    Unsupported,
    #[error("whole degrees required without a declared temperature step")]
    WholeDegreesRequired,
    #[error("group effects have not been reviewed")]
    UnreviewedGroup,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f53_color_and_brightness_must_match_in_one_observation() -> Result<(), serde_json::Error> {
        let level = Brightness::Percent(40);
        let dim = Operation::Brightness { brightness: level };
        let yellow = Operation::RgbColor {
            rgb_color: [255, 255, 0],
            brightness: Some(level),
        };
        let state = |mode: &str, color: Value, native: Option<Value>| {
            let mut attributes = json!({
                "supported_color_modes":["rgb","xy","color_temp"],
                "color_mode":mode, "rgb_color":color, "brightness_pct":40
            });
            if let Some(value) = native {
                attributes["brightness"] = value;
            }
            serde_json::from_value::<EntityState>(json!({
                "entity_id":"light.fixture", "state":"on", "attributes":attributes
            }))
        };
        // The alias always echoes the request. It is not evidence of a
        // matching native level, even on a lamp reporting the right color.
        for raw in 0..=u8::MAX {
            let seen = state("rgb", json!([255, 255, 0]), Some(json!(raw)))?;
            let matches = (101..=103).contains(&raw);
            assert_eq!(dim.observed(&seen), matches, "{raw}");
            assert_eq!(yellow.observed(&seen), matches, "{raw}");
            // Same independent rounding oracle as the catalog test. Zero
            // requests a power-off, never an ON lamp rounded down to 0 %.
            let displayed = (100.0 * f64::from(raw) / 255.0).round() as u8;
            for pct in 0..=100 {
                let request = Operation::Brightness {
                    brightness: Brightness::Percent(pct),
                };
                assert_eq!(
                    request.observed(&seen),
                    pct > 0 && pct == displayed,
                    "{raw} -> {pct}"
                );
            }
        }
        for invalid in [
            None,
            Some(json!(null)),
            Some(json!(-1)),
            Some(json!(256)),
            // Even an integral float is not the native u8 wire type.
            Some(json!(102.0)),
            Some(json!(102.4)),
            Some(json!("102")),
            Some(json!(true)),
        ] {
            let seen = state("rgb", json!([255, 255, 0]), invalid)?;
            assert!(!dim.observed(&seen));
            assert!(!yellow.observed(&seen));
        }
        for (mode, color, matches) in [
            ("xy", json!([252, 255, 3]), true),
            ("xy", json!([251, 255, 3]), false),
            ("xy", json!([252, 255, 4]), false),
            ("rgb", json!([255, 255, 1]), false),
            ("color_temp", json!([255, 255, 0]), false),
            ("rgb", Value::Null, false),
        ] {
            let seen = state(mode, color, Some(json!(102)))?;
            assert!(dim.observed(&seen));
            assert_eq!(yellow.observed(&seen), matches);
        }
        Ok(())
    }

    #[test]
    fn rgb_requires_a_real_color_mode_and_matching_observation() -> Result<(), serde_json::Error> {
        let operation = Operation::RgbColor {
            rgb_color: [255, 255, 0],
            brightness: None,
        };
        let state = |modes: Value, active: &str, rgb: Value, value: &str| {
            serde_json::from_value::<EntityState>(json!({
                "entity_id":"light.test","state":value, "attributes":{
                    "supported_color_modes":modes,"color_mode":active, "rgb_color":rgb,
                    "color_temp_kelvin":2700,
                }
            }))
        };
        for name in ["xy", "hs", "rgb", "rgbw", "rgbww"] {
            let light = state(json!([name]), name, json!([255, 255, 0]), "on")?;
            assert_eq!(operation.validate_leaf(&light, false), Ok(()));
            assert!(operation.observed(&light));
        }
        for modes in [
            json!(null),
            json!(["color_temp"]),
            json!(["brightness"]),
            json!(["xy", false]),
        ] {
            let light = state(modes, "xy", json!([255, 255, 0]), "on")?;
            assert!(operation.validate_leaf(&light, false).is_err());
            assert!(!operation.observed(&light));
        }
        for light in [
            state(json!(["xy"]), "xy", json!([255, 255, 0]), "off")?,
            state(json!(["xy"]), "xy", json!([255, 250, 0]), "on")?,
            state(json!(["xy"]), "hs", json!([255, 255, 0]), "on")?,
            state(json!(["rgb"]), "rgb", json!([255, 254, 0]), "on")?,
            state(
                json!(["xy", "color_temp"]),
                "color_temp",
                json!([255, 255, 0]),
                "on",
            )?,
            state(json!(["xy"]), "xy", json!([255, 255, 0, 0]), "on")?,
        ] {
            assert!(!operation.observed(&light));
        }
        for bad in [
            Operation::RgbColor {
                rgb_color: [0; 3],
                brightness: None,
            },
            Operation::RgbColor {
                rgb_color: [255; 3],
                brightness: Some(Brightness::Percent(0)),
            },
            Operation::RgbColor {
                rgb_color: [255; 3],
                brightness: Some(Brightness::Percent(101)),
            },
        ] {
            assert!(bad.validate().is_err());
        }
        Ok(())
    }

    #[test]
    fn missing_temperature_step_only_accepts_whole_degrees() -> Result<(), serde_json::Error> {
        let attrs = json!({
            "supported_features": 1, "min_temp": 7, "max_temp": 35,
            "hvac_modes": ["off", "cool", "heat"],
        });
        let state = |attrs: Value| {
            serde_json::from_value::<EntityState>(
                json!({"entity_id":"climate.test","state":"off","attributes":attrs}),
            )
        };
        let observed = state(attrs.clone())?;
        let half = Operation::SetTemperature { temperature: 22.5 };
        let whole = Operation::SetTemperature { temperature: 22.0 };
        assert_eq!(whole.validate_leaf(&observed, true), Ok(()));
        assert_eq!(
            half.validate_leaf(&observed, true),
            Err(OperationError::WholeDegreesRequired)
        );
        let unsupported = Err(OperationError::Unsupported);
        assert_eq!(half.validate_leaf(&observed, false), unsupported);
        for (key, value) in [
            ("max_temp", json!(20)),
            ("hvac_modes", json!([])),
            ("supported_features", json!(0)),
            ("temperature_unit", json!("°F")),
            ("target_temp_step", json!(null)),
            ("target_temp_step", json!(0)),
        ] {
            let mut invalid = attrs.clone();
            invalid[key] = value;
            assert_eq!(
                half.validate_leaf(&state(invalid)?, true),
                unsupported,
                "{key}"
            );
        }
        let mut fractional = attrs;
        fractional["target_temp_step"] = json!(0.5);
        assert_eq!(half.validate_leaf(&state(fractional)?, true), Ok(()));
        Ok(())
    }

    #[test]
    fn observation_uses_target_attributes_and_rejects_unknown_states()
    -> Result<(), serde_json::Error> {
        let state = |value: &str, attrs: Value| {
            serde_json::from_value::<EntityState>(
                json!({"entity_id":"climate.test", "state":value, "attributes":attrs}),
            )
        };
        let climate = state(
            "cool",
            json!({"temperature":23.5,"current_temperature":25.0}),
        )?;
        assert!(Operation::SetTemperature { temperature: 23.5 }.observed(&climate));
        assert!(!Operation::SetTemperature { temperature: 25.0 }.observed(&climate));
        assert!(
            Operation::SetHvacMode {
                hvac_mode: HvacMode::Cool
            }
            .observed(&climate)
        );
        assert!(
            !Operation::SetHvacMode {
                hvac_mode: HvacMode::Off
            }
            .observed(&climate)
        );
        let color = Operation::ColorTempKelvin {
            color_temp_kelvin: 2700,
            brightness: Some(Brightness::Raw(128)),
        };
        let attrs = json!({"color_temp_kelvin":2700, "brightness":128});
        assert!(color.observed(&state("on", attrs.clone())?));
        for other in ["unknown", "unavailable", "off", ""] {
            assert!(!color.observed(&state(other, attrs.clone())?));
        }
        assert!(!color.observed(&state("on", json!({"color_temp_kelvin":2700}))?));
        assert!(!color.observed(&state(
            "on",
            json!({"brightness":128, "color_temp_kelvin":4000})
        )?));
        Ok(())
    }
}
