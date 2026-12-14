//! Answer state questions from the same reviewed, fresh observations as Casa.

use nexa_nlu::grammar::{Domain, HomeStateQuery};
use nexa_proto::v1::HomeEntity;

use crate::Brain;

const UNKNOWN: &str = "No tengo un estado reciente de ese dispositivo.";

impl Brain {
    pub(crate) fn home_state_reply(&self, query: HomeStateQuery) -> String {
        use HomeStateQuery::*;
        let (domain, room) = match &query {
            Light(room) => (Domain::Light, room),
            Climate(room) | RoomTemperature(room) => (Domain::Climate, room),
            Clarify => return "¿Qué dispositivo y qué habitación querés consultar?".into(),
        };
        let Some(id) = self
            .room_device(domain, room)
            .filter(|id| self.config.ha_controls.entities.contains_key(id))
        else {
            return "No tengo ese dispositivo configurado en esa habitación.".into();
        };
        let snapshot = self.catalog();
        if matches!(
            snapshot.sync_issue.as_str(),
            "unauthorized" | "credentials_paused" | "forbidden"
        ) {
            return "Home Assistant me denegó el acceso.".into();
        }
        if snapshot.stale {
            return UNKNOWN.into();
        }
        let Some(entity) = snapshot
            .entities
            .iter()
            .find(|e| e.entity_id == id && e.available)
        else {
            return UNKNOWN.into();
        };
        match query {
            Light(_) => match entity.state.as_str() {
                "off" => "La luz está apagada.".into(),
                "on" => entity.brightness_pct.map_or_else(
                    || "La luz está encendida.".into(),
                    |level| format!("La luz está encendida al {level} por ciento."),
                ),
                _ => UNKNOWN.into(),
            },
            Climate(_) => climate_reply(entity),
            RoomTemperature(_) => entity.current_temperature.map_or_else(
                || "No tengo una lectura de temperatura ambiente.".into(),
                |temp| format!("Hay {} grados en ese ambiente.", degrees(temp)),
            ),
            Clarify => unreachable!(),
        }
    }
}

fn degrees(temp: f64) -> String {
    let rounded = format!("{temp:.1}");
    rounded.trim_end_matches(".0").replace('.', ",")
}

fn climate_reply(entity: &HomeEntity) -> String {
    let mode = match entity.state.as_str() {
        "off" => return "El aire está apagado.".into(),
        "cool" => "frío",
        "heat" => "calor",
        "auto" | "heat_cool" => "automático",
        "dry" => "deshumidificación",
        "fan_only" => "ventilación",
        _ => return UNKNOWN.into(),
    };
    let mut answer = format!("El aire está en modo {mode}");
    if let Some(target) = entity.temperature
        && matches!(entity.state.as_str(), "cool" | "heat" | "auto")
    {
        answer.push_str(&format!(", a {} grados", degrees(target)));
    }
    answer.push('.');
    if let Some(current) = entity.current_temperature {
        answer.push_str(&format!(" El ambiente está a {} grados.", degrees(current)));
    }
    answer
}
