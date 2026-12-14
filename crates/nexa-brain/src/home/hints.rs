//! Spoken examples for Casa. Never use HA display names as executable phrases.
use crate::Brain;
use nexa_nlu::{
    grammar,
    router_engine::{Route, RouteContext},
};
use nexa_proto::v1::{HomeCatalogSnapshot, HomeEntity};

fn location(room: &str) -> Option<&'static str> {
    Some(match grammar::canonical_room(room)? {
        "hall" if room == "escalera" => "de la escalera",
        "hall" => "del hall",
        "living" => "del living",
        "cuarto" => "del cuarto",
        "bano" => "del baño",
        "balcon" => "del balcón",
        "cocina" => "de la cocina",
        "escritorio" => "del escritorio",
        _ => return None,
    })
}

fn scene_phrase(id: &str) -> Option<String> {
    let key = super::spoken_scene_key(id.strip_prefix("scene.")?);
    let target = match key.split_once('_') {
        Some((room, name)) if location(room).is_some() => {
            format!("{} {}", name.replace('_', " "), location(room)?)
        }
        _ => format!("general {}", key.replace('_', " ")),
    };
    Some(format!("Nexa, activá la escena {target}"))
}

impl Brain {
    pub(crate) fn panel_catalog(&self) -> HomeCatalogSnapshot {
        let mut catalog = self.catalog();
        for entity in &mut catalog.entities {
            entity.voice_example = self.voice_example(entity);
        }
        catalog
    }

    fn voice_example(&self, entity: &HomeEntity) -> Option<String> {
        let phrase = match entity.domain.as_str() {
            "scene" => scene_phrase(&entity.entity_id)?,
            "light" if entity.capabilities.iter().any(|cap| cap == "turn_on") => {
                format!("Nexa, prendé la luz {}", location(&entity.room_id)?)
            }
            "light" if entity.capabilities.iter().any(|cap| cap == "brightness") => {
                format!("Nexa, poné la luz {} al 40%", location(&entity.room_id)?)
            }
            "climate" if entity.hvac_modes.iter().any(|mode| mode == "cool") => format!(
                "Nexa, prendé el aire {} en frío",
                location(&entity.room_id)?
            ),
            _ => return None,
        };
        // An explicit example must resolve to this exact entity even when spoken
        // outside its room. No model, service request or device read is involved.
        let source = "voice_example";
        let context = RouteContext {
            source_room: Some(source),
            acoustic_wake: true,
            wake_score: 1.0,
            rms: 0.04,
            ..RouteContext::default()
        };
        let Route::Domotics(command) = self.router.route(&phrase, context).route else {
            return None;
        };
        let action = self.resolve_voice_action(&command, source)?;
        (action.entity_id == entity.entity_id && self.allow_home(&action).is_ok()).then_some(phrase)
    }
}
