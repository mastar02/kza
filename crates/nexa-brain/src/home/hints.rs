//! Spoken examples for Casa. Never use HA display names as executable phrases.
use crate::Brain;
use nexa_nlu::{
    grammar,
    router_engine::{Route, RouteContext},
};
use nexa_proto::v1::{HomeCatalogSnapshot, HomeEntity};

pub(super) const LOCATIONS: &[(&str, &str)] = &[
    ("hall", "el hall"),
    ("living", "el living"),
    ("cuarto", "el cuarto"),
    ("bano", "el baño"),
    ("balcon", "el balcón"),
    ("cocina", "la cocina"),
    ("escritorio", "el escritorio"),
];

pub(super) fn of_room(noun: &str) -> String {
    match noun.strip_prefix("el ") {
        Some(room) => format!("del {room}"),
        None => format!("de {noun}"),
    }
}

fn location(room: &str) -> Option<String> {
    if room == "escalera" {
        return Some("de la escalera".into());
    }
    let room = grammar::canonical_room(room)?;
    LOCATIONS
        .iter()
        .find_map(|&(id, label)| (room == id).then(|| of_room(label)))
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
        let frame = self.home.deps.as_ref().map(|h| h.client.frame());
        let instant = tokio::time::Instant::now();
        let mut catalog = super::build_catalog_from_frame(
            &self.config.rooms,
            &self.config.ha_controls,
            frame.as_deref(),
            instant,
            self.now(),
        );
        self.add_room_lighting(&mut catalog, frame.as_deref(), instant);
        for entity in &mut catalog.entities {
            entity.voice_example = self.voice_example(entity);
        }
        catalog
    }

    /// Reuse the reviewed Casa example for this one room and device. No
    /// display name, entity id, arbitrary transcript or wake word is spoken.
    pub(crate) fn climate_mode_example(
        &self,
        command: &grammar::HomeCommand,
        source: &str,
        entity_id: &str,
    ) -> Option<String> {
        let room = command.room.as_deref()?;
        let catalog = self.catalog();
        if catalog.stale {
            return None;
        }
        let entity = catalog.entities.iter().find(|e| {
            e.available && e.entity_id == entity_id && e.domain == "climate" && e.room_id == room
        })?;
        // voice_example requires cooling support, a matching resolved
        // entity and the grant. Only shorten a truly local bare request.
        let phrase = self.voice_example(entity)?;
        let example = phrase.strip_prefix("Nexa, ")?;
        Some(if command.target.is_empty() && room == source {
            "prendé el aire en frío".to_owned()
        } else {
            example.to_owned()
        })
    }

    fn voice_example(&self, entity: &HomeEntity) -> Option<String> {
        let phrase = match entity.domain.as_str() {
            "nexa_room" => {
                let (_, place) = LOCATIONS.iter().find(|(id, _)| *id == entity.room_id)?;
                format!("Nexa, prendé {place}")
            }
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
        (action.entity_id == entity.entity_id
            && (self.lighting_granted(&action, super::HomeOrigin::DirectVoice)
                || self.allow_home(&action).is_ok()))
        .then_some(phrase)
    }
}
