//! Read-only state questions. Unclear targets cannot become device commands.

use crate::normalize::words;

use super::canonical_room;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HomeStateQuery {
    Light(String),
    Climate(String),
    RoomTemperature(String),
    Clarify,
}

pub(crate) fn parse_state_query(core: &str, source: &str, indoor: bool) -> Option<HomeStateQuery> {
    let plain = words(core);
    let light = LIGHT.is_match(&plain);
    let climate = AIR.is_match(&plain);
    if !indoor && (!(light || climate) || !STATUS.is_match(&plain)) {
        return None;
    }
    if light && climate {
        return Some(HomeStateQuery::Clarify);
    }
    let mut explicit = None;
    for token in plain.split_whitespace() {
        if let Some(room) = canonical_room(token) {
            if explicit.replace(room).is_some() {
                return Some(HomeStateQuery::Clarify);
            }
        } else if !QUERY_WORD.is_match(token) {
            // A named fixture, unknown room or second clause must not silently
            // fall back to the microphone's own room.
            return Some(HomeStateQuery::Clarify);
        }
    }
    let room = explicit.unwrap_or(source).to_owned();
    Some(if light {
        HomeStateQuery::Light(room)
    } else if climate {
        HomeStateQuery::Climate(room)
    } else {
        HomeStateQuery::RoomTemperature(room)
    })
}

regex_patterns! {
    LIGHT => r"\b(?:luz|luces|brillo)\b";
    AIR => r"\baire\b";
    STATUS => concat!(
        r"^(?:(?:decime|dime|contame|me decis|sabes) (?:si )?)?",
        r"(?:(?:como )?(?:esta|estan|sigue|siguen|quedo|quedaron)|a cuanto|a que temperatura|que temperatura|",
        r"en que modo|que brillo|a que brillo|a cuantos grados|cual es el estado|estado de|",
        r"(?:(?:la|el|las) )?(?:luces|luz|aire|brillo) .*?(?:esta|estan|sigue|siguen|quedo|quedaron))\b"
    );
    QUERY_WORD => concat!(
        r"^(?:decime|dime|contame|me|decis|sabes|si|a|en|al|de|del|la|el|las|un|que|como|cual|cuanto|cuantos|",
        r"es|esta|estan|sigue|siguen|quedo|quedaron|hay|hace|tiene|marca|ahora|aca|aqui|adentro|actual|",
        r"estado|luz|luces|brillo|aire|acondicionado|modo|frio|calor|temperatura|grados|",
        r"(?:prendid|encendid|apagad|configurad|puest)[ao]s?)$"
    );
}
