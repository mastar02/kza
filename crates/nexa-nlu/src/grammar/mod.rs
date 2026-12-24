//! Deterministic device commands and slots.

use crate::normalize::{strip_head, words};

pub use explicit_settings::{
    checked_light_percentage, direct_light_color, direct_light_setting, has_explicit_light_setting,
    has_light_percentage,
};
pub use guards::InferredActionLimit;
pub(crate) use guards::{
    addressed_modal, has_deferral_time, inferred_action_limit, inferred_home_command,
    negative_light_switch, non_immediate,
};
pub(crate) use lexicon::{action, entity_at};
pub use light::{has_preposed_light_color, is_light_setting_value, spoken_light_color};
pub(crate) use parse::parse_core;
pub use query::HomeStateQuery;
pub(crate) use query::parse_state_query;
pub(crate) use rooms::ROOM_PREPS;

use rooms::ROOMS;

mod explicit_settings;
mod guards;
mod lexicon;
mod light;
mod parse;
mod query;
mod rooms;
mod slots;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Light,
    Climate,
    Cover,
    Scene,
    Fan,
    MediaPlayer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HvacMode {
    Off,
    Cool,
    Heat,
    Dry,
    FanOnly,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    On,
    Off,
    SetLight,
    SetTemperature,
    SetHvacMode,
    OpenCover,
    CloseCover,
    StopCover,
    SetCoverPosition,
    ActivateScene,
    MediaPlay,
    MediaPause,
    MediaNext,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Slots {
    pub brightness_pct: Option<u8>,
    pub rgb_color: Option<[u8; 3]>,
    pub color_temp_kelvin: Option<u16>,
    pub temperature: Option<f64>,
    pub hvac_mode: Option<HvacMode>,
    pub position: Option<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HomeCommand {
    pub domain: Domain,
    pub operation: Operation,
    pub target: String,
    pub room: Option<String>,
    /// The user named the room itself, without a device noun or light setting.
    /// Only a separately configured local control may expand this shorthand.
    pub room_only: bool,
    pub slots: Slots,
}

/// A bounded request for clarification carries no device command. Callers
/// parsing individual actions (including compounds) must treat it as blocked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HomeClarification {
    RoomVerb,
    LightVerb,
    SceneName,
}

impl HomeClarification {
    pub const fn code(self) -> &'static str {
        match self {
            Self::RoomVerb | Self::LightVerb => "weak_named_fragment",
            Self::SceneName => "missing_scene_name",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarBlock {
    Clarify(HomeClarification),
    InvalidBrightness,
    InvalidTemperature,
    Negation,
    Conditional,
    ReportedSpeech,
    Past,
    Future,
    Information,
    Deferred,
    Reminder,
    Security,
    Incomplete,
    UnknownRoom,
}

impl GrammarBlock {
    pub fn code(self) -> &'static str {
        match self {
            Self::Clarify(prompt) => prompt.code(),
            Self::InvalidBrightness => "invalid_brightness_percentage",
            Self::InvalidTemperature => "invalid_temperature",
            Self::Negation => "non_immediate:negation",
            Self::Conditional => "non_immediate:subjunctive_cond",
            Self::ReportedSpeech => "non_immediate:report_of_speech",
            Self::Past => "non_immediate:past_action",
            Self::Future => "non_immediate:future_action",
            Self::Information => "non_immediate:information_request",
            Self::Deferred => "non_immediate:deferred",
            Self::Reminder => "non_immediate:reminder_request",
            Self::Security => "security_order",
            Self::Incomplete => "incomplete_home_command",
            Self::UnknownRoom => "unresolved_room",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GrammarMatch {
    Unclaimed,
    Blocked(GrammarBlock),
    Command(HomeCommand),
}

/// Use the same room qualifier for scene admission and device resolution.
/// A missing separator is different from an unknown room after one.
pub fn split_scene_qualifier(target: &str) -> Option<(&str, &str)> {
    [" en la ", " en el ", " en ", " de la ", " del ", " de "]
        .iter()
        .find_map(|sep| target.rsplit_once(sep))
}

/// An alias must match the entire candidate; there is no fuzzy room substitution.
pub fn canonical_room(alias: &str) -> Option<&'static str> {
    ROOMS
        .iter()
        .find_map(|&(key, room)| (key == alias).then_some(room))
}

/// A switch can sound identical to the beginning of an order cut after
/// the article ("apagá la ..."). A pronoun alone is not evidence of an
/// object. This check can veto a voice action, never infer one. Preserve
/// explicit device nouns even when ASR fused the article into the verb.
pub fn unbound_switch_pronoun(text: &str) -> bool {
    use lexicon::Verb;
    let plain = words(text);
    let mut tokens = plain.split_whitespace();
    while let Some(word) = tokens.next() {
        if (word.ends_with("la") || word.ends_with("lo"))
            && matches!(action(word), Some(Verb::On | Verb::Off))
        {
            let mut rest = tokens.clone();
            let noun = match rest.next() {
                Some("el" | "la" | "los" | "las") => rest.next(),
                other => other,
            };
            if noun.and_then(entity_at).is_none() {
                return true;
            }
        }
    }
    false
}

/// A short unclaimed fragment may be the start of a quotation. This is
/// only a reason to delay a reply. Never repair a verb or infer an action.
pub fn short_home_fragment(text: &str) -> bool {
    let body = strip_head(text, &[]);
    let plain = words(&body);
    // At most two verb pieces, an article, a device and a room qualifier.
    let tokens: Vec<_> = plain.split_whitespace().take(8).collect();
    let Some(i) = tokens
        .iter()
        .position(|w| entity_at(w).is_some() || canonical_room(w).is_some())
    else {
        return false;
    };
    let (lead, target) = tokens.split_at(i);
    let short = match lead {
        [] | [_] | [_, "la" | "el" | "las" | "los"] => true,
        // A stray initial letter or a split known verb, not arbitrary
        // short words in conversational phrases such as "me gusta".
        [a, b, "la" | "el" | "las" | "los"] => a.len() == 1 || action(&format!("{a}{b}")).is_some(),
        _ => false,
    };
    let nominal = match target {
        [_] | ["aire", "acondicionado"] | ["sala", "de", "estar"] => true,
        [_, "del" | "de" | "en", room] | [_, "de" | "en", "la" | "el", room] => {
            canonical_room(room).is_some()
        }
        _ => false,
    };
    short && nominal && inferred_action_limit(&body, &[]) != InferredActionLimit::Block
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SlotExtractor;

#[derive(Debug, Clone, Default)]
pub struct CommandGrammar {
    wake_words: Vec<String>,
}

impl CommandGrammar {
    pub fn new(wake_words: &[String]) -> Self {
        Self {
            wake_words: wake_words.iter().map(|w| words(w)).collect(),
        }
    }

    /// Parse a device command with explicit targets taking precedence over capturing room.
    pub fn parse(&self, text: &str, source_room: Option<&str>) -> GrammarMatch {
        parse_core(&strip_head(text, &self.wake_words), source_room)
    }
}

type CommandParts<'a> = Result<Option<(Operation, &'a str, Slots)>, GrammarBlock>;

pub(crate) fn prepare_patterns() {
    guards::prepare_patterns();
    slots::prepare_patterns();
    light::prepare_patterns();
    parse::prepare_patterns();
    query::prepare_patterns();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_room_or_an_earlier_clause_cannot_supply_a_missing_object() {
        for text in [
            "¡Nexa, apagala!",
            "¿Nexa, podés por favor apagarla?",
            "Nexa apagalo, Nexa, apagalo.",
            "Nexa, prendela en la cocina.",
            "Nexa, encendélo ahora",
            "Nexa, la luz del hall y apagarlo.",
            "Nexa, apagá la luz de la cocina y apagala",
            "Encenderla, por favor.",
        ] {
            assert!(unbound_switch_pronoun(text), "{text}");
        }
        for text in [
            "¡Nexa, apagá la luz!",
            "Nexa, apagá el escritorio",
            "Nexa, apagala luz",
            "Nexa, apagalo el aire",
            "Nexa, prendela la lámpara",
            "Encendelo el ventilador",
            "Nexa, ponela al 40 por ciento",
            "Nexa, hola",
        ] {
            assert!(!unbound_switch_pronoun(text), "{text}");
        }
    }

    #[test]
    fn only_short_nominal_fragments_delay_chat_without_correcting_the_verb() {
        for text in [
            "Nexa, a para el escritorio.",
            "Nexa, a para la cocina.",
            "Nexa, a paga el aire acondicionado",
            "Nexa, pren de las lámparas del salón",
            "Nexa, enc endé la luz del hall",
            "Nexa, a para la luz de la cocina",
            "Nexa, apa ga la sala de estar",
            "Nexa, la oficina",
        ] {
            assert!(short_home_fragment(text), "{text}");
            assert!(
                !matches!(
                    CommandGrammar::default().parse(text, Some("living")),
                    GrammarMatch::Command(_)
                ),
                "{text}"
            );
        }
        for text in [
            "Nexa, ¿qué es la luz?",
            "Nexa, decime qué es el aire",
            "Nexa, quién prendió el escritorio",
            "Nexa, explicame cómo encender el aire",
            "Nexa, dame una receta de cocina",
            "Nexa, una receta de cocina",
            "Nexa, me gusta la música",
            "Nexa, hablame de la cocina",
            "Nexa, vivo en la cocina",
            "Nexa, voy a la cocina",
            "Nexa, luz y sombra",
            "Nexa, la luz del día",
            "Nexa, a para el escritorio que tengo en casa",
            "Nexa, a para",
        ] {
            assert!(!short_home_fragment(text), "{text}");
        }
    }
}
