//! Offline upper bound only. This binary has no Brain, RPC, follow-up or action path.
//! Run on a pinned native **tune** experiment. The historical TURNs belong to
//! the reported source revision, not the parser in this checkout.
//!
//! NEXA_READCHECK_RUN=/path/run.json NEXA_READCHECK_SHA256=<trusted SHA-256> \
//! NEXA_READCHECK_BANK=/path/tune cargo test --offline --locked -p nexa-brain \
//!   --test readcheck -- --ignored --exact evaluate_tune_queries --nocapture
//!
//! A candidate is a *textual ceiling*, not proof that timing, consent or any
//! live gate would allow a reply. A padded Whisper reread is not an independent
//! recognizer. Only the first Whisper transcript and Parakeet shadow qualify.

#[path = "readcheck/evidence.rs"]
mod evidence;

use nexa_nlu::{
    grammar::HomeStateQuery,
    normalize::{normalize_utterance, words},
    router_engine::{Route, RouteContext, RouterEngine, marked_state_question},
    world::ClockQuery,
};
use serde::Serialize;

const ROOM: &str = "escritorio";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Query {
    Clock,
    LocalLight,
    LocalLights,
    NamedLight,
    NamedLightOn,
    NamedLightOff,
}

impl Query {
    fn expected(self) -> &'static str {
        match self {
            Self::Clock => "time",
            _ => "state",
        }
    }
}

fn addressed_body(normalized: &str) -> Option<&str> {
    ["nexa ", "nexa, ", "nexa! ", "¡nexa! ", "nexa. "]
        .into_iter()
        .find_map(|head| normalized.strip_prefix(head))
}

// More restrictive than multi_rate.rs. Inspect punctuation before words()
// can erase a quotation or fold an alias into the exact name.
fn question(router: &RouterEngine, text: &str) -> Option<Query> {
    if text.len() > 256 || text.chars().any(char::is_control) {
        return None;
    }
    let normalized = normalize_utterance(text);
    let body = addressed_body(&normalized)?;
    let inner = body.strip_prefix('¿').unwrap_or(body);
    let inner = inner.strip_suffix(['?', '.']).unwrap_or(inner);
    if !inner
        .chars()
        .all(|c| c.is_ascii_lowercase() || matches!(c, ' ' | 'á' | 'é' | 'í' | 'ó' | 'ú'))
    {
        return None;
    }
    // Parse both readings as text. Never assign Whisper confidence to
    // Parakeet. The capture and Whisper checks are separate in evidence.rs.
    let turn = router.route(
        text,
        RouteContext {
            acoustic_wake: true,
            source_room: Some(ROOM),
            ..RouteContext::default()
        },
    );
    if !turn.acceptance.accept
        || turn.requires_veto
        || turn.acceptance.ring_stop
        || turn.acceptance.refusal_only
    {
        return None;
    }
    let plain = words(inner);
    let request = ["decime ", "dime ", "me decis "]
        .into_iter()
        .find_map(|prefix| plain.strip_prefix(prefix));
    let core = request.unwrap_or(&plain);
    if matches!(turn.route, Route::Time(ClockQuery::Time)) {
        return (matches!(
            core,
            "que hora es" | "que hora tenemos" | "que hora tenes" | "que horas son"
        ) || (request.is_some() && core == "la hora"))
            .then_some(Query::Clock);
    }
    let state = router.home_state_query(&turn, ROOM)?;
    if !matches!(&state, HomeStateQuery::Light(target) if target == ROOM) {
        return None;
    }
    match core {
        "como esta la luz" | "cual es el estado de la luz" => Some(Query::LocalLight),
        "como estan las luces" => Some(Query::LocalLights),
        "como esta la luz del escritorio" | "como esta la luz en el escritorio"
            if request.is_none() =>
        {
            Some(Query::NamedLight)
        }
        _ if marked_state_question(body, &state) => match core
            .strip_suffix(" la luz del escritorio")
            .or_else(|| core.strip_suffix(" la luz en el escritorio"))?
        {
            "esta prendida" | "esta encendida" => Some(Query::NamedLightOn),
            "esta apagada" => Some(Query::NamedLightOff),
            _ => None,
        },
        _ => None,
    }
}

fn same_question(primary: Option<Query>, shadow: Option<Query>) -> Option<Query> {
    if primary == shadow { primary } else { None }
}

#[test]
fn only_two_independently_parsed_questions_about_the_same_thing() {
    let router = RouterEngine::default();
    for (first, second, expected) in [
        (
            "Nexa, ¿qué hora tenemos?",
            "Nexa decime la hora",
            Query::Clock,
        ),
        ("Nexa, ¿qué hora es?", "Nexa que hora es", Query::Clock),
        (
            "Nexa, ¿cómo está la luz?",
            "Nexa decime cómo está la luz",
            Query::LocalLight,
        ),
        (
            "Nexa, ¿cómo está la luz del escritorio?",
            "Nexa como esta la luz en el escritorio",
            Query::NamedLight,
        ),
        (
            "Nexa, ¿está prendida la luz del escritorio?",
            "Nexa, ¿está encendida la luz en el escritorio?",
            Query::NamedLightOn,
        ),
    ] {
        let a = question(&router, first);
        let b = question(&router, second);
        assert_eq!(same_question(a, b), Some(expected));
        assert_eq!(same_question(b, a), Some(expected));
    }
    // Accents alone already agree on the ordinary corroboration path.
    assert_eq!(words("Nexa, ¿qué hora es?"), words("nexa que hora es"));
}

#[test]
fn malformed_or_unaddressed_text_never_repairs_the_other_read() {
    let router = RouterEngine::default();
    for invalid in [
        "",
        "qué hora es",
        "Néxa, qué hora es",
        "Alexa, qué hora es",
        "Neza, qué hora es",
        "Next up, qué hora es",
        "Nexa, Alexa, qué hora es",
        "Nexa, decime en la hora",
        "Nexa, qué ahora tenemos",
        "Nexa, qué fecha es",
        "Nexa, no me digas qué hora es",
        "Nexa, ¿qué hora es? no, cancelá",
        "Nexa, «qué hora es»",
        "Dijo Nexa, ¿qué hora es?",
        "Nexa, 'cómo está la luz'",
        "Nexa, cómo está la luz y apagá el aire",
        "Nexa, prendé la luz",
        "Nexa, cómo está el aire",
        "Nexa, cómo está la luz del living",
        "Nexa, cómo está la luz del escritorio y del living",
        "Nexa, está prendida la luz del escritorio",
        "Nexa, ¿está rota la luz del escritorio?",
        "Nexa, ¿está prendida la luz del escritorio o apagada?",
        "Nexa, ¿está prendida la luz del escritorio y la del living?",
        "Nexa, qué brillo tiene la luz",
    ] {
        assert_eq!(question(&router, invalid), None, "{invalid}");
    }
    for (first, second) in [
        ("Nexa decime la hora", "Nexa como esta la luz"),
        (
            "Nexa como esta la luz",
            "Nexa como esta la luz del escritorio",
        ),
        ("Nexa como esta la luz", "Nexa como estan las luces"),
        (
            "Nexa ¿está prendida la luz del escritorio?",
            "Nexa ¿está apagada la luz del escritorio?",
        ),
    ] {
        let a = question(&router, first);
        let b = question(&router, second);
        assert!(a.is_some() && b.is_some());
        assert_eq!(same_question(a, b), None);
    }
}

#[test]
#[ignore = "pinned native synthetic tune experiment only"]
fn evaluate_tune_queries() -> Result<(), &'static str> {
    let result = evidence::measure()?;
    println!("{result}");
    Ok(())
}
