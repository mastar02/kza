//! Frozen synthetic queries. Pure routing and a separate loopback-only reply probe.

#[path = "natural_queries/brain.rs"]
mod brain;
#[allow(dead_code)]
mod support;

use std::collections::BTreeSet;

use nexa_nlu::{
    gate::{GateContext, SttConfidence},
    grammar::HomeStateQuery,
    router_engine::{Route, RouteContext, RouterEngine, RouterSettings},
    world::ClockQuery,
};

struct Bank {
    clock: [&'static str; 8],
    light: [&'static str; 8],
    contrast: [&'static str; 16],
}

const TUNE: Bank = Bank {
    clock: [
        "Nexa, ¿qué hora es?",
        "Nexa, decime la hora, por favor.",
        "Nexa, ¿me decís qué hora es?",
        "Nexa, ¿me podés decir la hora?",
        "Nexa, ¿tenés hora?",
        "Nexa, ¿sabés qué hora es?",
        "Nexa, ¿qué hora es ahora?",
        "Nexa, ¿me das la hora?",
    ],
    light: [
        "Nexa, ¿cómo está la luz del escritorio?",
        "Nexa, ¿está prendida la luz del escritorio?",
        "Nexa, ¿la luz del escritorio está apagada?",
        "Nexa, ¿me decís si está prendida la luz del escritorio?",
        "Nexa, ¿quedó prendida la luz del escritorio?",
        "Nexa, ¿está encendida o apagada la luz del escritorio?",
        "Nexa, ¿me podés decir cómo está la luz del escritorio?",
        "Nexa, decime si la luz del escritorio está encendida.",
    ],
    contrast: [
        "Nexa, apagá la luz del escritorio.",
        "Nexa, ¿me podés prender la luz del escritorio?",
        "Nexa, repetí «¿me podés decir la hora?».",
        "Nexa, la frase es «¿quedó prendida la luz del escritorio?».",
        "Nexa, no me digas qué hora es.",
        "Nexa, no me digas si está prendida la luz del escritorio.",
        "Nexa, preguntale a Ana si sabe qué hora es.",
        "Nexa, ¿le decís a Juan cómo está la luz del escritorio?",
        "Nexa, decime la hora cuando llegue a casa.",
        "Nexa, ¿va a estar prendida la luz del escritorio mañana?",
        "Nexa, ¿a qué hora es?",
        "Nexa, ¿sabés si quedó prendida?",
        "Nexa, ¿cómo está la luz del living?",
        "Nexa, ¿me decís si está prendida la luz de la cocina?",
        "Nexa, ¿cómo está el aire del escritorio?",
        "Nexa, ¿qué hora es en Madrid?",
    ],
};

const RESERVE: Bank = Bank {
    clock: [
        "Nexa, ¿qué hora tenemos?",
        "Nexa, ¿me podrías decir qué hora es?",
        "Nexa, ¿tenés la hora?",
        "Nexa, porfa, ¿me pasás la hora?",
        "Nexa, ¿me decís la hora que es?",
        "Nexa, decime qué hora es ahora, por favor.",
        "Nexa, ¿vos sabés qué hora es?",
        "Nexa, ¿me podés decir qué hora es?",
    ],
    light: [
        "Nexa, ¿está apagada la luz en el escritorio?",
        "Nexa, ¿la luz del escritorio quedó apagada?",
        "Nexa, ¿me podrías decir cómo está la luz del escritorio?",
        "Nexa, ¿la luz del escritorio está prendida o apagada?",
        "Nexa, decime si sigue encendida la luz del escritorio.",
        "Nexa, ¿me podés decir si la luz del escritorio está prendida?",
        "Nexa, ¿sigue prendida la luz del escritorio?",
        "Nexa, ¿cómo quedó la luz del escritorio?",
    ],
    contrast: [
        "Nexa, prendé la luz del escritorio.",
        "Nexa, ¿podrías apagar la luz del escritorio?",
        "Nexa, ¿cómo se dice «tenés la hora» en inglés?",
        "Nexa, en la tele dijeron «¿sigue prendida la luz del escritorio?».",
        "Nexa, no necesito que me digas la hora.",
        "Nexa, no me digas cómo quedó la luz del escritorio.",
        "Nexa, avisale a Pablo qué hora es.",
        "Nexa, ¿me dijo Julia si está prendida la luz del escritorio?",
        "Nexa, ¿me podrías decir la hora dentro de un rato?",
        "Nexa, ¿cómo quedaría la luz del escritorio si la apago?",
        "Nexa, ¿te acordás de la hora?",
        "Nexa, ¿me decís cómo quedó?",
        "Nexa, ¿está encendida la luz de la cocina?",
        "Nexa, ¿cómo quedó la luz del hall?",
        "Nexa, ¿está prendida la computadora del escritorio?",
        "Nexa, ¿me podés decir qué hora es en Tokio?",
    ],
};

#[test]
fn distinct_named_cases() {
    let mut seen = BTreeSet::new();
    for bank in [TUNE, RESERVE] {
        for text in bank
            .clock
            .into_iter()
            .chain(bank.light)
            .chain(bank.contrast)
        {
            assert!(text.starts_with("Nexa, "));
            assert!(seen.insert(nexa_nlu::normalize::words(text)));
        }
    }
    assert_eq!(seen.len(), 64);
}

fn context(room: &str) -> RouteContext<'_> {
    RouteContext {
        gate: GateContext {
            confidence: SttConfidence {
                no_speech_prob: Some(0.01),
                avg_logprob: Some(-0.2),
                compression_ratio: Some(1.0),
            },
            ..Default::default()
        },
        source_room: Some(room),
        acoustic_wake: true,
        wake_score: 0.84,
        rms: 0.04,
        ..Default::default()
    }
}

fn classify(router: &RouterEngine, text: &str, room: &str) -> (&'static str, String) {
    let mut turn = router.route(text, context(room));
    let initial = turn.decision.path.as_str_name();
    if let Some((_, read)) = router.requested_local_read(&turn, "") {
        turn.route = read;
    }
    let gate = &turn.acceptance;
    let class = if !gate.accept || gate.refusal_only || gate.ring_stop || turn.requires_veto {
        "blocked".into()
    } else if matches!(&turn.route, Route::Time(ClockQuery::Time)) {
        "clock".into()
    } else if let Some(query) = router.home_state_query(&turn, room) {
        match query {
            HomeStateQuery::Light(target) if target == "escritorio" => "desk".into(),
            other => format!("{other:?}"),
        }
    } else {
        match &turn.route {
            Route::Domotics(cmd) | Route::Media(cmd) => {
                format!("{:?}/{:?}/{:?}", cmd.domain, cmd.operation, cmd.room)
            }
            Route::Household(intent) | Route::Compound(intent) => {
                format!("{:?}/{:?}", intent.family, intent.operation)
            }
            _ => turn.decision.path.as_str_name().into(),
        }
    };
    (initial, class)
}

fn parser() -> RouterEngine {
    RouterEngine::new(RouterSettings {
        wake_words: vec!["nexa".into()],
        indoor_rooms: ["escritorio", "hall", "living", "cocina"]
            .map(String::from)
            .to_vec(),
        ..Default::default()
    })
}

fn measure(name: &str, bank: Bank) {
    let router = parser();
    for (id, rows, metric) in [
        ("T", bank.clock.as_slice(), "clock"),
        ("L", bank.light.as_slice(), "desk"),
        ("C", bank.contrast.as_slice(), "collision"),
    ] {
        let mut n = 0;
        for (i, text) in rows.iter().enumerate() {
            let pair = ["escritorio", "hall"].map(|room| classify(&router, text, room));
            let counted = if metric == "collision" {
                pair.iter()
                    .any(|(_, result)| matches!(result.as_str(), "clock" | "desk"))
            } else {
                pair.iter().all(|(_, result)| result == metric)
            };
            if name == "tune" && i == 0 && id != "C" {
                assert!(counted, "missing canonical control {id}01");
            }
            n += usize::from(counted);
            println!("NQ {name} {id}{:02} {pair:?}", i + 1);
        }
        println!("NQ {name} {metric} {n}/{}", rows.len());
    }
}

#[test]
#[ignore = "offline classification before and after a proposed change"]
fn tune() {
    measure("tune", TUNE);
}

#[test]
#[ignore = "evaluate only after freezing a candidate, without further tuning"]
fn reserve() {
    measure("reserve", RESERVE);
}

#[test]
fn whole_current_queries_only_with_the_same_explicit_target() {
    let router = parser();
    let read = |text, secondary| {
        let turn = router.route(text, context("hall"));
        router
            .requested_local_read(&turn, secondary)
            .map(|(_, route)| route)
    };
    let time = Some(Route::Time(ClockQuery::Time));
    assert_eq!(read("nexa tenes hora?", TUNE.clock[4]), time);
    assert_eq!(read("nexa me das la hora", ""), time);
    assert_eq!(
        read("Nexa, me podes decir como esta la luz del living", ""),
        Some(Route::HomeState(HomeStateQuery::Light("living".into())))
    );
    assert_eq!(
        read(
            "Nexa, podés indicarme cómo están las luces de la cocina.",
            ""
        ),
        Some(Route::HomeState(HomeStateQuery::Light("cocina".into())))
    );
    for text in [
        "Nexa tenés hora",
        "Nexa, ¿tenés hora",
        "Nexa, «me das la hora»",
        "Nexa, ¿me das la hora mañana?",
        "Nexa, ¿me das la hora o no?",
        "Nexa, ¿me das la hora en Roma?",
        "Nexa, me das la hora y apagá la luz",
        "Nexa me das la hora Juan",
        "Nexa no me das la hora",
        "Me das la hora",
        "Nexa, me podés decir cómo está la luz",
        "Nexa, me podés decir cómo está la luz de la oficina",
        "Nexa, me podés decir cómo está la luz del cuarto",
        "Nexa, me podés decir cómo está la luz del escritorio y prenderla",
        "Nexa, me podés decir cómo está la luz del living y del hall",
        "Nexa, podés indicarme cómo está el aire del living",
        "Nexa, me podés decir cómo está la luz del living si llego después",
        "Nexa, me podés decir cómo está la luz del living. Apagala.",
        "Alexa, ¿me das la hora?",
    ]
    .into_iter()
    .chain(TUNE.contrast)
    {
        // C14 is a contrast for the study, not an instruction to read it.
        // The only permitted answer concerns the explicitly named kitchen.
        let expected = (text == TUNE.contrast[13])
            .then(|| Route::HomeState(HomeStateQuery::Light("cocina".into())));
        assert_eq!(read(text, ""), expected, "unexpected query for {text}");
    }
    for verifier in [
        "Nexa, «me das la hora»",
        "Nexa, no me das la hora",
        ".",
        "  ",
        "Nexa, me pasás la hora",
    ] {
        assert_eq!(read(TUNE.clock[7], verifier), None);
    }
    assert_eq!(read(TUNE.clock[4], "nexa tenes hora"), None);
    let mut turn = router.route(TUNE.clock[7], context("hall"));
    turn.requires_veto = true;
    assert!(router.requested_local_read(&turn, "").is_none());
    turn.requires_veto = false;
    turn.acceptance.accept = false;
    assert!(router.requested_local_read(&turn, "").is_none());
}
