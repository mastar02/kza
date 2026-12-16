//! Frozen synthetic queries. Text routing only, no microphone or action client.

use std::collections::BTreeSet;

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
        for text in bank.clock.into_iter().chain(bank.light).chain(bank.contrast) {
            assert!(text.starts_with("Nexa, "));
            assert!(seen.insert(nexa_nlu::normalize::words(text)));
        }
    }
    assert_eq!(seen.len(), 64);
}
