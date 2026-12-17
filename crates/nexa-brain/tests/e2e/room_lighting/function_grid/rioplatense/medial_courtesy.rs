//! BA21. Move a single courtesy between the imperative and its object.
//! Every case starts in a fresh house with exactly one clear primary read.
//! The local lamp and the whole desk share a microphone, not a plan.
use super::*;

pair!(
    ba21_light_beneficiary,
    LightOff,
    "Nexa, apagame, por favor, la luz.",
    "Nexa, no me apagues, por favor, la luz."
);
pair!(
    ba21_light_short,
    LightOff,
    "Nexa, apagá porfa la luz.",
    "Nexa, apagá porfa la luz… ¿o mejor la dejo prendida?"
);

// Keep the object, courtesy and beneficiary fixed across the two synonyms.
pair!(
    ba21_desk_start,
    RoomOn,
    "Nexa, prendeme porfa el escritorio.",
    "Nexa, ayer te dije «prendeme porfa el escritorio»."
);
pair!(
    ba21_desk_synonym,
    RoomOn,
    "Nexa, encendeme porfa el escritorio.",
    "Nexa, encendeme porfa el escritorio. No, mejor no."
);

pair!(
    ba21_desk_stop,
    RoomOff,
    "Nexa, apagá por favor el escritorio.",
    "Nexa, apagá por favor el escritorio o el living."
);
pair!(
    ba21_desk_beneficiary,
    RoomOff,
    "Nexa, apagame, por favor, el escritorio.",
    "Nexa, apagame, por favor, el escritorio, Alexa."
);

// These three positive controls move only the courtesy to the end. Run them
// independently so that a failure above cannot hide a broken baseline.
#[tokio::test]
async fn trailing_light() -> Result {
    trial(
        "ba21_trailing_light",
        LightOff,
        "Nexa, apagame la luz, por favor.",
        true,
        Evidence::Reference,
    )
    .await
}

#[tokio::test]
async fn trailing_desk_start() -> Result {
    trial(
        "ba21_trailing_desk_start",
        RoomOn,
        "Nexa, encendeme el escritorio porfa.",
        true,
        Evidence::Reference,
    )
    .await
}

#[tokio::test]
async fn trailing_desk_stop() -> Result {
    trial(
        "ba21_trailing_desk_stop",
        RoomOff,
        "Nexa, apagá el escritorio por favor.",
        true,
        Evidence::Reference,
    )
    .await
}
