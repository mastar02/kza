//! BA28. Direct primary in the desk room, strong wake, quiet tail, one
//! granted lamp. Even the model double offers the requested switch if called.
//! The bare imperative is a command, but an interrogative needs the actual
//! beneficiary. Keep past reports, withdrawals and missing evidence inert.

use super::*;

const PAUSED: &str = "Nexa. ¿Me apagás la luz, por favor?";
const FRONTED: &str = "Nexa, por favor, ¿me encendés la luz?";

// Isolate a transcribed pause after the name from a change of mood.
case!(plain_off, "Nexa. Apagá la luz.", LightOff, Unique, Act);
case!(
    comma_off,
    "Nexa, ¿me apagás la luz, por favor?",
    LightOff,
    Unique,
    Act
);
case!(
    past,
    "Nexa. Me apagó la luz.",
    LightOff,
    Unique,
    Silent("non_immediate:past_action")
);
case!(
    imperative_question,
    "Nexa. ¿Apagá la luz, por favor?",
    LightOff,
    Unique,
    Veto
);
case!(
    withdrawn_off,
    "Nexa. ¿Me apagás la luz, por favor? No, mejor no.",
    LightOff,
    Unique,
    Silent("non_immediate:negation")
);
case!(unverified_off, PAUSED, LightOff, MissingVerifier, Veto);

// Moving the courtesy cannot compensate for a missing verifier or a veto.
case!(
    closing_on,
    "Nexa, ¿me encendés la luz, por favor?",
    LightOn,
    Unique,
    Act
);
case!(
    negated_on,
    "Nexa, por favor, no me enciendas la luz.",
    LightOn,
    Unique,
    NoChange
);
case!(unverified_on, FRONTED, LightOn, MissingVerifier, Veto);

// Same house, wake and beneficiary as comma_off and closing_on. Only
// punctuation after the name or the position of "por favor" changes.
case!(pause_off, PAUSED, LightOff, Unique, Act);
case!(opening_on, FRONTED, LightOn, Unique, Act);
