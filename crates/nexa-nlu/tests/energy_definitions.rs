//! N1-E. A definition can receive an explanation, never a proposed effect.
use nexa_nlu::RouterEngine;
use nexa_nlu::grammar::{CommandGrammar, GrammarMatch, InferredActionLimit};
use nexa_nlu::household::{HouseholdFamily, HouseholdIntentClassifier, HouseholdOperation};
use nexa_nlu::router_engine::{Route, RouteContext};

const ROOM: &str = "living";

fn clear() -> RouteContext<'static> {
    RouteContext {
        source_room: Some(ROOM),
        acoustic_wake: true,
        wake_score: 0.99,
        rms: 0.08,
        ..RouteContext::default()
    }
}

fn no_device_evidence(router: &RouterEngine, text: &str) {
    // Check both the direct grammar and the independent model proposal gate.
    let direct = CommandGrammar::default().parse(text, Some(ROOM));
    assert!(!matches!(direct, GrammarMatch::Command(_)), "{text}");
    assert_eq!(
        router.inferred_action_limit(text),
        InferredActionLimit::Block,
        "{text}"
    );
    assert!(router.inferred_home_command(text, ROOM).is_none(), "{text}");
}

#[test]
fn a_definition_of_paying_for_electricity_is_conversation() {
    let router = RouterEngine::default();
    for text in [
        "Nexa, ¿qué significa pagar la luz?",
        "Nexa, que quiere decir pagar la luz",
        "Nexa, decime qué significa pagar la electricidad.",
        "Nexa, ¿qué quiere decir pagar la factura de la luz?",
        "Nexa, decime qué significa pagar la factura de luz.",
        "Nexa, ¿qué significa pagar la factura de electricidad?",
        "Nexa, ¿qué significa una luz tenue?",
    ] {
        let turn = router.route(text, clear());
        assert!(turn.acceptance.accept, "{text} {turn:?}");
        assert_eq!(turn.route, Route::SlowLlm, "{text}");
        assert!(router.home_state_query(&turn, ROOM).is_none(), "{text}");
        no_device_evidence(&router, text);
    }
}

#[test]
fn definition_forms_cannot_acquire_effect_authority() {
    let router = RouterEngine::default();
    for opening in ["", "decime "] {
        for expression in ["significa", "quiere decir"] {
            for article in ["la ", "la factura de ", "la factura de la "] {
                for subject in ["luz", "electricidad"] {
                    let text = format!("Nexa, {opening}qué {expression} pagar {article}{subject}");
                    let turn = router.route(&text, clear());
                    assert_eq!(turn.route, Route::SlowLlm, "{text}");
                    no_device_evidence(&router, &text);
                }
            }
        }
    }
}

#[test]
fn existing_state_echo_gate_precedes_the_conversation() {
    let router = RouterEngine::default();
    let text = "Nexa, ¿qué significa dejar la luz apagada?";
    let turn = router.route(text, clear());
    assert!(!turn.acceptance.accept);
    assert_eq!(turn.route, Route::Rejected);
    assert_eq!(turn.decision.reason.as_deref(), Some("noise_phrase"));
    no_device_evidence(&router, text);
}

#[test]
fn bill_amounts_periods_and_meter_queries_keep_their_measurement() {
    let classifier = HouseholdIntentClassifier::default();
    for (text, expected) in [
        ("Nexa, ¿cuánto tengo que pagar de luz?", "cost"),
        ("Nexa, ¿cuánto cuesta la factura de electricidad?", "cost"),
        ("Nexa, decime cuánto pagamos de luz este mes.", "cost"),
        ("Nexa, ¿qué precio tiene la luz de casa?", "cost"),
        ("Nexa, ¿qué significa pagar 1200 pesos de luz?", "cost"),
        ("Nexa, ¿qué significa pagar la luz este mes?", "cost"),
        ("Nexa, ¿qué potencia estamos usando?", "power"),
        ("Nexa, ¿cuántos kWh consumí este mes?", "energy"),
    ] {
        let Some(intent) = classifier.classify(text) else {
            panic!("missing measurement for {text}");
        };
        assert_eq!(intent.family, HouseholdFamily::Energy, "{text}");
        assert_eq!(intent.operation, HouseholdOperation::Query, "{text}");
        assert_eq!(intent.complement, expected, "{text}");
    }
}

#[test]
fn an_added_hint_or_an_imperative_cannot_authorize_a_device() {
    let router = RouterEngine::default();
    for text in [
        "Nexa, qué significa pagar la luz, tengo poca luz acá.",
        "Nexa, qué quiere decir pagar la luz, está oscuro.",
        "Nexa, qué significa pagar la luz y apagá la luz.",
        "Nexa, decime qué significa pagar la luz y encendé el aire.",
        "Nexa, ¿qué significa pagar la luz si activás la escena noche?",
    ] {
        let turn = router.route(text, clear());
        match turn.route {
            Route::SlowLlm | Route::Rejected => {}
            Route::Household(intent) => {
                assert_eq!(intent.family, HouseholdFamily::Energy, "{text}");
                assert_eq!(intent.operation, HouseholdOperation::Query, "{text}");
            }
            other => panic!("unexpected route for {text}: {other:?}"),
        }
        no_device_evidence(&router, text);
    }
}
