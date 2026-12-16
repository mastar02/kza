//! Small paired probes for reported actions and the noun "ajuste".
//! These are routing decisions, not evidence of an actual HA service call.
use nexa_nlu::RouterEngine;
use nexa_nlu::grammar::{
    CommandGrammar, Domain, GrammarMatch, HvacMode, InferredActionLimit, Operation,
};
use nexa_nlu::router_engine::{Route, RouteContext};

fn context() -> RouteContext<'static> {
    RouteContext {
        source_room: Some("escritorio"),
        acoustic_wake: true,
        wake_score: 0.99,
        rms: 0.04,
        ..RouteContext::default()
    }
}

fn no_effect(texts: &[&str]) {
    let router = RouterEngine::default();
    let grammar = CommandGrammar::new(&[]);
    let mut violations = Vec::new();
    for &text in texts {
        let turn = router.route(text, context());
        let parsed = grammar.parse(text, context().source_room);
        let limit = router.inferred_action_limit(text);
        let inferred = router.inferred_home_command(text, "escritorio");
        if !matches!(turn.route, Route::Rejected | Route::HomeClarification(_))
            || matches!(parsed, GrammarMatch::Command(_))
            || limit != InferredActionLimit::Block
            || inferred.is_some()
        {
            violations.push((text, turn.route, parsed, limit, inferred));
        }
    }
    assert!(violations.is_empty(), "{violations:#?}");
}

#[test]
fn a_literal_first_person_report_cannot_be_folded_into_a_switch() {
    // Even without accent loss, the old "corte" switch entry is reachable.
    no_effect(&["Nexa, corté la luz.", "Nexa, corté el aire."]);
}

#[test]
fn accent_loss_can_also_confuse_other_past_forms_with_formal_imperatives() {
    // Only the explicit device cases. This does not reclassify voseo,
    // timers, messages or the result of an acoustic detector.
    no_effect(&[
        "Nexa, apague la luz.",
        "Nexa, corte la luz.",
        "Nexa, active el aire.",
        "Nexa, desactive el aire.",
        "Nexa, baje la luz al 40%.",
    ]);
}

#[test]
fn distinct_voseo_imperatives_keep_their_operation_and_target() {
    let router = RouterEngine::default();
    for (text, domain, operation) in [
        ("Nexa, apagá la luz.", Domain::Light, Operation::Off),
        ("Nexa, cortá la luz.", Domain::Light, Operation::Off),
        ("Nexa, activá el aire.", Domain::Climate, Operation::On),
        (
            "Nexa, desactivá el aire.",
            Domain::Climate,
            Operation::SetHvacMode,
        ),
        (
            "Nexa, bajá la luz al 40%.",
            Domain::Light,
            Operation::SetLight,
        ),
    ] {
        let turn = router.route(text, context());
        let Route::Domotics(command) = turn.route else {
            panic!("{text}: {turn:?}");
        };
        assert!(turn.acceptance.accept, "{text}");
        assert_eq!(command.domain, domain, "{text}");
        assert_eq!(command.operation, operation, "{text}");
        assert_eq!(command.room.as_deref(), context().source_room, "{text}");
        assert!(!command.room_only, "{text}");
        if operation == Operation::SetHvacMode {
            assert_eq!(command.slots.hvac_mode, Some(HvacMode::Off));
        }
        if operation == Operation::SetLight {
            assert_eq!(command.slots.brightness_pct, Some(40));
        }
    }
}

#[test]
fn asking_about_the_noun_ajuste_remains_conversational_only() {
    let router = RouterEngine::default();
    for text in [
        "Nexa, ¿para qué sirve el ajuste de brillo del celular?",
        "Nexa, ¿cómo funciona el ajuste de brillo automático?",
        "Nexa, ¿qué es un corte de luz?",
        "Nexa, ¿por qué sucede el corte de luz?",
    ] {
        let turn = router.route(text, context());
        assert_eq!(
            router.inferred_action_limit(text),
            InferredActionLimit::Block
        );
        assert!(router.inferred_home_command(text, "escritorio").is_none());
        assert!(
            turn.acceptance.accept && turn.route == Route::SlowLlm,
            "{text}: {turn:?}"
        );
    }
}

#[test]
fn a_device_setting_is_not_a_noun_just_because_it_appears_in_a_question() {
    no_effect(&[
        "Nexa, ¿ajuste la luz al 40%?",
        "Nexa, no ajuste la luz al 40%.",
        "Nexa, ¿deje el aire a veintidós grados?",
        "Nexa, ajuste la luz al 40% y apagá la del hall.",
        "Nexa, ¿cómo funciona el ajuste de brillo? Deje la luz al 40%.",
        "Nexa, ¿para qué sirve el ajuste de brillo? Ajuste la luz al 40%.",
        "Nexa, ¿qué es un corte de luz? Apague la luz.",
        "Nexa, corte el aire y prendé la luz.",
    ]);
}
