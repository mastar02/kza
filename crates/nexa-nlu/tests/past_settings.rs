//! A missing accent in a reported setting must not turn it into a request.
use nexa_nlu::RouterEngine;
use nexa_nlu::gate::GateReason;
use nexa_nlu::grammar::{
    CommandGrammar, GrammarBlock, GrammarMatch, InferredActionLimit, Operation,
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

#[test]
fn reported_settings_have_no_automatic_or_model_route_after_accent_loss() {
    let router = RouterEngine::default();
    let grammar = CommandGrammar::new(&[]);
    let mut leaks = Vec::new();
    for verb in [
        "dejé",
        "deje",
        "ajusté",
        "ajuste",
        "cambié",
        "cambie",
        "configuré",
        "configure",
    ] {
        for object in [
            "la luz al 40%",
            "la luz al cuarenta por ciento",
            "las luces del living al 12 %",
            "la luz amarilla",
            "el brillo al 35%",
            "el aire a 22 grados",
            "lámparas al 40%",
            "persiana de la cocina al 40%",
            "termostato a 23 grados",
            "extractor al 60 por ciento",
            "ayer la radio al 50%",
        ] {
            for text in [
                format!("Nexa, {verb} {object}."),
                format!("NEXA... {verb} {object}!").to_uppercase(),
                format!("Nexa, buenos días, {verb} {object}."),
                format!("Nexa, {verb} {object} y apagá la luz del hall."),
                format!("Nexa, prendé la luz del living y {verb} {object}."),
            ] {
                let turn = router.route(&text, context());
                if turn.acceptance.accept
                    || !matches!(turn.route, Route::Rejected)
                    || turn.acceptance.reason != GateReason::NonImmediate(GrammarBlock::Past)
                    || !matches!(
                        grammar.parse(&text, Some("escritorio")),
                        GrammarMatch::Blocked(GrammarBlock::Past)
                    )
                    || router.inferred_action_limit(&text) != InferredActionLimit::Block
                    || router.inferred_home_command(&text, "escritorio").is_some()
                {
                    leaks.push((text, turn.acceptance.reason));
                }
            }
        }
    }
    assert!(
        leaks.is_empty(),
        "{} cases, first {:?}",
        leaks.len(),
        leaks.first()
    );
}

#[test]
fn unambiguous_setting_imperatives_preserve_the_requested_brightness() {
    let router = RouterEngine::default();
    for verb in [
        "poné",
        "pone",
        "pon",
        "dejá",
        "deja",
        "ajustá",
        "ajusta",
        "cambiá",
        "configurá",
    ] {
        for pct in [1, 40, 100] {
            let text = format!("Nexa, {verb} la luz al {pct}%.");
            let turn = router.route(&text, context());
            let Route::Domotics(command) = turn.route else {
                panic!("{text}: {turn:?}")
            };
            assert!(turn.acceptance.accept, "{text}");
            assert_eq!(command.operation, Operation::SetLight, "{text}");
            assert_eq!(command.slots.brightness_pct, Some(pct), "{text}");
        }
    }
}
