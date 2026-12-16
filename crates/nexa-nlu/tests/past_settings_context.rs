//! Test device intent at the NLU boundary. Chat admission alone says
//! nothing about whether a proposed operation can be corroborated.
use nexa_nlu::RouterEngine;
use nexa_nlu::grammar::{CommandGrammar, Domain, GrammarMatch, InferredActionLimit, Operation};
use nexa_nlu::router_engine::{Route, RouteContext};

const ROOM: &str = "escritorio";

fn context() -> RouteContext<'static> {
    RouteContext {
        source_room: Some(ROOM),
        acoustic_wake: true,
        wake_score: 0.99,
        rms: 0.04,
        ..RouteContext::default()
    }
}

#[test]
fn reported_or_unspecified_settings_supply_no_device_intent() {
    let router = RouterEngine::default();
    let grammar = CommandGrammar::default();
    for text in [
        "Nexa, la deje prendida.",
        "Nexa, lo deje apagado.",
        "Nexa, deje todo en 22 grados.",
        "Nexa, lo cambie a modo calor.",
        "Nexa, ajuste al cuarenta porciento.",
        "Nexa, configure la escena noche.",
        "Nexa, me deje la del hall.",
        "Nexa, poné el ajuste al 40%.",
    ] {
        let turn = router.route(text, context());
        let parsed = grammar.parse(text, Some(ROOM));
        assert!(
            !matches!(parsed, GrammarMatch::Command(_)),
            "{text}: {parsed:?}"
        );
        assert!(
            !matches!(
                turn.route,
                Route::Domotics(_) | Route::Media(_) | Route::Compound(_) | Route::Household(_)
            ),
            "{text}: {turn:?}"
        );
        // Mirror both model pathways in Brain::may_propose_effect. Standard
        // still needs a complete independently parsed operation. A local
        // light hint could instead authorize ON without such an operation.
        let limit = router.inferred_action_limit(text);
        let inferred = router.inferred_home_command(text, ROOM);
        assert_ne!(limit, InferredActionLimit::LocalLightOn, "{text}");
        assert!(inferred.is_none(), "{text}: {limit:?} {inferred:?}");
    }
}

#[test]
fn an_explicit_scene_imperative_still_has_the_same_typed_target() {
    let text = "Nexa, activá la escena noche.";
    let router = RouterEngine::default();
    let turn = router.route(text, context());
    let Route::Domotics(command) = &turn.route else {
        panic!("{turn:?}");
    };
    assert!(turn.acceptance.accept);
    assert_eq!(command.domain, Domain::Scene);
    assert_eq!(command.operation, Operation::ActivateScene);
    assert_eq!(command.target, "noche");
    assert_eq!(
        router.inferred_action_limit(text),
        InferredActionLimit::Standard
    );
    assert_eq!(
        router.inferred_home_command(text, ROOM).as_ref(),
        Some(command)
    );
}
