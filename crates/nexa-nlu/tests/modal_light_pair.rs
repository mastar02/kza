//! Check recognition only. Brain must still verify both readings, the
//! acoustic evidence, the quiet tail and the permissions before dispatch.
use nexa_nlu::RouterEngine;
use nexa_nlu::grammar::{Domain, Operation, Slots};
use nexa_nlu::router_engine::{Route, RouteContext};

fn context() -> RouteContext<'static> {
    RouteContext {
        source_room: Some("living"),
        acoustic_wake: true,
        wake_score: 0.99,
        rms: 0.08,
        ..RouteContext::default()
    }
}

fn pair(router: &RouterEngine, text: &str, expected: [(&str, Operation); 2]) {
    let turn = router.route(text, context());
    let Route::Compound(plan) = &turn.route else {
        panic!("{text}: {turn:?}");
    };
    assert!(
        turn.acceptance.accept && turn.requires_veto,
        "{text}: {turn:?}"
    );
    // An earlier split rule must never capture two complete infinitives
    // as a regular R5 and lose the mandatory corroboration marker.
    assert!(plan.is_modal_light_pair(), "{text}: {plan:?}");
    assert_eq!(plan.parts.len(), 2, "{text}");
    for (part, (room, operation)) in plan.parts.iter().zip(expected) {
        let Some(cmd) = &part.command else {
            panic!("{text}: {part:?}");
        };
        assert!(part.intent.is_none() && !part.security_refusal, "{text}");
        assert_eq!(cmd.domain, Domain::Light, "{text}");
        assert_eq!(cmd.room.as_deref(), Some(room), "{text}");
        assert_eq!(cmd.operation, operation, "{text}");
        assert!(!cmd.room_only, "{text}");
        assert_eq!(cmd.slots, Slots::default(), "{text}");
    }
}

#[test]
fn explicit_room_pairs_keep_their_own_order_and_marker() {
    let router = RouterEngine::default();
    let rooms = [
        ("living", "del living"),
        ("hall", "del hall"),
        ("escritorio", "del escritorio"),
        ("cocina", "de la cocina"),
    ];
    let verbs = [
        ("apagar", Operation::Off),
        ("prender", Operation::On),
        ("encender", Operation::On),
    ];
    for (first, left) in rooms {
        for (second, right) in rooms {
            if first == second {
                continue;
            }
            for (verb, op) in verbs {
                for (next, other) in verbs {
                    let text =
                        format!("Nexa, ¿podés {verb} la luz {left} y {next} las luces {right}?");
                    pair(&router, &text, [(first, op), (second, other)]);
                }
            }
        }
    }
}

#[test]
fn complete_clauses_keep_the_marker_across_recognizer_punctuation() {
    let router = RouterEngine::default();
    for (head, end) in [
        ("Nexa, ¿podés", "?"),
        ("Nexa ¿podrías", ""),
        ("Nexa, podes", "."),
        ("Nexa podrias", "?"),
        ("NEXA, ¿PODE\u{301}S", ""),
    ] {
        let text = format!("{head} apagar las luces y encender la luz del hall{end}");
        pair(
            &router,
            &text,
            [("living", Operation::Off), ("hall", Operation::On)],
        );
    }
}

#[test]
fn existing_imperative_and_shared_target_plans_stay_on_their_own_route() {
    let router = RouterEngine::default();
    for text in [
        "Nexa, apagá la luz del hall y prendé la luz.",
        "Nexa, ¿podés apagar la luz del hall y del living?",
    ] {
        let turn = router.route(text, context());
        let Route::Compound(plan) = turn.route else {
            panic!("{text}: {turn:?}");
        };
        assert!(!plan.is_modal_light_pair(), "{text}");
        assert_eq!(plan.parts.len(), 2, "{text}");
    }
}

#[test]
fn invalid_evidence_cannot_fall_back_to_an_ordinary_device_plan() {
    let router = RouterEngine::default();
    for text in [
        "¿Podés apagar la luz del hall y prender la luz?",
        "Nesa, ¿podés apagar la luz del hall y prender la luz?",
        "Nexa, podés apagar la luz del pasillo y prender la luz.",
        "Nexa, ¿podés apagar la luz del hall y prender la luz del cuarto?",
        "Nexa, ¿podés apagar la luz del living y prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y no prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y prendé la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz.",
        "Nexa, ¿podés? ¿Apagar la luz del hall y prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y ¿prender la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz？",
        "Nexa, ¿podés apagar la luz del hall y prender la luz⁇",
        "Nexa, ¿podés apagar la luz del hall y 'prender la luz'?",
        "Nexa, ¿podés apagar la luz del hall y ＇prender la luz＇?",
        "Nexa, ¿podés apagar la luz del hall y prender’la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender'la luz?",
        "Nexa, ¿podés apagar la luz del hall y prender la luz del hall?",
    ] {
        let turn = router.route(text, context());
        assert!(
            !matches!(turn.route, Route::Compound(_) | Route::Domotics(_)),
            "{text}: {turn:?}"
        );
        assert!(
            router.inferred_home_command(text, "living").is_none(),
            "{text}"
        );
    }
}
