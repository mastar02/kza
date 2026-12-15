//! Wording may change the order of the adjective, never the typed intent.
use nexa_nlu::{
    RouterEngine,
    grammar::{CommandGrammar, Domain, GrammarMatch, Operation, has_preposed_light_color},
    router_engine::{Route, RouteContext},
};

fn direct() -> RouteContext<'static> {
    RouteContext {
        acoustic_wake: true,
        source_room: Some("escritorio"),
        wake_score: 0.82,
        rms: 0.04,
        ..Default::default()
    }
}

#[test]
fn preposed_color_verifier_consumes_only_a_complete_folded_body() {
    for body in [
        "pone amarilla la luz",
        "poneme amarillas las luces de la cocina",
        "pon azules las luces del hall",
        "pone verdes las luces en el escritorio",
        "pone violetas las luces del living",
    ] {
        assert!(has_preposed_light_color(body), "{body}");
        let GrammarMatch::Command(cmd) = CommandGrammar::default().parse(body, None) else {
            panic!("{body}")
        };
        assert!(cmd.slots.rgb_color.is_some());
        assert_eq!(cmd.operation, Operation::SetLight);
    }
    for body in [
        "nexa pone amarilla la luz",
        "alexa pone amarilla la luz",
        "next up, pone amarilla la luz",
        "pone amarilla la luz alexa",
        "pone amarilla la luz del escritorio y del living",
        "pone amarillo la luz",
        "pone azuls las luces",
        "pone amarillas la luz",
        "pone amarilla las luces",
        "pone negras las luces",
        "pone amarilla la luz roja",
        "pone amarilla la luz al 50%",
        "pone calida la luz",
        "pone amarilla la luz de la oficina azul",
        "apaga amarilla la luz",
        "si llueve pone amarilla la luz",
    ] {
        assert!(!has_preposed_light_color(body), "{body}");
    }
}

#[test]
fn preposed_color_matches_the_entire_existing_light_command() {
    let router = RouterEngine::default();
    for (front, usual, room, rgb) in [
        (
            "Nexa, poné amarilla la luz",
            "Nexa, poné la luz amarilla",
            "escritorio",
            [255, 255, 0],
        ),
        (
            "Nexa, poné amarillas las luces",
            "Nexa, poné las luces amarillas",
            "escritorio",
            [255, 255, 0],
        ),
        (
            "Nexa, poneme amarilla la luz del living, por favor.",
            "Nexa, poneme la luz amarilla del living",
            "living",
            [255, 255, 0],
        ),
        (
            "Nexa, poné verde la luz de la cocina",
            "Nexa, poné la luz de la cocina verde",
            "cocina",
            [0, 255, 0],
        ),
        (
            "Nexa, poné azules las luces del hall",
            "Nexa, poné las luces del hall en azul",
            "hall",
            [0, 0, 255],
        ),
        (
            "Nexa, poné rojas las luces del living",
            "Nexa, poné las luces del living en rojo",
            "living",
            [255, 0, 0],
        ),
    ] {
        let expected = router.route(usual, direct());
        let got = router.route(front, direct());
        assert_eq!(got.route, expected.route, "{front}");
        assert_eq!(got.requires_veto, expected.requires_veto, "{front}");
        assert_eq!(got.decision.path, expected.decision.path);
        assert!(got.acceptance.accept && !got.requires_veto);
        let Route::Domotics(cmd) = got.route else {
            panic!("{front}")
        };
        assert_eq!(cmd.domain, Domain::Light);
        assert_eq!(cmd.operation, Operation::SetLight);
        assert!(!cmd.room_only);
        assert_eq!(cmd.room.as_deref(), Some(room));
        assert_eq!(cmd.slots.rgb_color, Some(rgb));
        assert_eq!(cmd.slots.brightness_pct, None);
        assert_eq!(cmd.slots.color_temp_kelvin, None);
    }
}

#[test]
fn preposed_color_does_not_bypass_wake_or_room_checks() {
    let router = RouterEngine::default();
    let unnamed = "Poné amarilla la luz";
    let ordinary = router.route(unnamed, RouteContext::default());
    assert!(ordinary.requires_veto || !ordinary.acceptance.accept);
    let mut recovered = router.route(unnamed, direct());
    assert!(!router.restrict_recovered_home(&mut recovered));
    let mut television = direct();
    television.tv_signal = true;
    let addressed = "Nexa, poné amarilla la luz";
    assert!(router.route(addressed, television).requires_veto);
    let GrammarMatch::Command(cmd) = CommandGrammar::default().parse(addressed, None) else {
        panic!("missing local light interpretation")
    };
    assert!(cmd.room.is_none() && cmd.target.is_empty() && !cmd.room_only);
}

#[test]
fn preposed_color_never_guesses_the_setting_or_the_destination() {
    let grammar = CommandGrammar::default();
    for phrase in [
        "Nexa, no pongas amarilla la luz",
        "Dijo que Nexa, poné amarilla la luz",
        "Nexa, «poné amarilla la luz»",
        "Nexa, ¿poné amarilla la luz?",
        "Nexa, poné amarilla y azul la luz",
        "Nexa, poné amarilla la luz roja",
        "Nexa, poné amarilla la luz del living y del hall",
        "Nexa, poné amarillas las luces de la cocina del living",
        "Nexa, poné amarilla la luz del taller",
        "Nexa, poné amarilla la luz de toda la casa",
        "Nexa, poné amarilla el escritorio",
        "Nexa, poné amarilla luz",
        "Nexa, poné amarilla las luces",
        "Nexa, poné amarillas la luz",
        "Nexa, poné negra la luz",
        "Nexa, poné cálida la luz",
        "Nexa, apagá amarilla la luz",
    ] {
        let parsed = grammar.parse(phrase, Some("escritorio"));
        assert!(
            !matches!(parsed, GrammarMatch::Command(_)),
            "{phrase} {parsed:?}"
        );
    }
}
