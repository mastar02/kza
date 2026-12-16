//! A trailing location must be equivalent to the ordinary room-first
//! percentage. No subclause, model suggestion or secondary gains a command.
use nexa_nlu::{
    RouterEngine,
    gate::{GateContext, SttConfidence},
    grammar::{CommandGrammar, Domain, GrammarBlock, GrammarMatch, Operation, Slots},
    household::HouseholdOperation,
    normalize_utterance,
    router_engine::{Route, RouteContext},
};

const REQUEST: &str = "Nexa, poné la luz al cuarenta por ciento en el escritorio, porfa";

fn direct() -> RouteContext<'static> {
    RouteContext {
        acoustic_wake: true,
        source_room: Some("hall"),
        wake_score: 0.84,
        rms: 0.04,
        gate: GateContext {
            confidence: SttConfidence {
                no_speech_prob: Some(0.01),
                avg_logprob: Some(-0.19),
                compression_ratio: Some(1.0),
            },
            ..Default::default()
        },
        ..Default::default()
    }
}

fn same_command(router: &RouterEngine, phrase: &str, usual: &str, room: &str, percent: u8) {
    let expected = router.route(usual, direct());
    let mut got = router.route(phrase, direct());
    assert_eq!(got.route, Route::Rejected, "{phrase}");
    router.resolve_located_brightness(&mut got, direct());
    assert_eq!(got.route, expected.route, "{phrase} {:?}", got.decision);
    assert_eq!(got.decision.path, expected.decision.path);
    assert_eq!(got.decision.normalized_text, normalize_utterance(phrase));
    assert_eq!(got.acceptance, expected.acceptance);
    assert!(got.acceptance.accept && !got.requires_veto);
    let Route::Domotics(cmd) = got.route else {
        panic!("{phrase}")
    };
    assert_eq!(cmd.domain, Domain::Light);
    assert_eq!(cmd.operation, Operation::SetLight);
    assert_eq!(cmd.room.as_deref(), Some(room));
    assert!(!cmd.room_only && !cmd.target.is_empty());
    assert_eq!(
        cmd.slots,
        Slots {
            brightness_pct: Some(percent),
            ..Default::default()
        }
    );
}

#[test]
fn explicit_percent_can_precede_a_single_location() {
    let router = RouterEngine::default();
    for (phrase, usual, room, percent) in [
        (
            REQUEST,
            "Nexa, poné la luz en el escritorio al cuarenta por ciento, porfa",
            "escritorio",
            40,
        ),
        (
            "Nexa poneme las luces al setenta y tres por ciento en la cocina.",
            "Nexa poneme las luces en la cocina al 73%.",
            "cocina",
            73,
        ),
        (
            "Nexa, ajustá el brillo a veintidós por ciento en el salón, por favor.",
            "Nexa, ajustá el brillo en el salón a 22%.",
            "living",
            22,
        ),
        (
            "Nexa, pon la luz al 17 % en el estudio.",
            "Nexa, pon la luz en el estudio al 17%.",
            "escritorio",
            17,
        ),
        (
            "Nexa, poné la luz a cien por ciento en el living",
            "Nexa, poné la luz en el living a 100%",
            "living",
            100,
        ),
        (
            "Nexa, poné la luz al 6 por ciento en cocina",
            "Nexa, poné la luz en cocina al 6%",
            "cocina",
            6,
        ),
    ] {
        same_command(&router, phrase, usual, room, percent);
    }
}

#[test]
fn numeric_endpoints_match_the_existing_brightness_domain() {
    let router = RouterEngine::default();
    for n in 0..=100 {
        same_command(
            &router,
            &format!("Nexa, poné la luz al {n}% en el living."),
            &format!("Nexa, poné la luz en el living al {n}%."),
            "living",
            n,
        );
    }
}

#[test]
fn no_new_parse_for_intermediate_consumers_or_missing_evidence() {
    let router = RouterEngine::default();
    assert_eq!(
        CommandGrammar::default().parse(REQUEST, Some("hall")),
        GrammarMatch::Blocked(GrammarBlock::InvalidBrightness)
    );
    assert!(router.inferred_home_command(REQUEST, "hall").is_none());
    for index in 0..10 {
        let mut ctx = direct();
        match index {
            0 => ctx.acoustic_wake = false,
            1 => ctx.tv_signal = true,
            2 => ctx.source_room = None,
            3 => ctx.gate.confidence = SttConfidence::default(),
            4 => ctx.gate.confidence.avg_logprob = None,
            5 => ctx.gate.confidence.no_speech_prob = Some(0.99),
            6 => ctx.gate.stt_vetoed = true,
            7 => ctx.gate.ring_stop_open = true,
            8 => ctx.wake_score = f32::NAN,
            _ => ctx.gate.confidence.compression_ratio = Some(f32::NAN),
        }
        let mut turn = router.route(REQUEST, ctx);
        router.resolve_located_brightness(&mut turn, ctx);
        assert_eq!(turn.route, Route::Rejected, "{index}");
        router.resolve_located_brightness(&mut turn, direct());
        if ctx.gate.confidence != direct().gate.confidence {
            assert_eq!(turn.route, Route::Rejected, "borrowed score {index}");
        }
    }
}

fn no_action(router: &RouterEngine, phrase: &str) {
    let mut got = router.route(phrase, direct());
    router.resolve_located_brightness(&mut got, direct());
    let mut shadow = direct();
    shadow.gate.confidence = SttConfidence::default();
    assert_eq!(got.route, router.route(phrase, shadow).route, "{phrase}");
    if let Route::Household(intent) = &got.route {
        assert_eq!(intent.operation, HouseholdOperation::Clarify, "{phrase}");
    }
    assert!(
        !matches!(
            got.route,
            Route::Domotics(_) | Route::Compound(_) | Route::Media(_)
        ),
        "{phrase} {got:?}"
    );
}

#[test]
fn no_range_fraction_correction_or_second_setting_becomes_an_action() {
    let router = RouterEngine::default();
    for setting in [
        "40% o al 70%",
        "40% y al 80%",
        "cuarenta por ciento u ochenta por ciento",
        "40%/70%",
        "40%-70%",
        "30-60%",
        "40%, no, mejor al 80%",
        "40% al 80%",
        "40%, en el living, al 80%",
        "40% y al 40%",
        "40,5%",
        "40.0 por ciento",
        "cuarenta coma cinco por ciento",
        "cuarenta con cero por ciento",
        "treinta cinco por ciento",
        "menos tres por ciento",
        "-1%",
        "+30%",
        "101%",
        "ciento veinte por ciento",
        "2e1%",
        "cuatro cero por ciento",
        "40",
        "mitad por ciento",
        "40% en el escritorio",
    ] {
        no_action(
            &router,
            &format!("Nexa, poné la luz al {setting} en la cocina."),
        );
    }
    for phrase in [
        "Nexa, poné la luz entre el 40% y el 80% en la cocina.",
        "Nexa, encendé la luz en amarillo al 0% en el living.",
        "Nexa, apagá la luz al 40% en el living.",
        "Nexa, poné la luz al 40% en la cocina y al 80%.",
        "Nexa, poné la luz al 40% en el living, no, al 80%.",
        "Nexa, poné la luz en amarillo al 40% en el living.",
        "Nexa, poné la luz al cuarenta por ciento, no, esperá, dejala como estaba",
    ] {
        no_action(&router, phrase);
    }
}

#[test]
fn the_whole_request_and_addressee_are_required() {
    let router = RouterEngine::default();
    for phrase in [
        "Poné la luz al 40% en el living.",
        "Alexa, poné la luz al 40% en el living.",
        "Next up, poné la luz al 40% en el living.",
        "Nexa, Alexa, poné la luz al 40% en el living.",
        "Nexa, poné la luz al 40% en el living, Alexa.",
        "Nexa, no pongas la luz al 40% en el living.",
        "Nexa, ¿poné la luz al 40% en el living?",
        "Nexa, «poné la luz al 40% en el living».",
        "Le dije Nexa, poné la luz al 40% en el living.",
        "Nexa, poné la luz al 40% en el living mañana.",
        "Nexa, poné la luz al 40% en el living si te aviso.",
        "Nexa, poné la luz al 40% en el taller.",
        "Nexa, poné la luz al 40% en toda la casa.",
        "Nexa, poné la luz al 40% en el living o en la cocina.",
        "Nexa, poné la luz al 40% en el living y en la cocina.",
        "Nexa, poné la luz al 40% en el living y apagá la luz del escritorio.",
        "Nexa, apagá la luz del escritorio y poné la luz al 40% en el living.",
        "Nexa, poné la luz del escritorio al 40% en la cocina.",
        "Nexa, poné la luz al 40% en el living de la cocina.",
        "Nexa, poné la luz al 40% en el living, pará, no hagas nada.",
    ] {
        no_action(&router, phrase);
    }
}
