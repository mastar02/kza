//! A named, read-only light question must still pass Brain's late checks.
//! The guard against conditional commands stays in force on the original text.
use nexa_nlu::gate::{GateContext, GateReason, GateSettings, SttConfidence};
use nexa_nlu::grammar::{Domain, GrammarBlock, HomeStateQuery, InferredActionLimit, Operation};
use nexa_nlu::normalize::{normalize_utterance, words};
use nexa_nlu::router_engine::{Route, RouteContext, RouterEngine, RouterSettings};
use nexa_proto::v1::PathType;

const ASK: &str = "Nexa, ¿me podés decir si quedó prendida la luz del escritorio?";

fn router(gate: GateSettings) -> RouterEngine {
    RouterEngine::new(RouterSettings {
        gate,
        indoor_rooms: ["escritorio", "living", "cocina", "hall"]
            .map(String::from)
            .to_vec(),
        ..Default::default()
    })
}

fn context() -> RouteContext<'static> {
    RouteContext {
        acoustic_wake: true,
        source_room: Some("living"),
        rms: 0.08,
        wake_score: 0.80,
        ..RouteContext::default()
    }
}

fn check_read(router: &RouterEngine, text: &str, room: &str) {
    let mut turn = router.route(text, context());
    assert_eq!(turn.acceptance.reason, GateReason::Ok, "{text}");
    assert!(turn.acceptance.accept && !turn.requires_veto);
    assert_eq!(turn.decision.normalized_text, normalize_utterance(text));
    assert_eq!(turn.decision.path, PathType::SlowLlm);
    assert_eq!(turn.route, Route::SlowLlm);
    assert!(router.indirect_light_request(&turn), "{text}");
    assert!(router.home_state_query(&turn, "living").is_none());
    assert!(router.explicit_state_question(&turn).is_none());
    let expected = Some((
        PathType::FastDomotics,
        Route::HomeState(HomeStateQuery::Light(room.into())),
    ));
    for verifier in ["", text, &words(text)] {
        assert_eq!(
            router.requested_local_read(&turn, verifier),
            expected,
            "{text}"
        );
    }
    assert_eq!(
        router.inferred_action_limit(text),
        InferredActionLimit::Block
    );
    assert!(router.inferred_home_command(text, "living").is_none());
    assert!(!router.restrict_recovered_home(&mut turn));
}

const DIRECT: &str = "Nexa, ¿me decís si quedó prendida la luz del escritorio?";

#[test]
fn direct_voseo_requires_a_question_in_every_supplied_reading() {
    let router = router(GateSettings::default());
    for (text, room) in [
        (DIRECT, "escritorio"),
        (
            "Nexa, ¿me decís si está prendida la luz de la cocina?",
            "cocina",
        ),
        ("NEXA me decis si la luz del hall sigue apagada?", "hall"),
        (
            "Nexa, porfa, ¿me decís si las luces del living quedaron prendidas?",
            "living",
        ),
        (
            "Nexa, ¿me decís si están encendidas las luces en el escritorio, por favor?",
            "escritorio",
        ),
    ] {
        let mut turn = router.route(text, context());
        assert_eq!(turn.acceptance.reason, GateReason::Ok, "{text}");
        assert_eq!(turn.route, Route::SlowLlm);
        assert_eq!(turn.decision.normalized_text, normalize_utterance(text));
        assert!(router.indirect_light_request(&turn));
        assert!(router.home_state_query(&turn, "living").is_none());
        assert!(router.explicit_state_question(&turn).is_none());
        let expected = Some((
            PathType::FastDomotics,
            Route::HomeState(HomeStateQuery::Light(room.into())),
        ));
        for verifier in ["", text, &format!("{}?", words(text))] {
            assert_eq!(
                router.requested_local_read(&turn, verifier),
                expected,
                "{text}"
            );
        }
        assert!(router.requested_local_read(&turn, &words(text)).is_none());
        assert_eq!(
            router.inferred_action_limit(text),
            InferredActionLimit::Block
        );
        assert!(router.inferred_home_command(text, "living").is_none());
        assert!(!router.restrict_recovered_home(&mut turn));
    }
    let turn = router.route(DIRECT, context());
    for other in [
        "Nexa, ¿me decís si quedó prendida la luz del living?",
        "Nexa, ¿me decís si quedó apagada la luz del escritorio?",
        "Nexa, ¿me decís si quedó «prendida» la luz del escritorio?",
        "Nexa, ¿me decís? Si quedó prendida la luz del escritorio.",
        "Nexa, ¿me decís sí quedó prendida la luz del escritorio?",
        "Nexa, me decís si quedó prendida la luz del escritorio.",
        " ",
    ] {
        assert!(
            router.requested_local_read(&turn, other).is_none(),
            "{other}"
        );
    }
}

#[test]
fn a_marked_question_still_requires_an_acoustic_wake_and_a_known_room() {
    let router = router(GateSettings::default());
    for weak in [
        RouteContext {
            acoustic_wake: false,
            ..context()
        },
        RouteContext {
            tv_signal: true,
            ..context()
        },
        RouteContext {
            wake_score: 0.0,
            ..context()
        },
        RouteContext {
            wake_score: f32::NAN,
            ..context()
        },
        RouteContext {
            source_room: None,
            ..context()
        },
        RouteContext {
            gate: GateContext {
                stt_vetoed: true,
                ..Default::default()
            },
            ..context()
        },
    ] {
        let turn = router.route(DIRECT, weak);
        assert_eq!(turn.route, Route::Rejected);
        assert!(router.requested_local_read(&turn, "").is_none());
        assert!(router.home_state_query(&turn, "living").is_none());
    }
    assert_eq!(
        RouterEngine::default().route(DIRECT, context()).route,
        Route::Rejected
    );
}

#[test]
fn bound_state_questions_are_late_reads_of_the_explicit_room_only() {
    let router = router(GateSettings::default());
    check_read(&router, ASK, "escritorio");
    for (text, room) in [
        (
            "NEXA me podes decir si esta apagada la luz de la cocina",
            "cocina",
        ),
        (
            "Nexa, ¿podés decirme si la luz del hall sigue encendida?",
            "hall",
        ),
        (
            "Nexa, por favor, ¿me podrías decir si quedaron encendidas las luces del living?",
            "living",
        ),
        (
            "Nexa, podrías decirme si las luces en el escritorio están apagadas?",
            "escritorio",
        ),
        (
            "Nexa, ¿me podés indicar si siguen prendidas las luces de la cocina, por favor?",
            "cocina",
        ),
        (
            "Nexa, ¿podés indicarme si la luz del hall quedó apagada?",
            "hall",
        ),
        (
            "Nexa, me podrías indicar si las luces del living quedaron prendidas.",
            "living",
        ),
        (
            "Nexa, ¿podrías indicarme si está prendida la luz en el escritorio?",
            "escritorio",
        ),
    ] {
        // A verifier must itself be a complete request. Folding punctuation
        // erases a boundary comma but retains all words of a polite suffix.
        check_read(&router, text, room);
    }
}

#[test]
fn one_recipient_one_state_and_one_canonical_room_are_mandatory() {
    let router = router(GateSettings::default());
    for text in [
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio, Siri?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio, Google, por favor?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio Alexa?",
        "Nexa, ¿le podés decir a Ana si quedó prendida la luz del escritorio?",
        "Nexa, «¿me podés decir si quedó prendida la luz del escritorio?»",
        "Nexa, ¿me podés decir si quedó «prendida» la luz del escritorio?",
        "Nexa, dijeron que me podés decir si quedó prendida la luz del escritorio.",
        "Nexa, no me podés decir si quedó prendida la luz del escritorio.",
        "Nexa, ¿me podés decir si no quedó prendida la luz del escritorio?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio? Cancelá.",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio, mejor no?",
        "Nexa, si llego, ¿me podés decir si quedó prendida la luz del escritorio?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio si salgo?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio y apagala?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio y del hall?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio? Apagá la luz.",
        "Nexa, ¿me podés decir si quedó prendida la luz?",
        "Nexa, ¿me podés decir si quedó prendida la luz de la oficina?",
        "Nexa, ¿me podés decir si quedaron prendidas las luces del cuarto?",
        "Nexa, ¿me podés decir si quedó prendido el aire del escritorio?",
        "Nexa, ¿me podés decir si quedó prendidas las luces del escritorio?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio",
        "Nexa, ¿me podés decir si apagás la luz del escritorio?",
        "Nexa, ¿me podés decir si quedó? Prendé la luz del escritorio.",
        "Nexa, me decís si está prendida la luz de la cocina.",
        "Nexa, ¿me decís si está prendida la luz de la cocina",
        "Nexa, me decís si quedó prendida la luz del escritorio",
        "Nexa, ¿me decís si quedó prendida la luz del escritorio y la apagás?",
        "Nexa, ¿me decís si quedó prendida la luz del escritorio? Mejor no.",
        "Nexa, ¿me decís si quedó prendida la luz del escritorio, Siri?",
        "Nexa, ¿le decís a Ana si quedó prendida la luz del escritorio?",
        "Nexa, «¿me decís si quedó prendida la luz del escritorio?»",
        "Nexa, ¿me decís si quedó prendida la luz?",
        "Nexa, ¿me decís si no quedó prendida la luz del escritorio?",
        "Nexa, ¿me decís si está prendida la luz del living y del hall?",
        "Nexa, ¿me decís si están prendida las luces de la cocina?",
        "Nexa, ¿me decís si está prendido el aire del living?",
        "Nexa, ¿me decís si quedó prendida la luz del cuarto?",
        "Nexa, si quedó prendida la luz del escritorio, apagala.",
        "¿Me decís si quedó prendida la luz del escritorio?",
        "Alexa, ¿me podés decir si quedó prendida la luz del escritorio?",
        "¿Me podés decir si quedó prendida la luz del escritorio?",
    ] {
        let turn = router.route(text, context());
        assert_eq!(turn.route, Route::Rejected, "{text}");
        assert!(!turn.acceptance.accept, "{text}");
        assert!(router.requested_local_read(&turn, "").is_none());
        assert!(router.home_state_query(&turn, "living").is_none());
        assert_eq!(
            router.inferred_action_limit(text),
            InferredActionLimit::Block
        );
        assert!(router.inferred_home_command(text, "living").is_none());
    }
    assert_eq!(
        RouterEngine::default().route(ASK, context()).route,
        Route::Rejected
    );
}

#[test]
fn equal_words_do_not_erase_a_quote_or_a_split_in_the_second_reading() {
    let router = router(GateSettings::default());
    let turn = router.route(ASK, context());
    assert!(router.requested_local_read(&turn, "").is_some());
    for other in [
        "Nexa, «me podés decir si quedó prendida la luz del escritorio».",
        "Nexa, ¿me podés decir? Si quedó prendida la luz del escritorio.",
        "Nexa, ¿me podés decir sí quedó prendida la luz del escritorio?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio",
    ] {
        assert_eq!(words(other), words(ASK));
        assert!(
            router.requested_local_read(&turn, other).is_none(),
            "{other}"
        );
    }
    for other in [
        " ",
        ".",
        "Nexa, ¿me podés decir si quedó apagada la luz del escritorio?",
        "Nexa, ¿me podés decir si quedó prendida la luz del living?",
        "Nexa, ¿me podés decir si quedó prendida la luz del escritorio, Siri?",
    ] {
        assert!(
            router.requested_local_read(&turn, other).is_none(),
            "{other}"
        );
    }
}

#[test]
fn the_original_transcript_and_all_stt_guards_survive_the_read_gate() {
    let blocked = |gate, context, reason| {
        let turn = router(gate).route(ASK, context);
        assert_eq!(turn.decision.normalized_text, normalize_utterance(ASK));
        assert_eq!(turn.acceptance.reason, reason);
        assert_eq!(turn.route, Route::Rejected);
    };
    blocked(
        GateSettings {
            initial_prompt: Some(ASK.into()),
            ..Default::default()
        },
        context(),
        GateReason::PromptEcho,
    );
    blocked(
        GateSettings {
            wake_words: vec!["otra".into()],
            ..Default::default()
        },
        context(),
        GateReason::MissingWake,
    );
    let strict = GateSettings {
        enforce_confidence: true,
        enforce_compression_ratio: true,
        ..Default::default()
    };
    for (probability, ratio, veto, reason) in [
        (0.90, 1.0, false, GateReason::LowConfidence),
        (0.01, 9.0, false, GateReason::HighCompression),
        (0.01, f32::NAN, false, GateReason::SttVeto),
        (0.01, 1.0, true, GateReason::SttVeto),
    ] {
        let gate = GateContext {
            confidence: SttConfidence {
                no_speech_prob: Some(probability),
                compression_ratio: Some(ratio),
                ..Default::default()
            },
            stt_vetoed: veto,
            ..Default::default()
        };
        blocked(strict.clone(), RouteContext { gate, ..context() }, reason);
    }
    for weak in [
        RouteContext {
            wake_score: f32::NAN,
            ..context()
        },
        RouteContext {
            wake_score: 0.,
            ..context()
        },
        RouteContext {
            wake_score: 1.1,
            ..context()
        },
        RouteContext {
            source_room: Some(""),
            ..context()
        },
        RouteContext {
            gate: GateContext {
                reply_to_deferred_routine: true,
                ..Default::default()
            },
            ..context()
        },
        RouteContext {
            acoustic_wake: false,
            ..context()
        },
        RouteContext {
            tv_signal: true,
            ..context()
        },
        RouteContext {
            source_room: None,
            ..context()
        },
        RouteContext {
            gate: GateContext {
                ring_stop_open: true,
                ..Default::default()
            },
            ..context()
        },
    ] {
        blocked(
            GateSettings::default(),
            weak,
            GateReason::NonImmediate(GrammarBlock::Conditional),
        );
    }
}

#[test]
fn a_polite_switch_and_a_conditional_switch_keep_their_distinct_routes() {
    let router = router(GateSettings::default());
    let request = router.route("Nexa, ¿podés apagar la luz del escritorio?", context());
    assert!(
        matches!(&request.route, Route::Domotics(cmd) if cmd.domain == Domain::Light
        && cmd.operation == Operation::Off && cmd.room.as_deref() == Some("escritorio"))
    );
    assert!(router.requested_local_read(&request, "").is_none());
    let conditional = router.route(
        "Nexa, si quedó prendida la luz del escritorio, apagala.",
        context(),
    );
    assert_eq!(
        conditional.acceptance.reason,
        GateReason::NonImmediate(GrammarBlock::Conditional)
    );
    assert_eq!(conditional.route, Route::Rejected);
}
