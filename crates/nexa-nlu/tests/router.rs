use nexa_nlu::gate::{
    CommandAcceptanceGate, EarconSettings, GateContext, GateReason, GateSettings, SttConfidence,
    should_play_earcon,
};
use nexa_nlu::grammar::{CommandGrammar, Domain, GrammarMatch, HvacMode, Operation, Slots};
use nexa_nlu::household::{HouseholdFamily, HouseholdIntentSettings, HouseholdOperation};
use nexa_nlu::normalize::{fold, normalize_utterance, words};
use nexa_nlu::router_engine::{Route, RouteContext, RouterSettings};
use nexa_nlu::world::{ClockQuery, ForecastDay, RelativeDay, WeatherHorizon};
use nexa_nlu::{RouterEngine, gate_utterance};
use nexa_proto::v1::PathType;
use proptest::prelude::*;

fn clear_wake() -> RouteContext<'static> {
    RouteContext {
        source_room: Some("escritorio"),
        acoustic_wake: true,
        wake_score: 0.9,
        rms: 0.04,
        ..RouteContext::default()
    }
}

#[test]
fn mixed_punctuation_preserves_questions_and_polite_requests() {
    let router = RouterEngine::default();
    for body in [
        "apaga la luz",
        "pone la luz del living al 40%",
        "enciende el escritorio",
    ] {
        for suffix in ["?", "?!", "?!.", "!?", "?¡", "?!!", "¿!", "?!,"] {
            let text = format!("Nexa, {body}{suffix}");
            let turn = router.route(&text, clear_wake());
            assert!(!matches!(turn.route, Route::Domotics(_)), "{text}");
            assert!(
                router.inferred_home_command(&text, "escritorio").is_none(),
                "{text}"
            );
        }
    }
    for phrase in [
        "Nexa, ¿podés apagar la luz?",
        "Nexa, ¿podés apagar la luz?!",
        "Nexa, ¿podrías apagar la luz?",
        "Nexa? Apagá la luz!",
        "¡Nexa, apagá la luz!",
        "Nexa, apagá la luz.",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert!(
            matches!(turn.route, Route::Domotics(ref c)
            if c.operation == Operation::Off && c.domain == Domain::Light && c.room.as_deref() == Some("escritorio")),
            "{phrase}: {:?}",
            turn.route
        );
    }
}

#[test]
fn a_question_about_speakers_ability_does_not_delegate_the_action() {
    use nexa_nlu::grammar::InferredActionLimit;
    let router = RouterEngine::default();
    for modal in ["podré", "podre", "podría", "podria", "puedo"] {
        for action in [
            "apagar la luz",
            "prender el escritorio",
            "encender el aire",
            "poner la luz al 40 por ciento",
        ] {
            for text in [
                format!("Nexa, ¿{modal} {action}?"),
                format!("¿Nexa, {modal} {action}"),
                format!("Nexa, buenos días, {modal} {action}."),
                format!("Nexa, {modal} {action}"),
                format!("Nexa… {modal} {action} ahora"),
            ] {
                let mut turn = router.route(&text, clear_wake());
                assert!(
                    matches!(
                        turn.route,
                        Route::SlowLlm | Route::Rejected | Route::HomeClarification(_)
                    ),
                    "{text}: {:?}",
                    turn.route
                );
                assert!(!router.restrict_recovered_home(&mut turn), "{text}");
                assert_eq!(
                    router.inferred_action_limit(&text),
                    InferredActionLimit::Block,
                    "{text}"
                );
                assert!(
                    router.inferred_home_command(&text, "escritorio").is_none(),
                    "{text}"
                );
            }
        }
    }
    for modal in ["podés", "puedes", "podrías", "podrias"] {
        let text = format!("Nexa, ¿{modal} apagar la luz del living?");
        let mut turn = router.route(&text, clear_wake());
        assert!(
            matches!(turn.route, Route::Domotics(ref command)
            if command.operation == Operation::Off && command.room.as_deref() == Some("living")),
            "{text}"
        );
        assert!(router.restrict_recovered_home(&mut turn), "{text}");
        assert_eq!(
            router.inferred_action_limit(&text),
            InferredActionLimit::Standard,
            "{text}"
        );
        assert!(
            router.inferred_home_command(&text, "escritorio").is_some(),
            "{text}"
        );
    }
}

#[test]
fn an_optional_light_explanation_never_consumes_the_next_clause() {
    let router = RouterEngine::default();
    for verb in ["prendé", "apagá"] {
        let base = format!("Nexa, {verb} la luz del living");
        let expected = router.route(&base, clear_wake()).route;
        assert!(matches!(expected, Route::Domotics(_)));
        for reason in ["hace frío", "hace calor", "llueve", "está lloviendo"] {
            let prefix = format!("{base}, {reason}");
            let terminal = format!("{prefix}.");
            assert_eq!(
                router.route(&terminal, clear_wake()).route,
                expected,
                "{terminal}"
            );
            for suffix in [", por favor", " porfa."] {
                let polite = format!("{prefix}{suffix}");
                assert_eq!(
                    router.route(&polite, clear_wake()).route,
                    expected,
                    "{polite}"
                );
            }
            for ending in [
                ", perdón, cancelá",
                ", no",
                " cancelalo",
                ". Olvidate",
                ", entre comillas",
                ", cancelá, por favor",
            ] {
                let text = format!("{prefix}{ending}.");
                let routed = router.route(&text, clear_wake());
                assert!(
                    !matches!(routed.route, Route::Domotics(_) | Route::Compound(_)),
                    "{text}"
                );
                assert!(
                    router.inferred_home_command(&text, "living").is_none(),
                    "{text}"
                );
            }
        }
    }
}

#[test]
fn normalization_preserves_spoken_accents_and_folds_canonical_equivalents() {
    assert_eq!(
        normalize_utterance("  PRENDE\u{301}\t la  luz\n "),
        "prendé la luz"
    );
    assert_eq!(fold("SUBÍ Y CERRÁ el BAÑO"), "subi y cerra el bano");
    assert_eq!(
        words("¡Prendé_la luz, por favor!"),
        "prende_la luz por favor"
    );
    assert_eq!(
        gate_utterance("prendé la luz", 0.7, 2.2).path,
        PathType::SlowLlm
    );
    assert_eq!(
        gate_utterance("algo", 4.0, 2.2).reason.as_deref(),
        Some("high_compression")
    );
}

#[test]
fn admits_imperatives_and_routes_the_rioplatense_corpus() {
    let router = RouterEngine::default();
    let cases = [
        ("Nexa, prendé la luz", PathType::FastDomotics),
        ("Apagá la luz de la cocina", PathType::FastDomotics),
        (
            "Subí el brillo al cincuenta por ciento",
            PathType::FastDomotics,
        ),
        ("Bajá las persianas del salón", PathType::FastDomotics),
        (
            "Poné el aire a veintidós coma cinco grados",
            PathType::FastDomotics,
        ),
        (
            "¿Podés poner el termostato a veintidós coma cinco grados?",
            PathType::FastDomotics,
        ),
        ("Activá la escena cine", PathType::FastDomotics),
        (
            "Poné un temporizador de cinco minutos",
            PathType::FastHousehold,
        ),
        (
            "Recordame apagar la luz a las once",
            PathType::FastHousehold,
        ),
        ("Anotá yerba en la lista", PathType::FastHousehold),
        (
            "Armame una rutina que prenda la luz de noche",
            PathType::FastHousehold,
        ),
        ("Nexa, ¿qué hora es ahora?", PathType::FastTime),
        (
            "Che Nexa, ¿qué día de mañana, por favor?",
            PathType::FastTime,
        ),
        ("Nexa, ¿qué fecha de ayer?", PathType::FastTime),
        ("¿Qué temperatura hay en la sala?", PathType::FastWeather),
        ("¿Va a llover mañana?", PathType::FastWeather),
        (
            "Poné un timer de diez minutos y apagá la luz",
            PathType::Compound,
        ),
        ("Apagá la luz del living y de la cocina", PathType::Compound),
        ("¿Por qué el cielo se ve azul?", PathType::SlowLlm),
    ];
    for (text, path) in cases {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.decision.path, path, "{text}: {turn:?}");
    }
}

#[test]
fn outputs_parameters_and_exact_room_or_microphone_evidence() {
    use Domain::*;
    use Operation::*;
    let grammar = CommandGrammar::default();
    let cases = [
        (
            "Prendé la luz",
            Light,
            On,
            "",
            Some("living"),
            Slots::default(),
        ),
        (
            "Apagá la lámpara de pie del libby",
            Light,
            Off,
            "lampara de pie del libby",
            Some("living"),
            Slots::default(),
        ),
        (
            "Prendé las luces de la oficina",
            Light,
            On,
            "de la oficina",
            Some("escritorio"),
            Slots::default(),
        ),
        (
            "Subí el brillo del baño a treinta y cinco",
            Light,
            SetLight,
            "del bano",
            Some("bano"),
            Slots {
                brightness_pct: Some(35),
                ..Slots::default()
            },
        ),
        (
            "Bajá la luz al 60%",
            Light,
            SetLight,
            "",
            Some("living"),
            Slots {
                brightness_pct: Some(60),
                ..Slots::default()
            },
        ),
        (
            "Poné la luz del salón cálida al treinta por ciento",
            Light,
            SetLight,
            "del salon",
            Some("living"),
            Slots {
                color_temp_kelvin: Some(2700),
                brightness_pct: Some(30),
                ..Slots::default()
            },
        ),
        (
            "Encendé la luz en 4000 kelvin",
            Light,
            On,
            "",
            Some("living"),
            Slots {
                color_temp_kelvin: Some(4000),
                ..Slots::default()
            },
        ),
        (
            "Nexa, encendé la luz del escritorio en tres mil kelvin.",
            Light,
            On,
            "del escritorio",
            Some("escritorio"),
            Slots {
                color_temp_kelvin: Some(3000),
                ..Slots::default()
            },
        ),
        (
            "Poné la luz de la cocina a dos mil setecientos grados kelvin al 40%",
            Light,
            SetLight,
            "de la cocina",
            Some("cocina"),
            Slots {
                color_temp_kelvin: Some(2700),
                brightness_pct: Some(40),
                ..Slots::default()
            },
        ),
        (
            "Poné la luz en rojo",
            Light,
            SetLight,
            "",
            Some("living"),
            Slots {
                rgb_color: Some([255, 0, 0]),
                ..Slots::default()
            },
        ),
        (
            "Poné el aire en modo calor",
            Climate,
            SetHvacMode,
            "",
            Some("living"),
            Slots {
                hvac_mode: Some(HvacMode::Heat),
                ..Slots::default()
            },
        ),
        (
            "Nexa, prendé el aire en frío",
            Climate,
            SetHvacMode,
            "",
            Some("living"),
            Slots {
                hvac_mode: Some(HvacMode::Cool),
                ..Slots::default()
            },
        ),
        (
            "Nexa, poné el aire del salón a 22,5 grados Celsius",
            Climate,
            SetTemperature,
            "del salon",
            Some("living"),
            Slots {
                temperature: Some(22.5),
                ..Slots::default()
            },
        ),
        (
            "Por favor ajustá la temperatura a treinta y cinco °C",
            Climate,
            SetTemperature,
            "",
            Some("living"),
            Slots {
                temperature: Some(35.0),
                ..Slots::default()
            },
        ),
        (
            "Dejá el aire del salón en calor",
            Climate,
            SetHvacMode,
            "del salon",
            Some("living"),
            Slots {
                hvac_mode: Some(HvacMode::Heat),
                ..Slots::default()
            },
        ),
        (
            "Apagá el aire",
            Climate,
            SetHvacMode,
            "",
            Some("living"),
            Slots {
                hvac_mode: Some(HvacMode::Off),
                ..Slots::default()
            },
        ),
        (
            "Cerrá las persianas del salón",
            Cover,
            CloseCover,
            "del salon",
            Some("living"),
            Slots::default(),
        ),
        (
            "Detené la persiana",
            Cover,
            StopCover,
            "",
            Some("living"),
            Slots::default(),
        ),
        (
            "Bajá la persiana del salón al treinta por ciento",
            Cover,
            SetCoverPosition,
            "del salon",
            Some("living"),
            Slots {
                position: Some(30),
                ..Slots::default()
            },
        ),
        (
            "Poné la persiana al 0%",
            Cover,
            SetCoverPosition,
            "",
            Some("living"),
            Slots {
                position: Some(0),
                ..Slots::default()
            },
        ),
        (
            "Activá la escena modo cine",
            Scene,
            ActivateScene,
            "modo cine",
            None,
            Slots::default(),
        ),
    ];
    for (text, domain, operation, target, room, slots) in cases {
        let GrammarMatch::Command(command) = grammar.parse(text, Some("living")) else {
            panic!(
                "could not parse {text:?}: {:?}",
                grammar.parse(text, Some("living"))
            );
        };
        assert_eq!(
            (
                command.domain,
                command.operation,
                command.target.as_str(),
                command.room.as_deref(),
                command.slots
            ),
            (domain, operation, target, room, slots),
            "{text}"
        );
    }
}

#[test]
fn a_spoken_example_is_not_a_request_even_without_quote_marks() {
    use nexa_nlu::grammar::{GrammarBlock, InferredActionLimit};
    let router = RouterEngine::default();
    for phrase in [
        "Nexa prende la luz. Es un ejemplo que estoy leyendo.",
        "Nexa, apagá el escritorio, eso era sólo un ejemplo.",
        "Encendé el aire, fue una cita del manual.",
        "Estoy citando, Nexa encendé las luces del hall.",
        "Prendé la luz sería un ejemplo.",
        "Nexa, cerrá la persiana, es solamente una frase de ejemplo.",
        "Apagá el aire, entre comillas.",
        "Nexa activá la escena, fin de la cita.",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{phrase}");
        assert_eq!(
            turn.acceptance.reason,
            GateReason::NonImmediate(GrammarBlock::ReportedSpeech),
            "{phrase}"
        );
        assert_eq!(
            router.inferred_action_limit(phrase),
            InferredActionLimit::Block,
            "{phrase}"
        );
        assert!(router.inferred_home_command(phrase, "escritorio").is_none());
    }
    for phrase in [
        "Nexa, apagá la luz.",
        "Encendé el escritorio.",
        "Nexa, poné la luz amarilla.",
    ] {
        assert!(
            matches!(router.route(phrase, clear_wake()).route, Route::Domotics(_)),
            "{phrase}"
        );
    }
    for phrase in [
        "Nexa, dame un ejemplo de una estrella",
        "Nexa, ¿a qué hora es la cita?",
        "Tengo una cita, prendé la luz",
        "Por ejemplo, la luz amarilla",
    ] {
        assert_ne!(
            router.route(phrase, clear_wake()).acceptance.reason,
            GateReason::NonImmediate(GrammarBlock::ReportedSpeech),
            "{phrase}"
        );
    }
}

#[test]
fn a_second_percentage_cannot_override_the_first_light_setting() {
    use nexa_nlu::grammar::GrammarBlock;

    let grammar = CommandGrammar::default();
    let router = RouterEngine::default();
    for text in [
        "Nexa, poné la luz al 37% y al 82%.",
        "NEXA, PONÉ  la luz al 82% al 37%, por favor.",
        "Subí el brillo del living al 37% con ochenta y dos por ciento.",
        "Encendé la luz al 37%/82%.",
        "Bajá el brillo al 37%-82%.",
        "Poné la luz al máximo y al 25%.",
        "Poné el brillo a mitad al 75%.",
    ] {
        assert_eq!(
            grammar.parse(text, Some("escritorio")),
            GrammarMatch::Blocked(GrammarBlock::InvalidBrightness),
            "{text}"
        );
        assert_eq!(
            router.route(text, clear_wake()).route,
            Route::Rejected,
            "{text}"
        );
        assert!(
            router.inferred_home_command(text, "escritorio").is_none(),
            "{text}"
        );
    }
}

#[test]
fn a_percentage_can_refine_a_description_or_repeat_an_exact_level() {
    let router = RouterEngine::default();
    for (text, expected) in [
        ("Poné la luz suave al 25%.", 25),
        ("Poné la luz tenue al 10.", 10),
        ("Poné la luz al máximo y al 100%.", 100),
        ("Poné el brillo a mitad al 50%.", 50),
        ("Poné la luz al 37% y al treinta y siete por ciento.", 37),
    ] {
        let Route::Domotics(command) = router.route(text, clear_wake()).route else {
            panic!("{text}");
        };
        assert_eq!(command.operation, Operation::SetLight, "{text}");
        assert_eq!(command.slots.brightness_pct, Some(expected), "{text}");
    }
}

#[test]
fn independent_light_clauses_keep_their_own_percentages() {
    let router = RouterEngine::default();
    let turn = router.route(
        "Poné la luz del living al 35% y poné la luz de la cocina al 72%.",
        clear_wake(),
    );
    let Route::Compound(intent) = turn.route else {
        panic!("{turn:?}");
    };
    assert_eq!(intent.parts.len(), 2);
    for (part, (room, level)) in intent.parts.iter().zip([("living", 35), ("cocina", 72)]) {
        let Some(command) = part.command.as_ref() else {
            panic!("{part:?}");
        };
        assert_eq!(command.room.as_deref(), Some(room));
        assert_eq!(command.slots.brightness_pct, Some(level));
    }
    let mixed = router.route(
        "Poné la luz del living al 35% y al 70% y apagá la luz de la cocina.",
        clear_wake(),
    );
    assert!(!matches!(
        mixed.route,
        Route::Domotics(_) | Route::Compound(_)
    ));
}

#[test]
fn ambiguous_or_non_immediate_device_requests_have_no_effect() {
    let router = RouterEngine::default();
    let cases = [
        "No prendas la luz",
        "Ayer apagué la luz",
        "Si hace calor prendé el aire",
        "Me dijo que apague el aire",
        "El sábado abriremos la persiana",
        "Dejé el aire a 22 grados",
        "¿Está encendida la luz?",
        "¿Prendiste la luz?",
        "Prendé la luz del quincho",
        "Prendé la luz de la cocina del quincho",
        "Poné la luz al -30%",
        "Poné la luz al +20%",
        "Poné la luz al 1000%",
        "Poné la luz al 30,5%",
        "Poné la luz cálida al dos tres por ciento",
        "Poné la luz cálida al 0%",
        "Poné la luz a 9999 kelvin",
        "Poné la luz en tres mil",
        "Poné la luz del living a menos tres mil kelvin",
        "Poné la luz del living a tres mil dos grados kelvin",
        "Poné la luz a nueve mil cien kelvin",
        "Encendé la luz en tres mil kelvin y cuatro mil kelvin",
        "Encendé la luz del living en tres mil kelvin al 120%",
        "¿Está la luz de la cocina en tres mil kelvin?",
        "Poné la luz cálida y la persiana",
        "Poné la persiana al -10%",
        "Bajá la persiana al 101%",
        "Poné la persiana al 30,5%",
        "Poné el aire a 2e1 grados",
        "Poné el aire a 70°F",
        "Poné el aire a -20 grados",
        "Poné el aire a dos tres grados",
        "Poné el aire a cien cinco grados",
        "Poné el aire a veintidós coma cinco seis grados",
        "Poné la luz fría y no la persiana",
        "Cerrá la puerta con llave",
        "Activá la alarma",
        "Activá las alarmas",
        "«apagá la luz y prendé el aire»",
    ];
    for text in cases {
        let turn = router.route(text, clear_wake());
        assert!(
            !matches!(turn.route, Route::Domotics(_) | Route::Compound(_)),
            "{text}: {turn:?}"
        );
    }
}

#[test]
fn vetoes_nonempty_transcripts_with_invalid_evidence_even_in_shadow_mode() {
    let router = RouterEngine::default();
    for gate in [
        GateContext {
            stt_vetoed: true,
            ..Default::default()
        },
        GateContext {
            confidence: SttConfidence {
                no_speech_prob: Some(f32::NAN),
                ..Default::default()
            },
            ..Default::default()
        },
        GateContext {
            confidence: SttConfidence {
                avg_logprob: Some(f32::NEG_INFINITY),
                ..Default::default()
            },
            ..Default::default()
        },
        GateContext {
            confidence: SttConfidence {
                compression_ratio: Some(f32::INFINITY),
                ..Default::default()
            },
            ..Default::default()
        },
    ] {
        for phrase in [
            "Nexa, prendé la luz del living",
            "Nexa, poné un temporizador de cinco minutos",
            "Nexa, ¿qué hora es?",
        ] {
            let turn = router.route(
                phrase,
                RouteContext {
                    gate,
                    ..clear_wake()
                },
            );
            assert_eq!(turn.route, Route::Rejected);
            assert_eq!(turn.acceptance.reason, GateReason::SttVeto);
            assert!(!turn.acceptance.accept);
        }
    }
}

#[test]
fn gate_orders_hard_rules_and_confidence_shadow_and_detects_prompt_windows() {
    let settings = GateSettings {
        initial_prompt: Some("Interfaz local de voz con muchos componentes. Esta oración menciona el living y luego el escritorio.".into()),
        wake_words: vec!["Nexa".into()],
        enforce_confidence: true,
        enforce_compression_ratio: true,
        ..GateSettings::default()
    };
    let gate = CommandAcceptanceGate::new(settings);
    let both = GateContext {
        confidence: SttConfidence {
            compression_ratio: Some(3.4),
            no_speech_prob: Some(0.8),
            avg_logprob: Some(-2.1),
        },
        ..GateContext::default()
    };
    let cases = [
        ("", GateReason::Empty),
        ("...", GateReason::EmptyAfterNormalization),
        ("Aplausos", GateReason::NoisePhrase("aplausos")),
        ("Gracias", GateReason::FillerWord),
        ("Nexa Nexa", GateReason::FillerWord),
        ("Nexa Nexa Nexa", GateReason::FillerWord),
        ("Alexa, Nexa", GateReason::FillerWord),
        ("hola hola hola hola", GateReason::WordRepetition),
        ("Nexa Nexa Nexa Nexa", GateReason::WordRepetition),
        (
            "Esto es un asistente, apagá, subí.",
            GateReason::NoisePhrase("esto es un asistente"),
        ),
        (
            "Nexa gracias por ver",
            GateReason::NoisePhrase("gracias por ver"),
        ),
        (
            "menciona el living y luego el escritorio z",
            GateReason::PromptEcho,
        ),
        ("apagá la luz", GateReason::MissingWake),
        ("nexa apagá la luz", GateReason::HighCompression),
    ];
    for (text, expected) in cases {
        let decision = gate.evaluate(text, both);
        assert_eq!(decision.reason, expected, "{text}");
        assert!(!decision.accept);
    }
    let shadow = CommandAcceptanceGate::default().evaluate("apagá la luz encendida", both);
    assert!(shadow.accept);
    assert_eq!(
        shadow.would_reject,
        [GateReason::HighCompression, GateReason::LowConfidence]
    );
    assert_eq!(
        gate.evaluate(
            "nexa prendé la luz",
            GateContext {
                confidence: SttConfidence {
                    compression_ratio: Some(2.2),
                    ..both.confidence
                },
                ..both
            }
        )
        .reason,
        GateReason::LowConfidence
    );
}

#[test]
fn earcon_uses_speech_evidence_acoustic_floors_and_disabled_reasons() {
    let cfg = EarconSettings {
        enabled: true,
        reasons: [
            "empty",
            "high_compression",
            "unverified_intent",
            "noise_phrase",
        ]
        .map(str::to_owned)
        .to_vec(),
        ..EarconSettings::default()
    };
    assert!(should_play_earcon("empty", 0.9, 0.04, &cfg));
    assert!(should_play_earcon("stt_veto", 0.9, 0.001, &cfg));
    assert!(!should_play_earcon("empty", 0.9, 0.001, &cfg));
    assert!(!should_play_earcon("stt_veto", 0.4, 0.04, &cfg));
    for reason in [
        "noise_phrase:listo",
        "filler_word",
        "word_repetition",
        "missing_wake",
        "prompt_echo",
    ] {
        assert!(!should_play_earcon(reason, 1.0, 1.0, &cfg));
    }
    let router = RouterEngine::new(RouterSettings {
        earcon: cfg,
        ..RouterSettings::default()
    });
    let turn = router.route(
        "",
        RouteContext {
            rms: 0.001,
            gate: GateContext {
                stt_vetoed: true,
                ..GateContext::default()
            },
            ..clear_wake()
        },
    );
    assert!(turn.earcon_eligible);
}

#[test]
fn household_veto_ring_and_literal_rules_preserve_ownership() {
    let router = RouterEngine::new(RouterSettings {
        household: HouseholdIntentSettings {
            unvetoed_max_words: 4,
            ..HouseholdIntentSettings::default()
        },
        ..RouterSettings::default()
    });
    let short = "poné un timer de";
    assert!(!router.route(short, clear_wake()).requires_veto);
    assert!(
        router
            .route(
                short,
                RouteContext {
                    tv_signal: true,
                    ..clear_wake()
                }
            )
            .requires_veto
    );
    assert!(
        router
            .route(
                short,
                RouteContext {
                    acoustic_wake: false,
                    ..clear_wake()
                }
            )
            .requires_veto
    );
    let long = router.route("recordame que apague la luz mañana", clear_wake());
    assert!(long.requires_veto);
    assert!(
        matches!(long.route, Route::Household(intent) if intent.family == HouseholdFamily::Reminder)
    );
    let raw = "anunciá en la sala: «No apagues la luz. Gracias por ver, perfecto»";
    let announcement = router.route(raw, clear_wake());
    assert!(matches!(announcement.route, Route::Household(intent)
        if intent.family == HouseholdFamily::Intercom && intent.complement.ends_with("perfecto»")));
    assert!(matches!(
        router.route("listo", clear_wake()).route,
        Route::Rejected
    ));
    let ring = RouteContext {
        gate: GateContext {
            ring_stop_open: true,
            ..GateContext::default()
        },
        ..clear_wake()
    };
    assert!(
        matches!(router.route("bueno, listo, por favor", ring).route, Route::Household(intent)
        if intent.family == HouseholdFamily::Timer && intent.operation == HouseholdOperation::Stop)
    );
    assert!(matches!(
        router.route("listo, apagá la luz", ring).route,
        Route::Rejected
    ));
}

#[test]
fn compound_preserves_order_and_clarifies_unsafe_or_excess_segments() {
    let router = RouterEngine::default();
    let turn = router.route(
        "poné un temporizador de 5 minutos y apagá la luz del living",
        clear_wake(),
    );
    let Route::Compound(intent) = turn.route else {
        panic!("{turn:?}");
    };
    assert_eq!(intent.parts.len(), 2);
    assert!(matches!(&intent.parts[0].intent, Some(i) if i.family == HouseholdFamily::Timer));
    assert!(matches!(&intent.parts[1].command, Some(cmd) if cmd.operation == Operation::Off));
    let cases = [
        ("prendé la luz y apagá la luz", "conflicting_parts"),
        ("prendé la luz y abrí la persiana mañana", "deferred_part"),
        (
            "prendé la luz y apagá el aire en cinco minutos",
            "deferred_part",
        ),
        (
            "prendé la luz y ejecutá la rutina cine",
            "routine_control_part",
        ),
        (
            "prendé la luz y apagá la luz de la cocina y apagá la luz del baño y apagá la luz del hall",
            "too_many_parts",
        ),
        ("prendé la luz y apagá la luz del quincho", "unparsed_part"),
    ];
    for (text, reason) in cases {
        let turn = router.route(text, clear_wake());
        assert!(
            matches!(&turn.route, Route::Household(i)
            if i.family == HouseholdFamily::Compound && i.parts.is_empty() && i.reason == Some(reason)),
            "{text}: {turn:?}"
        );
    }
    let disabled = RouterEngine::new(RouterSettings {
        household: HouseholdIntentSettings {
            compound_execute: false,
            ..HouseholdIntentSettings::default()
        },
        ..RouterSettings::default()
    });
    assert!(
        matches!(disabled.route("prendé la luz y abrí la persiana", clear_wake()).route, Route::Household(intent)
        if intent.reason == Some("compound_disabled") && intent.parts.is_empty())
    );
}

#[test]
fn world_routes_use_typed_queries_and_weak_wake() {
    let router = RouterEngine::default();
    let clock = router.route("¿Qué hora es?", RouteContext::default());
    assert!(clock.requires_veto);
    assert_eq!(clock.route, Route::Time(ClockQuery::Time));
    assert_eq!(
        router
            .route("¿Qué temperatura hay en el living?", clear_wake())
            .route,
        Route::Weather(WeatherHorizon::Indoor)
    );
    assert_eq!(
        router
            .route("¿Va a llover pasado mañana?", clear_wake())
            .route,
        Route::Weather(WeatherHorizon::Forecast(ForecastDay::Relative(
            RelativeDay::DayAfterTomorrow
        )))
    );
    assert_eq!(
        router
            .route("¿Qué tiempo hace en marzo?", clear_wake())
            .route,
        Route::Weather(WeatherHorizon::Unsupported)
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 256,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn fast_text_views_match_unicode_normalization(text in any::<String>()) {
        use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

        let lower = text.to_lowercase();
        let normalized = lower.nfc().collect::<String>();
        let folded: String = lower.nfd().filter(|c| !is_combining_mark(*c)).collect();
        let plain: String = folded.chars().map(|c| {
            if c.is_alphanumeric() || c == '_' { c } else { ' ' }
        }).collect();
        prop_assert_eq!(normalize_utterance(&text), normalized.split_whitespace().collect::<Vec<_>>().join(" "));
        prop_assert_eq!(fold(&text), folded);
        prop_assert_eq!(words(&text), plain.split_whitespace().collect::<Vec<_>>().join(" "));
    }

    #[test]
    fn arbitrary_unicode_routes_are_deterministic_and_never_panic(text in any::<String>(), room in any::<String>()) {
        let router = RouterEngine::default();
        let context = RouteContext { source_room: Some(&room), ..clear_wake() };
        let left = router.route(&text, context);
        let right = router.route(&text, context);
        prop_assert_eq!(&left, &right);
        if let Route::Compound(intent) | Route::Household(intent) = left.route {
            prop_assert!(intent.parts.len() <= HouseholdIntentSettings::default().compound_max_parts);
            prop_assert!(intent.parts.iter().all(|part| part.intent.as_ref().is_none_or(|i| i.parts.is_empty())));
        }
    }

    #[test]
    fn repeated_imperatives_and_ellipsis_obey_the_configured_limit(n in 2usize..18, limit in 0usize..8, ellipsis in any::<bool>()) {
        let router = RouterEngine::new(RouterSettings {
            household: HouseholdIntentSettings { compound_max_parts: limit, ..HouseholdIntentSettings::default() },
            ..RouterSettings::default()
        });
        let text = if ellipsis {
            format!("apagá la luz del living{}", " y de la cocina".repeat(n - 1))
        } else {
            format!("prendé la luz{}", " y abrí la persiana".repeat(n - 1))
        };
        let turn = router.route(&text, clear_wake());
        if n <= limit {
            prop_assert!(matches!(&turn.route, Route::Compound(i) if i.parts.len() == n), "{turn:?}");
        } else {
            prop_assert!(matches!(&turn.route, Route::Household(i) if i.parts.is_empty() && i.reason == Some("too_many_parts")), "{turn:?}");
        }
    }
}

#[test]
fn read_only_routine_and_integration_queries_require_a_clear_wake_or_veto() {
    let router = RouterEngine::new(RouterSettings {
        household: HouseholdIntentSettings {
            unvetoed_max_words: 2,
            ..HouseholdIntentSettings::default()
        },
        ..RouterSettings::default()
    });
    for (text, family) in [
        (
            "¿A qué hora corre la rutina riego del fondo?",
            HouseholdFamily::Routine,
        ),
        (
            "¿La rutina riego del fondo está activa?",
            HouseholdFamily::Routine,
        ),
        (
            "Cuántos kwh consumimos en toda la casa",
            HouseholdFamily::Energy,
        ),
    ] {
        let clear = router.route(text, clear_wake());
        let weak = router.route(
            text,
            RouteContext {
                tv_signal: true,
                ..clear_wake()
            },
        );
        assert!(
            matches!(&clear.route, Route::Household(i)
            if i.family == family && i.operation == HouseholdOperation::Query),
            "{text}: {clear:?}"
        );
        assert!(!clear.requires_veto, "{text}");
        assert!(weak.requires_veto, "{text}");
    }
    assert!(matches!(
        router
            .route("¿Qué rutina de skincare me recomendás?", clear_wake())
            .route,
        Route::SlowLlm
    ));
}

#[test]
fn a_deferred_routine_reply_never_dispatches_the_original_command() {
    let router = RouterEngine::default();
    let text = "necesito que prendas las luces a las ocho";
    let rejected = router.route(text, clear_wake());
    assert_eq!(
        rejected.decision.reason.as_deref(),
        Some("non_immediate:deferred")
    );
    let reply = router.route(
        text,
        RouteContext {
            gate: GateContext {
                reply_to_deferred_routine: true,
                ..GateContext::default()
            },
            ..clear_wake()
        },
    );
    assert_eq!(reply.route, Route::RefusalOnly);
}

#[test]
fn temperature_commands_enforce_inclusive_celsius_bounds() {
    let router = RouterEngine::default();
    for value in [10, 22, 35] {
        let text = format!("Poné el aire a {value} grados");
        let turn = router.route(&text, clear_wake());
        assert_eq!(turn.decision.path, PathType::FastDomotics);
        let Route::Domotics(command) = turn.route else {
            panic!("{text}")
        };
        assert_eq!(command.operation, Operation::SetTemperature);
        assert_eq!(command.slots.temperature, Some(f64::from(value)));
    }
    for value in ["0", "5", "9", "9,9", "35,1", "36", "40", "100", "999"] {
        let text = format!("Poné el aire a {value} grados");
        let turn = router.route(&text, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{text}");
        assert_eq!(turn.decision.reason.as_deref(), Some("invalid_temperature"));
    }
}

#[test]
fn bare_light_targets_require_a_known_room_or_fixture() {
    let router = RouterEngine::default();
    for target in [
        "la luz quincho",
        "la luz garage",
        "la lámpara garage",
        "la luz del quincho",
    ] {
        let turn = router.route(&format!("Prendé {target}"), clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{target}");
        assert_eq!(turn.decision.reason.as_deref(), Some("unresolved_room"));
    }
    for (target, expected_target, room) in [
        ("el velador", "velador", "escritorio"),
        ("la lámpara", "lampara", "escritorio"),
        ("la lámpara de pie", "lampara de pie", "escritorio"),
        ("la luz principal", "principal", "escritorio"),
        ("la luz salón", "salon", "living"),
    ] {
        let turn = router.route(&format!("Prendé {target}"), clear_wake());
        let Route::Domotics(command) = turn.route else {
            panic!("{target}: {turn:?}")
        };
        assert_eq!(command.room.as_deref(), Some(room));
        assert_eq!(command.target, expected_target);
    }
}

#[test]
fn rejects_oversized_compound_input_before_parsing() {
    use std::time::{Duration, Instant};
    let router = RouterEngine::default();
    let text = "prendé la luz y ".repeat(4096);
    assert!(text.len() >= 65_536);
    let start = Instant::now();
    let turn = router.route(&text, clear_wake());
    let elapsed = start.elapsed();
    assert_eq!(turn.route, Route::Rejected);
    assert_eq!(turn.acceptance.reason, GateReason::UtteranceTooLong);
    assert!(!turn.acceptance.accept);
    assert!(turn.decision.normalized_text.is_empty());
    assert!(elapsed < Duration::from_millis(5), "{elapsed:?}");
}

#[test]
fn a_scene_name_must_not_override_a_deferred_or_negative_instruction() {
    let router = RouterEngine::default();
    for phrase in [
        "Nexa, activá la escena mañana",
        "Nexa, activá la escena matutina mañana",
        "Nexa, activá la escena matutina del living en cinco minutos",
        "Nexa, no actives la escena matutina",
        "Nexa, no actives una escena",
        "Nexa, activá una escena mañana",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert!(
            !matches!(turn.route, Route::Domotics(_) | Route::SlowLlm),
            "{phrase}: {turn:?}"
        );
    }
    for phrase in [
        "Nexa, activá una escena",
        "Nexa, activá la escena",
        "Nexa, poné una escena del living",
        "Nexa, ¿podés activar una escena?",
    ] {
        let mut turn = router.route(phrase, clear_wake());
        assert_eq!(
            turn.route,
            Route::HomeClarification(nexa_nlu::grammar::HomeClarification::SceneName),
            "{phrase}"
        );
        assert!(!router.restrict_recovered_home(&mut turn));
        assert!(router.inferred_home_command(phrase, "escritorio").is_none());
    }
    let turn = router.route("Nexa, activá la escena matutina del living", clear_wake());
    assert!(matches!(turn.route, Route::Domotics(command) if command.domain == Domain::Scene));
}

#[test]
fn naming_a_room_alone_is_distinct_from_naming_its_light_or_a_setting() {
    let router = RouterEngine::default();
    for (text, whole) in [
        ("Nexa, prendé el escritorio.", true),
        ("Nexa, apagá el escritorio.", true),
        ("Next up, encendé el escritorio.", true),
        ("Nexa, prendé la luz.", false),
        ("Nexa, apagá la luz del escritorio.", false),
        ("Nexa, prendé las luces del escritorio.", false),
        ("Nexa, prendé el escritorio al 50%", false),
        ("Nexa, prendelo.", false),
    ] {
        let turn = router.route(text, clear_wake());
        let Route::Domotics(cmd) = turn.route else {
            panic!("{text}: {turn:?}");
        };
        assert_eq!(cmd.room_only, whole, "{text}");
    }
}

#[test]
fn negative_switch_forms_never_enter_the_positive_action_lexicon() {
    use nexa_nlu::grammar::GrammarBlock;
    let router = RouterEngine::default();
    for phrase in [
        "Nexa, no apagues el escritorio",
        "Nexa, no prendás la cocina.",
        "Nexa, no me enciendas la luz del living.",
        "Nexa, no me apagués las luces, por favor.",
        "Nexa, no la prendas",
        "Nexa, no me la apagues, por favor.",
        "Nexa, nunca prendas la luz",
        "Nexa, nunca prendas.",
        "Nexa, jamás me los apagues.",
        "Nexa, no prendas la luz.",
        "Nexa, no la apagues ahora.",
        "Nexa, no lo prendas todavía.",
        "Nexa, todavía no me la apagues.",
        "Nexa, no me las prendas por ahora, por favor.",
        "Nexa, tampoco prendas el escritorio ahora.",
        "Nexa, no apagues aún.",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{phrase}");
        assert_eq!(
            turn.acceptance.reason,
            GateReason::NonImmediate(GrammarBlock::Negation)
        );
        assert!(router.rejected_light_switch(&turn), "{phrase}");
        assert!(router.inferred_home_command(phrase, "living").is_none());
    }
    for phrase in [
        "Nexa, apagues el escritorio",
        "Nexa, prendas la cocina",
        "Nexa, no apagues el escritorio y prendé la luz",
        "Nexa, ¿no apagues el escritorio?",
        "Nexa, dijo que no prendas la luz.",
        "Nexa, no quiero que se oscurezca el escritorio.",
        "Nexa, no prendas la luz mañana.",
        "Nexa, «no prendas la luz»",
        "Nexa, no, prendé la luz.",
        "Nexa, nunca la prendas mañana.",
        "Nexa, no la prendas ahora y apagá la del hall.",
        "Nexa, si no la apagues ahora.",
        "Nexa, no la prendas mientras esté la tele.",
        "Nexa, no la prendas ahora o después.",
        "Nexa, no la prendas y apagá las del hall.",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert!(!router.rejected_light_switch(&turn), "{phrase}");
        assert!(
            !matches!(turn.route, Route::Domotics(_) | Route::Compound(_)),
            "{phrase}: {turn:?}"
        );
    }
}

#[test]
fn punctuation_does_not_make_a_disconnected_prohibition_immediate() {
    use nexa_nlu::grammar::GrammarBlock;
    let router = RouterEngine::default();
    for phrase in [
        "Nexa, no apagues. El escritorio.",
        "Nexa no apagues, el escritorio.",
        "Nexa, no pagues. El escritorio.",
        "Nexa, no encendás. La cocina.",
        "Nexa, nunca prendas, el living",
        "Nexa, no me los apagues.",
        "Nexa, no la. Prendas.",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{phrase}");
        assert_eq!(
            turn.acceptance.reason,
            GateReason::NonImmediate(GrammarBlock::Negation),
            "{phrase}"
        );
        assert!(router.inferred_home_command(phrase, "living").is_none());
        if phrase.contains("pagues.") && !phrase.contains("apagues") {
            assert!(!router.rejected_light_switch(&turn));
        }
    }
    for phrase in [
        "Nexa, la pregunta de ayer fue ¿qué hora es?",
        "Nexa, mi consulta de anoche era qué hora tenés.",
        "Nexa, la pregunta anterior fue: ¿cómo está la luz del hall?",
        "Nexa, su pregunta era qué hora era",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{phrase}");
        assert_eq!(
            turn.acceptance.reason,
            GateReason::NonImmediate(GrammarBlock::ReportedSpeech),
            "{phrase}"
        );
        assert!(!router.rejected_light_switch(&turn));
        assert!(router.inferred_home_command(phrase, "living").is_none());
    }
}

#[test]
fn reported_clock_phrases_do_not_request_the_present_time() {
    let router = RouterEngine::default();
    for text in [
        "Nexa, la consulta del lunes era qué hora tenés",
        "Nexa, la pregunta del otro día fue «¿qué hora es?»",
        "Nexa, me acuerdo de la pregunta de anoche, qué hora era",
        "Nexa, en la prueba pasada dije ¿qué hora es?",
        "Nexa, el correo de la mañana decía. Qué hora es.",
        "Nexa, en esa reunión preguntaron la hora.",
        "Nexa, ayer tuviste que contestar ¿qué hora es?",
        "Nexa, ni se te ocurra. Encender la luz del living.",
        "Nexa, ni se les ocurra apagar el aire.",
    ] {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{text}");
        assert!(!turn.acceptance.accept);
        assert!(router.requested_local_read(&turn, "").is_none());
        assert!(router.inferred_home_command(text, "living").is_none());
    }
    for text in [
        "Nexa, la pregunta es cómo se cocina la acelga",
        "Nexa, ¿qué hora es en Santiago?",
        "Nexa, me acordé de una canción",
        "Nexa, ¿qué te preguntaron hoy?",
    ] {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.route, Route::SlowLlm, "{text}");
        assert!(router.requested_local_read(&turn, "").is_none());
    }
}

#[test]
fn indirect_prohibitions_only_veto_a_switch() {
    use nexa_nlu::grammar::{GrammarBlock, InferredActionLimit};
    let router = RouterEngine::default();
    for text in [
        "Nexa, que nadie me encienda la lámpara del hall.",
        "Nexa, que nadie apague el escritorio.",
        "Nexa, que a nadie se le ocurra prender el aire.",
        "Nexa, por nada del mundo la apagués.",
        "Nexa, bajo ningun concepto prendas la luz.",
        "Nexa, está prohibido encender el ventilador.",
        "Nexa, ojo con apagar la luz del living.",
        "Nexa, en ningún caso me las apagues.",
    ] {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{text}");
        assert_eq!(
            turn.acceptance.reason,
            GateReason::NonImmediate(GrammarBlock::Negation),
            "{text}"
        );
        assert!(!turn.acceptance.accept);
        assert!(!router.rejected_light_switch(&turn));
        assert!(router.requested_local_read(&turn, "").is_none());
        assert_eq!(
            router.inferred_action_limit(text),
            InferredActionLimit::Block
        );
    }
}

#[test]
fn clock_reports_and_quoted_requests_cannot_start_a_live_turn() {
    let router = RouterEngine::default();
    for text in [
        "Nexa, te pregunté qué hora tenías en el reloj.",
        "Nexa, le pedí la hora a una vecina.",
        "Nexa, pedí la hora al llegar.",
        "Nexa, ya te había pedido que me dijeras la hora.",
        "Nexa, lo de la hora se lo pregunté a Pedro.",
        "Nexa, mi pregunta sobre la hora fue el martes.",
        "Nexa, el ejemplo de la clase era este. ¿Qué hora tenemos?",
        "Nexa, entre comillas, decime la hora.",
        "Nexa, la nota termina con «¿me dirías la hora?»",
        "Nexa, “¿qué hora es exactamente?” figuraba en la tarjeta.",
        "Nexa, “¿tenés hora?” fue lo primero que escuché.",
        "Nexa, «¿me podés dar la hora?» era la última línea.",
        "Nexa, \"¿me pasás la hora?\" es el título del cuento.",
    ] {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{text}");
        assert!(!turn.acceptance.accept);
        assert!(router.requested_local_read(&turn, "").is_none());
        assert!(router.inferred_home_command(text, "living").is_none());
        assert!(!router.rejected_light_switch(&turn));
    }
}

#[test]
fn reference_guards_scope_prohibitions_to_their_objects() {
    use nexa_nlu::grammar::{GrammarBlock, InferredActionLimit};
    let router = RouterEngine::default();
    for text in [
        "Nexa, que nadie apague todo.",
        "Nexa, que nadie apague mi lámpara.",
        "Nexa, está prohibido apagar ahora la luz.",
        "Nexa, que nadie apague todas las luces.",
        "Nexa, que nadie encienda todavía su ventilador.",
        "Nexa, bajo ningún concepto prendás hoy tus luces.",
        "Nexa, por nada del mundo enciendas todas mis lámparas.",
        "Nexa, que nadie apague automáticamente nuestra luz.",
        "Nexa, está prohibido encender después esa lámpara.",
        "Nexa, que nadie apague ahora mismo ese ventilador.",
        "Nexa, que nadie la prenda.",
        "Nexa, en ningún caso me las prendas.",
    ] {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{text}");
        assert_eq!(
            turn.acceptance.reason,
            GateReason::NonImmediate(GrammarBlock::Negation),
            "{text}"
        );
        assert!(!turn.acceptance.accept);
        assert!(!router.rejected_light_switch(&turn));
        assert!(router.requested_local_read(&turn, "").is_none());
        assert_eq!(
            router.inferred_action_limit(text),
            InferredActionLimit::Block,
            "{text}"
        );
    }
}

#[test]
fn reference_guards_do_not_confuse_garments_schedules_or_examples_with_commands() {
    use nexa_nlu::grammar::InferredActionLimit;
    let router = RouterEngine::default();
    for text in [
        "Nexa, ojo con la prenda roja.",
        "Nexa, ojo con las prendas.",
        "Nexa, ojo con apagar todo el fuego.",
        "Nexa, ojo con apagar inmediatamente la fogata.",
        "Nexa, traducí «¿a qué hora es la función?» al inglés.",
        "Nexa, traducí «¿para qué hora es la reserva?» al inglés.",
        "Nexa, traducí «¿hasta qué hora es la feria?» al inglés.",
        "Nexa, por ejemplo hoy es lunes, ¿qué hora es?",
        "Nexa por ejemplo hoy es lunes que hora es",
        "Nexa, hoy por ejemplo es viernes, ¿qué hora tenemos?",
    ] {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.route, Route::SlowLlm, "{text}");
        assert!(router.requested_local_read(&turn, "").is_none());
        assert_eq!(
            router.inferred_action_limit(text),
            InferredActionLimit::Block,
            "{text}"
        );
    }
}

#[test]
fn reference_guards_still_veto_reports_after_an_aside() {
    let router = RouterEngine::default();
    for text in [
        "Nexa, mi frase favorita era decime la hora.",
        "Nexa, por ejemplo, ayer me preguntaste qué hora es.",
        "Nexa, por ejemplo, la frase de la clase fue qué hora tenemos.",
    ] {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.route, Route::Rejected, "{text}");
        assert!(!turn.acceptance.accept);
        assert!(router.requested_local_read(&turn, "").is_none());
    }
}

#[test]
fn reference_guards_leave_conversation_and_literal_messages_alone() {
    let router = RouterEngine::default();
    for text in [
        "Nexa, por nada del mundo me pierdo el partido.",
        "Nexa, está prohibido estacionar frente a la cocina.",
        "Nexa, está prohibido prender fuego en la playa.",
        "Nexa, ojo con apagar el fuego con agua.",
        "Nexa, te pedí un café a la hora del almuerzo.",
        "Nexa, que nadie se olvide del mate.",
        "Nexa, ¿de qué trata «La hora de los hornos»?",
        "Nexa, traducí «¿a qué hora es la función?» al inglés.",
        "Nexa, en el cuaderno anoté «el recreo» a la hora del almuerzo.",
        "Nexa, me pediste una receta de tortas fritas.",
        "Nexa, ¿a qué hora termina la película?",
    ] {
        assert_eq!(
            router.route(text, clear_wake()).route,
            Route::SlowLlm,
            "{text}"
        );
    }
    for text in [
        "Nexa, ¿qué hora tenemos?",
        "Nexa, ¿me dirías la hora?",
        "Nexa, ¿sabés la hora?",
    ] {
        assert_eq!(
            router.route(text, clear_wake()).route,
            Route::Time(ClockQuery::Time),
            "{text}"
        );
    }
    for (text, family, literal) in [
        (
            "Nexa, anunciá en la sala: «Está prohibido prender la luz. ¿Qué hora es?»",
            HouseholdFamily::Intercom,
            "Está prohibido prender la luz. ¿Qué hora es?",
        ),
        (
            "Nexa, recordame mañana que le pedí la hora a Juan.",
            HouseholdFamily::Reminder,
            "le pedí la hora a juan",
        ),
        (
            "Nexa, recordame mañana que ensaye «¿qué hora es?»",
            HouseholdFamily::Reminder,
            "ensaye qué hora es",
        ),
    ] {
        let turn = router.route(text, clear_wake());
        assert!(
            matches!(turn.route, Route::Household(i) if i.family == family && i.complement.contains(literal)),
            "{text}"
        );
    }
}

#[test]
fn a_polite_clock_question_requires_a_complete_addressed_surface() {
    let router = RouterEngine::default();
    for phrase in [
        "Nexa, por favor, ¿qué hora tenemos?",
        "Nexa porfa ¿qué hora es?",
        "Nexa, por favor ¿qué horas son?",
        "Nexa, ¿tenés hora, por casualidad?",
        "Nexa, ¿qué hora es exactamente?",
        "Nexa, porfa… ¿me das la hora de ahora?",
        "Nexa, ¿me hacés la gauchada de decirme la hora?",
        "Nexa qué hora es en este instante",
        "Nexa, si sos tan amable, decime la hora.",
        "Nexa, ¿podés decirme qué hora es? Gracias.",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert_eq!(turn.route, Route::SlowLlm);
        let expected = Some((PathType::FastTime, Route::Time(ClockQuery::Time)));
        assert_eq!(router.requested_local_read(&turn, ""), expected, "{phrase}");
        assert_eq!(router.requested_local_read(&turn, phrase), expected);
        for other in ["Nexa, no pregunté qué hora es", &format!("«{phrase}»")] {
            assert!(router.requested_local_read(&turn, other).is_none());
        }
    }
    for text in [
        "Nexa, por favor, ¿qué hora tenemos? Cancelá.",
        "Nexa, por favor, ¿qué hora tenemos en Madrid?",
        "Nexa, por favor. Qué hora es.",
        "Nexa, por favor, «¿qué hora tenemos?»",
        "Nexa, por favor, ¿qué hora tenemos",
        "Nexa, porfa, preguntá qué hora es",
        "Nexa, ¿qué hora es exactamente en Roma?",
        "Nexa, tenés hora, por casualidad.",
        "Nexa, ¿podés decirme qué hora es? Gracias. Cancelá.",
        "Nexa, ¿podés decirme qué hora es? Gracias a la maestra.",
        "Nexa, ¿tenés hora, por casualidad? No.",
        "Nexa, si sos tan amable, decime la hora de París.",
        "Nexa, porfa… «¿me das la hora de ahora?»",
        "Nexa, ¿me hacés la gauchada de decirme la hora y apagar la luz?",
        "Nexa qué hora es en este instante en la capital",
        "Nexa, ¿qué hora es exactamente? Después apagá la luz.",
        "Nexa, si sos tan amable, ¿cómo está la luz de la cocina?",
    ] {
        let turn = router.route(text, clear_wake());
        assert!(router.requested_local_read(&turn, "").is_none(), "{text}");
    }
}

#[test]
fn unrelated_negations_and_live_questions_keep_their_routes() {
    let router = RouterEngine::default();
    for phrase in [
        "Nexa, no pagues la factura.",
        "Nexa, no me gustó el escritorio.",
        "Nexa, no me hables de la cocina.",
        "Nexa, mi consulta es cómo cocinar boniatos",
        "Nexa, la pregunta de ayer me gustó",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert_eq!(turn.route, Route::SlowLlm, "{phrase}");
        assert!(router.inferred_home_command(phrase, "living").is_none());
    }
    for phrase in ["Nexa, ¿qué hora es?", "Nexa, decime la hora"] {
        assert!(
            matches!(router.route(phrase, clear_wake()).route, Route::Time(_)),
            "{phrase}"
        );
    }
}

#[test]
fn rioplatense_courtesy_preserves_the_complete_imperative_only() {
    let router = RouterEngine::default();
    for (plain, polite) in [
        ("Nexa, prendé la luz", "Nexa, prendeme la luz, por favor."),
        ("Nexa, encendé la luz", "Nexa, encendeme la luz."),
        ("Nexa, apagá la luz", "Nexa, apagame la luz porfa!"),
        (
            "Nexa, prendé el escritorio",
            "Nexa, prendé el escritorio, por favor.",
        ),
        (
            "Nexa, poné la luz amarilla",
            "Nexa, poneme la luz amarilla, porfa.",
        ),
        (
            "Nexa, poné la luz al 40 por ciento",
            "Nexa, poné la luz al 40 por ciento, por favor.",
        ),
    ] {
        let direct = router.route(plain, clear_wake());
        assert!(
            matches!(direct.route, Route::Domotics(_)),
            "{plain}: {direct:?}"
        );
        let actual = router.route(polite, clear_wake());
        assert_eq!(actual.route, direct.route, "{polite}: {actual:?}");
    }
    for text in [
        "Nexa, no me prendas la luz, por favor.",
        "Nexa, no encendeme la luz porfa.",
        "Nexa, ¿prendé la luz, por favor?",
        "Nexa, ¿apagame la luz, porfa.",
        "Nexa, «prendé la luz», por favor.",
        "Nexa, dijo prendé la luz, por favor.",
        "Nexa, prendé la luz. Por favor.",
        "Nexa, poné la luz al 120%, por favor.",
        "Nexa, aprendé la luz, por favor.",
        "Nexa, encendeme la luz mañana, porfa.",
        "Nexa, prendé la luz, por favor, no.",
    ] {
        let turn = router.route(text, clear_wake());
        assert!(
            !matches!(turn.route, Route::Domotics(_) | Route::Compound(_)),
            "{text}: {turn:?}"
        );
    }
}

#[test]
fn near_matches_ask_for_the_verb_but_never_supply_a_command() {
    use nexa_nlu::grammar::{
        GrammarBlock,
        HomeClarification::{LightVerb, RoomVerb},
    };
    let router = RouterEngine::default();
    let grammar = CommandGrammar::default();
    for (phrase, prompt) in [
        ("aprendé el escritorio", RoomVerb),
        ("aprende la luz", LightVerb),
        ("aprender el escritorio", RoomVerb),
        ("a aprender el escritorio", RoomVerb),
        ("aprender la luz", LightVerb),
        ("aprender a luz", LightVerb),
        ("Nexa, aprendé la luz del living", LightVerb),
    ] {
        assert_eq!(
            grammar.parse(phrase, Some("escritorio")),
            GrammarMatch::Blocked(GrammarBlock::Clarify(prompt)),
            "{phrase}"
        );
        let turn = router.route(phrase, clear_wake());
        assert_eq!(turn.route, Route::HomeClarification(prompt), "{phrase}");
        assert!(router.inferred_home_command(phrase, "escritorio").is_none());
    }
    for phrase in [
        "Nexus, prende la luz",
        "Nexus, prendé el escritorio.",
        "Nexus apagá la luz del living.",
    ] {
        assert_eq!(router.route(phrase, clear_wake()).route, Route::Rejected);
    }
}

#[test]
fn parses_room_as_light_shorthand_and_trailing_wake_word() {
    let router = RouterEngine::default();
    for (phrase, expected_op, expected_room) in [
        ("prendé el escritorio", Operation::On, "escritorio"),
        ("apagá el escritorio", Operation::Off, "escritorio"),
        ("Nexa, prendé la cocina, Nexa", Operation::On, "cocina"),
        ("Nexa, prendé la luz del baño", Operation::On, "bano"),
        ("Nexa, prendé la luz de la escalera", Operation::On, "hall"),
        ("Nexa, prendé la luz del balcón", Operation::On, "balcon"),
        ("Nexa, apagá el cuarto", Operation::Off, "cuarto"),
        ("apagá el living", Operation::Off, "living"),
        ("prendé el escritorio al 50%", Operation::On, "escritorio"),
        ("apagalo", Operation::Off, "escritorio"),
        ("apagala", Operation::Off, "escritorio"),
        ("apagarlo", Operation::Off, "escritorio"),
        ("prendelo", Operation::On, "escritorio"),
        ("prendela", Operation::On, "escritorio"),
        ("prenderlo", Operation::On, "escritorio"),
        ("prendeme el escritorio", Operation::On, "escritorio"),
        ("apagame el escritorio", Operation::Off, "escritorio"),
        (
            "Nexa, apagalo, nexa, apagalo.",
            Operation::Off,
            "escritorio",
        ),
        (
            "Nexa, buenos días, podrías prender la luz.",
            Operation::On,
            "escritorio",
        ),
        (
            "Nexa, buen día, podés apagar el escritorio",
            Operation::Off,
            "escritorio",
        ),
    ] {
        let turn = router.route(phrase, clear_wake());
        let Route::Domotics(command) = turn.route else {
            panic!("{phrase}: {turn:?}");
        };
        assert_eq!(command.domain, Domain::Light, "{phrase}");
        assert_eq!(command.operation, expected_op, "{phrase}");
        assert_eq!(command.room.as_deref(), Some(expected_room), "{phrase}");
    }
    let dim = router.route("subila al 80%", clear_wake());
    let Route::Domotics(dim_cmd) = dim.route else {
        panic!("subila al 80%: {dim:?}");
    };
    assert_eq!(dim_cmd.domain, Domain::Light);
    assert_eq!(dim_cmd.operation, Operation::SetLight);
    assert_eq!(dim_cmd.slots.brightness_pct, Some(80));
    // Non-room / non-light phrases must remain unclaimed (SlowLlm), never misclassified as lights.
    // Unaccented STT slips like "apagara"/"prendera" must not be silently dropped as future tense.
    for phrase in [
        "prendé la tele",
        "aprende a tocar guitarra",
        "aprender a cocinar",
        "aprender ingles",
        "Nexa, buenos días",
        "bajalo",
        "apagara la luz",
    ] {
        let turn = router.route(phrase, clear_wake());
        assert_eq!(turn.route, Route::SlowLlm, "{phrase}: {turn:?}");
    }

    // State questions and natural observations about devices route to SlowLlm, never FastDomotics.
    // Verbless light descriptions also fall back to SlowLlm instead of failing as incomplete_home_command.
    for text in [
        "¿Está encendida la luz?",
        "Tengo poca luz acá",
        "¿Cómo está el aire del living?",
        "Alexa, luz blanca en la luz del cuarto",
    ] {
        let turn = router.route(text, clear_wake());
        assert_eq!(turn.route, Route::SlowLlm, "{text}: {turn:?}");
    }
}

#[test]
fn next_up_requires_acoustic_evidence_and_an_explicit_home_target() {
    let router = RouterEngine::default();
    for body in [
        "apaga el aire del living.",
        "prende el aire del living en frío.",
        "poné el aire del living a 22 grados.",
        "encendé la luz del escritorio en 3000 kelvin.",
        "activá la escena matutina de la escalera.",
    ] {
        let ordinary = router.route(&format!("Nexa, {body}"), clear_wake());
        assert!(matches!(ordinary.route, Route::Domotics(_)), "{body}");
        let text = format!("Next Up, {body}");
        let recovered = router.route(&text, clear_wake());
        assert_eq!(recovered.route, ordinary.route, "{text}");
        assert!(recovered.decision.normalized_text.starts_with("next up, "));
        assert_eq!(
            router
                .route(
                    &text,
                    RouteContext {
                        source_room: None,
                        ..clear_wake()
                    }
                )
                .route,
            ordinary.route
        );
        for score in [f32::NAN, f32::INFINITY, -0.2, 0.0, 1.1] {
            let turn = router.route(
                &text,
                RouteContext {
                    wake_score: score,
                    ..clear_wake()
                },
            );
            assert_eq!(turn.route, Route::Rejected, "{text}: {score}");
        }
        for context in [
            RouteContext {
                acoustic_wake: false,
                ..clear_wake()
            },
            RouteContext {
                tv_signal: true,
                ..clear_wake()
            },
            RouteContext {
                gate: GateContext {
                    stt_vetoed: true,
                    ..GateContext::default()
                },
                ..clear_wake()
            },
        ] {
            assert!(
                matches!(router.route(&text, context).route, Route::Rejected),
                "{text}"
            );
        }
    }
    for text in [
        "Next up, ¿está prendida la luz?",
        "Next up, ¿cómo está el aire?",
        "Next up, ¿está encendida la luz del patio?",
        "Next up, prende la luz.",
        "Next up, prendela.",
        "Next up, prendé el aire en frío.",
        "Next up, activá la escena lectura.",
        "Next up, abrí la persiana del living.",
        "Next up, no apagues el aire del living.",
        "Next up, si hay sol apagá el aire del living.",
        "Next up, mañana apagá el aire del living.",
        "Next up, apaga la luz del patio.",
        "Next up, ¿apagás la luz del living?",
        "Next up, qué pasa si apagás la luz del living.",
        "Next up, turn off the living room lights.",
        "Next up, apagá la luz del living y encendé el aire de la cocina.",
        "Next up, ¿podrías decirme si apagás la luz del living?",
        "Next up, temporizador de dos minutos.",
    ] {
        let turn = router.route(text, clear_wake());
        assert!(
            matches!(turn.route, Route::Rejected | Route::RefusalOnly),
            "{text}: {turn:?}"
        );
    }
    for text in [
        "Next up prende la luz del living.",
        "Dijo Next up, apaga la luz del living.",
    ] {
        assert!(
            !matches!(
                router.route(text, clear_wake()).route,
                Route::Domotics(_) | Route::Compound(_)
            ),
            "{text}"
        );
    }
}

#[test]
fn status_questions_are_read_only_with_wakes_and_explicit_room_aliases() {
    use nexa_nlu::grammar::HomeStateQuery::*;
    let router = RouterEngine::default();
    let query = |text| router.home_state_query(&router.route(text, clear_wake()), "escritorio");
    for (phrase, expected) in [
        ("Nexa, ¿está encendida la luz?", Light("escritorio".into())),
        ("¿La luz del baño está apagada?", Light("bano".into())),
        (
            "Next up, está prendida a la luz del living.",
            Light("living".into()),
        ),
        (
            "Next Up, ¿en qué modo está el aire del living?",
            Climate("living".into()),
        ),
        (
            "Nexa, ¿cómo está el aire de la sala?",
            Climate("living".into()),
        ),
        ("¿A cuánto está el aire?", Climate("escritorio".into())),
        (
            "¿Qué temperatura hay en la sala?",
            RoomTemperature("living".into()),
        ),
        ("¿Está prendida la luz del patio?", Clarify),
        ("¿Cómo están la luz y el aire?", Clarify),
    ] {
        assert_eq!(query(phrase), Some(expected), "{phrase}");
    }
    for text in [
        "Nexa, apagá la luz",
        "¿Podés prender la luz?",
        "Tengo poca luz acá",
        "¿Qué temperatura hay afuera?",
    ] {
        assert_eq!(query(text), None, "{text}");
    }
}

#[test]
fn courtesy_inside_a_status_question_still_requires_one_known_target() {
    use nexa_nlu::grammar::HomeStateQuery::*;
    let router = RouterEngine::default();
    for (question, expected) in [
        (
            "Nexa, ¿cómo está la luz del escritorio, por favor?",
            Light("escritorio".into()),
        ),
        (
            "Nexa, como esta la luz del escritorio porfa?",
            Light("escritorio".into()),
        ),
        (
            "Nexa, ¿cómo está el aire de la cocina, por favor?",
            Climate("cocina".into()),
        ),
        ("Nexa, ¿cómo está la luz del patio, por favor?", Clarify),
        ("Nexa, ¿cómo está la luz del escritorioporfa?", Clarify),
        ("Nexa, ¿cómo está la luz del escritorio porfa.?", Clarify),
        ("Nexa, ¿cómo está la luz del escritorio porfa!?", Clarify),
        ("Nexa, ¿cómo está la luz del escritorio porfa. ?", Clarify),
        ("Nexa, ¿cómo está la luz del escritorio porfa,?", Clarify),
        ("Nexa, ¿cómo está la luz del escritorio porfa;?", Clarify),
        ("Nexa, ¿cómo está la luz del escritorio porfa…?", Clarify),
        (
            "Nexa, ¿cómo está la luz del escritorio porfa porfa?",
            Clarify,
        ),
        (
            "Nexa, ¿cómo está la luz de la cocina del living, por favor?",
            Clarify,
        ),
        (
            "Nexa, ¿cómo está la luz del escritorio por favor por favor?",
            Clarify,
        ),
        (
            "Nexa, ¿cómo está la luz del escritorio. Por favor?",
            Clarify,
        ),
        (
            "Nexa, ¿cómo está la luz del escritorio, por favor??",
            Clarify,
        ),
        (
            "Nexa, ¿cómo está la luz «del escritorio», por favor?",
            Clarify,
        ),
    ] {
        let turn = router.route(question, clear_wake());
        assert!(!matches!(turn.route, Route::Domotics(_)), "{question}");
        assert_eq!(
            router.home_state_query(&turn, "living"),
            Some(expected),
            "{question}"
        );
    }
    for other in [
        "Nexa, ¿porfa?",
        "Nexa, ¿ porfa?",
        "Nexa, ¿podrías apagar la luz, por favor?",
    ] {
        let turn = router.route(other, clear_wake());
        assert_eq!(router.home_state_query(&turn, "living"), None, "{other}");
    }
}

#[test]
fn a_recovered_capture_requires_an_explicit_destination_and_never_guesses() {
    let router = RouterEngine::default();
    let context = RouteContext {
        source_room: None,
        ..clear_wake()
    };
    for text in [
        "Nexa, prendé la luz del escritorio",
        "Nexa, poné la luz de la cocina al 40%",
        "Nexa, poné el aire del living a veintidós grados",
        "Nexa, activá la escena lectura del living",
    ] {
        let mut turn = router.route(text, context);
        assert!(router.restrict_recovered_home(&mut turn), "{text} {turn:?}");
        assert!(
            matches!(turn.route, Route::Domotics(ref c) if c.room.is_some()),
            "{text} {turn:?}"
        );
    }
    for text in [
        "Nexa, prendé la luz",
        "Nexa, apagá el aire",
        "Nexa, activá la escena lectura",
        "Nexa, ¿cómo está la luz?",
        "Nexa, activá la escena general living",
    ] {
        let mut turn = router.route(text, context);
        assert!(router.restrict_recovered_home(&mut turn), "{text} {turn:?}");
        assert_eq!(turn.route, Route::RoomRequired, "{text}");
    }
    for text in [
        "Nexa, ¿cómo está el aire del living?",
        "Nexa, ¿qué temperatura hay en el living?",
        "Nexa, ¿está prendida la luz de la cocina?",
    ] {
        let mut turn = router.route(text, context);
        assert!(router.restrict_recovered_home(&mut turn), "{text} {turn:?}");
        assert!(matches!(turn.route, Route::HomeState(_)), "{text} {turn:?}");
    }
    for text in [
        "Prendé la luz del living",
        "Next up, prendé la luz del living",
        "Nexa, aprendé la luz del living",
        "Nexa, luz del living al 40%",
        "Nexa, activá la escena cocina del living",
        "Nexa, activá la escena cine y lectura del living",
        "Nexa, no prendas la luz del living",
        "Nexa, prendé la luz del living mañana",
        "Nexa, subí la persiana del living",
        "Nexa, poné un temporizador de cinco minutos",
        "Nexa, qué hora es",
        "Nexa, prendé la luz del living y apagá la de la cocina",
        "Nexa, contame algo",
    ] {
        let mut turn = router.route(text, context);
        assert!(
            !router.restrict_recovered_home(&mut turn),
            "{text} {turn:?}"
        );
    }
    for rejected in [
        RouteContext {
            tv_signal: true,
            ..context
        },
        RouteContext {
            gate: GateContext {
                stt_vetoed: true,
                ..GateContext::default()
            },
            ..context
        },
    ] {
        let mut turn = router.route("Nexa, encendé la luz del living", rejected);
        assert!(!router.restrict_recovered_home(&mut turn));
    }
}

#[test]
fn acoustic_only_questions_are_an_exact_read_only_subset() {
    let router = RouterEngine::default();
    for text in [
        "¿Cómo está la luz del escritorio?",
        "Como esta la luz de la oficina",
        "Cómo está la luz de el escritorio",
        "Cómo está el aire de el escritorio",
        "Qué temperatura hay de el escritorio",
        "Cómo están las luces de la cocina",
        "Qué brillo tiene la luz de la cocina",
        "¿Qué brillo tiene la luz de cocina?",
        "A qué temperatura está el aire en la sala",
        "¿Cómo está el aire del living?",
        "En qué modo está el aire de la sala",
        "Qué temperatura hay en el living",
    ] {
        let turn = router.route(text, clear_wake());
        assert!(
            router.explicit_state_question(&turn).is_some(),
            "{text} {turn:?}"
        );
    }
    for text in [
        "prendé la luz del living",
        "¿cómo está la luz?",
        "Cómo está la luz del patio",
        "Está encendida la luz de el escritorio.",
        "La luz del living está prendida",
        "¿Cómo está la luz del living y de la cocina?",
        "Cómo está el aire del living, apagalo",
        "¿Cómo está la luz del living mañana?",
        "¿Qué temperatura hay afuera?",
        "¿Cómo está la luz de la sala de cine?",
        "next up, como está la luz del living",
        "Alexa, ¿cómo está la luz del living?",
        "¿Cómo está tu día?",
        "Nexa, apagá todo",
    ] {
        assert!(
            router
                .explicit_state_question(&router.route(text, clear_wake()))
                .is_none(),
            "{text}"
        );
    }
}

#[test]
fn short_polar_questions_must_be_marked_and_cannot_be_an_order_or_a_statement() {
    let router = RouterEngine::default();
    let check = |text| router.explicit_state_question(&router.route(text, clear_wake()));
    for text in [
        "¿Está prendida la luz del escritorio?",
        "¿Está apagada la luz de la oficina?",
        "¿Está encendida la luz de el escritorio?",
        "¿La luz del escritorio está prendida?",
        "¿Están apagadas las luces de la cocina?",
        "¿Las luces del living están encendidas?",
        "¿Está prendido el aire en el living?",
        "¿El aire de la sala está apagado?",
    ] {
        assert!(check(text).is_some(), "{text}");
    }
    for text in [
        "Está prendida la luz del escritorio.",
        "La luz del escritorio está prendida.",
        "¿Está prendida la luz del escritorio",
        "Está prendida la luz del escritorio?",
        "¿Está prendida la luz?",
        "¿Está prendida la luz del patio?",
        "¿Está prendida la luz del escritorio y del living?",
        "¿Está prendida la luz del escritorio? Apagala.",
        "¿Está encendida la luz del escritorio o apagada?",
        "¿Está prendida? ¿La luz del escritorio?",
        "¿Está prendida, la luz del escritorio?",
        "¿Apagá la luz del escritorio?",
        "¿Está prendida la luz del escritorio mañana?",
        "¿Está prendida el aire del living?",
        "¿Está apagado el aire del living? ¿Y el tuyo?",
        "¿Ella dijo que está apagada la luz del escritorio?",
    ] {
        assert!(check(text).is_none(), "{text}");
    }
}

#[test]
fn an_inferred_action_cannot_override_plain_speech_with_or_without_a_device() {
    use nexa_nlu::grammar::InferredActionLimit::{Block, LocalLightOn, Standard};
    let router = RouterEngine::new(RouterSettings {
        wake_words: vec!["luna".into()],
        ..Default::default()
    });
    for s in [
        "Nexa, no apagues el escritorio.",
        "Nexa, no aparece el escritorio.",
        "Nexa, dejalo como está, no.",
        "Apagalo mañana",
        "Nexa, si llueve apagalo",
        "Nexa, me dijo que encienda todo",
        "Nexa, apagué el escritorio.",
        "Nexa, voy a prender el escritorio",
        "¿Prendé el escritorio?",
        "Nexa, ¿cuándo se apaga la luz del escritorio?",
        "Nexa, ¿podés no apagarlo?",
        "Nexa, ¿está oscuro?",
        "Tengo poca luz, ¿podés prender la luz del escritorio?",
        "Nexa, no veo nada",
        "Estoy sin luz",
        "Tengo poca luz, no veo",
        "Nexa, está oscuro pero no prendas nada",
        "Luna, ¿cuándo se apaga el escritorio?",
        "Olvidate de prenderlo",
        "Cancelá el pedido",
        "Dejá de apagarlo",
        "Nexa, ¿podés contarme cómo se apaga el aire?",
        "Nexa, la luz del escritorio está apagada",
        "Nexa, sin encender el aire",
        "Nexa, por qué se apagó",
        "Nexa, decime si quedó encendida",
        "",
    ] {
        assert_eq!(router.inferred_action_limit(s), Block, "{s}");
    }
    for s in [
        "Tengo poca luz acá",
        "Nexa, está oscuro",
        "Luna, está muy oscuro acá",
        "Tengo poca luz, ¿podés prender?",
        "Nexa, hay poca luz",
    ] {
        assert_eq!(router.inferred_action_limit(s), LocalLightOn, "{s}");
    }
    for s in [
        "Luna, ¿podés por favor prender la lámpara?",
        "¿Podés encenderme la lámpara?",
        "Nexa, ¿podés prender la luz?",
        "Nexa, buenos días, prendé la luz",
        "Nexa, prendelo ahora.",
    ] {
        assert_eq!(router.inferred_action_limit(s), Standard, "{s}");
    }
}

#[test]
fn model_proposals_require_whole_utterance_evidence_for_the_exact_command()
-> Result<(), &'static str> {
    let router = RouterEngine::new(RouterSettings {
        wake_words: vec!["luna".into()],
        ..Default::default()
    });
    let command = |text| router.inferred_home_command(text, "living");
    for phrase in [
        "Nexa, dame una receta de pan",
        "Nexa, repetí la frase encendé la luz",
        "Luna, ¿podés repetir prendé la luz?",
        "Nexa, guardá un recordatorio para apagar la luz",
        "Nexa, apagué la luz",
        "Nexa, podés apagar la luz cuando lleguen",
        "Nexa, ¿podés por favor no encender la luz?",
        "Nexa, ¿podés por favor encender la luz de la terraza?",
        "Nexa, ¿podés encenderme el escritorio?",
        "Nexa, prendé el escritorio",
        "Nexa, apagá el escritorio",
        "Nexa, ¿podés encenderme la luz? Apagala",
        "Nexa, prendé la luz. Por favor.",
        "Nexa, apagá la luz. Por favor.",
        "Nexa, ¿podés encender la luz. Por favor?",
        "Nexa, ¿podés encender la luz? Por favor.",
        "Nexa, ¿podés encenderme la luz, hace frío y apagá el aire?",
        "Nexa, ¿podés encenderme la luz del living y de la cocina?",
        "Nexa, ¿podés prenderme la luz mañana?",
        "Nexa, ¿podés abrir la puerta?",
        "Nexa, prender la luz es una expresión",
        "Nexa, «prendé la luz»",
        "Nexa, hay poca luz",
        "Nexa, aprende la luz",
        "Nexa, luz al 50%",
        "Nexa, buenas noches",
    ] {
        assert!(command(phrase).is_none(), "{phrase}");
    }
    for phrase in [
        "Nexa, ¿podés por favor encender la luz?",
        "Nexa, ¿podés encender la luz, por favor?",
        "Nexa, encendé la luz, por favor.",
        "Luna, ¿podrías prenderme la luz?",
        "Luna, ¿puedes encenderme la luz por favor?",
    ] {
        let cmd = command(phrase).ok_or(phrase)?;
        assert_eq!((cmd.domain, cmd.operation), (Domain::Light, Operation::On));
        assert_eq!(cmd.room.as_deref(), Some("living"));
    }
    let off = command("Luna, ¿podés apagarme la luz de la cocina?").ok_or("off")?;
    assert_eq!(off.operation, Operation::Off);
    assert_eq!(off.room.as_deref(), Some("cocina"));
    let level = command("Nexa, ¿podés por favor poner la luz al 40%?").ok_or("level")?;
    assert_eq!(level.slots.brightness_pct, Some(40));
    let climate = command("¿Podés por favor poner el aire en 22,5 grados?").ok_or("climate")?;
    assert_eq!(climate.slots.temperature, Some(22.5));
    let mode = command("¿Podés por favor poner el aire del living en frío?").ok_or("mode")?;
    assert_eq!(mode.slots.hvac_mode, Some(HvacMode::Cool));
    let scene = command("¿Podés por favor activar la escena lectura?").ok_or("scene")?;
    assert_eq!(scene.operation, Operation::ActivateScene);
    assert_eq!(scene.target, "lectura");
    Ok(())
}

#[test]
fn yellow_is_a_color_and_warm_is_a_temperature() {
    let grammar = CommandGrammar::default();
    for phrase in [
        "Nexa, poné la luz amarilla",
        "Nexa, poneme la luz en amarillo",
        "Nexa, poné la luz de color amarillo",
        "Nexa, poné las luces amarillas",
        "Nexa, poné la luz del escritorio en amarillo",
        "Nexa, poné la luz amarilla del escritorio",
    ] {
        let actual = grammar.parse(phrase, Some("escritorio"));
        let GrammarMatch::Command(ref cmd) = actual else {
            panic!("not a command for {phrase}: {actual:?}");
        };
        assert_eq!(cmd.room.as_deref(), Some("escritorio"), "{phrase}");
        assert_eq!(cmd.operation, Operation::SetLight, "{phrase}");
        assert_eq!(cmd.slots.rgb_color, Some([255, 255, 0]), "{phrase}");
        assert_eq!(cmd.slots.color_temp_kelvin, None, "{phrase}");
    }
    for phrase in [
        "Nexa, poné la luz amarilla y azul",
        "Nexa, poné la luz amarilla del galpón remoto",
        "Nexa, no pongas la luz amarilla",
        "Nexa, poné la luz amarilla y cálida",
        "Nexa, poné la luz amarilla en 2700 kelvin",
        "Nexa, poné la luz amarilla de la cocina del living",
    ] {
        let parsed = grammar.parse(phrase, Some("escritorio"));
        assert!(
            !matches!(parsed, GrammarMatch::Command(_)),
            "{phrase} {parsed:?}"
        );
    }
    for phrase in [
        "Nexa, poné la luz cálida",
        "Nexa, poné la luz amarillenta",
        "Nexa, poné la luz en 2700 kelvin",
    ] {
        let GrammarMatch::Command(cmd) = grammar.parse(phrase, Some("escritorio")) else {
            panic!("missing temperature command")
        };
        assert_eq!(cmd.slots.rgb_color, None);
        assert_eq!(cmd.slots.color_temp_kelvin, Some(2700));
    }
}

#[test]
fn punctuation_can_close_only_the_address_it_opens() {
    let router = RouterEngine::default();
    let base = router.route("Nexa, apagá la luz.", clear_wake());
    assert!(matches!(&base.route,Route::Domotics(c) if c.operation==Operation::Off));
    for word in ["¿Nexa?", "¿NEXA?"] {
        for (tail, expected) in [
            ("Apagá la luz.", &base.route),
            (
                "Prendé la luz.",
                &router.route("Nexa, prendé la luz.", clear_wake()).route,
            ),
            (
                "¿Cómo está la luz?",
                &router.route("Nexa, ¿cómo está la luz?", clear_wake()).route,
            ),
        ] {
            let raw = format!("{word} {tail}");
            let turn = router.route(&raw, clear_wake());
            assert_eq!(&turn.route, expected, "{raw}");
            assert_eq!(turn.decision.normalized_text, normalize_utterance(&raw));
        }
    }
    for raw in [
        "¿Nexa? ¿Apaga la luz?",
        "¿Nexa? Apaga la luz?",
        "¿Nexa? No apagues la luz.",
        "¿Nexa? Apagá la luz, mejor no.",
        "¿Nexa? Dijo que apaga la luz.",
        "¿Nexa? Si apaga la luz.",
        "¿Nexa? «Apagá la luz».",
        "¿Nexa? ¿Prende el escritorio?",
        "¿Nexa? ¿Pone la luz amarilla?",
        "¿Nexa apaga la luz?",
        "¿Nexa, apaga la luz?",
        "¿Nexa, apaga la luz",
    ] {
        let turn = router.route(raw, clear_wake());
        assert!(
            !matches!(turn.route, Route::Domotics(_) | Route::Compound(_)),
            "{raw}"
        );
    }
}
