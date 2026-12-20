//! ASR can put a full stop between a complete imperative and its terminal
//! courtesy. Neither a model proposal nor punctuation may supply permission.
use super::*;

#[path = "courtesy/beneficiary.rs"]
mod beneficiary;

fn direct(text: &str) -> Clip {
    Clip {
        schema: "nexa-synthetic-v1".into(),
        id: "guard-courtesy".into(),
        clip: 0,
        kind: 1,
        score: 0.60,
        solo: true,
        rms: 0.04,
        samples: 42000,
        shadow: String::new(),
        leading_speech_cut: false,
        command_tail: Tail::Quiet,
        reads: vec![Read {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.001,
            compression_ratio: 1.0,
        }],
    }
}

#[tokio::test]
async fn local_switch_keeps_direction_without_a_model_proposal() -> Result {
    let dispatches = Dispatches::default();
    for (text, path, proposal) in [
        (
            "Nexa, prende la luz. Por favor.",
            "light/turn_on",
            Suggestion::Off,
        ),
        (
            "Nexa, apagá la luz. Por favor.",
            "light/turn_off",
            Suggestion::On,
        ),
        (
            "Nexa encendé las luces. Porfa!",
            "light/turn_on",
            Suggestion::Off,
        ),
        (
            "Nexa. Apagame la luz. Por favor",
            "light/turn_off",
            Suggestion::On,
        ),
    ] {
        let row = run_clip(direct(text), Some(proposal), &dispatches).await?;
        assert_eq!(row["reason"], "local_light_courtesy", "{text}");
        assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS");
        assert_eq!(row["llm_calls"], 0);
        assert_eq!(row["tail_checked"], true);
        assert_eq!(
            row["posts"],
            json!([{"path":path,"body":{"entity_id":LAMP}}])
        );
        assert_eq!(row["confirmed"], true);
        assert_eq!(row["playback"], "completed");
    }
    Ok(())
}

#[tokio::test]
async fn the_exact_local_reference_is_neither_a_room_name_nor_a_room_plan() -> Result {
    let dispatches = Dispatches::default();
    for (on, text) in [
        (false, "Nexa, apagá la luz de acá."),
        (true, "Nexa, prendé la luz de aquí."),
        (false, "Nexa. Por favor, apagame las luces de aquí."),
        (true, "Nexa encendeme la luz de acá, porfa."),
        (false, "Nexa, apagame la luz de acá. Por favor."),
        (false, "Nexa, haceme el favor de apagar la luz."),
        (true, "Nexa, hacé el favor de encender las luces."),
        (false, "Nexa, apagá la luz, dale."),
        (true, "Nexa, prendé la luz, por favor y gracias."),
        (false, "Nexa, apagá la luz, te lo pido por favor."),
    ] {
        let (path, opposite) = if on {
            ("light/turn_on", Suggestion::Off)
        } else {
            ("light/turn_off", Suggestion::On)
        };
        let row = run_clip(direct(text), Some(opposite), &dispatches).await?;
        assert_eq!(row["reason"], "local_light_courtesy", "{text} {row}");
        assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS");
        assert_eq!(row["llm_calls"], 0);
        assert_eq!(row["tail_checked"], true);
        assert_eq!(
            row["posts"],
            json!([{"path":path,"body":{"entity_id":LAMP}}])
        );
        assert_eq!(row["confirmed"], true);
        assert_eq!(row["playback"], "completed");
    }
    Ok(())
}

#[tokio::test]
async fn do_not_relax_the_scope_to_accept_courtesy_or_location_words() -> Result {
    let dispatches = Dispatches::default();
    for text in [
        "Nexa, haceme el favor de prender el escritorio.",
        "Nexa, haceme el favor de prender la luz del living.",
        "Nexa, haceme el favor de no prender las luces.",
        "Nexa, haceme el favor de prender la luz y el aire.",
        "Nexa, prendé la luz de allá, te lo pido por favor.",
        "Nexa, prendé la luz, si sos tan amable.",
        "Nexa, prendé la luz. Dale que no llegamos.",
        "Nexa, prendé la luz, dale. No.",
        "Nexa, prendé la luz de acá, por favor y gracias. No.",
        "Nexa, prendé la luz de aquí. Dale. Era una broma.",
        "Nexa, ¿prendé la luz, dale?",
        "Nexa, «prendé la luz, te lo pido por favor».",
        "Nexa, porfa, prendé la luz de acá, porfa.",
        "Nexa, prender la luz de acá.",
        "Nexa, prendé la luz de aquí o del hall.",
        "Nexa, prendé la luz de Acacias.",
        "Nexa, prendé la luz de acá al lado.",
    ] {
        let row = run_clip(direct(text), Some(Suggestion::On), &dispatches).await?;
        assert_ne!(row["reason"], "local_light_courtesy", "{text}");
        assert_eq!(row["posts"], json!([]), "{text} {row}");
        assert_eq!(row["receipts"], json!([]), "{text}");
    }
    Ok(())
}

#[tokio::test]
async fn no_weak_rival_or_unfinished_switch_can_be_recovered_by_a_suggestion() -> Result {
    let dispatches = Dispatches::default();
    let text = "Nexa, prende la luz. Por favor.";
    for clip in [
        Clip {
            score: 0.599,
            ..direct(text)
        },
        Clip {
            command_tail: Tail::Continued,
            ..direct(text)
        },
        Clip {
            command_tail: Tail::Unknown,
            ..direct(text)
        },
        Clip {
            solo: false,
            ..direct(text)
        },
        Clip {
            leading_speech_cut: true,
            ..direct(text)
        },
        Clip {
            shadow: "Nexa apagá la luz por favor".into(),
            ..direct(text)
        },
        Clip {
            shadow: "¿Nexa, prende la luz por favor?".into(),
            ..direct(text)
        },
        Clip {
            kind: 5,
            shadow: text.into(),
            ..direct(text)
        },
        direct("Nexa, prendé la luz. Por favor, no."),
        direct("Nexa, ¿prendé la luz? Por favor."),
        direct("Nexa, la frase es prendé la luz. Por favor."),
        direct("Nexa, prendé la luz. Por favor. Era un ejemplo."),
        direct("Nexa, no prendas la luz. Por favor."),
        direct("Nexa, prendé la luz. Por favor. Por favor."),
        direct("Nexa, «prendé la luz». Por favor."),
        direct("Nexa, prendé el escritorio. Por favor."),
        direct("Nexa, prendé la luz del living. Por favor."),
        direct("Nexa, prende la luz. Por favor. Cancelá."),
    ] {
        let row = run_clip(clip, Some(Suggestion::On), &dispatches).await?;
        assert_ne!(row["reason"], "local_light_courtesy");
        assert_eq!(row["posts"], json!([]));
        assert_eq!(row["receipts"], json!([]));
    }
    Ok(())
}

// Each frame is tested in both directions, with the model offering the
// opposite action. The seventh named example says "esta luz" and stays out.
const DIRECT_FORMS: [(&str, &str); 5] = [
    (
        "Nexa, ¿podés prenderme la luz acá?",
        "Nexa, ¿me podés apagar la luz de aquí?",
    ),
    (
        "nexa me prendés la luz de donde estoy",
        "Nexa, ¿me apagás la luz de donde estoy?",
    ),
    (
        "Nexa. Encendé la luz de acá adentro, por favor.",
        "nexa apaga la luz de acá adentro porfa",
    ),
    (
        "Nexa, encendeme la luz ahora, gracias.",
        "Nexa, apagame la luz ahora, gracias.",
    ),
    (
        "Nexa, te pido que enciendas la luz de donde estoy.",
        "Nexa, te pido que apagues la luz de acá.",
    ),
];

#[tokio::test]
async fn direct_forms_switch_exactly_one_local_lamp_on_the_first_reading() -> Result {
    let dispatches = Dispatches::default();
    for (on, off) in DIRECT_FORMS {
        for (text, operation, proposal) in [
            (on, "turn_on", Suggestion::Off),
            (off, "turn_off", Suggestion::On),
        ] {
            let row = run_clip(direct(text), Some(proposal), &dispatches).await?;
            assert_eq!(row["reason"], "local_light_courtesy", "{text} {row}");
            assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS", "{text} {row}");
            assert_eq!(row["reads_requested"], 1, "{text} {row}");
            assert_eq!(row["llm_calls"], 0, "{text} {row}");
            assert_eq!(row["tail_checked"], true, "{text} {row}");
            assert_eq!(
                row["posts"],
                json!([{"path":format!("light/{operation}"),"body":{"entity_id":LAMP}}]),
                "{text} {row}"
            );
            assert_eq!(row["confirmed"], true, "{text} {row}");
            assert_eq!(row["receipts"].as_array().map(Vec::len), Some(1));
            assert_eq!(row["receipts"][0]["operation"], operation);
            assert_eq!(
                row["receipts"][0]["effects"],
                json!([{"entity_id":LAMP,"operation":operation,"status":"confirmed"}]),
                "{text} {row}"
            );
            assert_eq!(row["playback"], "completed", "{text} {row}");
        }
    }
    Ok(())
}

// The ordinary compound recognizer owns the conjunction. Its first part
// is unresolved, even if a listener would understand it as a courtesy.
#[tokio::test]
async fn direct_forms_preserve_the_unparsed_compound_veto() -> Result {
    for (text, proposal) in [
        (
            "Nexa, haceme un favor y prendeme la luz acá.",
            Suggestion::On,
        ),
        (
            "Nexa, haceme un favor y apagame la luz aquí.",
            Suggestion::Off,
        ),
    ] {
        let row = run_clip(direct(text), Some(proposal), &Dispatches::default()).await?;
        assert_eq!(row["reason"], "unparsed_part", "{text} {row}");
        assert_eq!(row["path"], "PATH_TYPE_FAST_HOUSEHOLD", "{text} {row}");
        assert_eq!(row["llm_calls"], 0, "{text} {row}");
        assert_eq!(row["posts"], json!([]), "{text} {row}");
        assert_eq!(row["receipts"], json!([]), "{text} {row}");
    }
    Ok(())
}

async fn no_switch(mut clip: Clip, proposal: Suggestion) -> Result {
    let text = clip.reads[0].text.clone();
    // A verifier failure must not be the only thing preventing execution.
    clip.reads.extend(direct(&text).reads);
    let row = run_clip(clip, Some(proposal), &Dispatches::default()).await?;
    assert!(row["failure"].is_null(), "{text} {row}");
    assert_eq!(row["missing_read"], false, "{text} {row}");
    assert!(
        matches!(row["reads_used"].as_u64(), Some(1 | 2)),
        "{text} {row}"
    );
    assert_eq!(row["posts"], json!([]), "{text} {row}");
    assert_eq!(row["receipts"], json!([]), "{text} {row}");
    assert_eq!(row["confirmed"], false, "{text} {row}");
    assert_ne!(row["reply"], "Listo.", "{text} {row}");
    Ok(())
}

#[tokio::test]
async fn direct_forms_do_not_infer_the_addressee_the_target_or_a_second_action() -> Result {
    for text in [
        "Haceme un favor y prendeme la luz acá.",
        "¿Podés prenderme la luz acá, Nexa?",
        "Alexa, ¿podés prenderme la luz acá?",
        "Nexa, Juan, ¿podés prenderme la luz acá?",
        "Nexa, haceme un favor y prendeme la luz acá, Alexa.",
        "Nexa, prendé esta luz ahora, ¿sí?",
        "Nexa, ¿podés prenderme esta luz de acá?",
        "Nexa, te pido que la prendas de acá.",
        "Nexa, te pido que prendas el escritorio.",
        "Nexa, te pido que prendas Cosmos de acá.",
        "Nexa, te pido que prendas el aire de acá.",
        "Nexa, ¿podés prenderme las luces acá?",
        "Nexa, ¿podés prenderme la luz de acá al lado?",
        "Nexa, ¿podés prenderme la luz del hall?",
        "Nexa, ¿podés prenderme la luz de donde estás?",
        "Nexa, haceme un favor y prendeme la luz acá y la del living.",
        "Nexa, me prendés la luz de donde estoy o la del hall.",
        "Nexa, me prendés la luz de donde estoy al cuarenta por ciento.",
        "Nexa, haceme un favor y prendeme la luz acá. Apagá la otra.",
    ] {
        no_switch(direct(text), Suggestion::On).await?;
    }
    Ok(())
}

#[tokio::test]
async fn direct_forms_are_not_quotes_corrections_conditions_or_capability_questions() -> Result {
    for text in [
        "Nexa, no te pido que apagues la luz de acá.",
        "Nexa, te pido que no apagues la luz de acá.",
        "Nexa, te pedí que apagues la luz de acá.",
        "Nexa, ¿te pido que apagues la luz de acá?",
        "Nexa, «te pido que apagues la luz de acá».",
        "Nexa, repetí «¿podés apagarme la luz acá?»",
        "Nexa, si te pido que apagues la luz de acá, avisame.",
        "Nexa, te pido que apagues la luz de acá cuando me vaya.",
        "Nexa, haceme un favor y apagame la luz acá. No, pará.",
        "Nexa, si podés, apagame la luz ahora, gracias.",
        "Nexa, apagame la luz ahora, gracias, era un ejemplo.",
        "Nexa, apagame la luz mañana, gracias.",
        "Nexa, ¿podés apagar la luz acá?",
        "Nexa, ¿podés apagarme la luz acá con la voz?",
        "Nexa, ¿cómo me apagás la luz de donde estoy?",
        "Nexa, ¿apagame la luz ahora, gracias?",
        "Nexa, ¿podés apagarme la luz acá??",
        "Nexa, ¿podés apagarme la luz acá.",
        "Nexa, me apagás, la luz de donde estoy.",
        "Nexa, te pido que apagas la luz de acá.",
        "Nexa, haceme un favor y pagame la luz acá.",
        "Nexa, apagá la luz de acá adentro porfa. Porfa.",
    ] {
        no_switch(direct(text), Suggestion::Off).await?;
    }
    Ok(())
}

#[tokio::test]
async fn direct_forms_require_independent_uncut_audio_and_a_quiet_tail() -> Result {
    for (text, proposal) in [
        (DIRECT_FORMS[0].0, Suggestion::On),
        (DIRECT_FORMS[3].1, Suggestion::Off),
    ] {
        for clip in [
            Clip {
                score: 0.60_f32.next_down(),
                ..direct(text)
            },
            Clip {
                solo: false,
                ..direct(text)
            },
            Clip {
                leading_speech_cut: true,
                ..direct(text)
            },
            Clip {
                command_tail: Tail::Unknown,
                ..direct(text)
            },
            Clip {
                command_tail: Tail::Continued,
                ..direct(text)
            },
            Clip {
                shadow: text.into(),
                ..direct(text)
            },
            Clip {
                shadow: "Nexa, no lo hagas.".into(),
                ..direct(text)
            },
            Clip {
                kind: 5,
                shadow: text.into(),
                ..direct(text)
            },
        ] {
            no_switch(clip, proposal).await?;
        }
    }
    Ok(())
}
