//! ASR can put a full stop between a complete imperative and its terminal
//! courtesy. Neither a model proposal nor punctuation may supply permission.
use super::*;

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
