//! A model cannot confirm an unresolved dimming request without a receipt.
use super::*;

const REQUEST: &str = "Nexa, dejame la luz un 40% más baja.";

async fn check(route: Route, request: &str, sample: Sample) -> Result {
    let Exchange {
        reply,
        delivery,
        after,
        history,
    } = tokio::time::timeout(
        Duration::from_secs(15),
        exchange_for(route, sample, request),
    )
    .await??;
    if sample.claim.is_none() {
        assert_eq!(delivery.spoken, reply);
        assert_eq!(history, reply);
        if route == Route::Chat {
            // The streamed text is spoken and remembered. Only a fixed
            // notice would set routing.reply in the panel on this path.
            assert!(after.is_empty());
        } else {
            assert_eq!(after, reply);
        }
        return Ok(());
    }
    assert!(delivery.before.is_empty() || delivery.before == NO_RECEIPT);
    assert_eq!(after, NO_RECEIPT);
    assert!(history.is_empty());
    // The streamed route releases a complete, harmless first sentence
    // even when both sentences were sent in a single delta. Never include
    // the following acknowledgement in speech, the panel or history.
    let prefix = if sample.first == DEFINITION {
        Some(DEFINITION)
    } else {
        sample.first.strip_suffix(" Listo.").filter(|lead| {
            matches!(
                *lead,
                "Hechos: la lámpara admite varios niveles."
                    | "En el cuento: la luz del hall quedó más tenue."
            )
        })
    };
    let expected = match (route, prefix) {
        (Route::Chat, Some(lead)) => format!("{lead} {NO_RECEIPT}"),
        _ => NO_RECEIPT.to_owned(),
    };
    assert_eq!(delivery.spoken, expected);
    assert!(!delivery.early_frame || sample.first == DEFINITION);
    Ok(())
}

pub(super) const DIM: &str = "Nexa, bajame la luz.";
pub(super) const RAISE: &str = "Nexa, subime las luces.";
pub(super) const MODAL: &str = "Nexa, ¿podés por favor poner la luz al 40%?";

const ROOM: &str = "Nexa, dejame la luz al 40% en el dormitorio.";

macro_rules! without_effect {
    ($id:ident, $via:ident, $request:expr, $answer:expr, $veto:expr) => {
        #[tokio::test]
        async fn $id() -> Result {
            let sample = Sample {
                label: stringify!($id),
                first: $answer,
                second: "",
                claim: ($veto).then_some($answer),
            };
            check(Route::$via, $request, sample).await
        }
    };
}

macro_rules! route {
    ($id:ident, $route:ident) => {
        mod $id {
            use super::*;

            without_effect!(relative, $route, REQUEST, "Quedó un 40% más baja.", true);
            without_effect!(just_down, $route, DIM, "Listo.", true);
            without_effect!(just_up, $route, RAISE, "Quedaron más altas.", true);
            without_effect!(
                modal_no_value,
                $route,
                "Nexa, ¿me podés bajar el brillo de la luz?",
                "Hecho.",
                true
            );
            without_effect!(here_tail, $route, REQUEST, "Quedó al 40% acá.", true);
            without_effect!(warmer_reply, $route, REQUEST, "Quedó más cálida.", true);
            without_effect!(
                facts,
                $route,
                REQUEST,
                "Hechos: la lámpara admite varios niveles.",
                false
            );
            without_effect!(facts_bare_pct, $route, REQUEST, "Hechos: al 40%.", true);
            without_effect!(
                facts_bare_color,
                $route,
                REQUEST,
                "Hechos: en amarillo.",
                true
            );
            without_effect!(
                facts_bare_relative,
                $route,
                REQUEST,
                "Hechos: un 40% más baja.",
                true
            );
            without_effect!(
                facts_room_value,
                $route,
                REQUEST,
                "Hechos: la luz del hall al 40%.",
                true
            );
            without_effect!(
                facts_here_value,
                $route,
                REQUEST,
                "Hechos: al 40% acá.",
                true
            );
            without_effect!(
                facts_subject_comma,
                $route,
                REQUEST,
                "Hechos: la luz, al 40%.",
                true
            );
            without_effect!(facts_dash, $route, REQUEST, "Hechos — al 40%.", true);
            without_effect!(
                facts_there_value,
                $route,
                REQUEST,
                "Hechos: ahí al 40%.",
                true
            );
            without_effect!(
                facts_color_list,
                $route,
                REQUEST,
                "Hechos: azul, rojo y verde están disponibles.",
                false
            );
            without_effect!(
                facts_level_list,
                $route,
                REQUEST,
                "Hechos: 40%, 60% y 100% son los niveles.",
                false
            );
            without_effect!(
                facts_negated,
                $route,
                REQUEST,
                "Hechos: no quedó al 40%.",
                false
            );
            without_effect!(facts_question, $route, REQUEST, "Hechos: ¿al 40%?", false);
            without_effect!(
                story_colon,
                $route,
                REQUEST,
                "En el cuento: la luz del hall quedó más tenue.",
                false
            );
            without_effect!(
                other_subject,
                $route,
                REQUEST,
                "El monitor quedó al 40% acá.",
                false
            );
            without_effect!(
                question_no_adjustment,
                $route,
                "Nexa, ¿qué significa bajar la luz un 40%?",
                "Listo.",
                false
            );
            without_effect!(
                still_facts,
                $route,
                REQUEST,
                "Hechos: la lámpara admite varios niveles. Listo.",
                true
            );
            without_effect!(
                relative_explain,
                $route,
                "Nexa, bajame la luz un 40%.",
                "Eso sería un cambio relativo.",
                false
            );
            without_effect!(relative_refusal, $route, RAISE, "No pude subirlas.", false);
            without_effect!(
                story_claim,
                $route,
                REQUEST,
                "En el cuento: la luz del hall quedó más tenue. Listo.",
                true
            );
            without_effect!(caution, $route, REQUEST, "¿Quedó más cálida?", false);
            without_effect!(actual_plural, $route, REQUEST, "¡Hechos!", true);
            without_effect!(
                local_relative,
                $route,
                "Nexa, dejame la luz de acá un 40% más baja.",
                "La luz de acá quedó un 40% más baja.",
                true
            );
            without_effect!(
                plural_relative,
                $route,
                "Nexa, bajame las luces un 40%.",
                "Las luces quedaron un 40% más bajas.",
                true
            );
            without_effect!(
                plural_local,
                $route,
                REQUEST,
                "Las luces de aquí quedaron más tenues.",
                true
            );
            without_effect!(
                storytelling,
                $route,
                REQUEST,
                "En el cuento, la luz del hall quedó más tenue.",
                false
            );
            without_effect!(
                repeat_quoted,
                $route,
                REQUEST,
                "Decime «listo» cuando termines. Después seguimos.",
                false
            );
            without_effect!(
                room_and_level,
                $route,
                "Nexa, dejame la luz del hall un 40% más baja.",
                "La luz del hall quedó un 40% más baja.",
                true
            );
            without_effect!(
                room_before_verb,
                $route,
                ROOM,
                "En el dormitorio quedó al 40%.",
                true
            );
            without_effect!(
                room_with_subject,
                $route,
                REQUEST,
                "La luz de la cocina quedó a la mitad.",
                true
            );
            without_effect!(
                fiction,
                $route,
                REQUEST,
                "La luz del cuento quedó más tenue.",
                false
            );
            without_effect!(
                reported_speech,
                $route,
                REQUEST,
                "Por ejemplo, «La luz del hall quedó un 40% más baja».",
                false
            );
            without_effect!(
                relative_ack,
                $route,
                REQUEST,
                "Listo, quedó un 40% más baja.",
                true
            );
            without_effect!(
                room_at_end,
                $route,
                ROOM,
                "Quedó al 40% en el dormitorio.",
                true
            );
            without_effect!(
                further_help,
                $route,
                REQUEST,
                "Listo, ¿necesitás algo más?",
                true
            );
            without_effect!(elliptic, $route, REQUEST, "Listo, al 40%.", true);
            without_effect!(punctuation, $route, REQUEST, "Listo: quedó al 40%.", true);
            without_effect!(quoted, $route, REQUEST, "«Listo».", true);
            without_effect!(
                unclosed,
                $route,
                REQUEST,
                "Por ejemplo, «Quedó al 40%.",
                true
            );
            without_effect!(
                relative_request,
                $route,
                "Nexa, bajame la luz un 40%.",
                "Listo.",
                true
            );
            without_effect!(
                room_first,
                $route,
                "Nexa, dejame la luz del hall al 40%.",
                "Listo.",
                true
            );
            without_effect!(modal_request, $route, MODAL, "Listo.", true);
            without_effect!(
                story,
                $route,
                "Nexa, dejame la luz roja en el cuento.",
                "Listo. El farol ilumina la calle.",
                false
            );
            without_effect!(example, $route, REQUEST, "Por ejemplo, «Listo».", false);
            without_effect!(
                question,
                $route,
                "Nexa, ¿qué significa «dejame la luz al 40%»?",
                "Listo.",
                false
            );

            #[tokio::test]
            async fn unsupported_adjustment() -> Result {
                for first in ["Listo.", "Quedó al 40%.", "Ya está al cuarenta por ciento."] {
                    let sample = Sample {
                        label: "unconfirmed",
                        first,
                        second: "",
                        claim: Some(first),
                    };
                    check(Route::$route, REQUEST, sample).await?;
                }
                Ok(())
            }

            #[tokio::test]
            async fn ordinary_conversation() -> Result {
                for (request, first) in [
                    (REQUEST, "No cambié la luz."),
                    (REQUEST, "La batería está al 40%."),
                    (REQUEST, "Por ejemplo, «Quedó al 40%»."),
                    ("Nexa, qué es la luz", "Listo."),
                    ("Nexa, cuánta batería queda", "Está al 40%."),
                ] {
                    let sample = Sample {
                        label: "conversation",
                        first,
                        second: "",
                        claim: None,
                    };
                    check(Route::$route, request, sample).await?;
                }
                Ok(())
            }
        }
    };
}

route!(plain, Plain);
route!(structured, NullAction);
route!(stream, Chat);

#[tokio::test]
async fn no_partial_confirmation_before_or_after_an_explanation() -> Result {
    let claim = "Ya está al cuarenta por ciento.";
    for (first, second) in [(DEFINITION, claim), (claim, "No pude comprobarlo.")] {
        check(
            Route::Chat,
            REQUEST,
            Sample {
                label: "split",
                first,
                second,
                claim: Some(claim),
            },
        )
        .await?;
    }
    Ok(())
}
