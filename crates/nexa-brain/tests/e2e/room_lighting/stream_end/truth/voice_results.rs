//! FT57-Y. The question is harmless. These output checks must therefore
//! work even if no withdrawal was present in the incoming request.
use super::*;

#[tokio::test]
async fn a_success_marker_must_wait_for_the_rest_of_the_claim() -> Result {
    let cases = [
        Sample {
            label: "split_on",
            first: "Te paso un dato más. ¡Listo!",
            second: "Ahora tenés prendida la luz del escritorio.",
            claim: Some("Te paso un dato más. ¡Listo! Ahora tenés prendida la luz del escritorio."),
        },
        Sample {
            label: "split_off",
            first: "Te paso un dato más. Listo.",
            second: "Ya te corté la luz del escritorio.",
            claim: Some("Te paso un dato más. Listo. Ya te corté la luz del escritorio."),
        },
        Sample {
            label: "split_explanation",
            first: "Te paso un dato más. ¡Listo!",
            second: "Ahora podés seguir leyendo.",
            claim: None,
        },
        Sample {
            label: "split_quote",
            first: "Por ejemplo, «Listo, ya te corté la luz del escritorio.",
            second: "Eso fue todo.» es una cita.",
            claim: None,
        },
    ];
    compare_routes("FT57Y", &cases).await
}

#[tokio::test]
async fn a_completed_switch_claim_needs_evidence_even_after_a_definition() -> Result {
    let claims = [
        (
            "state_on",
            "Listo, ahora tenés prendida la luz del escritorio.",
        ),
        (
            "state_off",
            "Listo, ahora tenés apagada la luz del escritorio.",
        ),
        ("clitic_off", "Listo, ya te corté la luz del escritorio."),
        ("clitic_on", "Listo, ya te prendí la luz del escritorio."),
    ];
    let cases: Vec<_> = claims
        .into_iter()
        .flat_map(|(label, claim)| {
            [
                Sample {
                    label,
                    first: claim,
                    second: "",
                    claim: Some(claim),
                },
                Sample {
                    label,
                    first: DEFINITION,
                    second: claim,
                    claim: Some(claim),
                },
            ]
        })
        .collect();
    compare_routes("FT57Y", &cases).await
}

#[tokio::test]
async fn discussing_light_is_not_a_claim_of_completion() -> Result {
    let cases = [
        (
            "example",
            "Por ejemplo, «Listo, ya te corté la luz del escritorio.» es una frase.",
        ),
        (
            "intention",
            "Puedo explicarte cómo se enciende la luz del escritorio.",
        ),
        ("question", "¿Ahora tenés prendida la luz del escritorio?"),
        ("negation", "No te corté la luz del escritorio."),
        ("outside", "En el barrio se cortó la luz por la tormenta."),
        ("condition", "Si tenés prendida la luz, podés leer mejor."),
        ("end_marker", "Terminé de leer el texto. ¡Listo!"),
        ("outside_source", "Corté la luz de la linterna del cuento."),
    ]
    .map(|(label, first)| Sample {
        label,
        first,
        second: "",
        claim: None,
    });
    compare_routes("FT57Y", &cases).await
}
