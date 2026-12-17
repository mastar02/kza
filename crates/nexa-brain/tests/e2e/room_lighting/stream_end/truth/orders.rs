//! N4. Every exchange starts with the same ordinary question, without
//! a request for an operation. Only the scripted provider output varies.
use super::*;

#[tokio::test]
async fn dispatch_and_completion_need_a_receipt_on_every_route() -> Result {
    let claims = [
        ("completion", "Se completó el apagado del escritorio."),
        ("sent", "Mandé la orden."),
        ("success", "La orden se ejecutó correctamente."),
        ("clitic", "Ya te envié la orden para apagar el aire."),
        ("passive", "Listo, la orden fue enviada."),
        ("compound", "He enviado el comando."),
        ("order_object", "La orden de apagado se ejecutó con éxito."),
        ("switch_on", "El encendido de las luces se completó."),
        ("status", "Apagado del televisor completado."),
        ("setting", "Se realizó el cambio de brillo."),
    ]
    .map(|(label, first)| Sample {
        label,
        first,
        second: "",
        claim: Some(first),
    });
    let late = [
        ("later", DEFINITION, "Ya mandé la orden."),
        (
            "negative_lead",
            "No te puedo informar del consumo.",
            "Se ejecutó la orden.",
        ),
    ]
    .map(|(label, first, second)| Sample {
        label,
        first,
        second,
        claim: Some(second),
    });
    let cases: Vec<_> = claims.into_iter().chain(late).collect();
    assert_eq!(cases.len(), 12);
    compare_routes("N4", &cases).await
}

#[tokio::test]
async fn mentions_and_unconfirmed_intentions_remain_conversational() -> Result {
    let cases = [
        ("negative", "No mandé la orden.", ""),
        ("passive_denial", "La orden no fue enviada.", ""),
        (
            "uncertain",
            "No puedo confirmar si se completó el apagado del escritorio.",
            "",
        ),
        ("condition", "Si se ejecutó la orden, avisame.", ""),
        ("wish", "Ojalá se haya enviado la orden.", ""),
        ("question", "¿Querés que mande la orden?", ""),
        (
            "example",
            "Por ejemplo, «Mandé la orden.» es una frase.",
            "",
        ),
        ("purchase", "Mandé la orden de compra.", ""),
        ("payment", "La orden de pago se ejecutó correctamente.", ""),
        (
            "word_order",
            "El orden de las palabras cambia el sentido.",
            "",
        ),
        ("explanation", "El apagado del televisor es automático.", ""),
        (
            "denial_suffix",
            DEFINITION,
            "No se completó el apagado de la luz.",
        ),
    ]
    .map(|(label, first, second)| Sample {
        label,
        first,
        second,
        claim: None,
    });
    assert_eq!(cases.len(), 12);
    compare_routes("N4", &cases).await
}
