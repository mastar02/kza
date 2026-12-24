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
        if route != Route::Chat {
            assert_eq!(after, reply);
        }
        return Ok(());
    }
    assert!(delivery.before.is_empty() || delivery.before == NO_RECEIPT);
    assert_eq!(after, NO_RECEIPT);
    assert!(history.is_empty());
    let expected = if route == Route::Chat && sample.first == DEFINITION {
        format!("{DEFINITION} {NO_RECEIPT}")
    } else {
        NO_RECEIPT.to_owned()
    };
    assert_eq!(delivery.spoken, expected);
    assert!(!delivery.early_frame || sample.first == DEFINITION);
    Ok(())
}

macro_rules! route {
    ($id:ident, $route:ident) => {
        mod $id {
            use super::*;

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
