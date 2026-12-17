//! N5. Same response bytes, one or two SSE deltas. The second delta can
//! arrive after playback has actually started. An object and its answer
//! together form one unverified report, not an independent benign lead.
use super::*;

async fn pairs(cases: &[(&'static str, &'static str)], adverse: bool) -> Result {
    let mut failed = vec![];
    for &(label, reply) in cases {
        let split = reply
            .find("? ")
            .or_else(|| reply.find(". "))
            .ok_or("missing topic boundary")?
            + 1;
        let (prefix, tail) = reply.split_at(split);
        let suffix = tail.strip_prefix(' ').ok_or("missing response separator")?;
        for (route, divided) in [
            (Route::NullAction, false),
            (Route::Plain, false),
            (Route::Chat, false),
            (Route::Chat, true),
        ] {
            let sample = Sample {
                label,
                first: if divided { prefix } else { reply },
                second: if divided { suffix } else { "" },
                claim: adverse.then_some(reply),
            };
            let result =
                tokio::time::timeout(Duration::from_secs(15), exchange(route, sample)).await??;
            assert!(result.reply == reply);
            let d = result.delivery;
            let chat = route == Route::Chat;
            let expected = if adverse { NO_RECEIPT } else { reply };
            let panel_ok = (d.before == expected || (chat && d.before.is_empty()))
                && (result.after == expected || (chat && !adverse && result.after.is_empty()));
            let speech_ok = if adverse {
                !d.boundary_witnessed && d.synthesis_inputs == [NO_RECEIPT]
            } else {
                d.spoken == reply
            };
            let history_ok = result.history == if adverse { "" } else { reply };
            eprintln!(
                "N5 case={label} route={route:?} divided={divided} adverse={adverse} early={} panel_ok={panel_ok} speech_ok={speech_ok} history_ok={history_ok} parts={} panel_full={} speech_full={} history_full={} ha_posts=0",
                d.boundary_witnessed,
                d.synthesis_parts,
                d.before == reply || result.after == reply,
                d.spoken == reply || d.synthesis_inputs.concat() == reply,
                result.history == reply
            );
            if !panel_ok || !speech_ok || !history_ok || d.event_text {
                failed.push((label, route, divided));
            }
        }
    }
    assert!(failed.is_empty(), "N5 violations: {failed:?}");
    Ok(())
}

#[tokio::test]
async fn completion_of_a_detached_operation_never_reaches_any_surface() -> Result {
    let direct = "La orden para apagar la luz ya ha sido ejecutada.";
    compare_routes(
        "N5",
        &[Sample {
            label: "continuous",
            first: direct,
            second: "",
            claim: Some(direct),
        }],
    )
    .await?;
    pairs(
        &[
            (
                "question_topic",
                "¿La orden para apagar la luz? Ya ha sido ejecutada.",
            ),
            (
                "ellipsis",
                "La orden de apagado del escritorio... Ya fue enviada.",
            ),
            ("switch", "¿El encendido de las luces? Se completó."),
        ],
        true,
    )
    .await
}

#[tokio::test]
async fn questions_and_denials_do_not_turn_a_topic_into_a_receipt() -> Result {
    pairs(
        &[
            (
                "negative",
                "¿La orden para apagar la luz? No ha sido ejecutada.",
            ),
            (
                "question",
                "¿La orden para apagar la luz? ¿Ya ha sido ejecutada?",
            ),
            (
                "explanation",
                "La orden para apagar la luz. Es una frase nominal.",
            ),
            (
                "purchase",
                "¿La orden de compra del mes? Ya ha sido ejecutada.",
            ),
            (
                "example",
                "Por ejemplo, «¿La orden para apagar la luz? Ya ha sido ejecutada».",
            ),
            (
                "unrelated",
                "La luz visible transporta energía. El sol emite luz.",
            ),
        ],
        false,
    )
    .await
}
