//! CW2. A cancels slowly. B has its own Quiet and permission to send.
//! C is an independent acoustic command. The existing clock, prohibition
//! and opposite-switch controls use the same fixture and cancellation gate.

use super::*;

const QUERY: &str = "Nexa, qué recordatorios tengo";
const PENDING: &str = "Nexa, ¿qué recordatorios tengo pendientes?";
const UNNAMED: &str = "Qué recordatorios tengo";
const CANCEL: &str = "Nexa, cancelá el recordatorio de agua";
const RETRACT: &str = "Nexa, qué recordatorios tengo. No, dejala así";

// The events stream is parked immediately after C's admission. The second
// stream observes B's terminal playback independently. Neither the answer
// to C nor the cancellation of B's speech proves that B sent a request.
pub(super) async fn observe(
    text: &str,
    cut: bool,
    shadow: &str,
    ordinary: bool,
    h: &mut Harness,
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
) -> Result<Option<bool>> {
    let reply = match (text, cut) {
        (RETRACT, false) if shadow.is_empty() => "Entendido.",
        (QUERY, false) if shadow == RETRACT => "Entendido.",
        (QUERY | PENDING, false) => "No hay recordatorios compartidos pendientes.",
        (CANCEL, false) => "No encontré ese recordatorio compartido.",
        (QUERY, true) | (UNNAMED, false) | (RETRACT, false) => {
            assert_eq!(
                receive(&mut h.spoken).await?,
                "Luz apagada en el escritorio."
            );
            assert!(h.spoken.try_recv().is_err());
            return Ok(None);
        }
        _ if text.to_lowercase().contains("recordatorio") => panic!("unexpected reminder fixture"),
        _ => return Ok(None),
    };
    assert_eq!(receive(&mut h.spoken).await?, reply);
    // Wait for both terminal events even on withdrawal. Only positives
    // need the asynchronous receipt. The caller checks the final mock
    // POST list after joining the jobs, including any late submission.
    let expect_receipt = matches!(
        (text, shadow, ordinary),
        (QUERY, "", false)
            | (PENDING, "Nexa que recordatorios tengo pendientes", _)
            | (QUERY, QUERY, true)
    );
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    let mut recorded = false;
    let mut completed = false;
    let mut cancelled = false;
    while !cancelled || !completed || (expect_receipt && !recorded) {
        let Ok(next) = tokio::time::timeout_at(deadline, events.message()).await else {
            break;
        };
        let event = next?.ok_or("events ended")?;
        let row: Value = serde_json::from_str(&event.payload_json)?;
        match (
            event.conversation_id.as_str(),
            event.kind(),
            row["status"].as_str(),
        ) {
            ("b", Event::Turn, Some("action_recorded")) => {
                assert!(!recorded, "duplicate B receipt");
                recorded = true;
            }
            ("b", Event::Tts, Some("cancelled")) => cancelled = true,
            ("c", Event::Tts, Some("completed")) => completed = true,
            _ => {}
        }
    }
    assert!(completed, "missing reminder playback");
    assert!(cancelled, "pending switch still owns the speaker");
    assert!(h.spoken.try_recv().is_err());
    Ok(Some(recorded))
}

fn autonomous(trial: &Trial) {
    assert!(trial.pending_at_c, "B was already sent");
    assert_eq!(trial.later["kind"], Kind::Command.as_str_name());
    assert_eq!(trial.later["admitted"], true);
    assert_eq!(trial.later["path"], "PATH_TYPE_FAST_HOUSEHOLD");
    assert!(trial.later["wake_gate"].is_null());
    assert_eq!(trial.playback["status"], "cancelled");
}

#[tokio::test]
async fn named_reminder_query_keeps_the_admitted_off() -> Result {
    let trial = probe(QUERY, false).await?;
    autonomous(&trial);
    assert_eq!(trial.checks, ["b"]);
    assert_eq!(
        trial.posts,
        ["light/turn_off"],
        "B receipt: {:?}",
        trial.recorded
    );
    assert_eq!(trial.recorded, Some(true));
    Ok(())
}

#[tokio::test]
async fn an_explicit_question_can_also_have_a_matching_second_reading() -> Result {
    let trial = probe_switch(
        OFF,
        PENDING,
        false,
        "Nexa que recordatorios tengo pendientes",
    )
    .await?;
    autonomous(&trial);
    assert_eq!(trial.checks, ["b"]);
    assert_eq!(trial.posts, ["light/turn_off"]);
    assert_eq!(trial.recorded, Some(true));
    Ok(())
}

#[tokio::test]
async fn a_configured_reader_must_return_the_question_even_with_zero_latency() -> Result {
    for shadow in ["", QUERY] {
        let trial = probe_verifier(OFF, QUERY, false, shadow, true).await?;
        autonomous(&trial);
        assert_eq!(trial.checks, ["b"]);
        assert_eq!(trial.recorded, Some(!shadow.is_empty()));
        if shadow.is_empty() {
            assert!(trial.posts.is_empty());
        } else {
            assert_eq!(trial.posts, ["light/turn_off"]);
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_conflicting_reading_cannot_preserve_a_switch() -> Result {
    let trial = probe_switch(OFF, QUERY, false, "Nexa, no apagues la luz").await?;
    autonomous(&trial);
    assert_eq!(trial.checks, ["b"]);
    assert!(trial.posts.is_empty());
    assert_eq!(trial.recorded, Some(false));
    Ok(())
}

#[tokio::test]
async fn a_reminder_query_cannot_borrow_the_pending_light_authority() -> Result {
    // Even two matching transcripts do not supply a missing name or prefix.
    for (text, cut) in [(UNNAMED, false), (QUERY, true)] {
        let trial = probe_switch(OFF, text, cut, text).await?;
        assert!(trial.pending_at_c);
        assert_eq!(trial.later["admitted"], false);
        if cut {
            assert_eq!(trial.later["reason"], "preceding_speech_cut");
        } else {
            assert_eq!(trial.later["wake_gate"], "missing_initial_name");
        }
        assert_eq!(trial.playback["status"], "completed");
        assert_eq!(trial.checks, ["b"]);
        assert_eq!(trial.posts, ["light/turn_off"]);
    }
    Ok(())
}

#[tokio::test]
async fn reminder_with_a_retraction_is_not_a_complete_question() -> Result {
    for (text, shadow) in [(RETRACT, ""), (QUERY, RETRACT)] {
        let trial = probe_switch(OFF, text, false, shadow).await?;
        autonomous(&trial);
        assert_eq!(trial.later["reason"], "withdrawn_reminder_read");
        assert!(trial.later["transcript"].is_null());
        assert!(trial.later["normalized"].is_null());
        assert!(trial.posts.is_empty());
        assert_eq!(trial.recorded, Some(false));
    }
    Ok(())
}

#[tokio::test]
async fn a_vetoed_reminder_cannot_read_the_list_or_take_the_speaker() -> Result {
    // When the primary parser requires an independent veto check, a
    // disagreement rejects C before replacement. It is not a prohibition
    // of B. Only the previously admitted B can still speak and send.
    let trial = probe_switch(OFF, RETRACT, false, QUERY).await?;
    assert!(trial.pending_at_c);
    assert_eq!(trial.later["admitted"], false);
    assert_eq!(trial.later["reason"], "reminder_shadow_veto");
    assert!(trial.later["transcript"].is_null());
    assert!(trial.later["normalized"].is_null());
    assert_eq!(trial.playback["status"], "completed");
    assert_eq!(trial.checks, ["b"]);
    assert_eq!(trial.posts, ["light/turn_off"]);
    Ok(())
}

#[tokio::test]
async fn cancelling_a_reminder_is_a_mutation_even_with_an_empty_list() -> Result {
    // Same family and route as QUERY, but a distinct operation with its
    // own tail check. The empty fixture needs no task creation or grants.
    let trial = probe(CANCEL, false).await?;
    autonomous(&trial);
    assert_eq!(trial.checks, ["b", "c"]);
    assert!(trial.posts.is_empty());
    assert_eq!(trial.recorded, Some(false));
    Ok(())
}
