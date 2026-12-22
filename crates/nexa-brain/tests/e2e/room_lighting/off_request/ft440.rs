//! A matched secondary transcript is an intermediate result. Keep both
//! targets on before every trial so a spurious OFF cannot be a no-op.
//! The scripted reads and tail start at Brain's boundary, after capture.
use super::*;
use v1::CommandTailState as Tail;

const ID: &str = "matched";
const DESK: &str = "Nexa, apagá el escritorio";
const CLOCK: &str = "Nexa, ¿qué hora es?";
const STATE: &str = "Nexa, ¿cómo está la luz del escritorio?";

#[derive(Clone, Copy)]
enum Outcome {
    Lamp,
    Room,
    Ask,
    Answer,
    Silent(&'static str),
}

async fn trial(text: &str, score: f32, tail: Tail, expected: Outcome) -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
    private_review::private_mode(&mut h, true).await?;
    let seed = h
        .client
        .execute_home_action(panel("seed", "turn_on"))
        .await?
        .into_inner();
    assert_eq!(seed.status, "confirmed");
    let mut events = room_events(&mut h).await?;
    h.tail.answer(ID, tail).await;
    h.capture_scripted(
        v1::AudioUtterance {
            wake_score: score,
            rms: 0.08,
            parakeet_latency_ms: 80,
            ..multi_rate_clip(&h, ID, text)
        },
        // 25 frames through the wake and 23 more, beyond the 1.5 s overlap.
        48 * 1_280,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = turn(&mut events, ID).await?;
    assert_eq!(row["multi_rate_gate"], "matched", "{row}");
    assert_eq!(
        row["admitted"],
        !matches!(expected, Outcome::Silent(_)),
        "{row}"
    );
    assert_eq!(
        row["reason"],
        match expected {
            Outcome::Lamp | Outcome::Room => "verified_multi_rate_wake",
            Outcome::Ask => "ask_explicit_room",
            Outcome::Answer => "verified_multi_rate_query",
            Outcome::Silent(reason) => reason,
        },
        "{row}"
    );
    let path = if text == CLOCK {
        "PATH_TYPE_FAST_TIME"
    } else {
        "PATH_TYPE_FAST_DOMOTICS"
    };
    assert_eq!(row["path"], path);
    assert!(row["transcript"].is_null() && row["normalized"].is_null());
    if row["admitted"] == true {
        let reply = receive(&mut h.spoken).await?;
        assert_eq!(
            reply,
            match expected {
                Outcome::Lamp => "Luz apagada en el escritorio.",
                Outcome::Room => "Cosmos detenido y luces apagadas en el escritorio.",
                Outcome::Ask => "Repetí mi nombre y el pedido con la habitación.",
                Outcome::Answer if text == CLOCK => "Son las 5:00.",
                Outcome::Answer => "La luz está encendida.",
                Outcome::Silent(_) => unreachable!(),
            }
        );
        h.playback().await?;
    }
    let mut history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    history.retain(|receipt| receipt.request_id != "seed");
    let mut paths = vec!["light/turn_on", "switch/turn_on"];
    let target: Option<(&str, &[&str])> = match expected {
        Outcome::Lamp => {
            paths.push("light/turn_off");
            Some((LIGHT, &[LAMP]))
        }
        Outcome::Room => {
            paths.extend(["switch/turn_off", "light/turn_off"]);
            Some((ROOM, &[EFFECT, LAMP]))
        }
        _ => None,
    };
    assert_eq!(history.len(), usize::from(target.is_some()));
    if let Some((id, leaves)) = target {
        assert_eq!(history[0].entity_id, id);
        assert_eq!(history[0].operation, "turn_off");
        assert_eq!(history[0].status, "confirmed");
        assert_eq!(history[0].effects.len(), leaves.len());
        for (effect, &leaf) in history[0].effects.iter().zip(leaves) {
            assert_eq!(effect.entity_id, leaf);
            assert_eq!(effect.operation, "turn_off");
            assert_eq!(effect.status, "confirmed");
        }
    }
    let tails = h.tail.requests.clone();
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    assert!(spoken.try_recv().is_err());
    assert_eq!(sent(&ha).await, paths);
    let requests = tails.lock().await;
    assert_eq!(
        requests.len(),
        usize::from(!matches!(expected, Outcome::Answer))
    );
    assert!(
        requests
            .iter()
            .all(|r| r.utterance_id == ID && r.room_id == "escritorio" && r.capture_epoch == 7)
    );
    Ok(())
}

#[tokio::test]
async fn the_last_score_below_local_authority_only_allows_an_explicit_target() -> Result {
    for (score, local) in [(0.60_f32.next_down(), Outcome::Ask), (0.60, Outcome::Lamp)] {
        trial(VOSEO, score, Tail::Quiet, local).await?;
        trial(DESK, score, Tail::Quiet, Outcome::Room).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_matched_switch_or_room_prompt_still_needs_quiet_but_a_read_does_not() -> Result {
    for (tail, reason) in [
        (Tail::Continued, "speech_continued"),
        (Tail::Unspecified, "speech_tail_unavailable"),
    ] {
        trial(VOSEO, 0.55, tail, Outcome::Silent(reason)).await?;
        for text in [VOSEO, DESK] {
            trial(text, 0.60, tail, Outcome::Silent(reason)).await?;
        }
        for text in [CLOCK, STATE] {
            trial(text, 0.60, tail, Outcome::Answer).await?;
        }
    }
    Ok(())
}
