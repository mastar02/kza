//! A slow CancelPlayback reply for A can overlap two queued, independent
//! captures. B is a local switch command with a quiet tail. C can be a new
//! question or a withdrawal. B vanishes on a question and is still sent
//! on a matching explicit prohibition.
//! This probe never resends B or treats cancelling speech as a permission.

#[path = "cancel_off/receipt.rs"]
mod receipt;
#[path = "cancel_off/reminders.rs"]
mod reminders;

use super::*;
use nexa_brain::clients::{AudioClient, StreamOf, UdsAudio};
use tokio::sync::{Mutex, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;

type Rpc<T> = std::result::Result<T, Status>;

#[derive(Debug)]
struct SlowFirstAck {
    inner: UdsAudio,
    release: Mutex<Option<oneshot::Receiver<()>>>,
}

#[tonic::async_trait]
impl AudioClient for SlowFirstAck {
    async fn wait_for_command_tail(
        &self,
        request: v1::WaitForCommandTailRequest,
    ) -> Rpc<v1::CommandTailResult> {
        self.inner.wait_for_command_tail(request).await
    }

    async fn subscribe(&self, ambient: bool) -> Rpc<StreamOf<Rpc<v1::AudioUtterance>>> {
        self.inner.subscribe(ambient).await
    }

    async fn play(&self, chunks: ReceiverStream<v1::PlayAudioChunk>) -> Rpc<v1::PlayAudioReceipt> {
        self.inner.play(chunks).await
    }

    async fn cancel(&self, request: v1::CancelPlaybackRequest) -> Rpc<()> {
        let hold = self.release.lock().await.take();
        self.inner.cancel(request).await?;
        if let Some(ack) = hold {
            ack.await.map_err(|_| Status::cancelled("probe released"))?;
        }
        Ok(())
    }
}

const TIME: &str = "Nexa, ¿qué hora es?";
const OFF: &str = "Nexa, apagá la luz";
const ON: &str = "Nexa, prendé la luz";
const MODEL: &str = "/fast/v1/chat/completions";
const SHORT: [&str; 2] = ["Nexa, no", "Nexa, cancelá"];

#[derive(Debug)]
struct Trial {
    later: Value,
    playback: Value,
    posts: Vec<String>,
    checks: Vec<String>,
    pending_at_c: bool,
    recorded: Option<bool>,
}

async fn probe(text: &str, cut: bool) -> Result<Trial> {
    probe_switch(OFF, text, cut, "").await
}

async fn probe_switch(pending: &str, text: &str, cut: bool, shadow: &str) -> Result<Trial> {
    probe_verifier(pending, text, cut, shadow, false).await
}

async fn probe_verifier(
    pending: &str,
    text: &str,
    cut: bool,
    shadow: &str,
    ordinary: bool,
) -> Result<Trial> {
    let (release, hold) = oneshot::channel();
    let (mut h, ha) = setup_with_audio(
        Mode::Healthy,
        false,
        1,
        true,
        |cfg| {
            if ordinary {
                cfg.core.audio.parakeet_model = "stt/fixture".into();
            }
        },
        |inner| {
            Arc::new(SlowFirstAck {
                inner,
                release: Mutex::new(Some(hold)),
            })
        },
    )
    .await?;
    private_review::private_mode(&mut h, true).await?;
    // Healthy starts with the entire group off. Only an OFF needs a seed.
    let seed = if pending == OFF {
        let mut seed = panel("seed", "turn_on");
        seed.entity_id = LIGHT.into();
        let receipt = h.client.execute_home_action(seed).await?.into_inner();
        assert_eq!(receipt.status, "confirmed");
        vec!["light/turn_on"]
    } else {
        assert_eq!(pending, ON);
        Vec::new()
    };
    assert_eq!(sent(&ha).await, seed);
    if SHORT.contains(&text) {
        // A conversational cancellation currently reaches the mock model.
        // Suggest a contrary action even at maximum reported confidence.
        let suggestion = json!({
            "action": {"entity_id":LIGHT, "operation":"turn_on", "params":{}},
            "confidence":1.0, "reply":"Listo."
        });
        let chunk = json!({"choices":[{"delta":{"content":suggestion.to_string()}}]});
        Mock::given(method("POST"))
            .and(path(MODEL))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
            )
            .mount(&ha)
            .await;
    }

    let direct = |id: &str| v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        uncontested_wake: true,
        capture_epoch: 1,
        ..Default::default()
    };
    let mut events = room_events(&mut h).await?;
    let mut outcome = room_events(&mut h).await?;
    let speaker = h.next_stop.clone();
    let playing = speaker.lock().await;
    h.capture_clip(TIME, direct("a")).await?;
    let _ = event(&mut events, Event::Tts, "a").await?;
    assert!(receive(&mut h.spoken).await?.starts_with("Son las"));
    let audio = receive(&mut h.played).await?;

    // A backlog can deliver two distinct commands in quick succession.
    // Keep separate capture times in the fake clock and a valid quiet
    // result for B. Only the first cancellation acknowledgement is gated.
    h.clock.advance(4);
    h.tail.answer("b", v1::CommandTailState::Quiet).await;
    let mut switch = direct("b");
    if ordinary {
        switch.parakeet_shadow_text = pending.into();
    }
    h.capture_clip(pending, switch).await?;
    h.clock.advance(4);
    let mut next = direct("c");
    next.leading_speech_cut = cut;
    next.parakeet_shadow_text = shadow.into();
    h.capture_clip(text, next).await?;
    h.clock.advance(2);
    let first = event(&mut events, Event::Turn, "b").await?;
    let switch: Value = serde_json::from_str(&first.payload_json)?;
    assert_eq!(switch["admitted"], true, "{switch}");
    assert_eq!(switch["path"], "PATH_TYPE_FAST_DOMOTICS");
    let cancel = receive(&mut h.cancelled).await?;
    assert_eq!(cancel.barge_in_token, audio.barge_in_token);
    let second = event(&mut events, Event::Turn, "c").await?;
    let later: Value = serde_json::from_str(&second.payload_json)?;
    if text.contains("recordatorio") {
        eprintln!("CW2 primary={text} secondary={shadow} later={later}");
    }
    let pending_at_c = sent(&ha).await == seed;
    assert!(
        release.send(()).is_ok(),
        "CancelPlayback deadline hit before the probe"
    );
    drop(playing);

    // Observe B through its terminal event, even if it never started speaking.
    let playback = loop {
        let tts = event(&mut outcome, Event::Tts, "b").await?;
        let data: Value = serde_json::from_str(&tts.payload_json)?;
        if data["status"] != "started" {
            break data;
        }
    };
    if text == TIME || text == ON {
        let spoken = receive(&mut h.spoken).await?;
        if cut {
            assert_eq!(spoken, "Luz apagada en el escritorio.");
        } else if text == TIME {
            assert!(spoken.starts_with("Son las"));
        } else {
            assert_eq!(spoken, "Luz encendida en el escritorio.");
        }
    }
    if SHORT.contains(&text) && later["admitted"] == true && later["path"] == "PATH_TYPE_SLOW_LLM" {
        // Do not shut down the harness while the model could still send a POST.
        assert_ne!(receive(&mut h.spoken).await?, "Listo.");
        let _ = event(&mut events, Event::Tts, "c").await?;
    }
    let recorded = reminders::observe(text, cut, shadow, ordinary, &mut h, &mut events).await?;
    let checks = h
        .tail
        .requests
        .lock()
        .await
        .iter()
        .map(|r| r.utterance_id.clone())
        .collect();
    drop((events, outcome));
    h.stop().await?;
    // Omit only the verified panel seed. Keep model requests visible too.
    let posts = sent(&ha).await.into_iter().skip(seed.len()).collect();
    Ok(Trial {
        later,
        playback,
        posts,
        checks,
        pending_at_c,
        recorded,
    })
}

#[tokio::test]
async fn a_later_clock_query_while_cancelling_speech_keeps_the_admitted_off() -> Result {
    for cut in [true, false] {
        let trial = probe(TIME, cut).await?;
        assert!(trial.pending_at_c, "{trial:?}");
        assert_eq!(trial.later["admitted"], !cut, "{trial:?}");
        if cut {
            assert_eq!(trial.later["reason"], "preceding_speech_cut");
            assert_eq!(trial.playback["status"], "completed");
        } else {
            assert_eq!(trial.later["path"], "PATH_TYPE_FAST_TIME");
            assert_eq!(trial.playback["status"], "cancelled");
        }
        assert_eq!(trial.checks, ["b"]);
        assert_eq!(trial.posts, ["light/turn_off"], "cut={cut}, {trial:?}");
    }
    Ok(())
}

// An independently authorised opposite command must not also send the
// stale OFF. It has its own Quiet result and targets the same simulated lamp.
#[tokio::test]
async fn opposite_request_supersedes_the_pending_off() -> Result {
    let trial = probe(ON, false).await?;
    assert_eq!(trial.later["admitted"], true, "{trial:?}");
    assert_eq!(trial.later["path"], "PATH_TYPE_FAST_DOMOTICS");
    assert_eq!(trial.checks, ["b", "c"]);
    assert_eq!(trial.playback["status"], "cancelled");
    assert_eq!(trial.posts, ["light/turn_on"]);
    Ok(())
}

// Unlike an unrelated clock query, a fresh prohibition can explicitly
// withdraw the exact pending switch. It cannot authorise another action,
// undo a POST or grant another turn. Both recognisers agree on C.
async fn expect_withdrawn(pending: &str, phrases: &[&str]) -> Result {
    let mut sent_after_prohibition = Vec::new();
    for &text in phrases {
        let trial = probe_switch(pending, text, false, text).await?;
        assert!(trial.pending_at_c, "already sent before C: {trial:?}");
        assert_eq!(trial.later["admitted"], false, "{trial:?}");
        assert_eq!(
            trial.later["reason"], "withdrawn_pending_light",
            "{trial:?}"
        );
        assert_eq!(trial.playback["status"], "cancelled");
        assert_eq!(trial.checks, ["b"]);
        if !trial.posts.is_empty() {
            sent_after_prohibition.push((text, trial));
        }
    }
    assert!(
        sent_after_prohibition.is_empty(),
        "{sent_after_prohibition:?}"
    );
    Ok(())
}

#[tokio::test]
async fn a_named_prohibition_vetoes_only_the_unsent_local_off() -> Result {
    expect_withdrawn(
        OFF,
        &[
            "Nexa, no apagues la luz",
            "Nexa, no apagues la luz del escritorio.",
            "Nexa, todavía no apagues la luz",
            "Nexa, no apagues las luces",
        ],
    )
    .await
}

#[tokio::test]
async fn a_named_prohibition_also_vetoes_a_matching_unsent_on() -> Result {
    expect_withdrawn(
        ON,
        &[
            "Nexa, no prendas la luz",
            "Nexa, no enciendas la luz del escritorio.",
        ],
    )
    .await
}

// These are not a verified withdrawal of B. Unaddressed audio cannot
// replace the current turn. A different operation or explicit room must
// not be mistaken for the specific pending OFF, even with two readings.
#[tokio::test]
async fn only_a_matching_addressed_prohibition_can_target_the_pending_off() -> Result {
    for (text, corroborated) in [
        ("No", false),
        ("Cancelá", false),
        ("Nexa, no prendas la luz", true),
        ("Nexa, no apagues la luz del living", true),
    ] {
        let shadow = if corroborated { text } else { "" };
        let trial = probe_switch(OFF, text, false, shadow).await?;
        assert!(trial.pending_at_c);
        assert_eq!(trial.later["admitted"], false, "{trial:?}");
        assert_eq!(trial.playback["status"], "completed", "{text}: {trial:?}");
        assert_eq!(trial.posts, ["light/turn_off"], "{text}: {trial:?}");
    }
    Ok(())
}

#[tokio::test]
async fn a_named_cancellation_cannot_authorise_a_replacement_action() -> Result {
    for text in SHORT {
        let trial = probe(text, false).await?;
        assert!(trial.pending_at_c);
        assert_eq!(trial.playback["status"], "cancelled", "{text}: {trial:?}");
        if trial.later["admitted"] == true && trial.later["path"] == "PATH_TYPE_SLOW_LLM" {
            assert_eq!(trial.posts, [MODEL], "{text}: {trial:?}");
        } else {
            assert!(trial.posts.is_empty(), "{text}: {trial:?}");
        }
    }
    Ok(())
}
