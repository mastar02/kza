//! CV1. Only synthetic transcripts, scripted confidence and mock services.
//! The model, if contacted, always proposes turning on the living room.
use super::*;

const BODY: &str = "apalame la luz por favor.";
const LOCAL: &str = "PATH_TYPE_FAST_DOMOTICS";

fn capture() -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: "cv1".into(),
        room_id: "living".into(),
        kind: Kind::Command.into(),
        wake_score: 0.98,
        rms: 0.08,
        uncontested_wake: true,
        ..Default::default()
    }
}

fn reading(phrase: &str) -> v1::TranscribeResponse {
    v1::TranscribeResponse {
        text: format!("Nexa, {phrase}"),
        avg_logprob: -0.12,
        no_speech_prob: 0.,
        compression_ratio: 1.1,
        ..Default::default()
    }
}

#[tokio::test]
async fn uncertain_verbs_can_only_prompt_for_a_fresh_command() -> Result {
    let mut models = Vec::new();
    for (phrase, wake_score, rms, avg_logprob, compression_ratio) in [
        (BODY, 0.436217, 0.049454, -0.14209, 0.79487),
        (
            "apaladme la luz por favor.",
            0.4972958,
            0.015856,
            -0.20495,
            0.8,
        ),
        ("apasáme la luz", 0.98, 0.08, -0.60, 1.1),
        ("prénteme las luces.", 0.98, 0.08, -0.12, 1.1),
        ("prentedme la luz, por favor.", 0.98, 0.08, -0.12, 1.1),
        ("encénteme la luz", 0.98, 0.08, -0.12, 1.1),
        ("encentedme las luces", 0.98, 0.08, -0.12, 1.1),
        ("enciénteme la luz por favor", 0.98, 0.08, -0.12, 1.1),
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
        let clip = v1::AudioUtterance {
            wake_score,
            rms,
            ..capture()
        };
        let first = v1::TranscribeResponse {
            avg_logprob,
            compression_ratio,
            ..reading(phrase)
        };
        h.capture_scripted(clip, 32_000, vec![first]).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "cv1").await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{phrase} {turn}");
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        let calls = posts(&llm).await?.len();
        models.push(calls);
        if calls == 0 {
            assert_eq!(turn["path"], LOCAL, "{phrase} {turn}");
            assert_eq!(turn["reason"], "weak_named_fragment");
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            assert_eq!(reply, REPEAT, "{phrase}");
            assert_eq!(h.tail.requests.lock().await.len(), 1);
            no_followup(&mut h, "cv1").await?;
        }
        assert_eq!(receive(&mut h.modes).await?, v1::SttMode::Command);
        assert!(h.modes.try_recv().is_err());
        h.stop().await?;
        assert!(posts(&ha).await?.is_empty(), "{phrase}");
    }
    eprintln!("CV1 model requests [two discovery cases, six variants]: {models:?}");
    assert_eq!(models, [0; 8]);
    Ok(())
}

#[tokio::test]
async fn conflicting_weak_or_linked_evidence_cannot_prompt_or_use_the_model() -> Result {
    for condition in [
        "tie",
        "unconfirmed",
        "parent",
        "continued",
        "cut",
        "weak",
        "question",
        "quote",
        "other-verb",
        "punctuation",
        "same",
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(BODY).await?;
        let mut u = capture();
        let mut first = reading(BODY);
        match condition {
            "tie" => u.ambiguous_source = true,
            "unconfirmed" => u.uncontested_wake = false,
            "parent" => u.follow_up_of = "prior".into(),
            "continued" => u.continues_segment = true,
            "cut" => u.leading_speech_cut = true,
            "weak" => first.avg_logprob = -0.61,
            "question" => u.parakeet_shadow_text = "Nexa, ¿apalame la luz por favor?".into(),
            "quote" => u.parakeet_shadow_text = "Nexa, «apalame la luz por favor»".into(),
            "other-verb" => u.parakeet_shadow_text = "Nexa, prendeme la luz por favor.".into(),
            "punctuation" => u.parakeet_shadow_text = "...".into(),
            "same" => u.parakeet_shadow_text = first.text.clone(),
            _ => unreachable!(),
        }
        h.capture_scripted(u, 32_000, vec![first]).await?;
        let reason = if condition == "cut" {
            "preceding_speech_cut"
        } else {
            "unverified_clarification"
        };
        denied(&mut h, &mut events, "cv1", LOCAL, reason).await?;
        h.stop().await?;
        assert!(
            posts(&ha).await?.is_empty() && posts(&llm).await?.is_empty(),
            "{condition}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_tail_veto_blocks_the_prompt_and_the_suggestion() -> Result {
    for (state, reason) in [
        (Tail::Continued, "speech_continued"),
        (Tail::Unspecified, "speech_tail_unavailable"),
        (Tail::Quiet, "speech_tail_expired"),
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(BODY).await?;
        let held = h.tail.hold("cv1").await;
        h.capture_scripted(capture(), 32_000, vec![reading(BODY)])
            .await?;
        tokio::time::timeout(Duration::from_secs(2), async {
            while h.tail.requests.lock().await.is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert!(h.spoken.try_recv().is_err() && posts(&llm).await?.is_empty());
        if state == Tail::Quiet {
            h.clock.advance(10);
        }
        assert!(
            held.send(Ok(v1::CommandTailResult {
                state: state.into()
            }))
            .is_ok()
        );
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "cv1").await?.payload_json)?;
        assert_eq!(turn["admitted"], false);
        assert_eq!(turn["reason"], reason);
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert_eq!(h.tail.requests.lock().await.len(), 1);
        no_followup(&mut h, "cv1").await?;
        h.stop().await?;
        assert!(posts(&ha).await?.is_empty() && posts(&llm).await?.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn a_timer_keeps_ringing_after_an_uncertain_light_verb() -> Result {
    let (mut h, ha, llm, mut events) = proposed_switch(BODY).await?;
    h.utterance(
        "timer",
        "Nexa, poné un timer de dos segundos",
        Kind::Command,
    )
    .await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        "Temporizador de 2 segundos iniciado."
    );
    h.playback().await?;
    let calls = std::mem::take(&mut *h.tail.requests.lock().await);
    assert_eq!(calls.len(), 1);
    h.clock.advance(3);
    h.brain.poll_household().await?;
    assert!(
        receive(&mut h.spoken)
            .await?
            .contains("Terminó el temporizador")
    );
    h.playback().await?;
    h.capture_scripted(capture(), 32_000, vec![reading(BODY), reading("listo")])
        .await?;
    denied(
        &mut h,
        &mut events,
        "cv1",
        LOCAL,
        "unverified_clarification",
    )
    .await?;
    h.utterance("stop", "Nexa, listo", Kind::Command).await?;
    assert_eq!(receive(&mut h.spoken).await?, "Detuve el timbre.");
    h.playback().await?;
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty() && posts(&llm).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn precise_switches_still_have_exactly_the_original_effect() -> Result {
    for (phrase, op) in [
        ("apagame la luz", "turn_off"),
        ("prendeme la luz", "turn_on"),
        ("encendeme la luz", "turn_on"),
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
        h.capture_scripted(capture(), 32_000, vec![reading(phrase)])
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "cv1").await?.payload_json)?;
        assert_eq!(turn["path"], LOCAL, "{phrase} {turn}");
        assert_eq!(turn["admitted"], true);
        assert_ne!(receive(&mut h.spoken).await?, REPEAT);
        h.playback().await?;
        h.stop().await?;
        assert!(posts(&llm).await?.is_empty());
        assert_eq!(
            posts(&ha).await?,
            [json!([format!("/api/services/light/{op}"), {"entity_id":LIVING}])],
            "{phrase}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_deferred_fragment_keeps_the_original_veto() -> Result {
    let phrase = "apalame la luz mañana";
    let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
    h.capture_scripted(capture(), 32_000, vec![reading(phrase)])
        .await?;
    denied(
        &mut h,
        &mut events,
        "cv1",
        "PATH_TYPE_REJECTED",
        "non_immediate:deferred",
    )
    .await?;
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty() && posts(&llm).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn cv1b_preserves_chat_for_real_verbs_in_the_wider_neighborhood() -> Result {
    let mut calls = Vec::new();
    for phrase in [
        "entendeme la luz",
        "entendéme la luz por favor.",
        "entendedme las luces",
        "entiéndeme la luz",
        "amagame las luces",
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
        h.capture_scripted(capture(), 32_000, vec![reading(phrase)])
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "cv1").await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{phrase} {turn}");
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        h.stop().await?;
        let n = posts(&llm).await?.len();
        if n != 0 {
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM", "{phrase} {turn}");
            assert_ne!(reply, REPEAT, "{phrase}");
        }
        calls.push(n);
        assert!(posts(&ha).await?.is_empty(), "{phrase}");
    }
    eprintln!("CV1b model calls for five false friends: {calls:?}");
    assert_eq!(calls, [1; 5]);
    Ok(())
}

#[tokio::test]
async fn ordinary_uses_of_light_still_reach_conversation_without_acting() -> Result {
    for phrase in [
        "explicame la luz",
        "contame algo sobre la luz",
        "pagame la luz",
        "prestame la luz por favor",
        "mostrame la luz",
        "¿apalame la luz por favor?",
        "apalame la luz amarilla",
        "apalame la luz del hall",
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
        h.capture_scripted(capture(), 32_000, vec![reading(phrase)])
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "cv1").await?.payload_json)?;
        assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM", "{phrase} {turn}");
        assert_eq!(turn["admitted"], true, "{phrase} {turn}");
        assert_ne!(receive(&mut h.spoken).await?, REPEAT);
        h.playback().await?;
        h.stop().await?;
        assert_eq!(posts(&llm).await?.len(), 1, "{phrase}");
        assert!(posts(&ha).await?.is_empty());
    }
    Ok(())
}
