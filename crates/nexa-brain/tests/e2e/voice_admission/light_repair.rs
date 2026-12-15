//! No recognition may supply a missing verb. A direct, addressed light
//! fragment can ask for a complete new request after the acoustic check.
use super::*;
use v1::CommandTailState as Tail;

const REPEAT: &str = "No entendí bien. Repetí mi nombre y el pedido.";

async fn proposed_switch(
    phrase: &str,
) -> Result<(
    Harness,
    MockServer,
    MockServer,
    tonic::Streaming<v1::LiveRuntimeEvent>,
)> {
    let (mut h, ha, llm) = suggested_living_actions(&[(phrase, "turn_on", 0.99)]).await?;
    let events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::DiagnosticsRead, P::ConversationsRead],
            )),
        })
        .await?
        .into_inner();
    Ok((h, ha, llm, events))
}

async fn no_followup(h: &mut Harness, parent: &str) -> Result {
    // Scripted confidence fixtures do not populate the acoustic parent.
    // Address the actual capture so a mismatched parent cannot hide a permit.
    h.capture_clip(
        "Prendé la luz",
        v1::AudioUtterance {
            utterance_id: "after".into(),
            room_id: "living".into(),
            kind: Kind::FollowUp.into(),
            follow_up_of: parent.into(),
            ..Default::default()
        },
    )
    .await?;
    wait_for_expired_followup(h).await?;
    assert!(
        h.spoken.try_recv().is_err() && h.queries.try_recv().is_err(),
        "{parent}"
    );
    Ok(())
}

async fn scripted_noun(
    h: &Harness,
    phrase: &str,
    avg_logprob: f32,
    clip: v1::AudioUtterance,
) -> Result {
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: "weak".into(),
            room_id: "living".into(),
            kind: Kind::Command.into(),
            wake_score: 0.98,
            rms: 0.08,
            ..clip
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: format!("Nexa, {phrase}"),
            avg_logprob,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await
}

#[tokio::test]
async fn bare_light_never_reaches_the_model_or_opens_a_listening_window() -> Result {
    for (tied, verified) in [(false, false), (false, true), (true, false), (true, true)] {
        for phrase in ["la luz", "luz", "la luz del escritorio"] {
            let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
            let text = format!("Nexa, {phrase}");
            h.capture_clip(
                &text,
                v1::AudioUtterance {
                    utterance_id: "noun".into(),
                    room_id: "living".into(),
                    kind: Kind::Command.into(),
                    wake_score: 0.98,
                    uncontested_wake: !tied,
                    ambiguous_source: tied,
                    parakeet_shadow_text: if verified {
                        format!("{text}.")
                    } else {
                        String::new()
                    },
                    ..Default::default()
                },
            )
            .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, "noun").await?.payload_json)?;
            assert_eq!(turn["admitted"], true, "{text} {tied} {turn}");
            assert_eq!(receive(&mut h.spoken).await?, REPEAT, "{text} {tied}");
            h.playback().await?;
            assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
            assert_eq!(turn["reason"], "weak_named_fragment");
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            no_followup(&mut h, "noun").await?;
            assert_eq!(h.tail.requests.lock().await.len(), 1);
            h.stop().await?;
            assert!(posts(&ha).await?.is_empty() && posts(&llm).await?.is_empty());
        }
    }
    Ok(())
}

#[tokio::test]
async fn prior_weak_fragments_keep_their_local_prompt_but_no_other_weak_case_gains_one() -> Result {
    // The old notice keeps its original candidate path. At the boundary
    // only the recognition score changes eligibility, not a solo wake.
    let legacy = Some("PATH_TYPE_SLOW_LLM");
    let local = Some("PATH_TYPE_FAST_DOMOTICS");
    for (phrase, avg_logprob, uncontested, accepted_path) in [
        ("la luz", -0.84, false, legacy),
        ("luz", -1.12, false, legacy),
        ("la luz.", -0.84, false, legacy),
        ("luz!", -1.12, false, legacy),
        ("la luz", -0.61, false, None),
        ("la luz", -0.61, true, None),
        ("la luz", -0.60, false, local),
        ("la luz", -0.60, true, local),
        ("luz", -0.84, false, None),
        ("la luz del escritorio", -0.84, false, None),
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
        scripted_noun(
            &h,
            phrase,
            avg_logprob,
            v1::AudioUtterance {
                uncontested_wake: uncontested,
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "weak").await?.payload_json)?;
        assert_eq!(
            turn["admitted"],
            accepted_path.is_some(),
            "{phrase} {avg_logprob} {turn}"
        );
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        if let Some(expected) = accepted_path {
            assert_eq!(turn["path"], expected);
            assert_eq!(receive(&mut h.spoken).await?, REPEAT);
            h.playback().await?;
            assert_eq!(turn["reason"], "weak_named_fragment");
            assert_eq!(h.tail.requests.lock().await.len(), 1);
        } else {
            assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
            assert_eq!(turn["reason"], "unverified_clarification");
            assert!(h.tail.requests.lock().await.is_empty());
            assert!(h.spoken.try_recv().is_err());
        }
        no_followup(&mut h, "weak").await?;
        h.stop().await?;
        assert!(posts(&ha).await?.is_empty() && posts(&llm).await?.is_empty());
    }
    Ok(())
}

async fn denied(
    h: &mut Harness,
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
    path: &str,
    reason: &str,
) -> Result {
    let turn: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    // The path classifies the candidate. Only admitted/reason and the actual
    // counters and requests establish whether the candidate proceeded.
    assert_eq!(turn["path"], path, "{id} {turn}");
    assert_eq!(turn["reason"], reason, "{id} {turn}");
    assert_eq!(turn["admitted"], false, "{id} {turn}");
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    assert!(turn["executed_entity"].is_null() && turn["executed_status"].is_null());
    no_followup(h, id).await?;
    assert!(h.tail.requests.lock().await.is_empty(), "{id}");
    Ok(())
}

#[tokio::test]
async fn unsafe_weak_fragments_neither_request_a_repeat_nor_return_to_the_model() -> Result {
    let mut unexpected = Vec::new();
    for (phrase, score, continued, shadow) in [
        ("la luz", -0.84, true, ""),
        ("luz", -1.12, true, ""),
        ("la luz", -0.84, false, "..."),
        ("luz", -1.12, false, "?"),
        ("¿luz?", -1.12, false, ""),
        ("luz?", -1.12, false, ""),
        ("«luz»", -1.12, false, ""),
        ("“la luz”", -0.84, false, ""),
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
        scripted_noun(
            &h,
            phrase,
            score,
            v1::AudioUtterance {
                continues_segment: continued,
                parakeet_shadow_text: shadow.into(),
                ..Default::default()
            },
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, "weak").await?.payload_json)?;
        if turn["admitted"] == true {
            let reply = receive(&mut h.spoken).await?;
            h.playback().await?;
            unexpected.push((
                phrase,
                score,
                continued,
                shadow,
                turn["reason"].clone(),
                reply,
            ));
        } else {
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert_eq!(turn["reason"], "fragment_vetoed");
            assert!(h.tail.requests.lock().await.is_empty());
        }
        no_followup(&mut h, "weak").await?;
        h.stop().await?;
        assert!(posts(&ha).await?.is_empty() && posts(&llm).await?.is_empty());
    }
    assert!(unexpected.is_empty(), "{unexpected:?}");
    Ok(())
}

#[tokio::test]
async fn a_nominal_turn_cannot_ignore_a_different_or_quoted_reading_or_a_cut() -> Result {
    for (id, phrase, shadow) in [
        ("question", "la luz", "Nexa, ¿la luz?"),
        ("quotation", "la luz", "Nexa, «la luz»."),
        ("negation", "la luz", "Nexa, no prendas la luz."),
        ("negation-first", "no prendas la luz", "Nexa, la luz"),
        ("quote-first", "entre comillas, la luz", "Nexa, la luz"),
        ("other-person", "la luz", "Alexa, la luz"),
        ("added-room", "la luz", "Nexa, la luz del hall"),
        (
            "different-room",
            "la luz del escritorio",
            "Nexa, la luz del hall",
        ),
        ("verb", "la luz", "Nexa, apagá la luz"),
        ("lost-verb", "prendé la luz", "Nexa, la luz"),
        ("opposite-verb", "prendé la luz", "Nexa, apagá la luz"),
        ("punctuation", "la luz", "..."),
        ("cut", "la luz", "Nexa, la luz"),
        ("continued", "la luz", "Nexa, la luz"),
        ("recovered", "la luz", "Nexa, la luz"),
    ] {
        let (mut h, ha, llm, mut events) = proposed_switch(phrase).await?;
        let kind = if id == "recovered" {
            Kind::RecoveredCommand
        } else {
            Kind::Command
        };
        h.capture_clip(
            &format!("Nexa, {phrase}"),
            v1::AudioUtterance {
                utterance_id: id.into(),
                room_id: "living".into(),
                kind: kind.into(),
                wake_score: 0.98,
                parakeet_shadow_text: shadow.into(),
                leading_speech_cut: id == "cut",
                continues_segment: id == "continued",
                ..Default::default()
            },
        )
        .await?;
        let (path, reason) = match id {
            "recovered" => ("PATH_TYPE_SLOW_LLM", "unverified_recovery"),
            "cut" => ("PATH_TYPE_FAST_DOMOTICS", "preceding_speech_cut"),
            "negation-first" => ("PATH_TYPE_REJECTED", "non_immediate:negation"),
            "quote-first" => ("PATH_TYPE_REJECTED", "non_immediate:report_of_speech"),
            "lost-verb" | "opposite-verb" => {
                ("PATH_TYPE_FAST_DOMOTICS", "conflicting_action_evidence")
            }
            _ => ("PATH_TYPE_FAST_DOMOTICS", "unverified_clarification"),
        };
        denied(&mut h, &mut events, id, path, reason).await?;
        let health = h.client.get_health(v1::Empty {}).await?.into_inner();
        for counter in ["voice_admitted=0", "voice_rejected=1"] {
            assert!(
                health.detail.split("; ").any(|s| s == counter),
                "{id} {counter}"
            );
        }
        h.stop().await?;
        assert!(
            posts(&ha).await?.is_empty() && posts(&llm).await?.is_empty(),
            "{id}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_ringing_timer_vetoes_matching_light_nouns_and_remains_active() -> Result {
    let (mut h, ha, llm, mut events) = proposed_switch("la luz").await?;
    h.utterance(
        "start",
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
    assert_eq!(calls[0].utterance_id, "start");
    h.clock.advance(3);
    h.brain.poll_household().await?;
    assert!(
        receive(&mut h.spoken)
            .await?
            .contains("Terminó el temporizador")
    );
    h.playback().await?;
    h.utterance("ringing", "Nexa, la luz", Kind::Command)
        .await?;
    denied(
        &mut h,
        &mut events,
        "ringing",
        "PATH_TYPE_FAST_DOMOTICS",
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
async fn a_late_suffix_lost_audio_or_expiry_still_cancels_the_local_repeat() -> Result {
    let (mut h, ha, mut events) = setup().await?;
    for (id, state, reason) in [
        ("late-speech", Tail::Continued, "speech_continued"),
        ("lost", Tail::Unspecified, "speech_tail_unavailable"),
        ("expired", Tail::Quiet, "speech_tail_expired"),
    ] {
        let reply = h.tail.hold(id).await;
        h.utterance(id, "Nexa, la luz", Kind::Command).await?;
        tokio::time::timeout(Duration::from_secs(2), async {
            while h.tail.requests.lock().await.is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert!(h.spoken.try_recv().is_err());
        if state == Tail::Quiet {
            h.clock.advance(10);
        }
        assert!(
            reply
                .send(Ok(v1::CommandTailResult {
                    state: state.into()
                }))
                .is_ok()
        );
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{id}");
        assert_eq!(turn["reason"], reason, "{id}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        let calls = std::mem::take(&mut *h.tail.requests.lock().await);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].utterance_id, id);
    }
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(posts(&ha).await?.is_empty());
    Ok(())
}
