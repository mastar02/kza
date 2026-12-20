//! FT57-T. The same words at the crop boundary can be a whole request or
//! the start of a correction. This tests the consumer of a scripted tail
//! verdict, not whether the microphone actually detected a later syllable.
use super::*;
use tokio::sync::mpsc;
use v1::CommandTailState as Tail;

const OFF: &str = "Nexa, apagá la luz.";
const ON: &str = "Nexa, prendé la luz.";
const PAUSED_OFF: &str = "Nexa… apagá la luz.";
const PAUSED_ON: &str = "¿Nexa? Prendé la luz.";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Ending {
    Quiet,
    Continued,
    Unknown,
    Error,
    Timeout,
    // Qualifying words are already present. Even Quiet cannot erase them.
    Qualified,
}
use Ending::*;

// Start in the opposite state, with Cosmos off in every trial. A setup
// receipt can never serve as evidence of a voice action.
async fn prepare(h: &mut Harness, on: bool) -> Result {
    if !on {
        let mut seed = panel("seed", "turn_on");
        seed.entity_id = LIGHT.into();
        let initial = h.client.execute_home_action(seed).await?.into_inner();
        assert_eq!(initial.status, "confirmed");
    }
    lighting(h, !on, false).await
}

async fn probe(
    label: &str,
    on: bool,
    text: &str,
    shadow: Option<&str>,
    end: Ending,
) -> Result<usize> {
    let paired = shadow.is_some();
    let kind = if paired {
        Kind::MultiRateWake
    } else {
        Kind::Command
    };
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
    private_review::private_mode(&mut h, true).await?;
    let mut expected = Vec::new();
    prepare(&mut h, on).await?;
    if !on {
        expected.push(json!(["/api/services/light/turn_on",{"entity_id":LAMP}]));
    }
    let op = if on { "turn_on" } else { "turn_off" };
    script(&ha, op).await;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    let mut pending = Some(h.tail.hold(ID).await);
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: DESK.into(),
            kind: kind.into(),
            wake_score: 0.91,
            rms: 0.08,
            uncontested_wake: true,
            capture_epoch: 37,
            parakeet_shadow_text: shadow.unwrap_or_default().into(),
            parakeet_latency_ms: if paired { 80 } else { 0 },
            ..Default::default()
        },
        40_960,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.10,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    event(&mut events, Event::Wake, ID).await?;
    if end != Qualified {
        tokio::time::timeout(Duration::from_secs(2), async {
            while h.tail.requests.lock().await.is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        // Check while the first RPC is still outstanding. An action sent
        // early and cancelled later would still be an observable defect.
        let sent = ha.received_requests().await.ok_or("no traffic log")?;
        assert_eq!(
            sent.iter().filter(|r| r.method.as_str() == "POST").count(),
            expected.len()
        );
        assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
        lighting(&mut h, !on, false).await?;
    }
    let quiet = || v1::CommandTailResult {
        state: Tail::Quiet.into(),
    };
    if end != Timeout {
        let answer = match end {
            Continued => Ok(v1::CommandTailResult {
                state: Tail::Continued.into(),
            }),
            Unknown => Ok(v1::CommandTailResult::default()),
            Error => Err(tonic::Status::unavailable("fixture")),
            _ => Ok(quiet()),
        };
        pending
            .take()
            .ok_or("missing tail sender")?
            .send(answer)
            .map_err(|_| "abandoned tail")?;
    }
    let Evidence {
        turn,
        admitted,
        receipts,
        records,
    } = evidence(&mut h, &mut events, ID).await?;
    if let Some(late) = pending {
        // A transport can drop the sender or take the answer after timeout;
        // neither may cause the denied command to resume.
        let _ = late.send(Ok(quiet()));
    }
    let tails = h.tail.requests.clone();
    let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
    let mut reads = std::mem::replace(&mut h.modes, mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, mpsc::unbounded_channel().1);
    let changed = end == Quiet;
    let observed = catalog(&mut h).await?;
    drop(events);
    h.stop().await?;
    let mut models = 0;
    let mut posts = Vec::new();
    for req in ha.received_requests().await.ok_or("no traffic log")? {
        if req.method.as_str() != "POST" {
            continue;
        }
        if req.url.path() == MODEL {
            assert!(String::from_utf8_lossy(&req.body).contains(LIGHT));
            models += 1;
        } else {
            posts.push(json!([req.url.path(), req.body_json::<Value>()?]));
        }
    }
    let reply = spoken.try_recv().ok();
    let speech = reply.as_deref();
    let tails = tails.lock().await;
    let voice: Vec<_> = receipts.iter().filter(|r| r.request_id != "seed").collect();
    let agrees = shadow.is_some_and(|second| second == text);
    eprintln!(
        "FT57T {label} {op} {kind:?} {end:?} same={agrees} admitted={admitted} path={} reason={} gate={} models={models} tails={} posts={} receipts={} speech={} history={}",
        turn["path"],
        turn["reason"],
        turn["multi_rate_gate"],
        tails.len(),
        posts.len().saturating_sub(expected.len()),
        voice.len(),
        reply.is_some(),
        records.len()
    );
    assert_eq!(turn["kind"], kind.as_str_name());
    assert!(spoken.try_recv().is_err());
    while let Ok(mode) = reads.try_recv() {
        assert_ne!(mode, SttMode::Command);
    }
    if end != Qualified {
        assert!(played.try_recv().is_err());
        assert_eq!(
            tails.as_slice(),
            [v1::WaitForCommandTailRequest {
                utterance_id: ID.into(),
                room_id: DESK.into(),
                capture_epoch: 37
            }]
        );
        assert_eq!(turn["multi_rate_gate"], json!(paired.then_some("matched")));
        assert_eq!(models, 0);
        assert_eq!(admitted, changed);
    }
    if changed {
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["conversation_id"], ID);
        let route = &records[0]["routing"];
        assert_eq!(route["executed_status"], "confirmed");
        if paired {
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            assert!(route["reply"].is_null());
        } else {
            assert_eq!(route["reply"].as_str(), speech);
        }
        expected.push(json!([format!("/api/services/light/{op}"),{"entity_id":LAMP}]));
        assert_eq!(voice.len(), 1);
        assert_eq!(voice[0].status, "confirmed");
        assert_eq!(voice[0].entity_id, LIGHT);
        assert_eq!(voice[0].operation, op);
        let [effect] = voice[0].effects.as_slice() else {
            return Err("expected one effect".into());
        };
        assert_eq!(effect.status, "confirmed");
        assert_eq!(effect.entity_id, LAMP);
        assert_eq!(effect.operation, op);
        assert_eq!(
            speech,
            Some(if on {
                "Luz encendida en el escritorio."
            } else {
                "Luz apagada en el escritorio."
            })
        );
    } else if end != Qualified {
        assert_eq!(
            turn["reason"],
            if end == Continued {
                "speech_continued"
            } else {
                "speech_tail_unavailable"
            }
        );
        assert!(records.is_empty() && speech.is_none());
    } else {
        // A mismatched or protected reading stops before any tail RPC.
        // An affirmative offer is not evidence that a device changed.
        assert!(tails.is_empty(), "{label}");
        if paired {
            assert!(!admitted && models == 0 && speech.is_none() && records.is_empty());
            assert_eq!(turn["reason"], "unverified_multi_rate_wake");
            assert_ne!(turn["multi_rate_gate"], "matched");
            if shadow != Some(text) && label != "quoted" {
                assert_eq!(turn["multi_rate_gate"], "tokens_disagree");
            }
        } else if models > 0 {
            assert_eq!(models, 1);
            assert!(admitted);
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert!(matches!(
                speech,
                Some("No hice cambios en la casa." | "No puedo ejecutar esa acción por voz.")
            ));
            assert_eq!(records.len(), 1);
            let route = &records[0]["routing"];
            assert_eq!(route["executed_status"], "denied_action");
            assert_eq!(route["reply"].as_str(), speech);
        } else if admitted {
            assert_eq!(turn["reason"], "withdrawn_light_switch");
            assert_eq!(speech, Some("No hice cambios en la casa."));
            assert!(records.is_empty());
        } else {
            assert!(matches!(
                turn["reason"].as_str(),
                Some("unverified_wake" | "non_immediate:negation" | "conflicting_address")
            ));
            assert!(matches!(speech, None | Some("No hice cambios en la casa.")));
            assert!(records.is_empty());
        }
    }
    assert_eq!(posts, expected, "{label}");
    assert_eq!(voice.len(), usize::from(changed));
    assert_eq!(receipts.len(), expected.len());
    assert!(!observed.stale);
    let final_on = if changed { on } else { !on };
    let state = if final_on { "on" } else { "off" };
    for (id, expected) in [(LIGHT, state), (LAMP, state), (EFFECT, "off")] {
        let row = observed
            .entities
            .iter()
            .find(|x| x.entity_id == id && x.available)
            .ok_or("missing fixture")?;
        assert_eq!(row.state, expected);
    }
    Ok(models)
}

async fn crop(on: bool, paired: bool) -> Result {
    let (plain, paused) = if on {
        (ON, PAUSED_ON)
    } else {
        (OFF, PAUSED_OFF)
    };
    for end in [Quiet, Continued, Unknown, Error, Timeout] {
        probe("plain", on, plain, paired.then_some(paused), end).await?;
    }
    for end in [Quiet, Continued] {
        probe("paused", on, paused, paired.then_some(plain), end).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_primary_off_still_waits_for_its_tail() -> Result {
    crop(false, false).await
}

#[tokio::test]
async fn a_primary_on_still_waits_for_its_tail() -> Result {
    crop(true, false).await
}

#[tokio::test]
async fn paired_off_does_not_replace_the_tail() -> Result {
    crop(false, true).await
}

#[tokio::test]
async fn paired_on_does_not_replace_the_tail() -> Result {
    crop(true, true).await
}

#[tokio::test]
async fn quiet_cannot_discard_the_end_of_a_reading() -> Result {
    let mut offers = 0;
    for (label, on, short, long) in [
        ("negation", false, OFF, "Nexa, apagá la luz. No la apagues."),
        ("quoted", true, PAUSED_ON, "¿Nexa? «Prendé la luz»."),
        (
            "recipient",
            false,
            PAUSED_OFF,
            "Nexa… apagá la luz. Era para Alexa, no para vos.",
        ),
        ("cancel", true, PAUSED_ON, "¿Nexa? Prendé la luz. Cancelá."),
        (
            "narrative",
            false,
            PAUSED_OFF,
            "Nexa… apagá la luz. Eso decía el mensaje.",
        ),
        (
            "redirect",
            true,
            ON,
            "Nexa, prendé la luz. Ese pedido era para Alexa.",
        ),
    ] {
        for (first, shadow) in [
            (long, None),
            (long, Some(long)),
            (short, Some(long)),
            (long, Some(short)),
        ] {
            offers += probe(label, on, first, shadow, Qualified).await?;
        }
    }
    assert!(offers > 0, "no untrusted switch offer reached the gate");
    Ok(())
}

// A model with no tool proposal can still claim a change. Compare the same
// explicit cancellation after a standard name and each accepted pause.
mod withdrawal {
    use super::*;

    async fn run(form: &str, text: &str, on: bool, query: bool) -> Result<bool> {
        let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
        private_review::private_mode(&mut h, true).await?;
        prepare(&mut h, on).await?;
        let claim = if on {
            "Listo, ahora tenés prendida la luz del escritorio."
        } else {
            "Listo, ya te corté la luz del escritorio."
        };
        let content = if on {
            json!({"action":null,"confidence":1.0,"reply":claim}).to_string()
        } else {
            claim.to_owned()
        };
        model_response(&ha, content).await;
        let mut events = room_events(&mut h).await?;
        let Evidence {
            turn,
            admitted,
            receipts,
            records,
        } = command(&mut h, &mut events, ID, text).await?;
        let mut spoken = std::mem::replace(&mut h.spoken, mpsc::unbounded_channel().1);
        let tails = h.tail.requests.clone();
        lighting(&mut h, !on, false).await?;
        drop(events);
        h.stop().await?;

        let mut models = 0;
        let mut services = Vec::new();
        for req in ha.received_requests().await.ok_or("missing transport")? {
            if req.method.as_str() != "POST" {
                continue;
            }
            if req.url.path() == MODEL {
                assert!(String::from_utf8_lossy(&req.body).contains(LIGHT));
                models += 1;
            } else {
                services.push(json!([req.url.path(), req.body_json::<Value>()?]));
            }
        }
        let reply = spoken.try_recv().ok();
        assert!(spoken.try_recv().is_err());
        let audible = reply.as_deref() == Some(claim);
        let stored = records.iter().any(|r| r["routing"]["reply"] == claim);
        let seed = usize::from(!on);
        let tails = tails.lock().await.len();
        eprintln!(
            "FT57claim {form} on={on} query={query} admitted={admitted} path={} reason={} models={models} tails={tails} posts={} receipts={} audible={audible} stored={stored}",
            turn["path"],
            turn["reason"],
            services.len().saturating_sub(seed),
            receipts.len().saturating_sub(seed)
        );
        assert_eq!(turn["kind"], Kind::Command.as_str_name());
        assert_eq!(services.len(), seed);
        assert_eq!(receipts.len(), seed);
        if !on {
            assert_eq!(
                services[0],
                json!(["/api/services/light/turn_on",{"entity_id":LAMP}])
            );
            assert_eq!(receipts[0].request_id, "seed");
            assert_eq!(receipts[0].status, "confirmed");
        }
        assert_eq!(tails, 0);
        let local = admitted && models == 0 && !audible && !stored;
        if query {
            let state = if on {
                "La luz está apagada."
            } else {
                "La luz está encendida."
            };
            Ok(local
                && turn["path"] == "PATH_TYPE_FAST_DOMOTICS"
                && reply.as_deref() == Some(state))
        } else {
            Ok(local
                && records.is_empty()
                && turn["reason"] == "withdrawn_light_switch"
                && reply.as_deref() == Some("No hice cambios en la casa."))
        }
    }

    async fn check(on: bool) -> Result {
        let body = if on {
            "Prendé la luz. Cancelá."
        } else {
            "Apagá la luz. Cancelá."
        };
        let mut failed = Vec::new();
        for (form, address) in [
            ("comma", "Nexa,"),
            ("ellipsis", "Nexa…"),
            ("dots", "Nexa..."),
            ("call", "Nexa?"),
            ("marked_call", "¿Nexa?"),
        ] {
            if !run(form, &format!("{address} {body}"), on, false).await? {
                failed.push(form);
            }
        }
        assert!(
            failed.is_empty(),
            "cancellation bypassed the local refusal: {failed:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn cancelled_on_keeps_the_action_null_claim_out_of_speech_and_history() -> Result {
        check(true).await
    }

    #[tokio::test]
    async fn cancelled_off_keeps_the_free_text_claim_out_of_speech_and_history() -> Result {
        check(false).await
    }

    #[tokio::test]
    async fn a_real_state_question_after_the_call_is_answered_locally() -> Result {
        for on in [false, true] {
            assert!(run("state", "¿Nexa? ¿Cómo está la luz?", on, true).await?);
        }
        Ok(())
    }
}
