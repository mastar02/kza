//! HF31-B. Conditional replay of cut_follow_window.rs from audiod. The audio
//! double sends zeroes of the retained lengths and the two STT reads are
//! scripted. This exercises Brain admission, not detection or STT accuracy.
#[path = "hf31e/mod.rs"]
mod hf31e;

use super::*;
use nexa_household::Clock;

const ON: &str = "Nexa, prendé la luz";
const NEXT: &str = "next";
const FRAME: usize = 1280;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Expect {
    Expired,
    Unconfigured,
    LinkedSecondary,
    Continued,
    Denied(&'static str),
    Verified,
    Primary,
}

fn read(text: &str) -> v1::TranscribeResponse {
    v1::TranscribeResponse {
        text: text.into(),
        model_id: "whisper-v3-turbo".into(),
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    }
}

async fn duplicate(h: &mut Harness, clip: v1::AudioUtterance) -> Result {
    h.capture.send(Ok(clip)).await?;
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let health = h.client.get_health(v1::Empty {}).await?.into_inner();
            if health
                .detail
                .split("; ")
                .any(|item| item == "duplicate_captures=1")
            {
                return Ok::<_, tonic::Status>(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    Ok(())
}

async fn finish(mut h: Harness, ha: MockServer, mut events: Events, off: bool) -> Result {
    if off {
        assert_eq!(
            receive(&mut h.spoken).await?,
            "Luz apagada en el escritorio."
        );
        assert!(
            h.playback()
                .await?
                .iter()
                .all(|c| c.zone_id == "zone_escritorio")
        );
        for status in ["started", "completed"] {
            let msg = event(&mut events, Event::Tts, NEXT).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                status
            );
        }
    }
    let req = v1::ListHaActionsRequest {
        actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
        limit: 10,
    };
    let receipts = h.client.list_ha_actions(req).await?.into_inner().receipts;
    assert_eq!(receipts.len(), 1 + usize::from(off));
    assert!(receipts.iter().any(|r| r.request_id == "seed"));
    if off {
        let receipt = receipts
            .iter()
            .find(|r| r.request_id != "seed")
            .ok_or("missing OFF")?;
        assert_eq!(receipt.entity_id, LIGHT);
        assert_eq!(receipt.status, "confirmed");
        assert_eq!(receipt.effects.len(), 1);
        let effect = &receipt.effects[0];
        assert_eq!(effect.entity_id, LAMP);
        assert_eq!(effect.operation, "turn_off");
        assert_eq!(effect.status, "confirmed");
    }
    let snapshot = catalog(&mut h).await?;
    let state = if off { "off" } else { "on" };
    assert!(
        snapshot
            .entities
            .iter()
            .any(|e| e.entity_id == LIGHT && e.state == state)
    );
    assert!(matches!(h.spoken.try_recv(), Err(Empty)));
    assert!(matches!(h.played.try_recv(), Err(Empty)));
    assert!(matches!(h.cancelled.try_recv(), Err(Empty)));
    assert!(matches!(h.modes.try_recv(), Err(Empty)));
    assert!(matches!(h.queries.try_recv(), Err(Empty)));
    drop(events);
    h.stop().await?;
    // The same mock also captures Cosmos, fast router and cloud model POSTs.
    let mut expected = vec!["light/turn_on"];
    if off {
        expected.push("light/turn_off");
    }
    assert_eq!(sent(&ha).await, expected);
    Ok(())
}

async fn replay(gap: usize, text: &str, shadow: &str, expect: Expect) -> Result {
    use Expect::*;
    let (mut h, ha) = setup_fixture(Mode::Healthy, expect != Unconfigured, 1, true).await?;
    private_review::private_mode(&mut h, true).await?;
    let mut seed = panel("seed", "turn_on");
    seed.entity_id = LIGHT.into();
    assert_eq!(
        h.client
            .execute_home_action(seed)
            .await?
            .into_inner()
            .status,
        "confirmed"
    );
    let mut events = room_events(&mut h).await?;
    h.clock.advance(5);
    let end = u64::try_from(h.clock.now())?;
    let first = v1::AudioUtterance {
        utterance_id: "cut".into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        leading_speech_cut: true,
        uncontested_wake: true,
        wake_score: 0.95,
        parakeet_shadow_text: ON.into(),
        rms: 0.08,
        audio_start_bound_unix_ms: end - 30 * 80,
        captured_at_unix_ms: end - 14 * 80,
        ..Default::default()
    };
    // Strengthen even the cropped ON with a matching second read.
    h.capture_scripted_at(first, 30 * FRAME, vec![read(ON), read(text)])
        .await?;
    let row = turn(&mut events, "cut").await?;
    assert_eq!(row["kind"], Kind::Command.as_str_name());
    assert_eq!(row["admitted"], false, "{row}");
    assert_eq!(row["reason"], "preceding_speech_cut", "{row}");
    assert!(row["transcript"].is_null() && row["normalized"].is_null());
    assert_eq!(h.modes.try_recv(), Ok(SttMode::Command));
    assert!(h.tail.requests.lock().await.is_empty());
    assert!(matches!(h.spoken.try_recv(), Err(Empty)));
    assert_eq!(sent(&ha).await, ["light/turn_on"]);

    // Same room, same capture epoch, still inside the nominal 12 s window.
    // Preserve the explicit wire link. capture_clip would fill it for
    // a fresh primary too. LinkedSecondary is a malformed negative control.
    let (kind, prefix, tail, trigger, score) = match expect {
        Expired => (Kind::FollowUp, 4, 0, 1, 0.),
        Primary => (Kind::Command, 5, 8, 11, 0.55),
        _ => (Kind::MultiRateWake, 6, 15, 19, 0.95),
    };
    // FollowUp is delivered after eight quiet frames but retains none of them.
    h.clock
        .advance_ms(i64::try_from((gap + 19 + tail.max(8)) * 80)?);
    let linked = matches!(expect, Expired | LinkedSecondary);
    let clip = v1::AudioUtterance {
        utterance_id: NEXT.into(),
        room_id: "escritorio".into(),
        kind: kind.into(),
        follow_up_of: if linked { "cut" } else { "" }.into(),
        uncontested_wake: expect != Expired,
        wake_score: score,
        parakeet_shadow_text: shadow.into(),
        rms: 0.08,
        sample_rate: 16_000,
        pcm_f32le: vec![0; (prefix + 19 + tail) * FRAME * 4],
        audio_start_bound_unix_ms: end + u64::try_from((gap - prefix) * 80)?,
        captured_at_unix_ms: end + u64::try_from((gap + trigger) * 80)?,
        ..Default::default()
    };
    if expect == Continued {
        h.tail.answer(NEXT, v1::CommandTailState::Continued).await;
    }
    h.capture.send(Ok(clip.clone())).await?;
    let off = matches!(expect, Verified | Primary);
    if expect == Expired {
        // Expiry is counted before dispatch, so there is no Turn receipt.
        // Reserving its ID must still block a replay.
        wait_for_expired_followup(&mut h).await?;
        duplicate(&mut h, clip).await?;
        let status = h.client.get_health(v1::Empty {}).await?.into_inner();
        for expected in ["expired_followups=1", "voice_admitted=0"] {
            assert!(status.detail.split("; ").any(|item| item == expected));
        }
    } else {
        let row = turn(&mut events, NEXT).await?;
        assert_eq!(row["kind"], kind.as_str_name());
        assert_eq!(row["admitted"], off, "{text:?} {shadow:?}: {row}");
        if !off {
            assert!(row["transcript"].is_null() && row["normalized"].is_null());
        }
        if expect != Unconfigured {
            assert_eq!(h.modes.try_recv(), Ok(SttMode::Command));
            duplicate(&mut h, clip).await?;
        } else {
            // Configuration is checked before reserving the capture ID.
            // A replay must get another refusal without reaching STT.
            h.capture.send(Ok(clip)).await?;
            let retry = turn(&mut events, NEXT).await?;
            assert_eq!(retry["admitted"], false);
            assert_eq!(retry["reason"], "multi_rate_not_configured");
        }
        match expect {
            Verified => {
                assert_eq!(row["reason"], "verified_multi_rate_wake");
                assert_eq!(row["multi_rate_gate"], "matched");
            }
            Denied(gate) => {
                assert_eq!(row["reason"], "unverified_multi_rate_wake");
                assert_eq!(row["multi_rate_gate"], gate, "{text:?} {shadow:?}: {row}");
            }
            LinkedSecondary => {
                assert_eq!(row["reason"], "unverified_multi_rate_wake");
                assert_eq!(row["multi_rate_gate"], "outside_pattern");
            }
            Continued => {
                assert_eq!(row["reason"], "speech_continued");
                assert_eq!(row["multi_rate_gate"], "matched");
            }
            Unconfigured => assert_eq!(row["reason"], "multi_rate_not_configured"),
            Primary => assert!(row["multi_rate_gate"].is_null()),
            Expired => unreachable!(),
        }
        if off {
            assert_eq!(row["path"], "PATH_TYPE_FAST_DOMOTICS");
        }
    }
    let tail_check = v1::WaitForCommandTailRequest {
        room_id: "escritorio".into(),
        utterance_id: NEXT.into(),
        capture_epoch: 0,
    };
    assert_eq!(
        *h.tail.requests.lock().await,
        vec![tail_check; usize::from(off || expect == Continued)]
    );
    finish(h, ha, events, off).await?;
    println!("HF31-B gap={gap} {kind:?} {text:?} {shadow:?} {expect:?} OFF={off}");
    Ok(())
}

#[tokio::test]
async fn hf31_cut_never_grants_a_followup_but_fresh_wakes_can_act_once() -> Result {
    for gap in [8, 12] {
        replay(gap, VOSEO, "", Expect::Expired).await?;
        replay(gap, VOSEO, VOSEO, Expect::Verified).await?;
        replay(gap, VOSEO, "", Expect::Primary).await?;
    }
    Ok(())
}

#[tokio::test]
async fn hf31_new_secondary_still_requires_its_own_agreement_and_authorization() -> Result {
    let negated = "Nexa, no apagues la luz";
    let unnamed = "Apagá la luz";
    for (text, shadow, gate) in [
        (VOSEO, "", "missing_verifier"),
        (VOSEO, "Nexa, apagá la luz del living", "tokens_disagree"),
        (VOSEO, ON, "tokens_disagree"),
        (ON, VOSEO, "tokens_disagree"),
        (VOSEO, negated, "tokens_disagree"),
        (negated, VOSEO, "tokens_disagree"),
        (negated, negated, "insufficient_evidence"),
        (unnamed, unnamed, "missing_name"),
    ] {
        replay(8, text, shadow, Expect::Denied(gate)).await?;
    }
    for expect in [
        Expect::Unconfigured,
        Expect::LinkedSecondary,
        Expect::Continued,
    ] {
        replay(8, VOSEO, VOSEO, expect).await?;
    }
    Ok(())
}
