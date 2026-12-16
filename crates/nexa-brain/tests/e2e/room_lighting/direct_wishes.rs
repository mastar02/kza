//! The entire local request must be independently corroborated. Only
//! synthetic text is injected here. Every HTTP destination is a local mock.
use super::*;
use v1::CommandTailState as Tail;

const FIRST: &str = "Nexa, quiero que prendas la luz.";
const SECOND: &str = "Nexa quiero que prendas la luz";
const OFF: &str = "Nexa, quiero que apagues la luz.";

async fn verdict(
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
    accepted: bool,
) -> Result {
    let turn: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(turn["admitted"], accepted, "{id} {turn}");
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    if accepted {
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        assert_eq!(turn["reason"], "verified_multi_rate_wake");
        assert_eq!(turn["multi_rate_gate"], "matched");
    }
    Ok(())
}

async fn requests(ha: &MockServer, operations: &[&str]) -> Result {
    let posts = ha
        .received_requests()
        .await
        .ok_or("recording disabled")?
        .into_iter()
        .filter(|r| r.method.as_str() == "POST")
        .collect::<Vec<_>>();
    assert_eq!(posts.len(), operations.len());
    for (r, op) in posts.iter().zip(operations) {
        assert_eq!(r.url.path(), format!("/api/services/light/{op}"));
        assert_eq!(r.body_json::<Value>()?, json!({"entity_id":LAMP}));
    }
    Ok(())
}

fn candidate(h: &Harness, id: &str, other: &str) -> v1::AudioUtterance {
    let mut clip = multi_rate_clip(h, id, other);
    clip.wake_score = 0.99;
    clip
}

#[tokio::test]
async fn two_readings_of_a_literal_request_control_only_the_local_light() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    let mut expected = Vec::new();
    for (i, (primary, other)) in [
        (FIRST, SECOND),
        (OFF, OFF),
        (
            "Nexa, te pido que encendás las luces.",
            "Nexa te pido que encendas las luces.",
        ),
        (
            "Nexa, necesito que apagues la luz, por favor.",
            "Nexa necesito que apagues la luz por favor.",
        ),
        (
            "Nexa, por favor, quiero que enciendas la luz.",
            "Nexa por favor quiero que enciendas la luz.",
        ),
        (
            "Nexa, te pido que apagues las luces porfa.",
            "Nexa, te pido que apagues las luces, porfa.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        h.clock.advance(12);
        let id = format!("wish-{i}");
        h.capture_clip(primary, candidate(&h, &id, other)).await?;
        verdict(&mut events, &id, true).await?;
        let on = i % 2 == 0;
        assert_eq!(
            receive(&mut h.spoken).await?,
            if on {
                "Luz encendida en el escritorio."
            } else {
                "Luz apagada en el escritorio."
            }
        );
        h.playback().await?;
        expected.push(if on { "turn_on" } else { "turn_off" });
    }
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await?;
    requests(&ha, &expected).await
}

#[tokio::test]
async fn no_wish_can_be_supplied_by_a_model_quote_pronoun_or_future() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    for (i, bad) in [
        "Nexa, no quiero que prendas la luz.",
        "Nexa, quiero que no prendas la luz.",
        "Nexa, no necesito que apagues las luces.",
        "Nexa, quiero que nadie prenda la luz.",
        "Nexa, te pido que nunca prendas la luz.",
        "Nexa, quiero que prendas la luz, no.",
        "Nexa, quiero que prendas la luz. Mejor no.",
        "Nexa, quiero que prendas la luz del hall.",
        "Nexa, quiero que prendas la luz del escritorio.",
        "Nexa, quiero que prendas la luz cuando llegue.",
        "Nexa, quiero que prendas la luz si llueve.",
        "Nexa, quiero que prendas la luz a las diez.",
        "Nexa, quiero que prendas la luz y apagues el aire.",
        "Nexa, quiero que prendas la luz al veinte por ciento.",
        "Nexa, quiero que prendas la luz, Alexa.",
        "Nexa, quiero que prendas la luz?",
        "Nexa, ¿quiero que prendas la luz?",
        "Nexa, «quiero que prendas la luz».",
        "Nexa, quiero que prendas. La luz.",
        "Nexa, quiero que prendas la luz...",
        "Nexa, repetí quiero que prendas la luz.",
        "Nexa, quiero que prendas el escritorio.",
        "Nexa, quiero que prendas el aire.",
        "Nexa, quiero que la prendas.",
        "Nexa, quiero que prendas.",
        "Nexa, quiero que aprendas la luz.",
        "Nexa, necesito prender la luz.",
        "Nexa, te pido que enciendas el velador.",
        "Nexa, quiero que prendas la luz, por favor, por favor.",
        "No, Nexa, quiero que prendas la luz.",
        "Ella dijo Nexa, quiero que prendas la luz.",
        "Alexa, quiero que prendas la luz.",
        "Quiero que prendas la luz.",
    ]
    .into_iter()
    .enumerate()
    {
        for (j, (primary, other)) in [(FIRST, bad), (bad, SECOND), (bad, bad)]
            .into_iter()
            .enumerate()
        {
            let id = format!("blocked-wish-{i}-{j}");
            h.capture_clip(primary, candidate(&h, &id, other)).await?;
            verdict(&mut events, &id, false).await?;
        }
    }
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await?;
    requests(&ha, &[]).await
}

#[tokio::test]
async fn exact_requests_never_reopen_a_veto_or_continue_into_a_correction() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
    let mut events = room_events(&mut h).await?;
    for i in 0..14 {
        let id = format!("denied-wish-{i}");
        let mut clip = candidate(&h, &id, SECOND);
        match i {
            0 => clip.wake_score = 0.8999,
            1 => clip.uncontested_wake = false,
            2 => clip.ambiguous_source = true,
            3 => clip.leading_speech_cut = true,
            4 => clip.audio_start_bound_unix_ms = 0,
            5 => clip.continues_segment = true,
            6 => clip.follow_up_of = "older".into(),
            7 => clip.parakeet_shadow_text.clear(),
            8 => clip.room_id = "living".into(),
            9 => clip.parakeet_shadow_text = OFF.into(),
            10 => clip.parakeet_shadow_text = "Nexa, quiero que prendas las luces.".into(),
            11 => clip.parakeet_shadow_text = "Nexa, necesito que prendas la luz.".into(),
            12 => h.tail.answer(&id, Tail::Continued).await,
            _ => h.tail.answer(&id, Tail::Unspecified).await,
        }
        h.capture_clip(FIRST, clip).await?;
        verdict(&mut events, &id, false).await?;
    }
    assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
    h.stop().await?;
    requests(&ha, &[]).await
}

#[tokio::test]
async fn dual_readings_require_all_three_confidence_bounds() -> Result {
    for (id, score, logprob, silence, accepted) in [
        ("edge-wish", 0.90, -0.35, 0.02, true),
        ("faint-wish", 0.8999, -0.35, 0.02, false),
        ("weak-wish", 0.90, -0.3501, 0.02, false),
        ("quiet-wish", 0.90, -0.35, 0.0201, false),
        ("invalid-log", 0.99, 0.001, 0.01, false),
        ("invalid-silence", 0.99, -0.1, -0.001, false),
    ] {
        let (mut h, ha) = setup_fixture(Mode::Healthy, true, 1, true).await?;
        let mut events = room_events(&mut h).await?;
        let mut clip = candidate(&h, id, SECOND);
        clip.wake_score = score;
        clip.rms = 0.08;
        h.capture_scripted(
            clip,
            3_000 * 16,
            vec![v1::TranscribeResponse {
                text: FIRST.into(),
                avg_logprob: logprob,
                no_speech_prob: silence,
                compression_ratio: 1.2,
                ..Default::default()
            }],
        )
        .await?;
        verdict(&mut events, id, accepted).await?;
        if accepted {
            assert_eq!(
                receive(&mut h.spoken).await?,
                "Luz encendida en el escritorio."
            );
            h.playback().await?;
        }
        assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
        h.stop().await?;
        requests(&ha, if accepted { &["turn_on"] } else { &[] }).await?;
    }
    Ok(())
}

#[tokio::test]
async fn two_readings_do_not_replace_a_grant_or_select_a_shared_destination() -> Result {
    for shared in [false, true] {
        let (mut h, ha) = setup_with_policy(Mode::Healthy, true, 1, true, |cfg| {
            cfg.ha_controls.room_lighting.remove("escritorio");
            if shared {
                cfg.rooms
                    .rooms
                    .iter_mut()
                    .find(|r| r.room_id == "living")
                    .unwrap()
                    .default_light = Some(LIGHT.into());
            } else {
                cfg.ha_controls
                    .entities
                    .insert(LIGHT.into(), vec!["turn_off".into()]);
            }
        })
        .await?;
        let mut events = room_events(&mut h).await?;
        h.capture_clip(FIRST, candidate(&h, "scope-wish", SECOND))
            .await?;
        verdict(&mut events, "scope-wish", false).await?;
        assert!(h.queries.try_recv().is_err() && h.spoken.try_recv().is_err());
        h.stop().await?;
        requests(&ha, &[]).await?;
    }
    Ok(())
}
