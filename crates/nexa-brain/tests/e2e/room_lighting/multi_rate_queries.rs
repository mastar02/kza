//! Compare two live STT readings. All POSTs, including LLM calls, are
//! intercepted by the same loopback fixture as the home commands.
use super::*;

#[path = "multi_rate_queries/paused.rs"]
mod paused;

async fn setup_queries() -> Result<(Harness, MockServer)> {
    setup_fixture(Mode::Healthy, true, 1, true).await
}

#[tokio::test]
async fn direct_time_and_light_questions_stay_local_and_do_not_arm_a_followup() -> Result {
    let (mut h, ha) = setup_queries().await?;
    let mut events = room_events(&mut h).await?;
    for (i, (primary, other, clock, score)) in [
        ("Nexa, decime la hora.", "Nexa decime la hora", true, 0.60),
        (
            "Nexa, ¿qué hora tenemos?",
            "Nexa que hora tenemos",
            true,
            0.60,
        ),
        ("Nexa, ¿qué hora tenés?", "nexa que hora tenes", true, 0.81),
        (
            "Nexa, ¿me podés decir qué hora es?",
            "Nexa me podes decir que hora es",
            true,
            0.82,
        ),
        ("Nexa, ¿qué horas son?", "Nexa que horas son", true, 0.83),
        (
            "Nexa, decime la hora, por favor.",
            "Nexa decime la hora por favor",
            true,
            0.83,
        ),
        (
            "Nexa, ¿cómo está la luz?",
            "Nexa como esta la luz",
            false,
            0.60,
        ),
        (
            "Nexa, ¿cómo están las luces?",
            "Nexa como estan las luces",
            false,
            0.82,
        ),
        (
            "Nexa, ¿qué brillo tiene la luz?",
            "Nexa que brillo tiene la luz",
            false,
            0.82,
        ),
        (
            "Nexa, decime cómo está la luz.",
            "Nexa decime como esta la luz",
            false,
            0.82,
        ),
        (
            "Nexa, ¿está prendida la luz del escritorio?",
            "nexa esta prendida la luz del escritorio",
            false,
            0.60,
        ),
        (
            "Nexa, ¿la luz del escritorio está apagada?",
            "Nexa, ¿la luz del escritorio está apagada?",
            false,
            0.91,
        ),
        // Preserve the two established readings at the old floor.
        ("Nexa, ¿qué hora es?", "Nexa que hora es", true, 0.55),
        (
            "Nexa, ¿cómo está la luz del escritorio?",
            "Nexa como esta la luz del escritorio",
            false,
            0.55,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("direct-{i}");
        let mut clip = multi_rate_clip(&h, &id, other);
        clip.wake_score = score;
        h.capture_clip(primary, clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{primary} {turn}");
        assert_eq!(
            turn["reason"], "verified_multi_rate_query",
            "{primary} {turn}"
        );
        assert_eq!(turn["multi_rate_gate"], "matched");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert!(turn["executed_entity"].is_null() && turn["executed_status"].is_null());
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        if clock {
            assert_eq!(turn["path"], "PATH_TYPE_FAST_TIME");
            assert!(
                reply.starts_with("Son las ") || reply.starts_with("Es la "),
                "{primary} {reply}"
            );
        } else {
            assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
            assert_eq!(reply, "La luz está apagada.", "{primary}");
        }
        if i == 6 {
            h.clock.advance(1);
            h.capture_clip(
                "Prendé la luz",
                v1::AudioUtterance {
                    utterance_id: "after-light-query".into(),
                    room_id: "escritorio".into(),
                    kind: Kind::FollowUp.into(),
                    capture_epoch: 7,
                    follow_up_of: id,
                    ..Default::default()
                },
            )
            .await?;
            wait_for_expired_followup(&mut h).await?;
        }
    }
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn current_weather_only_reads_the_configured_cache() -> Result {
    let (mut h, ha) = setup_queries().await?;
    let mut events = room_events(&mut h).await?;
    for (id, original, verifier) in [
        (
            "now",
            "Nexa, ¿qué temperatura hace?",
            "Nexa que temperatura hace",
        ),
        (
            "outside",
            "Nexa, ¿qué temperatura hace afuera?",
            "Nexa que temperatura hace afuera",
        ),
        (
            "degrees",
            "Nexa, ¿cuántos grados hace?",
            "Nexa cuantos grados hace",
        ),
    ] {
        let mut clip = multi_rate_clip(&h, id, verifier);
        clip.wake_score = 0.60;
        h.capture_clip(original, clip).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], true, "{id} {turn}");
        assert_eq!(turn["reason"], "verified_multi_rate_query");
        assert_eq!(turn["path"], "PATH_TYPE_FAST_WEATHER");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        assert!(turn["executed_entity"].is_null() && turn["executed_status"].is_null());
        let reply = receive(&mut h.spoken).await?;
        h.playback().await?;
        assert_eq!(reply, "Hay 21 grados, soleado, 55 por ciento de humedad.");
    }
    assert!(h.queries.try_recv().is_err());
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn neither_reader_can_turn_a_quote_or_an_indirect_request_into_a_query() -> Result {
    let (mut h, ha) = setup_queries().await?;
    let mut events = room_events(&mut h).await?;
    for (i, (primary, second)) in [
        ("Nexa, ¿qué hora es?", "Nexa, «qué hora es»"),
        (
            "Nexa, «cómo está la luz del escritorio»",
            "Nexa como esta la luz del escritorio",
        ),
        ("Nexa, ¿cómo está la luz?", "Nexa, “cómo está la luz”"),
        ("Nexa, 'decime la hora'", "Nexa decime la hora"),
        ("Nexa, decime la hora.", "Nexa, decime la fecha."),
        ("Nexa, ¿cómo está la luz?", "Nexa como estan las luces"),
        ("Nexa, ¿cómo está la luz?", "Nexa, apagá la luz"),
        ("Nexa, decime la hora.", "Decime la hora"),
        ("Nexa, ¿qué hora tenemos?", "Nesa, ¿qué hora tenemos?"),
        ("Nexa, ¿cómo está la luz?", ""),
        ("¿Cómo está la luz?", "Nexa cómo está la luz"),
        (
            "Nexa, ¿qué temperatura hace?",
            "Nexa, qué temperatura hace mañana",
        ),
        (
            "Nexa, ¿qué temperatura hace?",
            "Nexa, «qué temperatura hace»",
        ),
        (
            "Nexa, ¿está prendida la luz del escritorio?",
            "Nexa apaga la luz del escritorio",
        ),
        (
            "Nexa, está prendida la luz del escritorio.",
            "Nexa, ¿está prendida la luz del escritorio?",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("dispute-{i}");
        h.capture_clip(primary, multi_rate_clip(&h, &id, second))
            .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{primary} {second} {turn}");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    for (i, text) in [
        "Nexa, quería saber qué hora es.",
        "Nexa, ¿qué día tenemos?",
        "Nexa, decime la fecha.",
        "Nexa, decime la hora y apagá la luz.",
        "Nexa, no me digas la hora.",
        "Nexa, ¿cómo está la luz de la cocina?",
        "Nexa, ¿cómo está la luz del escritorio y la cocina?",
        "Nexa, ¿cómo está la luz? ¡Apagala!",
        "Nexa, ¿cómo está el aire?",
        "Nexa, la luz está encendida.",
        "Nexa, está prendida la luz del escritorio.",
        "Nexa, ¿está prendida la luz de la cocina?",
        "Nexa, ¿está apagado el aire del escritorio?",
        "Nexa, ¿qué temperatura hace mañana?",
        "Nexa, ¿qué temperatura hace en casa?",
        "Nexa, ¿qué temperatura hace en la cocina?",
        "Nexa, ¿qué temperatura hace? Apagá la luz.",
        "Nexa, poné la temperatura a 21 grados.",
        "Nexa, decime la hora, Alexa.",
        "Nexa, decime. La hora.",
        "Dijo Nexa, decime la hora.",
        "Alexa, decime la hora.",
        "Decime la hora.",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("not-direct-{i}");
        h.capture_clip(text, multi_rate_clip(&h, &id, text)).await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
        assert_eq!(turn["admitted"], false, "{text} {turn}");
    }
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn new_local_questions_require_an_uncontested_wake_at_the_higher_floor() -> Result {
    let (mut h, ha) = setup_queries().await?;
    let mut events = room_events(&mut h).await?;
    for (i, text) in [
        "Nexa, decime la hora",
        "Nexa, ¿qué hora tenemos?",
        "Nexa, ¿cómo está la luz?",
        "Nexa, ¿está prendida la luz del escritorio?",
        "Nexa, ¿qué temperatura hace?",
    ]
    .into_iter()
    .enumerate()
    {
        for j in 0..7 {
            let id = format!("blocked-{i}-{j}");
            let mut clip = multi_rate_clip(&h, &id, text);
            clip.wake_score = 0.98;
            match j {
                0 => clip.wake_score = 0.5999,
                1 => clip.uncontested_wake = false,
                2 => clip.ambiguous_source = true,
                3 => clip.leading_speech_cut = true,
                4 => clip.audio_start_bound_unix_ms = 0,
                5 => clip.continues_segment = true,
                _ => clip.follow_up_of = "previous".into(),
            }
            h.capture_clip(text, clip).await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert_eq!(turn["admitted"], false, "{text} {j} {turn}");
        }
    }
    assert!(h.queries.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    h.stop().await?;
    assert!(sent(&ha).await.is_empty());
    Ok(())
}

#[tokio::test]
async fn agreement_does_not_override_the_confidence_or_age_limits() -> Result {
    // The fixture's clock is fixed. Model the instant of the wake at 2 s
    // into the clip, so 12 s of samples puts it exactly 10 s in the past.
    for (id, text, silence, logprob, age_ms, expected) in [
        ("edge", "Nexa, decime la hora.", 0.03, -0.50, 9_999, true),
        ("old", "Nexa, decime la hora.", 0.03, -0.50, 10_000, false),
        ("quiet", "Nexa, ¿cómo está la luz?", 0.031, -0.10, 0, false),
        ("weak", "Nexa, ¿qué hora tenemos?", 0.01, -0.501, 0, false),
    ] {
        let (mut h, ha) = setup_queries().await?;
        let mut events = room_events(&mut h).await?;
        let mut clip = multi_rate_clip(&h, id, text);
        clip.rms = 0.08;
        h.capture_scripted(
            clip,
            (2_000 + age_ms) * 16,
            vec![v1::TranscribeResponse {
                text: text.into(),
                avg_logprob: logprob,
                no_speech_prob: silence,
                compression_ratio: 1.2,
                ..Default::default()
            }],
        )
        .await?;
        let turn: Value =
            serde_json::from_str(&event(&mut events, Event::Turn, id).await?.payload_json)?;
        assert_eq!(turn["admitted"], expected, "{id} {turn}");
        if expected {
            assert_eq!(turn["reason"], "verified_multi_rate_query");
            assert_eq!(turn["path"], "PATH_TYPE_FAST_TIME");
            receive(&mut h.spoken).await?;
            h.playback().await?;
        } else {
            assert_eq!(turn["reason"], "unverified_multi_rate_wake");
        }
        assert!(h.queries.try_recv().is_err());
        assert!(h.spoken.try_recv().is_err());
        h.stop().await?;
        assert!(sent(&ha).await.is_empty());
    }
    Ok(())
}
