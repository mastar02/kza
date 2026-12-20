//! VF152: preserve the direct local read across a vocative pause.
//! The two STT strings are synthetic. Never use one to complete the other.
use super::*;

type Turns = tonic::Streaming<v1::LiveRuntimeEvent>;
const TIME: &str = "PATH_TYPE_FAST_TIME";
const WEATHER: &str = "PATH_TYPE_FAST_WEATHER";

async fn turn(events: &mut Turns, id: &str) -> Result<Value> {
    let row: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(row["kind"], Kind::MultiRateWake.as_str_name(), "{id}");
    assert!(row["transcript"].is_null() && row["normalized"].is_null());
    assert!(row["executed_entity"].is_null() && row["executed_status"].is_null());
    Ok(row)
}

async fn answered(h: &mut Harness, row: &Value, path: &str) -> Result<bool> {
    if row["admitted"] == false {
        assert_eq!(row["reason"], "unverified_multi_rate_wake");
        assert_eq!(row["multi_rate_gate"], "outside_pattern");
        return Ok(false);
    }
    assert_eq!(row["admitted"], true);
    assert_eq!(row["reason"], "verified_multi_rate_query");
    assert_eq!(row["multi_rate_gate"], "matched");
    assert_eq!(row["path"], path);
    let reply = match path {
        TIME => "Son las 5:00.",
        WEATHER => "Hay 21 grados, soleado, 55 por ciento de humedad.",
        _ => return Err("unexpected local route".into()),
    };
    assert_eq!(receive(&mut h.spoken).await?, reply);
    h.playback().await?;
    Ok(true)
}

async fn finish(mut h: Harness, ha: MockServer) -> Result {
    assert!(h.tail.requests.lock().await.is_empty());
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    assert!(h.queries.try_recv().is_err());
    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner();
    assert!(history.receipts.is_empty());
    h.stop().await?;
    // The fixture intercepts home, forecast and both model endpoints.
    let requests = ha.received_requests().await.ok_or("trace")?;
    assert!(!requests.is_empty() && requests.iter().all(|r| r.method.as_str() == "GET"));
    Ok(())
}

#[tokio::test]
async fn vf152_a_pause_in_either_reading_keeps_the_direct_local_answer() -> Result {
    let mut missed = Vec::new();
    for (i, (path, first, second)) in [
        (TIME, "Decime la hora.", "decime la hora"),
        (TIME, "¿Qué hora tenemos?", "que hora tenemos"),
        (TIME, "¿Qué hora tenés?", "que hora tenes"),
        (
            TIME,
            "¿Me podés decir qué hora es?",
            "me podes decir que hora es",
        ),
        (TIME, "¿Qué horas son?", "que horas son"),
        (
            TIME,
            "Decime la hora, por favor.",
            "decime la hora por favor",
        ),
        (TIME, "¿Qué hora es ahora?", "que hora es ahora"),
        (
            WEATHER,
            "¿Qué temperatura hace afuera?",
            "que temperatura hace afuera",
        ),
        (WEATHER, "¿Cuántos grados hace?", "cuantos grados hace"),
        (
            WEATHER,
            "¿Cuántos grados hace afuera?",
            "cuantos grados hace afuera",
        ),
        (
            WEATHER,
            "¿Qué temperatura hace, por favor?",
            "que temperatura hace por favor",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let (mut h, ha) = setup_queries().await?;
        let mut events = room_events(&mut h).await?;
        let pause = ["Nexa…", "Nexa...", "Nexa?", "¿Nexa?"][i % 4];
        for (side, a, b) in [
            ("plain", "Nexa,", "Nexa,"),
            ("primary", pause, "Nexa,"),
            ("shadow", "Nexa,", pause),
            ("both", pause, pause),
        ] {
            let id = format!("query-{i}-{side}");
            let mut clip = multi_rate_clip(&h, &id, &format!("{b} {second}"));
            clip.wake_score = 0.60;
            h.capture_clip(&format!("{a} {first}"), clip).await?;
            let row = turn(&mut events, &id).await?;
            if !answered(&mut h, &row, path).await? {
                assert_ne!(side, "plain", "{id}");
                missed.push(id);
            }
        }
        finish(h, ha).await?;
    }
    assert!(missed.is_empty(), "{} denied: {missed:?}", missed.len());
    Ok(())
}

#[tokio::test]
async fn vf152_a_pause_does_not_erase_quotes_conflicts_or_a_second_intent() -> Result {
    let (mut h, ha) = setup_queries().await?;
    let mut events = room_events(&mut h).await?;
    let clock = "Nexa… decime la hora.";
    let outside = "Nexa… ¿Cuántos grados hace afuera?";
    let crossed = [
        (clock, "Nexa, «decime la hora»"),
        (clock, "Nexa… decime, la hora."),
        (clock, "Nexa… decime la hora, por favor."),
        (clock, "Nexa… decime la fecha."),
        (clock, "Nexa… apagá la luz."),
        (clock, outside),
        (outside, "Nexa, ¿cuántos grados hace?"),
        (outside, "Nexa… ¿cuántos grados hace afuera mañana?"),
        (outside, "Nexa… “¿Cuántos grados hace afuera?”"),
        (outside, "Nexa… ¿Cuántos grados hace afuera."),
        (
            "Nexa… decime la hora, por favor.",
            "Nexa, decime la hora. Por favor.",
        ),
    ];
    let blocked = [
        "Nexa… no me digas la hora.",
        "Nexa… quería saber qué hora tenemos.",
        "Nexa? ¿Qué día tenemos?",
        "Nexa… decime la hora y apagá la luz.",
        "Nexa… decime la hora, por favor, por favor.",
        "Nexa… decime la hora. Por favor.",
        "Nexa... ¿Cuántos grados hace mañana?",
        "Nexa… ¿Qué temperatura hace en casa?",
        "Nexa… ¿Cuántos grados hace en el escritorio?",
        "Nexa… ¿Qué temperatura tiene el aire?",
        "Nexa… poné el aire a veintiún grados.",
        "Nexa… ¿Cuántos grados hace afuera? Prendé la luz.",
        "Nexa… dijo que preguntes cuántos grados hace afuera.",
        "Nexa… «cuántos grados hace afuera».",
        "Nexa… ¿Qué temperatura, hace afuera?",
    ];
    let cases = crossed
        .into_iter()
        .flat_map(|(a, b)| [(a, b), (b, a)])
        .chain(blocked.map(|s| (s, s)));
    for (i, (a, b)) in cases.enumerate() {
        let id = format!("veto-{i}");
        h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
        assert_eq!(turn(&mut events, &id).await?["admitted"], false, "{id}");
    }
    finish(h, ha).await
}

#[tokio::test]
async fn vf152_agreement_after_a_pause_does_not_lower_the_acoustic_or_time_limits() -> Result {
    use nexa_household::Clock;
    let mut missed = Vec::new();
    for (path, text) in [
        (TIME, "Nexa… ¿Qué hora tenés?"),
        (WEATHER, "Nexa… ¿Cuántos grados hace?"),
    ] {
        for guard in [
            "edge",
            "wake",
            "silence",
            "logprob",
            "bound",
            "expired",
            "cut",
            "shared",
            "ambiguous",
            "continuation",
            "parent",
        ] {
            let (mut h, ha) = setup_queries().await?;
            let mut events = room_events(&mut h).await?;
            let mut clip = multi_rate_clip(&h, guard, text);
            clip.wake_score = 0.60;
            clip.rms = 0.08;
            clip.captured_at_unix_ms = u64::try_from(h.clock.now())? - 9_999;
            clip.audio_start_bound_unix_ms = clip.captured_at_unix_ms - 4_000;
            let mut read = v1::TranscribeResponse {
                text: text.into(),
                avg_logprob: -0.50,
                no_speech_prob: 0.03,
                compression_ratio: 1.2,
                ..Default::default()
            };
            match guard {
                "edge" => {}
                "wake" => clip.wake_score = 0.60_f32.next_down(),
                "silence" => read.no_speech_prob = 0.03_f32.next_up(),
                "logprob" => read.avg_logprob = (-0.50_f32).next_down(),
                "bound" => clip.audio_start_bound_unix_ms -= 1,
                "expired" => {
                    clip.captured_at_unix_ms -= 1;
                    clip.audio_start_bound_unix_ms -= 1;
                }
                "cut" => clip.leading_speech_cut = true,
                "shared" => clip.uncontested_wake = false,
                "ambiguous" => clip.ambiguous_source = true,
                "continuation" => clip.continues_segment = true,
                "parent" => clip.follow_up_of = "prior".into(),
                _ => unreachable!(),
            }
            h.capture_scripted_at(clip, 5_120 * 16, vec![read]).await?;
            let row = turn(&mut events, guard).await?;
            if guard == "edge" {
                if !answered(&mut h, &row, path).await? {
                    missed.push(path);
                }
            } else {
                assert_eq!(row["admitted"], false, "{path} {guard}");
            }
            finish(h, ha).await?;
        }
    }
    assert!(missed.is_empty(), "inclusive limits lost: {missed:?}");
    Ok(())
}
