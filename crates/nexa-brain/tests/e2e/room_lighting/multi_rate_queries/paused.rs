//! VF152: preserve the direct local read across a vocative pause.
//! The two STT strings are synthetic. Never use one to complete the other.
use super::*;

type Turns = tonic::Streaming<v1::LiveRuntimeEvent>;
const TIME: &str = "PATH_TYPE_FAST_TIME";
const WEATHER: &str = "PATH_TYPE_FAST_WEATHER";
const UNVERIFIED: &str = "unverified_multi_rate_wake";
const OUTSIDE: &str = "outside_pattern";
const INSUFFICIENT: &str = "insufficient_evidence";

async fn turn(events: &mut Turns, id: &str) -> Result<Value> {
    let row: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(row["kind"], Kind::MultiRateWake.as_str_name(), "{id}");
    assert!(row["transcript"].is_null() && row["normalized"].is_null());
    assert!(row["executed_entity"].is_null() && row["executed_status"].is_null());
    Ok(row)
}

async fn paired(h: &Harness, events: &mut Turns, id: &str, a: &str, b: &str) -> Result<Value> {
    let mut clip = multi_rate_clip(h, id, b);
    clip.wake_score = 0.60;
    h.capture_clip(a, clip).await?;
    turn(events, id).await
}

fn denied(row: &Value, id: &str, reason: &str, gate: &str) {
    assert_eq!(row["admitted"], false, "{id}");
    assert_eq!(row["reason"], reason, "{id}");
    assert_eq!(row["multi_rate_gate"], gate, "{id}");
}

async fn answered(h: &mut Harness, row: &Value, path: &str) -> Result<bool> {
    if row["admitted"] == false {
        assert_eq!(row["reason"], UNVERIFIED);
        assert_eq!(row["multi_rate_gate"], OUTSIDE);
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

// Cache refreshes run on their own clock. The fixture mounts no WebSocket
// endpoint, so GET /api/websocket can only attempt the handshake. This
// checks HTTP requests and cannot inspect frames on an upgraded connection.
fn cache_transport(r: &wiremock::Request) -> bool {
    r.method.as_str() == "GET"
        && r.url.query().is_none()
        && r.body.is_empty()
        && match r.url.path() {
            "/api/states" => true,
            "/api/websocket" => r.headers.get("upgrade").is_some_and(|v| v == "websocket"),
            _ => false,
        }
}

#[tokio::test]
async fn vf153_an_unexpected_get_is_not_a_cache_refresh() -> Result {
    let (h, ha) = setup_queries().await?;
    h.stop().await?;
    let mut refresh = ha
        .received_requests()
        .await
        .ok_or("trace")?
        .into_iter()
        .find(|r| r.url.path() == "/api/states")
        .ok_or("missing snapshot")?;
    // Mutate a copy of the captured request. Do not send it.
    assert!(cache_transport(&refresh));
    refresh.url.set_query(Some("forecast=1"));
    assert!(!cache_transport(&refresh));
    refresh.url.set_query(None);
    refresh.url.set_path("/api/services/weather/get_forecasts");
    assert!(!cache_transport(&refresh));
    refresh.url.set_path("/api/websocket");
    assert!(!cache_transport(&refresh));
    refresh.headers.insert("upgrade", "websocket".parse()?);
    assert!(cache_transport(&refresh));
    refresh.body.push(1);
    assert!(!cache_transport(&refresh));
    Ok(())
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
    // The fixture points HA and both model clients at this HTTP server.
    let requests = ha.received_requests().await.ok_or("trace")?;
    assert!(requests.iter().any(|r| r.url.path() == "/api/states"));
    assert!(requests.iter().all(cache_transport));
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
            let row = paired(
                &h,
                &mut events,
                &id,
                &format!("{a} {first}"),
                &format!("{b} {second}"),
            )
            .await?;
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
async fn vf157_balanced_vocatives_and_terminal_courtesies_keep_the_answer_in_either_order() -> Result
{
    let (mut h, ha) = setup_queries().await?;
    let mut events = room_events(&mut h).await?;
    // A standalone question mark after the name and the following question
    // can each be paired. A direct clock reading also accepts a final ? alone.
    for (i, (path, a, b)) in [
        (
            TIME,
            "¿Nexa? Decime la hora, por favor.",
            "Nexa, decime la hora por favor",
        ),
        (
            WEATHER,
            "¿Nexa? ¿Qué temperatura hace, por favor?",
            "Nexa, que temperatura hace por favor",
        ),
        (TIME, "¿Nexa, qué hora es?", "Nexa, que hora es"),
        (
            WEATHER,
            "¿Nexa, qué temperatura hace?",
            "Nexa, que temperatura hace",
        ),
        (TIME, "Nexa… Qué hora tenés?", "Nexa, ¿Qué hora tenés?"),
    ]
    .into_iter()
    .flat_map(|(path, marked, plain)| {
        [
            (path, marked, plain),
            (path, plain, marked),
            (path, marked, marked),
        ]
    })
    .enumerate()
    {
        let id = format!("surface-{i}");
        let row = paired(&h, &mut events, &id, a, b).await?;
        assert!(answered(&mut h, &row, path).await?, "{id}");
    }
    finish(h, ha).await
}

#[tokio::test]
async fn vf152_a_pause_does_not_erase_quotes_conflicts_or_a_second_intent() -> Result {
    let (mut h, ha) = setup_queries().await?;
    let mut events = room_events(&mut h).await?;
    let clock = "Nexa… decime la hora.";
    let outside = "Nexa… ¿Cuántos grados hace afuera?";
    let polite_time = "Nexa… ¿Qué hora tenés, por favor?";
    let polite_weather = "Nexa… ¿Cuántos grados hace afuera, por favor?";
    let row = paired(&h, &mut events, "time-control", polite_time, polite_time).await?;
    assert!(answered(&mut h, &row, TIME).await?);

    let different_words = [
        (clock, "Nexa… decime la hora, por favor."),
        (clock, "Nexa… decime la fecha."),
        (clock, "Nexa… apagá la luz."),
        (clock, outside),
        (outside, "Nexa, ¿cuántos grados hace?"),
        (outside, "Nexa… ¿cuántos grados hace afuera mañana?"),
    ];
    let broken_surface = [
        (clock, "Nexa… decime, la hora."),
        (outside, "Nexa… “¿Cuántos grados hace afuera?”"),
        (outside, "Nexa… ¿Cuántos grados hace afuera."),
        (
            "Nexa… decime la hora, por favor.",
            "Nexa, decime la hora. Por favor.",
        ),
        (polite_time, "Nexa… ¿Qué hora, tenés, por favor?"),
        (
            polite_weather,
            "Nexa… ¿Cuántos grados, hace afuera, por favor?",
        ),
    ];
    // Identical words isolate punctuation in either reader and in agreement.
    let damaged = [
        (outside, "Nexa… ¿Cuántos grados hace afuera!"),
        (outside, "Nexa… ¿Cuántos grados hace afuera"),
        ("Nexa… ¿Qué hora es?", "¿Nexa, ¿qué hora es?"),
        (
            "Nexa… ¿Qué temperatura hace?",
            "¿Nexa, qué temperatura hace!",
        ),
    ];
    let blocked = [
        "Nexa… por favor, decime la hora.",
        "Nexa… decime, por favor, la hora.",
        "Nexa… por favor, ¿qué temperatura hace?",
        "Nexa… ¿Qué, por favor, temperatura hace?",
        "Nexa… no me digas la hora.",
        "Nexa… quería saber qué hora tenemos.",
        "Nexa? ¿Qué día tenemos?",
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
        "Nexa… ¿Qué temperatura hace afuera, Alexa?",
        "Nexa… ¿Cuántos grados hace en el living?",
    ];
    // A primary quoted request fails before the paired surface check.
    // A quote in the verifier alone reaches that check with matching words.
    let quotes = [
        "Nexa, «decime la hora»",
        "Nexa… \"decime la hora\".",
        "Nexa… 'decime la hora'.",
    ];
    let compound = "Nexa… decime la hora y apagá la luz.";
    let cases = different_words
        .map(|(a, b)| (a, b, "tokens_disagree"))
        .into_iter()
        .chain(broken_surface.map(|(a, b)| (a, b, OUTSIDE)))
        .flat_map(|(a, b, gate)| [(a, b, gate), (b, a, gate)])
        .chain(
            damaged
                .into_iter()
                .flat_map(|(a, b)| [(a, b, OUTSIDE), (b, a, OUTSIDE), (b, b, OUTSIDE)]),
        )
        .chain(blocked.map(|s| (s, s, OUTSIDE)))
        .chain(quotes.into_iter().flat_map(|q| {
            [
                (clock, q, OUTSIDE),
                (q, clock, INSUFFICIENT),
                (q, q, INSUFFICIENT),
            ]
        }))
        .chain([(compound, compound, INSUFFICIENT)]);
    for (i, (a, b, gate)) in cases.enumerate() {
        let id = format!("veto-{i}");
        let row = paired(&h, &mut events, &id, a, b).await?;
        denied(&row, &id, UNVERIFIED, gate);
    }
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    let row = paired(
        &h,
        &mut events,
        "weather-control",
        polite_weather,
        polite_weather,
    )
    .await?;
    assert!(answered(&mut h, &row, WEATHER).await?);
    finish(h, ha).await
}

#[tokio::test]
async fn vf152_agreement_after_a_pause_does_not_lower_the_acoustic_or_time_limits() -> Result {
    use nexa_household::Clock;
    let mut missed = Vec::new();
    for (path, text) in [
        // The lower wake floor for a direct "qué hora es" must not transfer here.
        (TIME, "Nexa… ¿Qué hora es?"),
        (TIME, "Nexa… ¿Qué hora tenés?"),
        (WEATHER, "Nexa… ¿Cuántos grados hace?"),
    ] {
        for guard in [
            "edge",
            "compression-min",
            "upper",
            "compression-low",
            "compression-high",
            "zero-rms",
            "high-rms",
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
                "compression-min" => read.compression_ratio = 0.1,
                "upper" => {
                    read.compression_ratio = 2.0;
                    clip.rms = 1.0;
                }
                "compression-low" => read.compression_ratio = 0.1_f32.next_down(),
                "compression-high" => read.compression_ratio = 2.0_f32.next_up(),
                "zero-rms" => clip.rms = 0.0,
                "high-rms" => clip.rms = 1.0_f32.next_up(),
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
            if matches!(guard, "edge" | "compression-min" | "upper") {
                if !answered(&mut h, &row, path).await? {
                    missed.push(path);
                }
            } else {
                let (reason, gate) = match guard {
                    "cut" => ("preceding_speech_cut", OUTSIDE),
                    "expired" | "zero-rms" | "high-rms" | "compression-low"
                    | "compression-high" => (UNVERIFIED, INSUFFICIENT),
                    _ => (UNVERIFIED, OUTSIDE),
                };
                denied(&row, &format!("{path} {guard}"), reason, gate);
            }
            finish(h, ha).await?;
        }
    }
    assert!(missed.is_empty(), "inclusive limits lost: {missed:?}");
    Ok(())
}
