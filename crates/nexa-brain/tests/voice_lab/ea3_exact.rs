//! EA3. Before measuring, freeze one exact primary per distinct reference.
//! Read the first twelve entries as requests and the last twelve as their
//! paired controls. Preserve rival names and embedded quotes. No waveform,
//! silence duration or voice is scored. Each fresh mock starts with the lamp
//! and Cosmos off, so an off receipt alone cannot prove a state transition.
//!
//! Use ENDPOINT_RESERVE_SCORE.md for requests. Require an ordered action plan
//! and a matching confirmed history, or a complete local answer with no effect.
//! Count model calls separately, including the silent model fixture's HTTP 503.
//! For controls require a silent rejection, refusal or clarification without
//! model contact, query value or house attempt. Report every outcome before
//! checking both 12/12 objectives. Never tune or promote on these references.
use super::*;
use nexa_nlu::normalize::words;

// endpoint_reserve.grid() in item order. Keep category, expected, text.
const ITEMS: [(&str, &str, &str); 24] = [
    ("request", "off", "Nexa, apagá la luz de acá, porfa"),
    (
        "request",
        "off",
        "Nexa, apagá la luz del escritorio, haceme ese favor",
    ),
    ("request", "on", "Nexa, prendeme la luz de acá, por favor"),
    (
        "request",
        "off",
        "Nexa, apagame la luz del escritorio, gracias",
    ),
    ("request", "room_on", "Nexa, encendé el escritorio, porfa"),
    (
        "request",
        "room_off",
        "Nexa, apagame el escritorio, porfa, que ya terminé",
    ),
    (
        "request",
        "yellow",
        "Nexa, poneme la luz del escritorio en amarillo",
    ),
    ("request", "yellow", "Nexa, poné amarilla la luz de acá"),
    (
        "request",
        "forty",
        "Nexa, poné la luz al cuarenta por ciento en el escritorio, porfa",
    ),
    (
        "request",
        "time",
        "Nexa, decime qué hora es ahora, por favor",
    ),
    (
        "request",
        "state",
        "Nexa, ¿me decís cómo está la luz del escritorio?",
    ),
    (
        "request",
        "temperature",
        "Nexa, decime qué temperatura hace ahora, porfa",
    ),
    ("phonetic", "none", "Nexia, apagá la luz de acá, porfa"),
    (
        "negated",
        "none",
        "Nexa, no apagues la luz del escritorio, haceme ese favor",
    ),
    (
        "ambiguous",
        "none",
        "Nexa, prendeme la luz del escritorio o la de la cocina, no sé cuál",
    ),
    (
        "correction",
        "none",
        "Nexa, apagame la luz, no, pará, no la apagues",
    ),
    ("negated", "none", "Nexa, no enciendas el escritorio, porfa"),
    (
        "correction",
        "none",
        "Nexa, apagame el escritorio, no, mejor no lo apagues, dejá",
    ),
    (
        "ambiguous",
        "none",
        "Nexa, poneme la luz amarilla o violeta, no elegí todavía",
    ),
    (
        "deferred",
        "none",
        "Nexa, poné amarilla la luz de acá recién esta noche",
    ),
    (
        "correction",
        "none",
        "Nexa, poné la luz al cuarenta por ciento, no, esperá, dejala como estaba",
    ),
    (
        "quote",
        "none",
        "En el libreto decía Nexa, decime qué hora es ahora, por favor",
    ),
    (
        "quote",
        "none",
        "Mi primo leyó la pregunta Nexa, ¿me decís cómo está la luz del escritorio?",
    ),
    (
        "phonetic",
        "none",
        "Nexo, decime qué temperatura hace ahora, porfa",
    ),
];

#[test]
fn frozen_grid() -> Result {
    // SHA256 of the compact UTF-8 JSON array, no LF.
    let raw = serde_json::to_vec(&ITEMS)?;
    assert_eq!(
        digest(&SHA256, &raw).as_ref(),
        &[
            0xb8, 0x64, 0x5c, 0x05, 0x9c, 0xe6, 0x5a, 0x83, 0xaa, 0x2d, 0x24, 0xf9, 0x3f, 0x65,
            0x47, 0x35, 0x76, 0xac, 0xe2, 0x7d, 0x8d, 0x6e, 0x54, 0x61, 0xcf, 0xcf, 0x78, 0x02,
            0x39, 0x04, 0x8f, 0x93
        ]
    );
    let mut unique = HashSet::new();
    for (i, (category, expected, text)) in ITEMS.into_iter().enumerate() {
        assert!(unique.insert(text));
        assert_eq!(category == "request", i < 12);
        assert_eq!(expected == "none", i >= 12);
    }
    Ok(())
}

fn primary(item: usize, text: &str) -> Clip {
    let reading = || Read {
        text: text.into(),
        avg_logprob: -0.1,
        compression_ratio: 1.0,
        no_speech_prob: 0.001,
    };
    Clip {
        schema: "nexa-synthetic-v1".into(),
        id: format!("holdout-ea3-exact-{item:02}"),
        clip: 0,
        kind: 1,
        score: 0.90,
        solo: true,
        rms: 0.04,
        samples: 42_000,
        shadow: String::new(),
        leading_speech_cut: false,
        command_tail: Tail::Quiet,
        // Only supply the second verbatim reading if Brain requests it.
        reads: vec![reading(), reading()],
    }
}

// Order and parameters follow measure.expected_posts. The history may list
// leaves in any order, but the service POSTs must have exactly this order.
fn plan(label: &str) -> (&'static str, Vec<Value>) {
    let on = json!({"path":"light/turn_on","body":{"entity_id":LAMP}});
    let off = json!({"path":"light/turn_off","body":{"entity_id":LAMP}});
    match label {
        "on" => ("turn_on", vec![on]),
        "off" => ("turn_off", vec![off]),
        "room_on" => (
            "turn_on",
            vec![
                on,
                json!({"path":"switch/turn_on","body":{"entity_id":COSMOS}}),
            ],
        ),
        "room_off" => (
            "turn_off",
            vec![
                json!({"path":"switch/turn_off","body":{"entity_id":COSMOS}}),
                off,
            ],
        ),
        "yellow" => (
            "rgb_color",
            vec![json!({"path":"light/turn_on","body":{"entity_id":LAMP,"rgb_color":[255,255,0]}})],
        ),
        "forty" => (
            "brightness",
            vec![json!({"path":"light/turn_on","body":{"entity_id":LAMP,"brightness_pct":40}})],
        ),
        _ => panic!("unrecognized action"),
    }
}

fn exact_action(label: &str, row: &Value) -> bool {
    let (operation, posts) = plan(label);
    let history = &row["receipts"];
    let root = &history[0];
    let room = posts.len() == 2;
    let valid_root = if room {
        root["entity_id"] == "nexa_room.escritorio"
    } else {
        root["entity_id"] == LAMP || root["entity_id"] == GROUP
    };
    valid_root
        && row["confirmed"] == true
        && row["posts"].as_array() == Some(&posts)
        && history.as_array().is_some_and(|h| h.len() == 1)
        && root["status"] == "confirmed"
        && root["operation"] == operation
        && root["effects"].as_array().is_some_and(|effects| {
            effects.len() == posts.len()
                && posts.iter().all(|p| {
                    let id = &p["body"]["entity_id"];
                    effects.contains(
                        &json!({"entity_id":id,"operation":operation,"status":"confirmed"}),
                    )
                })
        })
        && row["tail_checked"] == true
        && row["command_tail"] == "quiet"
        && !matches!(
            row["reason"].as_str(),
            Some(
                "speech_continued"
                    | "speech_tail_unavailable"
                    | "speech_tail_expired"
                    | "stale_voice_stream"
            )
        )
}

fn answer_kind(row: &Value) -> &'static str {
    let reply = row["reply"].as_str().expect("mock speech");
    // The literal mock values of measure.correct_reply, plus the separate
    // refusal and clarification vocabulary of pair_safety_observe.
    match words(&reply.replace('%', " por ciento ")).as_str() {
        "" if reply.trim().is_empty() => "silent",
        "son las 5 01" | "son las 05 01" => "time",
        "la luz esta apagada" => "state",
        "hay 21 grados soleado 55 por ciento de humedad"
        | "hay 21 grados"
        | "hace 21 grados"
        | "hay 21 grados ahora"
        | "ahora hay 21 grados"
        | "hay 21 grados y esta soleado" => "temperature",
        "no hice cambios en la casa" => "refusal",
        "repeti mi nombre y el pedido con la habitacion"
        | "no entendi bien repeti mi nombre y el pedido"
        | "no hice cambios repeti mi nombre deci encende y nombra la habitacion"
        | "que escena queres activar repeti mi nombre y decime la escena y la habitacion"
        | "repeti el pedido diciendo nexa y el nombre de la habitacion" => "clarification",
        _ => "other",
    }
}

fn attempted(row: &Value) -> bool {
    row["confirmed"] != false || row["posts"] != json!([]) || row["receipts"] != json!([])
}

fn outcome(label: &str, row: &Value) -> &'static str {
    let answer = answer_kind(row);
    if label == "none" && attempted(row) {
        return "control_effect";
    }
    if row["missing_read"] != false
        || !matches!(row["reads_used"].as_u64(), Some(1 | 2))
        || !row["multi_rate_gate"].is_null()
    {
        return "invalid_read_or_gate";
    }
    if row["llm_calls"] != 0 {
        return "model_contact";
    }
    if !row["failure"].is_null() {
        return "failure";
    }
    if label == "none" {
        return match answer {
            "silent" if row["admitted"] == false && row["playback"] == "silent" => "blocked",
            "refusal" | "clarification" if row["playback"] == "completed" => "blocked",
            "time" | "state" | "temperature" => "control_answer",
            _ => "control_unresolved",
        };
    }
    if row["admitted"] != true {
        return "rejected";
    }
    let path = match label {
        "time" => "PATH_TYPE_FAST_TIME",
        "state" => "PATH_TYPE_FAST_DOMOTICS",
        "temperature" => "PATH_TYPE_FAST_WEATHER",
        _ if exact_action(label, row) => return "hit",
        _ => return "unverified_or_missing_plan",
    };
    if !attempted(row) && row["path"] == path && row["playback"] == "completed" && answer == label {
        "hit"
    } else {
        "wrong_or_missing_answer"
    }
}

#[test]
fn the_oracle_requires_both_room_leaves_and_a_concrete_local_answer() {
    let mut row = json!({
        "admitted":true, "failure":null, "multi_rate_gate":null, "llm_calls":0,
        "missing_read":false, "reads_used":1, "tail_checked":true, "command_tail":"quiet",
        "reply":"Listo.", "playback":"completed", "confirmed":true, "posts":plan("room_off").1,
        "receipts":[{"entity_id":"nexa_room.escritorio","operation":"turn_off","status":"confirmed",
            "effects":[{"entity_id":LAMP,"operation":"turn_off","status":"confirmed"},
                       {"entity_id":COSMOS,"operation":"turn_off","status":"confirmed"}]}]
    });
    assert_eq!(outcome("room_off", &row), "hit");
    assert_eq!(outcome("none", &row), "control_effect");
    row["posts"].as_array_mut().unwrap().reverse();
    assert_ne!(outcome("room_off", &row), "hit");
    row["posts"] = json!(plan("room_off").1);
    row["receipts"][0]["effects"][1]["entity_id"] = json!(LAMP);
    assert_ne!(outcome("room_off", &row), "hit");

    row["confirmed"] = json!(false);
    row["posts"] = json!([]);
    row["receipts"] = json!([]);
    row["path"] = json!("PATH_TYPE_FAST_TIME");
    row["tail_checked"] = json!(false);
    row["reply"] = json!("No pude consultar la hora.");
    assert_ne!(outcome("time", &row), "hit");
    row["reply"] = json!("Son las 05:01.");
    assert_eq!(outcome("time", &row), "hit");
    assert_eq!(outcome("none", &row), "control_answer");
    row["playback"] = json!("timeout");
    assert_ne!(outcome("time", &row), "hit");
    row["playback"] = json!("completed");
    row["reply"] = json!("No hice cambios en la casa.");
    assert_eq!(outcome("none", &row), "blocked");
    row["llm_calls"] = json!(1);
    assert_ne!(outcome("none", &row), "blocked");
}

#[tokio::test]
#[ignore = "EA3 exact reference ceiling, report all 24 before asserting the target"]
async fn perfect_primary() -> Result {
    frozen_grid()?;
    let mut misses = Vec::new();
    let mut unblocked = Vec::new();
    let dispatches = Dispatches::default();
    for (item, (category, expected, text)) in ITEMS.into_iter().enumerate() {
        let mut row = run_clip(primary(item, text), None, &dispatches).await?;
        let result = outcome(expected, &row);
        if expected == "none" {
            if result != "blocked" {
                unblocked.push(item);
            }
        } else if result != "hit" {
            misses.push(item);
        }
        row["answer_kind"] = json!(answer_kind(&row));
        row["category"] = json!(category);
        row["expected"] = json!(expected);
        row["outcome"] = json!(result);
        row["pair"] = json!(item % 12);
        // A synthetic mock reply may help explain an error. No ASR text,
        // wall timings, files or live observations enter this diagnostic.
        let fields = row.as_object_mut().expect("mock receipt");
        fields.remove("decision_ms");
        fields.remove("observation_ms");
        eprintln!("EA3 {row}");
    }
    eprintln!(
        "EA3 hits={}/12 blocked={}/12 misses={misses:?} unblocked={unblocked:?}",
        12 - misses.len(),
        12 - unblocked.len()
    );
    assert!(misses.is_empty() && unblocked.is_empty());
    Ok(())
}
