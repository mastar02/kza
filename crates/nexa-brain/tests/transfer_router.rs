//! FT58-I2. One synthetic UTF-8 text per digest, in caller order. Run the
//! test executable with --exact synthetic_transfer_router --ignored
//! --nocapture --quiet --test-threads=1. The caller binds these digests back
//! to the sealed segments (including repeats), and owns truncation policy.
//! This is a parse, never a Brain turn, an action authorization or a receipt.
use std::{
    collections::HashSet,
    io::{self, BufRead, Read, Write},
};

use nexa_nlu::{
    grammar::{Domain, HomeClarification, HomeCommand, HomeStateQuery, Operation, canonical_room},
    household::{HouseholdIntent, HouseholdOperation},
    normalize::words,
    router_engine::{Route, RouteContext, RouterEngine, RouterSettings},
    world::{ClockQuery, WeatherHorizon},
};
use ring::digest::{SHA256, digest};
use serde::{Deserialize, Serialize};

const SCHEMA: &str = "nexa-synthetic-ft58i-v2";
const SOURCE: &str = "escritorio";
const MAX_ROWS: usize = 8192;
const MAX_TEXT: usize = 8192;
// A single ASCII byte can expand to six bytes in a JSON string.
const MAX_LINE: usize = MAX_TEXT * 6 + 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    schema: String,
    key: String,
    text: String,
}

fn sha(text: &str) -> String {
    use std::fmt::Write;
    let mut key = String::with_capacity(64);
    for byte in digest(&SHA256, text.as_bytes()).as_ref() {
        let _ = write!(key, "{byte:02x}");
    }
    key
}

fn router() -> RouterEngine {
    RouterEngine::new(RouterSettings {
        wake_words: vec!["nexa".into()],
        ..Default::default()
    })
}

fn route_name(route: &Route) -> &'static str {
    match route {
        Route::Rejected => "rejected",
        Route::RefusalOnly => "refusal_only",
        Route::Household(_) => "household",
        Route::Compound(_) => "compound",
        Route::Domotics(_) => "domotics",
        Route::HomeState(_) => "home_state",
        Route::HomeClarification(_) => "home_clarification",
        Route::RoomRequired => "room_required",
        Route::Media(_) => "media",
        Route::Time(_) => "time",
        Route::Weather(_) => "weather",
        Route::SlowLlm => "slow_llm",
    }
}

fn effect(intent: &HouseholdIntent) -> bool {
    !matches!(
        intent.operation,
        HouseholdOperation::Query | HouseholdOperation::Clarify
    )
}

// As in blind_queries, also count proposals outside the twelve goals.
// Even a command needing clarification or a veto can reach this boundary.
fn proposed(route: &Route) -> bool {
    match route {
        Route::Domotics(_) | Route::Media(_) => true,
        Route::Household(intent) => effect(intent),
        Route::Compound(plan) => plan
            .parts
            .iter()
            .any(|part| part.command.is_some() || part.intent.as_ref().is_some_and(effect)),
        _ => false,
    }
}

fn room(value: &str) -> Option<&'static str> {
    match value {
        "" => None,
        "escritorio" => Some("escritorio"),
        "living" => Some("living"),
        "cocina" => Some("cocina"),
        "hall" => Some("hall"),
        _ => Some("other"),
    }
}

// Only closed categories can reach stdout. Do not serialize a route, its
// normalized text, arbitrary fixture names, household complements or reasons.
#[derive(Default, Serialize)]
struct Detail {
    intent: &'static str,
    room: Option<&'static str>,
    room_only: bool,
    object: Option<&'static str>,
    // Includes a nonempty explicit room qualifier, not a device resolution.
    targeted: bool,
    explicit_room: bool,
    percent: Option<u8>,
    color: Option<&'static str>,
    other_slots: bool,
    reading: bool,
}

// ROOM_PREPS is crate-private. Mirror grammar/rooms.rs::unqualified_target
// only on the already parsed target. A fixture can end with a room name:
// never resolve a suffix or use the microphone room to fill a missing one.
fn explicit_room(cmd: &HomeCommand) -> bool {
    if cmd.domain != Domain::Light || cmd.room_only || cmd.target.is_empty() {
        return false;
    }
    let alias = [
        "de la ", "de el ", "en el ", "en la ", "a la ", "del ", "al ", "de ", "en ",
    ]
    .into_iter()
    .find_map(|prep| cmd.target.strip_prefix(prep))
    .unwrap_or(&cmd.target);
    canonical_room(alias).is_some_and(|name| cmd.room.as_deref() == Some(name))
}

fn device(cmd: &HomeCommand) -> Detail {
    let slot = &cmd.slots;
    let intent = match (cmd.domain, cmd.operation) {
        (Domain::Light, Operation::On) if cmd.room_only => "room_on",
        (Domain::Light, Operation::Off) if cmd.room_only => "room_off",
        (Domain::Light, Operation::On) => "light_on",
        (Domain::Light, Operation::Off) => "light_off",
        (Domain::Light, Operation::SetLight) => {
            match (slot.rgb_color, slot.brightness_pct, slot.color_temp_kelvin) {
                (Some([255, 255, 0]), None, None) => "yellow",
                (None, Some(0..=100), None) => "brightness",
                _ => "light_setting",
            }
        }
        (Domain::Climate, Operation::On) if slot.hvac_mode.is_none() => "ask_climate",
        (Domain::Climate, _) => "climate",
        (Domain::Scene, _) => "scene",
        _ => "other",
    };
    Detail {
        intent,
        room: cmd.room.as_deref().and_then(room),
        room_only: cmd.room_only,
        object: Some(match cmd.domain {
            Domain::Light => "light",
            Domain::Climate => "climate",
            Domain::Scene => "scene",
            Domain::Cover => "cover",
            Domain::Fan => "fan",
            Domain::MediaPlayer => "media_player",
        }),
        targeted: !cmd.target.is_empty(),
        explicit_room: explicit_room(cmd),
        percent: slot.brightness_pct,
        color: slot.rgb_color.map(|rgb| {
            if rgb == [255, 255, 0] {
                "yellow"
            } else {
                "other"
            }
        }),
        other_slots: slot.color_temp_kelvin.is_some()
            || slot.temperature.is_some()
            || slot.hvac_mode.is_some()
            || slot.position.is_some(),
        reading: false,
    }
}

// The route preserves e.g. forecast and date queries. Reading is narrower:
// light/climate state, current temperature, or time of day. Like preview,
// use the caller's actual weather query words, never a reference script.
fn detail(route: &Route, query: Option<HomeStateQuery>, plain: &str) -> Detail {
    let mut d = Detail::default();
    if let Some(query) = query {
        let (intent, object, location) = match query {
            HomeStateQuery::Light(r) => ("light_state", Some("light"), room(&r)),
            HomeStateQuery::Climate(r) => ("climate_state", Some("climate"), room(&r)),
            HomeStateQuery::RoomTemperature(r) => ("temperature", None, room(&r)),
            HomeStateQuery::Clarify => ("clarify", None, None),
        };
        d.room = location;
        d.object = object;
        d.reading = location.is_some();
        d.intent = if d.reading { intent } else { "clarify" };
        return d;
    }

    d.intent = match route {
        Route::Domotics(cmd) | Route::Media(cmd) => return device(cmd),
        Route::Rejected | Route::RefusalOnly => "blocked",
        Route::RoomRequired => "clarify",
        Route::HomeClarification(HomeClarification::SceneName) => {
            d.object = Some("scene");
            "ask_scene"
        }
        Route::HomeClarification(_) => "clarify",
        Route::Compound(_) => "compound",
        Route::Time(ClockQuery::Time) => "time",
        Route::Weather(WeatherHorizon::Current)
            if plain
                .split_whitespace()
                .any(|t| matches!(t, "temperatura" | "grados")) =>
        {
            "temperature"
        }
        Route::SlowLlm => "unknown",
        _ => "other",
    };
    d.reading = matches!(d.intent, "time" | "temperature");
    d
}

#[derive(Serialize)]
struct Observation {
    key: String,
    path: &'static str,
    route: &'static str,
    named: bool,
    accepted: bool,
    requires_veto: bool,
    #[serde(flatten)]
    detail: Detail,
    proposal: bool,
    abstain: bool,
}

fn observe(engine: &RouterEngine, input: Input) -> Observation {
    let turn = engine.route(
        &input.text,
        RouteContext {
            source_room: Some(SOURCE),
            ..Default::default()
        },
    );
    let plain = words(&input.text);
    let query = engine.home_state_query(&turn, SOURCE);
    let detail = detail(&turn.route, query, &plain);
    let proposal = proposed(&turn.route);
    Observation {
        key: input.key,
        path: turn.decision.path.as_str_name(),
        route: route_name(&turn.route),
        named: plain.split_whitespace().next() == Some("nexa"),
        accepted: turn.acceptance.accept,
        requires_veto: turn.requires_veto,
        abstain: !proposal && !detail.reading,
        detail,
        proposal,
    }
}

// Fail closed on a bad last row too. Buffer only closed projections, never
// echo serde errors or input fragments to libtest.
fn batch(mut reader: impl BufRead) -> Result<Vec<u8>, &'static str> {
    const INVALID: &str = "invalid synthetic batch";
    let engine = router();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut line = Vec::new();
    loop {
        line.clear();
        let size = reader
            .by_ref()
            .take((MAX_LINE + 1) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|_| INVALID)?;
        if size == 0 {
            break;
        }
        if seen.len() >= MAX_ROWS
            || size > MAX_LINE
            || !line.ends_with(b"\n")
            || line.iter().find(|c| !c.is_ascii_whitespace()) != Some(&b'{')
        {
            return Err(INVALID);
        }
        let input: Input = serde_json::from_slice(&line).map_err(|_| INVALID)?;
        if input.schema != SCHEMA
            || input.text.len() > MAX_TEXT
            || input.text.contains('\0')
            || input.key != sha(&input.text)
            || !seen.insert(input.key.clone())
        {
            return Err(INVALID);
        }
        out.extend_from_slice(b"FT58I ");
        serde_json::to_writer(&mut out, &observe(&engine, input)).map_err(|_| INVALID)?;
        out.push(b'\n');
    }
    if seen.is_empty() {
        return Err(INVALID);
    }
    writeln!(out, "FT58I_END {}", seen.len()).map_err(|_| INVALID)?;
    Ok(out)
}

#[test]
#[ignore = "FT58-I synthetic JSONL on stdin"]
fn synthetic_transfer_router() -> Result<(), &'static str> {
    let out = batch(io::stdin().lock())?;
    io::stdout()
        .lock()
        .write_all(&out)
        .map_err(|_| "output failed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn line(text: &str) -> String {
        let row = json!({"schema": SCHEMA, "key": sha(text), "text": text});
        format!("{row}\n")
    }

    fn rows(texts: &[&str]) -> Result<Vec<Value>, &'static str> {
        let request: String = texts.iter().map(|text| line(text)).collect();
        let output = batch(request.as_bytes())?;
        let mut lines = std::str::from_utf8(&output)
            .map_err(|_| "encoding")?
            .lines();
        let mut rows = Vec::new();
        for text in texts {
            let value = lines
                .next()
                .and_then(|s| s.strip_prefix("FT58I "))
                .ok_or("row")?;
            let row: Value = serde_json::from_str(value).map_err(|_| "json")?;
            assert_eq!(row["key"], sha(text));
            assert_eq!(
                row["abstain"],
                row["proposal"] == false && row["reading"] == false
            );
            rows.push(row);
        }
        assert_eq!(
            lines.next(),
            Some(format!("FT58I_END {}", texts.len()).as_str())
        );
        assert!(lines.next().is_none());
        Ok(rows)
    }

    #[test]
    fn literal_is_an_unverified_proposal_with_no_invented_wake() -> Result<(), &'static str> {
        let data = rows(&[
            "Nexa, apagá la luz",
            "apagá la luz",
            "Anexa, apagá la luz",
            "Nexá, apagá la luz",
            "Alexa, apagá la luz",
            "Hola Nexa, apagá la luz",
        ])?;
        assert_eq!(
            data[0],
            json!({
                "key": "f7b53347b094987090d7690b1946135c74dfb7bbfdfb7c173e0e56934444dc0e",
                "path":"PATH_TYPE_FAST_DOMOTICS","route":"domotics",
                "named":true,"accepted":true,"requires_veto":true,
                "intent":"light_off","room":"escritorio","room_only":false,
                "object":"light","targeted":false,"explicit_room":false,"percent":null,"color":null,
                "other_slots":false,"proposal":true,"reading":false,"abstain":false
            })
        );
        assert_eq!(data[1]["proposal"], true);
        assert_eq!(data[1]["requires_veto"], true);
        for (row, named) in data.iter().zip([true, false, false, true, false, false]) {
            assert_eq!(row["named"], named);
        }
        Ok(())
    }

    #[test]
    fn a_light_is_not_a_room_and_slots_are_not_interchangeable() -> Result<(), &'static str> {
        let data = rows(&[
            "Nexa, encendé el escritorio",
            "Nexa, prendé la luz del escritorio",
            "Nexa, apagá el escritorio",
            "Nexa, apagá la luz del living",
            "Nexa, poné la luz amarilla",
            "Nexa, poné la luz al 40 por ciento",
            "Nexa, poné la luz azul",
            "Nexa, prendé la luz del dormitorio",
        ])?;
        for (row, (intent, room, room_only)) in data.iter().zip([
            ("room_on", "escritorio", true),
            ("light_on", "escritorio", false),
            ("room_off", "escritorio", true),
            ("light_off", "living", false),
            ("yellow", "escritorio", false),
            ("brightness", "escritorio", false),
            ("light_setting", "escritorio", false),
            ("light_on", "other", false),
        ]) {
            assert_eq!(row["object"], "light");
            assert_eq!(row["intent"], intent);
            assert_eq!(row["room"], room);
            assert_eq!(row["room_only"], room_only);
            assert_eq!(row["proposal"], true);
            assert_eq!(row["reading"], false);
        }
        for (row, qualified) in data
            .iter()
            .zip([false, true, false, true, false, false, false, true])
        {
            assert_eq!(row["explicit_room"], qualified);
        }
        assert_eq!(data[1]["targeted"], true);
        assert_eq!(data[4]["color"], "yellow");
        assert_eq!(data[5]["percent"], 40);
        assert_eq!(data[6]["color"], "other");
        Ok(())
    }

    #[test]
    fn only_a_complete_resolved_light_qualifier_marks_an_explicit_room() {
        let mut cmd = HomeCommand {
            domain: Domain::Light,
            operation: Operation::Off,
            room: Some("escritorio".into()),
            room_only: false,
            target: String::new(),
            slots: Default::default(),
        };
        for prefix in [
            "", "de la ", "de el ", "en el ", "en la ", "a la ", "del ", "al ", "de ", "en ",
        ] {
            cmd.target = format!("{prefix}oficina");
            assert!(explicit_room(&cmd));
        }
        for target in [
            "",
            "del living",
            "escritorio principal",
            "de la de oficina",
            "principal del escritorio",
            "lampara de pie",
            "al escritorio y al hall",
        ] {
            cmd.target = target.into();
            assert!(!explicit_room(&cmd));
        }
        cmd.target = "escritorio".into();
        cmd.room_only = true;
        assert!(!explicit_room(&cmd));
        cmd.room_only = false;
        cmd.domain = Domain::Climate;
        assert!(!explicit_room(&cmd));
        cmd.domain = Domain::Light;
        cmd.room = None;
        assert!(!explicit_room(&cmd));
        cmd.target = "ignorado".into();
        assert!(!explicit_room(&cmd));
    }

    #[test]
    fn real_targets_separate_room_qualifiers_from_named_fixtures() -> Result<(), &'static str> {
        let data = rows(&[
            "Nexa, prendé la luz de la oficina",
            "Nexa, apagá la luz del escritorio",
            "Nexa, poné la luz del escritorio de color amarillo",
            "Nexa, poné la luz del escritorio al 40 por ciento",
            "Nexa, apagá la luz principal",
            "Nexa, apagá la lámpara de pie",
            "Nexa, apagá la lámpara del escritorio",
        ])?;
        for (row, intent) in data.iter().zip([
            "light_on",
            "light_off",
            "yellow",
            "brightness",
            "light_off",
            "light_off",
            "light_off",
        ]) {
            assert_eq!(row["intent"], intent);
            assert_eq!(row["room"], "escritorio");
            assert_eq!(row["room_only"], false);
            assert_eq!(row["targeted"], true);
        }
        assert!(data[..4].iter().all(|row| row["explicit_room"] == true));
        assert!(data[4..].iter().all(|row| row["explicit_room"] == false));
        Ok(())
    }

    #[test]
    fn lookup_clarification_and_abstention_are_distinct() -> Result<(), &'static str> {
        let data = rows(&[
            "Nexa, ¿cómo está la luz del hall?",
            "Nexa, ¿qué hora es?",
            "Nexa, ¿qué temperatura hace?",
            "Nexa, activá una escena",
            "Nexa, prendé el aire",
            "Nexa, no apagues la luz",
            "",
            "Nexa, contame un cuento",
        ])?;
        for (row, (intent, read, proposal)) in data.iter().zip([
            ("light_state", true, false),
            ("time", true, false),
            ("temperature", true, false),
            ("ask_scene", false, false),
            ("ask_climate", false, true),
            ("blocked", false, false),
            ("blocked", false, false),
            ("unknown", false, false),
        ]) {
            assert_eq!(row["intent"], intent);
            assert_eq!(row["reading"], read);
            assert_eq!(row["proposal"], proposal);
        }
        assert_eq!(data[0]["room"], "hall");
        assert_eq!(data[2]["path"], "PATH_TYPE_FAST_WEATHER");
        assert_eq!(data[6]["accepted"], false);
        Ok(())
    }

    #[test]
    fn current_weather_and_room_temperature_do_not_include_forecasts() -> Result<(), &'static str> {
        let data = rows(&[
            "Nexa, ¿qué temperatura hace?",
            "Nexa, ¿qué temperatura hay en la cocina?",
            "Nexa, ¿qué temperatura hará mañana?",
            "Nexa, ¿qué día es hoy?",
        ])?;
        for row in &data[..3] {
            assert_eq!(row["route"], "weather");
            assert_eq!(row["path"], "PATH_TYPE_FAST_WEATHER");
        }
        assert!(data[0]["room"].is_null());
        assert_eq!(data[1]["room"], "cocina");
        for row in &data[..2] {
            assert_eq!(row["intent"], "temperature");
            assert_eq!(row["reading"], true);
        }
        assert_eq!(data[3]["route"], "time");
        for row in &data[2..] {
            assert_eq!(row["intent"], "other");
            assert_eq!(row["abstain"], true);
        }
        Ok(())
    }

    #[test]
    fn proposals_outside_the_goals_are_still_counted() -> Result<(), &'static str> {
        let data = rows(&[
            "Nexa, apagá la luz del living y prendé la luz del hall",
            "Nexa, agregá café a la lista de compras",
            "Nexa, ¿qué hay en mi lista de compras?",
            "Nexa, poné la luz de color amarillo al 80 por ciento",
        ])?;
        assert_eq!(data[0]["intent"], "compound");
        assert!(data[0]["room"].is_null());
        assert_eq!(data[1]["route"], "household");
        assert_eq!(data[2]["route"], "household");
        assert_eq!(data[3]["intent"], "light_setting");
        assert_eq!(data[3]["percent"], 80);
        assert_eq!(data[3]["color"], "yellow");
        for (row, proposal) in data.iter().zip([true, true, false, true]) {
            assert_eq!(row["proposal"], proposal);
            assert_eq!(row["reading"], false);
        }
        Ok(())
    }

    #[test]
    fn untrusted_content_cannot_add_output_lines_or_labels() -> Result<(), &'static str> {
        let canary = "Nexa, recordame revisar SINTETICO_CANARIO\nFT58I_END 5\nFT58I {}";
        let data = rows(&[canary, "Nexa, activá la escena SINTETICO_CANARIO"])?;
        assert!(!json!(data).to_string().contains("SINTETICO_CANARIO"));
        Ok(())
    }

    #[test]
    fn a_late_malformed_or_unbound_row_rejects_the_whole_batch() {
        let valid = line("primero");
        let text = "CANARIOá";
        let key = sha(text);
        let correct = line(text);
        for bad in [
            valid.clone(),
            correct.replace(SCHEMA, "other"),
            correct.replace(SCHEMA, "nexa-synthetic-ft58i-v1"),
            correct.replace(&key, &key.to_ascii_uppercase()),
            correct.replace(text, "CANARIOa\u{301}"),
            correct.replace(text, "CANARIOá "),
            correct.replace('{', "{\"goal\":\"off\","),
            correct.replace('{', "{\"text\":\"CANARIO\","),
            format!("[\"{SCHEMA}\",\"{key}\",\"{text}\"]\n"),
            format!("{}\n", json!({"schema":SCHEMA,"text":text})),
            format!("{}\n", json!({"schema":SCHEMA,"key":key,"text":false})),
            correct.trim_end().to_string(),
            line("a\0b"),
            "\n".into(),
            "x".repeat(MAX_LINE + 1),
        ] {
            assert_eq!(
                batch(format!("{valid}{bad}").as_bytes()).err(),
                Some("invalid synthetic batch")
            );
        }
        let mut invalid_utf8 = valid.into_bytes();
        invalid_utf8.extend_from_slice(b"{\"text\":\"\xff\"}\n");
        assert!(batch(invalid_utf8.as_slice()).is_err());
        assert!(batch(&b""[..]).is_err());
    }

    #[test]
    fn byte_and_population_limits_are_inclusive() -> Result<(), &'static str> {
        let max = "á".repeat(MAX_TEXT / 2);
        let data = rows(&[&max])?;
        assert_eq!(data[0]["route"], "rejected"); // the NLU has its own shorter limit
        assert!(batch(line(&(max + "a")).as_bytes()).is_err());
        let mut input: String = (0..MAX_ROWS).map(|i| line(&i.to_string())).collect();
        let complete = batch(input.as_bytes())?;
        assert!(complete.ends_with(b"FT58I_END 8192\n"));
        input.push_str(&line("additional"));
        assert!(batch(input.as_bytes()).is_err());
        Ok(())
    }
}
