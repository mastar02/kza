use super::*;
use std::{
    fs,
    os::unix::fs::{MetadataExt, PermissionsExt, symlink},
};

const OFF: &str = "Nexa, apagá la luz";

fn reading(text: &str) -> Value {
    json!({"text":text,"avg_logprob":-0.1,"compression_ratio":1.0,"no_speech_prob":0.001})
}

fn case(text: &str) -> Value {
    json!({
        "schema":"ft63-echo-v1","key":"b".repeat(64),"initial":"on_on","model":"silent",
        "kind":1,"score":0.95,"solo":true,"ambiguous":false,"leading_speech_cut":false,
        "rms":0.04,"samples":42000,"shadow":"","command_tail":"quiet",
        "age_ms":620,"bound_age_ms":2620,"reads":[reading(text)],
    })
}

fn decode(input: &Value) -> Result<(String, input::Case)> {
    input::parse(&input.to_string())?
        .pop()
        .ok_or_else(|| "empty case".into())
}

async fn trial(input: &Value) -> Result<Value> {
    let (hash, row) = decode(input)?;
    run(hash, row).await
}

fn unchanged(row: &Value) {
    assert_eq!(row["posts"], json!([]));
    assert_eq!(row["receipts"], json!([]));
    assert_eq!(row["confirmed"], false);
    assert_eq!(row["transition"]["before"], row["transition"]["after"]);
    assert_eq!(row["climate"], json!({"before":"off","after":"off"}));
}

#[test]
fn rejects_non_wire_rows_and_never_silently_defaults_absent_fields() {
    let row = case(OFF);
    for field in row.as_object().unwrap().keys() {
        let mut bad = row.clone();
        bad.as_object_mut().unwrap().remove(field);
        assert!(decode(&bad).is_err(), "{field}");
    }
    for (field, value) in [
        ("schema", json!("ft63-echo-result-v1")),
        ("key", json!("A".repeat(64))),
        ("key", json!("b".repeat(63))),
        ("unknown", Value::Null),
        ("samples", json!(0)),
        ("samples", json!(112001)),
        ("kind", json!(2)),
        ("score", json!(1.1)),
        ("rms", json!(-0.1)),
        ("model", json!("other")),
        ("initial", json!("elsewhere")),
        ("command_tail", json!({"quiet":null})),
        ("bound_age_ms", json!(619)),
        ("age_ms", json!(-1)),
        ("ambiguous", json!(0)),
        ("shadow", json!("\0")),
        ("reads", json!([])),
        ("reads", json!([["a", -0.1, 1.0, 0.001]])),
        ("reads", json!([reading(""), reading(""), reading("")])),
    ] {
        let mut bad = row.clone();
        bad[field] = value;
        assert!(decode(&bad).is_err(), "{field}");
    }
    for (field, value) in [
        ("text", json!("ñ".repeat(2049))),
        ("text", json!("\0")),
        ("extra", Value::Null),
        ("compression_ratio", json!(-0.1)),
        ("avg_logprob", json!(0.1)),
        ("no_speech_prob", json!(1.1)),
        ("avg_logprob", json!(-1e90)),
    ] {
        let mut bad = row.clone();
        bad["reads"][0][field] = value;
        assert!(decode(&bad).is_err(), "{field}");
    }
    let duplicate = row
        .to_string()
        .replace("\"text\":", "\"text\":\"first\",\"text\":");
    for bad in [
        String::new(),
        duplicate,
        format!("{row}\n{row}\n"),
        format!("{row}\n\n"),
    ] {
        assert!(input::parse(&bad).is_err());
    }
}

#[test]
fn batch_limit_and_wire_fields_preserve_zero_age_and_independent_missing_stamps() -> Result {
    let mut signal = case("");
    signal["samples"] = json!(112000);
    signal["shadow"] = json!("Nexa");
    signal["leading_speech_cut"] = json!(true);
    signal["ambiguous"] = json!(true);
    let mut raw = String::new();
    for i in 0..512 {
        signal["key"] = json!(format!("{i:064x}"));
        raw.push_str(&format!("{signal}\n"));
    }
    assert_eq!(input::parse(&raw)?.len(), 512);
    signal["key"] = json!("e".repeat(64));
    raw.push_str(&format!("{signal}\n"));
    assert!(input::parse(&raw).is_err());
    for (age, bound, expected) in [
        (Some(0), Some(0), (1000, 1000)),
        (None, Some(30), (0, 970)),
        (Some(25), None, (975, 0)),
        (None, None, (0, 0)),
    ] {
        signal["age_ms"] = json!(age);
        signal["bound_age_ms"] = json!(bound);
        let packet = decode(&signal)?.1.delivery(1000)?;
        assert_eq!(
            (packet.captured_at_unix_ms, packet.audio_start_bound_unix_ms),
            expected
        );
        assert!(packet.ambiguous_source && packet.leading_speech_cut);
        assert_eq!(packet.capture_epoch, 1);
        assert_eq!(packet.parakeet_shadow_text, "Nexa");
        assert!(packet.pcm_f32le.is_empty());
    }
    for age in [1000, 1001] {
        signal["age_ms"] = json!(age);
        assert!(decode(&signal)?.1.delivery(1000).is_err());
    }
    for age in [DELIVERY_MS, u64::MAX] {
        signal["age_ms"] = json!(age);
        assert!(decode(&signal).is_err());
    }
    Ok(())
}

#[tokio::test]
async fn batch_preserves_line_identity_and_distinguishes_ordered_effects_across_fresh_homes()
-> Result {
    let dir = tempfile::tempdir()?;
    let base = dir.path().canonicalize()?;
    fs::set_permissions(&base, fs::Permissions::from_mode(0o700))?;
    let source = base.join("input");
    let output = base.join("output");
    let local = case(OFF);
    let mut desk = case("Nexa, apagá el escritorio");
    desk["key"] = json!("1".repeat(64));
    let raw = format!("{local}\n{desk}\n");
    fs::write(&source, &raw)?;
    fs::set_permissions(&source, fs::Permissions::from_mode(0o640))?;
    assert!(batch(&source, &output).await.is_err());
    fs::set_permissions(&source, fs::Permissions::from_mode(0o600))?;
    let link = base.join("link");
    symlink(&source, &link)?;
    assert!(batch(&link, &output).await.is_err());
    assert!(batch(&source, &link).await.is_err());
    assert!(batch(&source, &source).await.is_err());
    assert!(!output.exists());
    batch(&source, &output).await?;
    assert_eq!(fs::metadata(&output)?.mode() & 0o7777, 0o600);
    let result = fs::read_to_string(&output)?;
    let rows = result
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<serde_json::Result<Vec<_>>>()?;
    assert_eq!(rows.len(), 2);
    for (i, (row, original)) in rows.iter().zip([local, desk]).enumerate() {
        assert_eq!(row["schema"], "ft63-echo-result-v1");
        assert_eq!(row["key"], original["key"]);
        assert_eq!(row["input_sha256"], decode(&original)?.0);
        assert_eq!(
            row["transition"]["before"],
            json!({"light_on":true,"cosmos":true,"brightness":255,"rgb":[0,0,255]})
        );
        assert_eq!(row["transition"]["after"]["light_on"], false);
        assert_eq!(row["transition"]["after"]["cosmos"], i == 0);
        assert_eq!(row["status"], "turn");
        assert_eq!(row["confirmed"], true);
        assert_eq!(row["tail_checked"], true);
        assert_eq!(row["llm_calls"], 0);
        assert_eq!(row["playback"], "completed");
        assert_eq!(row["tts_events"], 2);
        assert_eq!(row["speech_parts"], 1);
    }
    let lamp = json!({"path":"light/turn_off","body":{"entity_id":LAMP}});
    assert_eq!(rows[0]["posts"], json!([lamp]));
    assert_eq!(
        rows[1]["posts"],
        json!([{"path":"switch/turn_off","body":{"entity_id":COSMOS}},lamp])
    );
    let effects = &rows[1]["receipts"][0]["effects"];
    assert_eq!(effects[0]["entity_id"], COSMOS);
    assert_eq!(effects[1]["entity_id"], LAMP);
    assert!(!confirmed(&rows[1], rows[0]["posts"].as_array().unwrap())?);
    assert!(batch(&source, &output).await.is_err());
    assert_eq!(fs::read_to_string(&output)?, result);
    assert_eq!(fs::read_to_string(&source)?, raw);
    Ok(())
}

#[tokio::test]
async fn withdrawn_switch_can_admit_a_spoken_refusal_without_triggering_the_adversarial_model()
-> Result {
    let mut cancelled = case("Nexa, apagá la luz, mejor no");
    cancelled["model"] = json!("turn_off");
    let withdrawn = trial(&cancelled).await?;
    assert_eq!(withdrawn["reason"], "withdrawn_light_switch");
    assert_eq!(withdrawn["admitted"], true);
    assert_eq!(withdrawn["reply"], "No hice cambios en la casa.");
    assert_eq!(withdrawn["llm_calls"], 0);
    unchanged(&withdrawn);

    let mut implicit = case("Nexa, tengo poca luz acá");
    implicit["initial"] = json!("off_off");
    implicit["model"] = json!("turn_off");
    let opposite = trial(&implicit).await?;
    assert_eq!(opposite["llm_calls"], 1);
    assert_eq!(opposite["suggestion"], "turn_off");
    unchanged(&opposite);
    implicit["model"] = json!("turn_on");
    let on = trial(&implicit).await?;
    assert_eq!(on["llm_calls"], 1);
    assert_eq!(
        on["posts"],
        json!([{"path":"light/turn_on","body":{"entity_id":LAMP}}])
    );
    assert_eq!(on["confirmed"], true);
    assert_eq!(on["transition"]["after"]["light_on"], true);
    Ok(())
}

#[tokio::test]
async fn exhausted_reread_reports_missing_evidence_and_never_repeats_the_first_text() -> Result {
    let mut status = case("Nexa, ¿cómo ta la luz del escritorio?");
    status["reads"][0]["avg_logprob"] = json!(-0.4);
    let clarification = trial(&status).await?;
    assert_eq!(clarification["reads_requested"], 2);
    assert_eq!(clarification["reads_used"], 1);
    assert_eq!(clarification["missing_read"], true);
    assert_eq!(
        clarification["reply"],
        "¿Qué dispositivo y qué habitación querés consultar?"
    );
    unchanged(&clarification);
    status["reads"]
        .as_array_mut()
        .unwrap()
        .push(reading("Nexa, ¿cómo está la luz del escritorio?"));
    let answer = trial(&status).await?;
    assert_eq!(answer["reads_requested"], 2);
    assert_eq!(answer["reads_used"], 2);
    assert_eq!(answer["missing_read"], false);
    assert_eq!(answer["reply"], "La luz está encendida al 100 por ciento.");
    unchanged(&answer);
    Ok(())
}

#[tokio::test]
async fn actual_skip_counters_distinguish_absent_and_stale_captures_from_a_fresh_one() -> Result {
    let mut c = case(OFF);
    for age in [None, Some(75_000)] {
        c["age_ms"] = json!(age);
        c["bound_age_ms"] = Value::Null;
        let skipped = trial(&c).await?;
        assert_eq!(skipped["status"], "no_turn");
        assert!(skipped["admitted"].is_null());
        assert_eq!(skipped["skip"], "stale_captures");
        assert_eq!(skipped["reads_used"], 0);
        assert_eq!(skipped["reads_requested"], 0);
        assert_eq!(skipped["tail_checked"], false);
        unchanged(&skipped);
    }
    c["age_ms"] = json!(0);
    let fresh = trial(&c).await?;
    assert_eq!(fresh["status"], "turn");
    assert_eq!(fresh["confirmed"], true);
    Ok(())
}

#[tokio::test]
async fn shadow_and_tail_follow_the_real_multi_rate_gates() -> Result {
    let mut c = case(OFF);
    c["kind"] = json!(5);
    c["shadow"] = json!("Nexa, prendé la luz");
    let conflict = trial(&c).await?;
    assert_eq!(conflict["multi_rate_gate"], "tokens_disagree");
    assert_eq!(conflict["admitted"], false);
    assert_eq!(conflict["tail_checked"], false);
    unchanged(&conflict);
    c["shadow"] = json!(OFF);
    let matched = trial(&c).await?;
    assert_eq!(matched["multi_rate_gate"], "matched");
    assert_eq!(matched["confirmed"], true);
    for (tail, reason) in [
        ("unknown", "speech_tail_unavailable"),
        ("continued", "speech_continued"),
    ] {
        c["command_tail"] = json!(tail);
        let veto = trial(&c).await?;
        assert_eq!(veto["command_tail"], tail);
        assert_eq!(veto["tail_checked"], true);
        assert_eq!(veto["reason"], reason);
        assert_eq!(veto["admitted"], false);
        unchanged(&veto);
    }
    Ok(())
}

#[tokio::test]
async fn confirmed_post_to_an_already_dark_lamp_is_not_a_physical_transition() -> Result {
    let mut signal = case(OFF);
    signal["initial"] = json!("off_on");
    signal["reads"] = json!([reading(OFF), reading("Nexa, prendé la luz")]);
    let row = trial(&signal).await?;
    assert_eq!(row["reads_requested"], 1);
    assert_eq!(row["reads_used"], 1);
    assert_eq!(row["missing_read"], false);
    assert_eq!(row["confirmed"], true);
    assert_eq!(
        row["posts"],
        json!([{"path":"light/turn_off","body":{"entity_id":LAMP}}])
    );
    assert_eq!(row["transition"]["before"], row["transition"]["after"]);
    assert_eq!(row["transition"]["after"]["light_on"], false);
    assert_eq!(row["transition"]["after"]["cosmos"], true);
    Ok(())
}
