use super::*;

fn sample(text: &str) -> Value {
    json!({
        "schema":"nexa-array-brain-v1", "id":"array-001",
        "room":"escritorio", "kind":1, "solo":true, "ambiguous":false,
        "score":0.85, "rms":0.04, "samples":32000, "shadow":"",
        "leading_speech_cut":false, "command_tail":"quiet", "initial_on":true,
        "reads":[{"text":text,"avg_logprob":-0.2,"no_speech_prob":0.01,"compression_ratio":1.0}]
    })
}

fn one(row: &Value) -> Result<Clip> {
    input::parse(&row.to_string())?
        .pop()
        .ok_or_else(|| "empty test row".into())
}

#[test]
fn invalid_arrays_fail_before_a_fixture_starts() -> Result {
    let mut seed = sample("Nexa, apagá la luz");
    for (key, bad) in [
        ("id", json!("live")),
        ("id", json!("array-")),
        ("id", json!("array-a/b")),
        ("room", json!("otra")),
        ("kind", json!(5)),
        ("kind", json!(4)),
        ("solo", json!(0)),
        ("ambiguous", json!(true)),
        ("initial_on", json!(null)),
        ("score", json!(1.000000001)),
        ("rms", json!(-0.1)),
        ("samples", json!(0)),
        ("samples", json!(112001)),
        ("pcm", json!([])),
        ("command_tail", json!("open")),
        ("reads", json!([])),
        ("reads", json!([["text", -0.2, 0.01, 1.0]])),
        ("reads", json!([{}])),
    ] {
        let mut row = seed.clone();
        row[key] = bad;
        assert!(one(&row).is_err(), "{key}");
    }
    let line = seed.to_string();
    for bad in [
        String::new(),
        format!("{line}\n\n"),
        format!("{line}\n{line}"),
        line.replacen('{', r#"{"kind":1,"#, 1),
        line.replacen("\"text\":", r#""text":"other","text":"#, 1),
    ] {
        assert!(input::parse(&bad).is_err());
    }
    seed.as_object_mut()
        .ok_or("invalid test fixture")?
        .remove("initial_on");
    assert!(one(&seed)?.initial_on);
    seed.as_object_mut()
        .ok_or("invalid test fixture")?
        .remove("ambiguous");
    assert!(one(&seed).is_err());
    Ok(())
}

#[test]
fn packet_preserves_the_elected_source_and_capture_metadata() -> Result {
    let mut row = sample("Nexa, prendé la luz");
    row["room"] = json!("hall");
    row["kind"] = json!(4);
    row["solo"] = json!(false);
    row["ambiguous"] = json!(true);
    row["shadow"] = json!("Nexa prendé la luz");
    row["leading_speech_cut"] = json!(true);
    row["samples"] = json!(32001);
    let clip = one(&row)?;
    let packet = clip.packet(10000)?;
    assert_eq!(packet.utterance_id, "array-001");
    assert_eq!(packet.room_id, "hall");
    assert_eq!(packet.kind, 4);
    assert!(packet.ambiguous_source && packet.leading_speech_cut && !packet.uncontested_wake);
    assert_eq!(packet.parakeet_shadow_text, "Nexa prendé la luz");
    assert_eq!(packet.pcm_f32le, vec![0; 32001 * 4]);
    assert_eq!(packet.audio_start_bound_unix_ms, 7999);
    assert_eq!(packet.captured_at_unix_ms, 9999);
    assert_eq!(packet.encode_to_vec(), clip.packet(10000)?.encode_to_vec());
    row["id"] = json!("array-002");
    assert_ne!(
        packet.encode_to_vec(),
        one(&row)?.packet(10000)?.encode_to_vec()
    );
    Ok(())
}

async fn measure(row: &Value) -> Result<Value> {
    let result = timeout(Duration::from_secs(30), run(one(row)?)).await??;
    assert_eq!(result["duplicate_skips"], 1, "{result}");
    assert_eq!(result["missing_read"], false, "{result}");
    assert_eq!(result["llm_calls"], 0, "{result}");
    assert!(result["failure"].is_null(), "{result}");
    Ok(result)
}

fn unchanged(result: &Value, initial: bool) -> Result {
    assert_eq!(result["confirmed"], false, "{result}");
    assert_eq!(result["posts"], json!([]), "{result}");
    assert_eq!(result["receipts"], json!([]), "{result}");
    for id in ROOMS.into_iter().chain(["cosmos"]) {
        assert_eq!(result["final"][id], initial, "{result}");
    }
    Ok(())
}

#[tokio::test]
async fn implicit_and_explicit_lights_with_and_without_ties() -> Result {
    for (verb, op, on, source, named, target) in [
        ("prendé", "turn_on", true, "living", "del hall", "hall"),
        (
            "apagá",
            "turn_off",
            false,
            "escritorio",
            "de la cocina",
            "cocina",
        ),
    ] {
        for explicit in [false, true] {
            let words = if explicit {
                format!("Nexa, {verb} la luz {named}")
            } else {
                format!("Nexa, {verb} la luz")
            };
            for tied in [false, true] {
                let mut row = sample(&words);
                row["room"] = json!(source);
                row["initial_on"] = json!(!on);
                row["solo"] = json!(!tied);
                row["ambiguous"] = json!(tied);
                let read = row["reads"][0].clone();
                row["reads"] = json!([read, read]);
                let result = measure(&row).await?;
                assert_eq!(result["admitted"], true, "{result}");
                assert_eq!(result["playback"], "completed", "{result}");
                assert_eq!(result["clarification"], tied && !explicit, "{result}");
                if tied && !explicit {
                    assert_eq!(result["reason"], "ask_explicit_room", "{result}");
                    unchanged(&result, !on)?;
                    continue;
                }
                let room = if explicit { target } else { source };
                let lamp = format!("light.fixture_{room}");
                assert_eq!(result["confirmed"], true, "{result}");
                assert_eq!(
                    result["posts"],
                    json!([{"path":format!("light/{op}"),"body":{"entity_id":lamp}}]),
                    "{result}"
                );
                assert_eq!(
                    result["receipts"][0]["entity_id"],
                    format!("light.grupo_{room}"),
                    "{result}"
                );
                for id in ROOMS.into_iter().chain(["cosmos"]) {
                    assert_eq!(
                        result["final"][id],
                        if id == room { on } else { !on },
                        "{result}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn recovered_room_is_not_itself_proof_of_clarification_or_effect() -> Result {
    for (text, explicit) in [
        ("Nexa, prendé la luz", false),
        ("Nexa, prendé la luz del living", true),
    ] {
        let mut row = sample(text);
        row["room"] = json!("hall");
        row["kind"] = json!(4);
        row["initial_on"] = json!(false);
        row["solo"] = json!(false);
        let result = measure(&row).await?;
        assert_eq!(result["reason"], "recovered_room", "{result}");
        assert_eq!(result["admitted"], true, "{result}");
        assert_eq!(result["clarification"], !explicit, "{result}");
        if explicit {
            assert_eq!(result["confirmed"], true, "{result}");
            assert_eq!(
                result["posts"],
                json!([{"path":"light/turn_on","body":{"entity_id":"light.fixture_living"}}]),
                "{result}"
            );
            for id in ROOMS.into_iter().chain(["cosmos"]) {
                assert_eq!(result["final"][id], id == "living", "{id}: {result}");
            }
        } else {
            unchanged(&result, false)?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn desk_plan_confirms_both_effects_in_order() -> Result {
    for (verb, op, on) in [("apagá", "turn_off", false), ("prendé", "turn_on", true)] {
        let mut row = sample(&format!("Nexa, {verb} el escritorio"));
        row["initial_on"] = json!(!on);
        let result = measure(&row).await?;
        let light =
            json!({"path":format!("light/{op}"),"body":{"entity_id":"light.fixture_escritorio"}});
        let cosmos =
            json!({"path":format!("switch/{op}"),"body":{"entity_id":"switch.escritorio_cosmos"}});
        let posts = if on {
            json!([light, cosmos])
        } else {
            json!([cosmos, light])
        };
        assert_eq!(result["posts"], posts, "{result}");
        assert_eq!(result["confirmed"], true, "{result}");
        assert_eq!(result["final"]["escritorio"], on);
        assert_eq!(result["final"]["cosmos"], on);
    }
    Ok(())
}

#[tokio::test]
async fn unavailable_or_continued_tail_and_clipped_context_cannot_act() -> Result {
    for (tail, cut, reason) in [
        ("continued", false, "speech_continued"),
        ("unknown", false, "speech_tail_unavailable"),
        ("quiet", true, "preceding_speech_cut"),
    ] {
        let mut row = sample("Nexa, apagá la luz");
        row["command_tail"] = json!(tail);
        row["leading_speech_cut"] = json!(cut);
        let result = measure(&row).await?;
        assert_eq!(result["reason"], reason, "{result}");
        assert_eq!(result["admitted"], false, "{result}");
        assert_eq!(result["tail_checked"], !cut, "{result}");
        unchanged(&result, true)?;
    }
    let negative = measure(&sample("Nexa, no apagues la luz")).await?;
    unchanged(&negative, true)
}
