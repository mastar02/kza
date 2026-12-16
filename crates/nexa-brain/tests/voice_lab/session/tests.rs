use super::*;

#[path = "tests/onset.rs"]
mod onset_grid;

fn example(ordinal: usize, text: &str, tail: &str) -> Value {
    let start = ordinal * 44_800;
    json!({
        "schema":"nexa-synthetic-v1","id":"tune-90-000-0","clip":ordinal,
        "kind":1,"score":0.98,"solo":true,"rms":0.08,"shadow":"",
        "leading_speech_cut":false,"samples":42000,"command_tail":tail,
        "start":start,"end":start+42_000,"paired_source":{"method":"current"},
        "reads":[{"text":text,"avg_logprob":-0.1,"no_speech_prob":0.001,"compression_ratio":1.0}],
    })
}

#[test]
fn only_native_groups_in_publication_order_without_followup_authority() -> Result {
    let a = example(0, "Nexa, prendé la luz", "quiet");
    let b = example(1, "Nexa, apagá la luz", "continued");
    let raw = format!("{a}\n{b}");
    assert!(sessions(&raw, "h90").is_err());
    assert!(sessions(&raw, "speech").is_err());
    assert!(sessions(&format!("{b}\n{a}"), "current").is_err());
    assert!(sessions(&format!("{a}\n{a}"), "current").is_err());
    for (k, v) in [
        ("end", json!(44_000)),
        ("kind", json!(2)),
        ("id", json!("guard-0-000-0")),
        ("reads", json!([a["reads"][0], a["reads"][0]])),
    ] {
        let mut bad = a.clone();
        bad[k] = v;
        assert!(sessions(&bad.to_string(), "current").is_err());
    }
    let groups = sessions(&raw, "current")?;
    let packet = groups[0][1].packet(90_000);
    assert!(packet.follow_up_of.is_empty());
    assert_eq!(packet.audio_start_bound_unix_ms, 92_800);
    assert_eq!(packet.captured_at_unix_ms, 94_800);
    assert_eq!(packet.pcm_f32le, vec![0; 42_000 * 4]);
    assert_eq!(packet.utterance_id, "tune-90-000-0-1");
    Ok(())
}

async fn replay(examples: &[Value], repeat: bool) -> Result<Value> {
    let raw = examples
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    let slots = sessions(&raw, "current")?
        .pop()
        .ok_or("no synthetic wave")?;
    run_session(slots, None, repeat, &Dispatches::default()).await
}

#[tokio::test]
async fn shared_lamp_changes_and_same_id_is_skipped_even_after_an_effect() -> Result {
    let examples = [
        example(0, "Nexa, prendé la luz", "quiet"),
        example(1, "Nexa, ¿cómo está la luz?", "unknown"),
        example(2, "Nexa, apagá la luz", "quiet"),
    ];
    for repeat in [false, true] {
        let report = replay(&examples, repeat).await?;
        let rows = &report["deliveries"];
        let step = usize::from(repeat) + 1;
        assert_eq!(
            report["totals"],
            json!({"llm_calls":0,"posts":2,"receipts":2})
        );
        assert_eq!(rows[0]["confirmed"], true);
        assert_eq!(rows[step]["session"]["before"]["light"], "on");
        assert_eq!(rows[step]["posts"], json!([]));
        assert!(
            rows[step]["reply"]
                .as_str()
                .is_some_and(|s| s.contains("encendida"))
        );
        assert_eq!(rows[2 * step]["confirmed"], true);
        assert_eq!(report["final"]["light"], "off");
        assert_eq!(
            report["skips"]["duplicate_captures"],
            if repeat { 3 } else { 0 }
        );
        if repeat {
            for i in [1, 3, 5] {
                let info = &rows[i]["session"];
                assert_eq!(info["wire_sha256"], rows[i - 1]["session"]["wire_sha256"]);
                assert_eq!(info["before"], info["after"]);
                assert_eq!(info["skip"], "duplicate_captures");
                assert_eq!(info["turn"], false);
                assert_eq!(info["tts_events"], 0);
                assert_eq!(info["tail_queries"], 0);
                assert_eq!(rows[i]["reads_requested"], 0);
                assert_eq!(rows[i]["posts"], json!([]));
                assert_eq!(rows[i]["receipts"], json!([]));
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn rejection_also_consumes_the_id_but_not_the_next_read() -> Result {
    let report = replay(
        &[
            example(0, "Nexa, prendé la luz", "continued"),
            example(1, "Nexa, prendé la luz", "quiet"),
        ],
        true,
    )
    .await?;
    let steps = &report["deliveries"];
    assert_eq!(steps[0]["tail_checked"], true);
    assert_eq!(steps[0]["admitted"], false);
    assert_eq!(steps[0]["posts"], json!([]));
    assert_eq!(steps[1]["session"]["skip"], "duplicate_captures");
    assert_eq!(steps[2]["confirmed"], true);
    assert_eq!(report["totals"]["posts"], 1);
    assert_eq!(report["skips"]["duplicate_captures"], 2);
    Ok(())
}

#[test]
fn blank_line_between_clips_is_not_skipped_or_reassociated() {
    let a = example(0, "Nexa, prendé la luz", "quiet");
    let b = example(1, "Nexa, apagá la luz", "continued");
    for blank in ["", "  ", "\t"] {
        assert!(sessions(&format!("{a}\n{blank}\n{b}\n"), "current").is_err());
    }
}

#[test]
fn last_registered_wave_matches_the_python_protobuf_vector() -> Result {
    let mut last = example(0, "Nexa, apagá la luz", "quiet");
    last["id"] = json!("tune-90-071-4");
    last["kind"] = json!(5);
    last["shadow"] = json!("Nexa, apagá la luz");
    last["leading_speech_cut"] = json!(true);
    let groups = sessions(&last.to_string(), "current")?;
    let packet = groups[0][0].packet(1_800_000_090_000);
    let sha = digest(&SHA256, &packet.encode_to_vec());
    use std::fmt::Write;
    let mut hex = String::new();
    for byte in sha.as_ref() {
        write!(hex, "{byte:02x}")?;
    }
    assert_eq!(
        hex,
        "e79b7cb131ca1f150a419410e5dc6e2ab654772ed7b3ca03db8ce07c79e7ce44"
    );
    for id in [
        "tune-90-072-0",
        "tune-90-071-5",
        "tune-90-72-0",
        "tune-90-+71-0",
    ] {
        last["id"] = json!(id);
        assert!(sessions(&last.to_string(), "current").is_err());
    }
    Ok(())
}

#[test]
fn shutdown_is_required_but_cannot_mask_the_primary_measurement_error() -> Result {
    let both = closed::<()>(Err("measurement".into()), Err("shutdown".into()));
    assert!(matches!(both, Err(e) if e.to_string() == "measurement"));
    let only = closed(Ok(7), Err("shutdown".into()));
    assert!(matches!(only, Err(e) if e.to_string() == "shutdown"));
    assert_eq!(closed(Ok(7), Ok(()))?, 7);
    Ok(())
}
