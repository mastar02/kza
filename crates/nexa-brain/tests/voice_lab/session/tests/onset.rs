use super::*;

fn grid(tails: [&str; 2]) -> Vec<Value> {
    let mut rows = Vec::new();
    for index in 0_usize..37 {
        let (bank, wave, run) = match index {
            0..=10 => ("guard", index, 1),
            11..=17 => ("guard", index - 11, 2),
            _ => ("holdout", index - 18, 1),
        };
        let gap = if matches!(index, 10 | 29) { 33_280 } else { 0 };
        for (ordinal, tail) in tails.iter().enumerate() {
            let start = if ordinal == 0 {
                48 * 1_280
            } else {
                84 * 1_280 + gap
            };
            let mut row = example(ordinal, "Nexa, prendé la luz", tail);
            row["id"] = json!(format!("{bank}-94-{index:03}"));
            row["samples"] = json!(36 * 1_280);
            row["start"] = json!(start);
            row["end"] = json!(start + 36 * 1_280);
            row["leading_speech_cut"] = json!(index == 18 && ordinal == 1);
            row["paired_source"] = json!({
                "method":"onset", "index":index, "origin":format!("{bank}-0-{wave:03}-1"),
                "pulse":58+run, "run":run, "pcm":format!("{:064x}", 2*index+ordinal+1)
            });
            rows.push(row);
        }
    }
    rows
}

fn encode(rows: &[Value]) -> String {
    rows.iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

fn reject(edit: impl FnOnce(&mut Vec<Value>)) {
    let mut rows = grid(["quiet", "continued"]);
    edit(&mut rows);
    assert!(sessions(&encode(&rows), "onset").is_err());
}

#[test]
fn all_nine_tail_pairs_keep_physical_order_and_cut_flags() -> Result {
    let tails = ["unknown", "quiet", "continued"];
    for first in tails {
        for second in tails {
            let mut rows = grid([first, second]);
            for (index, origin) in [(17_usize, "guard-2-047-3"), (36, "holdout-1-034-3")] {
                for row in &mut rows[2 * index..2 * index + 2] {
                    row["paired_source"]["origin"] = json!(origin);
                    row["paired_source"]["run"] = json!(6);
                    row["score"] = json!(0.4);
                    row["reads"][0]["text"] = json!("");
                }
            }
            let groups = sessions(&format!("{}\n", encode(&rows)), "onset")?;
            assert_eq!(groups.len(), 37);
            for (index, slots) in groups.iter().enumerate() {
                assert_eq!(slots.len(), 2);
                assert_eq!(json!(slots[0].row.command_tail), first);
                assert_eq!(json!(slots[1].row.command_tail), second);
                let gap = if matches!(index, 10 | 29) { 2_080 } else { 0 };
                assert_eq!(slots[1].start_ms, slots[0].end_ms + gap);
                assert_eq!(slots[0].end_ms, 6_720);
                assert_eq!(slots[1].end_ms, 9_600 + gap);
                assert_eq!(slots[1].row.leading_speech_cut, index == 18);
            }
            let packet = groups[18][1].packet(1_800_000_090_000);
            assert!(packet.leading_speech_cut && packet.uncontested_wake);
            assert!(packet.follow_up_of.is_empty() && packet.parakeet_shadow_text.is_empty());
            assert_eq!(packet.utterance_id, "holdout-94-018-1");
            assert_eq!(packet.pcm_f32le, vec![0; 36 * 1_280 * 4]);
        }
    }
    Ok(())
}

#[test]
fn onset_and_legacy_policies_are_disjoint() {
    let raw = encode(&grid(["quiet", "quiet"]));
    for policy in ["current", "h90", "subordinate", "ONSET", "onset ", ""] {
        assert!(sessions(&raw, policy).is_err());
    }
    for policy in ["current", "h90", "subordinate"] {
        let mut row = example(0, "Nexa, apagá la luz", "quiet");
        row["paired_source"]["method"] = json!(policy);
        if let Some(obj) = row.as_object_mut() {
            obj.remove("leading_speech_cut");
        }
        assert!(sessions(&row.to_string(), policy).is_ok());
        assert!(sessions(&row.to_string(), "onset").is_err());
    }
    reject(|rows| rows.clear());
    reject(|rows| rows.truncate(72));
    reject(|rows| {
        rows.remove(37);
    });
    reject(|rows| rows.push(rows[73].clone()));
    reject(|rows| rows.swap(30, 31));
    reject(|rows| {
        rows.swap(0, 2);
        rows.swap(1, 3);
    });
    reject(|rows| rows[35] = example(1, "Nexa", "continued"));
    reject(|rows| rows[34]["id"] = json!("holdout-94-017"));
    reject(|rows| rows[36]["id"] = json!("guard-94-018"));
    reject(|rows| rows[72]["id"] = json!("holdout-94-37"));
    reject(|rows| rows[36]["command_tail"] = json!("unknown"));
    reject(|rows| rows[73]["command_tail"] = json!("quiet"));
}

#[test]
fn no_reassociated_sources_or_repeated_physical_runs() {
    for (field, bad) in [
        ("method", json!("subordinate")),
        ("index", json!(1)),
        ("pulse", json!(0)),
        ("pulse", json!(120)),
        ("pulse", json!(null)),
        ("run", json!(0)),
        ("run", json!(7)),
        ("run", json!(1.0)),
        ("index", json!(false)),
        ("origin", json!("holdout-0-000-1")),
        ("origin", json!("guard-3-000-1")),
        ("origin", json!("guard-0-048-1")),
        ("origin", json!("guard-0-+00-1")),
        ("origin", json!("guard-0-00-1")),
        ("origin", json!("guard-0-000-4")),
        ("origin", json!("guard-0-000-1-x")),
        ("pcm", json!("0".repeat(63))),
        ("pcm", json!("A".repeat(64))),
        ("pcm", json!("g".repeat(64))),
        ("pcm", json!(1)),
        ("extra", json!(true)),
    ] {
        reject(|rows| {
            rows[0]["paired_source"][field] = bad.clone();
            if field != "pcm" {
                rows[1]["paired_source"][field] = bad;
            }
        });
    }
    for bad in ["holdout-2-034-0", "holdout-1-035-0"] {
        reject(|rows| {
            for row in &mut rows[36..38] {
                row["paired_source"]["origin"] = json!(bad);
            }
        });
    }
    reject(|rows| rows[1]["paired_source"]["run"] = json!(3));
    reject(|rows| rows[1]["paired_source"]["pulse"] = json!(58));
    reject(|rows| rows[1]["paired_source"]["origin"] = json!("guard-2-047-2"));
    reject(|rows| rows[1]["paired_source"]["pcm"] = rows[0]["paired_source"]["pcm"].clone());
    for (field, value) in [("run", 1), ("pulse", 59)] {
        reject(|rows| {
            for row in &mut rows[22..24] {
                row["paired_source"][field] = json!(value);
            }
        });
    }
}

#[test]
fn only_complete_typed_nonoverlapping_turbo_clips() {
    for (field, value) in [
        ("schema", json!("other")),
        ("kind", json!(5)),
        ("solo", json!(false)),
        ("shadow", json!("Nexa")),
        ("leading_speech_cut", json!(null)),
        ("samples", json!(0)),
        ("samples", json!(1)),
        ("score", json!(0.39)),
        ("rms", json!(1.1)),
        ("extra", json!(true)),
        ("command_tail", json!({"quiet":null})),
        ("reads", json!([])),
        ("reads", json!([["x", -0.1, 1.0, 0.1]])),
    ] {
        reject(|rows| rows[0][field] = value);
    }
    for (field, value) in [
        ("compression_ratio", json!(-1)),
        ("no_speech_prob", json!(1.1)),
        ("no_speech_prob", json!(-0.1)),
        ("model", json!("other")),
    ] {
        reject(|rows| rows[0]["reads"][0][field] = value);
    }
    reject(|rows| {
        let read = rows[0]["reads"][0].clone();
        rows[0]["reads"] = json!([read, read]);
    });
    reject(|rows| {
        if let Some(obj) = rows[0].as_object_mut() {
            obj.remove("leading_speech_cut");
            obj.insert("unused".into(), json!(false));
        }
    });
    for (start, end) in [
        (83 * 1_280, 119 * 1_280),
        (84 * 1_280 + 1, 120 * 1_280 + 1),
        (84 * 1_280, 120 * 1_280 - 1),
        (84 * 1_280, 84 * 1_280),
        (84 * 1_280, 83 * 1_280),
    ] {
        reject(|rows| {
            rows[1]["start"] = json!(start);
            rows[1]["end"] = json!(end);
            rows[1]["samples"] = json!(end - start);
        });
    }
}

#[test]
fn duplicate_fields_are_rejected_before_projection() -> Result {
    let rows = grid(["quiet", "quiet"]);
    let raw = encode(&rows);
    for path in [
        "/start",
        "/clip",
        "/leading_speech_cut",
        "/paired_source/method",
        "/paired_source/origin",
        "/paired_source/pcm",
        "/reads/0/text",
    ] {
        let key = path.rsplit('/').next().ok_or("missing key")?;
        let value = rows[0].pointer(path).ok_or("missing synthetic value")?;
        let field = format!("\"{key}\":{value}");
        let bad = raw.replacen(&field, &format!("{field},{field}"), 1);
        assert!(bad != raw && sessions(&bad, "onset").is_err());
    }
    Ok(())
}

#[tokio::test]
async fn onset_deliveries_share_state_but_read_and_replay_only_their_own_packet() -> Result {
    let raw = encode(&grid(["continued", "quiet"]));
    for repeat in [false, true] {
        let slots = sessions(&raw, "onset")?
            .into_iter()
            .next()
            .ok_or("empty onset grid")?;
        let report = run_session(slots, None, repeat, &Dispatches::default()).await?;
        let deliveries = &report["deliveries"];
        let step = 1 + usize::from(repeat);
        assert_eq!(deliveries[0]["tail_checked"], true);
        assert_eq!(deliveries[0]["admitted"], false);
        assert_eq!(deliveries[0]["posts"], json!([]));
        assert_eq!(deliveries[step]["confirmed"], true);
        assert_eq!(report["totals"]["posts"], 1);
        if repeat {
            for i in [1, 3] {
                assert_eq!(deliveries[i]["session"]["skip"], "duplicate_captures");
                assert_eq!(
                    deliveries[i]["session"]["wire_sha256"],
                    deliveries[i - 1]["session"]["wire_sha256"]
                );
                assert_eq!(deliveries[i]["reads_requested"], 0);
                assert_eq!(deliveries[i]["posts"], json!([]));
            }
        }
    }
    Ok(())
}
