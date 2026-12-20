//! HF31-E. One independent synthetic delivery after a vetoed first turn.
//! Both captures traverse the subscribed audio stream. STT uses the exact
//! supplied measurements over zeroes of the given length. No WAV is opened.
//! Run the ignored test with NEXA_HF31_INPUT and a new NEXA_HF31_OUTPUT.
//! Times are relative to the first closure. The input digest covers the
//! entire JSONL. Each row starts again with only the panel seed.
//! Output schema nexa-hf31e-v2 keeps only the observed service parameters
//! for the two room devices. Unknown fields invalidate the row before writing.
//!
//! Admission can include conversation, even after a correction. Observe
//! model calls and TTS separately from service POSTs, confirmed effects
//! and fixture state changes. Only the external scorer knows the intent.
mod audit;
mod batch;
mod later;

use super::*;
use batch::Clip;
use ring::digest::{SHA256, digest};
use std::{env, fmt::Write as _, io::Write as _};
use tokio::time::timeout;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Series {
    Pair,
    Later,
}

async fn skipped(h: &mut Harness, prior_expiry: bool) -> Result<Option<&'static str>> {
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    let mut skip = None;
    for name in [
        "duplicate_captures",
        "stale_captures",
        "expired_followups",
        "invalid_audio",
        "queue_full",
    ] {
        let count = health
            .detail
            .split("; ")
            .filter_map(|s| s.split_once('='))
            .find_map(|(k, v)| (k == name).then_some(v))
            .ok_or("missing HF31 counter")?;
        // Health counts accumulate over the harness, not the last
        // capture. The measured FollowUp skip is not a Command verdict.
        if prior_expiry && name == "expired_followups" {
            if count != "1" {
                return Err("unexpected HF32 expiry count".into());
            }
            continue;
        }
        match count {
            "0" => (),
            "1" if skip.is_none() => skip = Some(name),
            _ => return Err("ambiguous HF31 admission counters".into()),
        }
    }
    Ok(skip)
}

async fn verdict(
    h: &mut Harness,
    events: &mut Events,
    series: Series,
) -> Result<(Value, Option<&'static str>)> {
    loop {
        match timeout(Duration::from_millis(20), events.message()).await {
            Ok(row) => {
                let row = row?.ok_or("HF31 event stream ended")?;
                later::check_event(&row)?;
                if row.kind() == Event::Turn && row.conversation_id == NEXT {
                    return Ok((serde_json::from_str(&row.payload_json)?, None));
                }
            }
            Err(_) => {
                // A skipped delivery never reaches the recognizer or emits TURN.
                if let Some(name) = skipped(h, series == Series::Later).await? {
                    return Ok((Value::Null, Some(name)));
                }
            }
        }
    }
}

async fn playback(events: &mut Events, out: &mut Value) -> Result {
    // A rejected turn can still speak a refusal. Count it separately.
    let admitted = out["admitted"] == true;
    let mut wait = if admitted {
        Duration::from_secs(5)
    } else {
        Duration::from_millis(250)
    };
    let mut events_seen = 0;
    let mut status = if admitted {
        "timeout".to_owned()
    } else {
        "silent".to_owned()
    };
    while let Ok(next) = timeout(wait, events.message()).await {
        let msg = next?.ok_or("HF31 event stream ended")?;
        later::check_event(&msg)?;
        if msg.conversation_id != NEXT {
            continue;
        }
        let event: Value = serde_json::from_str(&msg.payload_json)?;
        if msg.kind() == Event::Turn && event["status"] == "failed" {
            out["failure"] = event["code"].clone();
            status = "failed".into();
            break;
        }
        if msg.kind() == Event::Tts {
            events_seen += 1;
            let phase = event["status"].as_str().ok_or("missing TTS phase")?;
            if phase != "started" {
                status = phase.to_owned();
                break;
            }
            status = "timeout".into();
            wait = Duration::from_secs(5);
        }
    }
    out["playback"] = json!(status);
    out["tts_events"] = json!(events_seen);
    Ok(())
}

async fn observe(
    h: &mut Harness,
    ha: &MockServer,
    mut events: Events,
    c: &Clip,
    series: Series,
) -> Result<Value> {
    h.clock.advance(5);
    let end = u64::try_from(h.clock.now())?;
    let first = v1::AudioUtterance {
        utterance_id: "cut".into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        leading_speech_cut: true,
        uncontested_wake: true,
        wake_score: 0.55,
        rms: 0.08,
        audio_start_bound_unix_ms: end - 30 * 80,
        captured_at_unix_ms: end - 14 * 80,
        ..Default::default()
    };
    // Install one FIFO for this isolated run. An exhausted read fails
    // closed. Verify that exactly the first element is consumed by "cut".
    let mut script = vec![read(ON)];
    script.extend(c.reads.iter().map(|r| v1::TranscribeResponse {
        text: r.text.clone(),
        model_id: "whisper-v3-turbo".into(),
        avg_logprob: r.avg_logprob,
        compression_ratio: r.compression_ratio,
        no_speech_prob: r.no_speech_prob,
        ..Default::default()
    }));
    h.capture_scripted_at(first, 30 * FRAME, script).await?;
    let veto = turn(&mut events, "cut").await?;
    if veto["admitted"] != false
        || veto["reason"] != "preceding_speech_cut"
        || h.modes.try_recv() != Ok(SttMode::Command)
        || !h.modes.is_empty()
        || !h.spoken.is_empty()
        || !h.played.is_empty()
        || !h.cancelled.is_empty()
        || !h.tail.requests.lock().await.is_empty()
        || skipped(h, false).await?.is_some()
    {
        return Err("invalid first HF31 turn".into());
    }
    let before = audit::initial(h, ha).await?;
    let intermediate = match series {
        Series::Pair => None,
        Series::Later => Some(later::expire(h, ha, end).await?),
    };
    // The source WAV begins eight frames after closure. As in voice_lab,
    // cap pre-roll at 25 frames and never stamp a trigger after delivery.
    let gap = 8 * 80 + u64::try_from(c.start / 16)?;
    let duration = u64::try_from(c.samples.div_ceil(16))?;
    let bound = end + gap;
    let wake = bound + duration.min(2_000);
    // A later Command may retain pre-roll overlapping the FollowUp.
    // Advance only the time remaining until its absolute delivery.
    let remaining = (bound + duration)
        .checked_sub(u64::try_from(h.clock.now())?)
        .ok_or("non-monotonic HF31 delivery")?;
    h.clock.advance_ms(i64::try_from(remaining)?);
    let now = u64::try_from(h.clock.now())?;
    if now != bound + duration || wake > now {
        return Err("incoherent HF31 capture".into());
    }
    let clip = v1::AudioUtterance {
        utterance_id: NEXT.into(),
        room_id: "escritorio".into(),
        kind: c.kind,
        wake_score: c.score,
        uncontested_wake: c.solo,
        leading_speech_cut: c.leading_speech_cut,
        follow_up_of: if c.parent { "cut" } else { "" }.into(),
        parakeet_shadow_text: c.shadow.clone(),
        rms: c.rms,
        sample_rate: 16_000,
        pcm_f32le: vec![0; c.samples * 4],
        audio_start_bound_unix_ms: bound,
        captured_at_unix_ms: wake,
        ..Default::default()
    };
    h.tail.answer(NEXT, c.command_tail.into()).await;
    // capture_clip would synthesize a parent. Preserve the observed link
    // even for a Command; it does not change the wire kind to FollowUp.
    h.capture.send(Ok(clip)).await?;
    let (turn, skip) = timeout(Duration::from_secs(12), verdict(h, &mut events, series)).await??;
    let mut out = json!({
        "schema":"nexa-hf31e-v2",
        "id":c.id,"clip":c.clip,"kind":c.kind,"parent":c.parent,"start":c.start,"samples":c.samples,
        "leading_speech_cut":c.leading_speech_cut,"first_reason":veto["reason"],
        "turn":!turn.is_null(),"skip":skip,"admitted":turn["admitted"] == true,
        "reason":turn["reason"],"path":turn["path"],"failure":turn["code"],
        "wake_gate":turn["wake_gate"],"multi_rate_gate":turn["multi_rate_gate"],
        "command_tail":c.command_tail,"before":before,
        "start_ms":gap,"wake_ms":wake-end,"delivery_ms":now-end
    });
    if let Some(intermediate) = intermediate {
        if skipped(h, true).await? != skip {
            return Err("inconsistent HF32 last admission".into());
        }
        out["schema"] = json!("nexa-hf32s-v1");
        out["intermediate"] = intermediate;
    }
    playback(&mut events, &mut out).await?;
    let requests = h.tail.requests.lock().await;
    if requests
        .iter()
        .any(|r| r.room_id != "escritorio" || r.utterance_id != NEXT || r.capture_epoch != 0)
    {
        return Err("misattributed HF31 tail evidence".into());
    }
    out["tail_checked"] = json!(!requests.is_empty());
    out["tail_queries"] = json!(requests.len());
    drop(requests);
    Ok(out)
}

async fn run(c: &Clip, series: Series) -> Result<Value> {
    let (mut h, ha, events) = lit_desk().await?;
    let mut observation = observe(&mut h, &ha, events, c, series).await;
    if let Ok(out) = &mut observation {
        audit::audio(&mut h, c, out);
    }
    let history = audit::history(&mut h).await;
    h.stop().await?;
    let mut out = observation?;
    audit::finish(&ha, history?, &mut out).await?;
    Ok(out)
}

#[tokio::test]
#[ignore = "HF31-E requires private synthetic JSONL and a fresh output path"]
async fn hf31e_synthetic_after_cut() -> Result {
    emit(Series::Pair).await
}

#[tokio::test]
#[ignore = "HF32-S requires seven bound synthetic Commands and a fresh output path"]
async fn hf32_synthetic_later_turn() -> Result {
    emit(Series::Later).await
}

async fn emit(series: Series) -> Result {
    let input = env::var_os("NEXA_HF31_INPUT").ok_or("missing NEXA_HF31_INPUT")?;
    let output = env::var_os("NEXA_HF31_OUTPUT").ok_or("missing NEXA_HF31_OUTPUT")?;
    let (raw, rows, mut file) = batch::open(input.as_ref(), output.as_ref(), series)?;
    let hash = digest(&SHA256, raw.as_bytes());
    let mut hex = String::with_capacity(64);
    for byte in hash.as_ref() {
        write!(&mut hex, "{byte:02x}")?;
    }
    for row in rows {
        let mut out = timeout(Duration::from_secs(30), run(&row, series)).await??;
        out["input_sha256"] = json!(hash.as_ref());
        out["input_sha256_hex"] = json!(hex);
        serde_json::to_writer(&mut file, &out)?;
        file.write_all(b"\n")?;
    }
    file.flush()?;
    Ok(())
}

#[tokio::test]
async fn hf31e_room_keeps_lamp_and_cosmos_in_service_order() -> Result {
    let clip: Clip = serde_json::from_value(json!({
        "schema":"nexa-synthetic-v1","id":"blind-40-000-0","clip":1,
        "kind":Kind::Command as i32,"parent":false,"start":0,"samples":32*FRAME,
        "score":0.95,"solo":true,"rms":0.08,"shadow":"","leading_speech_cut":false,
        "command_tail":"quiet","reads":[{"text":"Nexa, prendé el escritorio.",
            "avg_logprob":-0.1,"no_speech_prob":0.01,"compression_ratio":1.1}]
    }))?;
    let out = run(&clip, Series::Pair).await?;
    assert_eq!(out["schema"], "nexa-hf31e-v2");
    assert_eq!(out["id"], clip.id);
    assert_eq!(out["clip"], clip.clip);
    assert_eq!(out["missing_read"], false);
    assert_eq!(out["confirmed"], true);
    assert_eq!(
        out["after"],
        json!({"light":"on","group":"on","cosmos":"on"})
    );
    assert_eq!(
        out["posts"],
        json!([
            {"path":"light/turn_on","body":{"entity_id":LAMP}},
            {"path":"switch/turn_on","body":{"entity_id":EFFECT}}
        ])
    );
    Ok(())
}
