//! HF32-S. A real admission attempt between the cut and the independent
//! Command. All times are milliseconds relative to the first closure.
//! The trace fixes kind and bounds. Intermediate RMS and captured_ms are
//! control stimuli, not measurements: use the HF31-B fixture's first
//! trigger after four frames of pre-roll, then eight unretained quiet
//! frames after the nine retained ones. This FollowUp has no STT script.
//! The third delivery_ms is relative to the same first closure even if
//! its pre-roll starts before delivery of the FollowUp.

use super::*;

const IDS: [&str; 7] = [
    "blind-40-001-2",
    "blind-40-003-2",
    "blind-40-007-2",
    "blind-40-015-2",
    "blind-40-019-2",
    "blind-40-027-2",
    "blind-40-031-2",
];
const FOLLOW: &str = "expired";
const START: u64 = 640 + 2160;
const CAPTURED: u64 = START + 5 * 80;
const SAMPLES: usize = 9 * FRAME;
const DELIVERY: u64 = START + 9 * 80 + 8 * 80;

// The legacy Clip decoder already checks types and rejects repeated known
// fields. Only HF32-S additionally requires closed boxes, not positional
// arrays or extra fields. Preserve HF31-E's input and output contracts.
pub(super) fn validate(raw: &str, clips: &[Clip]) -> Result {
    if clips.len() != IDS.len() || !raw.ends_with('\n') {
        return Err("incomplete HF32 batch".into());
    }
    for ((c, id), line) in clips.iter().zip(IDS).zip(raw.lines()) {
        let fields: Value = serde_json::from_str(line).map_err(|_| "invalid HF32 row")?;
        if !fields.as_object().is_some_and(|o| o.len() == 14)
            || !fields["reads"].as_array().is_some_and(|rs| {
                rs.iter()
                    .all(|r| r.as_object().is_some_and(|m| m.len() == 4))
            })
            || c.id != id
            || c.clip != 2
            || c.kind != Kind::Command as i32
            || c.parent
            || !matches!(c.start, 37_120 | 38_400)
            || c.samples > 112_000
            || !c.samples.is_multiple_of(FRAME)
            || 640 + (c.start + c.samples) / 16 < DELIVERY as usize
            || c.score < 0.4
            || !c.shadow.is_empty()
            || c.reads.len() != 2
            || c.reads
                .iter()
                .any(|r| !(0.0..=1.0).contains(&r.no_speech_prob))
        {
            return Err("invalid HF32 delivery".into());
        }
    }
    Ok(())
}

pub(super) fn check_event(event: &v1::LiveRuntimeEvent) -> Result {
    if event.conversation_id == FOLLOW && matches!(event.kind(), Event::Turn | Event::Tts) {
        return Err("expired HF32 FollowUp reached dispatch".into());
    }
    Ok(())
}

async fn quiet(h: &mut Harness, ha: &MockServer, end: u64) -> Result {
    if h.clock.now() != i64::try_from(end + DELIVERY)?
        || !h.modes.is_empty()
        || !h.spoken.is_empty()
        || !h.played.is_empty()
        || !h.cancelled.is_empty()
        || !h.queries.is_empty()
        || !h.observations.is_empty()
        || !h.tail.requests.lock().await.is_empty()
        || skipped(h, false).await? != Some("expired_followups")
    {
        return Err("HF32 intermediate activity or clock mismatch".into());
    }
    let status = h.client.get_health(v1::Empty {}).await?.into_inner();
    for count in ["voice_rejected=1", "voice_admitted=0", "voice_failed=0"] {
        if !status.detail.split("; ").any(|s| s == count) {
            return Err("unexpected HF32 intermediate turn".into());
        }
    }
    // Only the verified panel seed may be present, including in the POST
    // ledger shared by the simulated HA, local model and cloud model.
    audit::initial(h, ha).await?;
    Ok(())
}

fn follow_up(end: u64) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: FOLLOW.into(),
        room_id: "escritorio".into(),
        kind: Kind::FollowUp.into(),
        follow_up_of: "cut".into(),
        rms: 0.08,
        sample_rate: 16_000,
        pcm_f32le: vec![0; SAMPLES * 4],
        audio_start_bound_unix_ms: end + START,
        captured_at_unix_ms: end + CAPTURED,
        ..Default::default()
    }
}

pub(super) async fn expire(h: &mut Harness, ha: &MockServer, end: u64) -> Result<Value> {
    h.clock.advance_ms(i64::try_from(DELIVERY)?);
    h.capture.send(Ok(follow_up(end))).await?;
    wait_for_expired_followup(h).await?;
    quiet(h, ha, end).await?;
    Ok(json!({
        "clip":1,"kind":Kind::FollowUp as i32,"parent":true,
        "start_ms":START,"captured_ms":CAPTURED,"delivery_ms":DELIVERY,"samples":SAMPLES,
        "skip":"expired_followups","turn":false,"reads_requested":0,"other_reads":0,
        "tail_queries":0,"tts":0,"frames":0,"cancel_calls":0,"llm_calls":0,
        "posts":0,"receipts":0,"changed":false
    }))
}

fn fixture() -> [Value; 7] {
    let reading = |text: &str| {
        json!({
            "text":text,"avg_logprob":-0.1,"no_speech_prob":0.01,"compression_ratio":1.1
        })
    };
    // Deliberately opposite second read. A stolen FIFO slot would change
    // the service and the receipt even if the read count looked plausible.
    IDS.map(|id| {
        json!({
            "schema":"nexa-synthetic-v1","id":id,"clip":2,"kind":Kind::Command as i32,
            "parent":false,"start":37120,"samples":32*FRAME,
            "score":0.95,"solo":true,"rms":0.08,"shadow":"","leading_speech_cut":false,
            "command_tail":"quiet","reads":[reading(VOSEO),reading(ON)]
        })
    })
}

#[test]
fn hf32_only_the_complete_ordered_batch_can_open_output() -> Result {
    let lines = |rows: &[Value]| rows.iter().map(|r| format!("{r}\n")).collect::<String>();
    let rows = fixture();
    let raw = lines(&rows);
    let decode = |input: &str| batch::decode(input, Series::Later);
    assert_eq!(decode(&raw)?.len(), 7);
    assert!(decode(raw.trim_end()).is_err());
    assert!(decode(&lines(&rows[..6])).is_err());
    assert!(decode(&format!("{raw}{}\n", rows[0])).is_err());
    let mut reordered = fixture();
    reordered.swap(3, 4);
    assert!(decode(&lines(&reordered)).is_err());
    for (field, value) in [
        ("id", json!("blind-40-004-2")),
        ("id", rows[1]["id"].clone()),
        ("clip", json!(1)),
        ("parent", json!(true)),
        ("kind", json!(5)),
        ("start", json!(35840)),
        ("samples", json!(40961)),
        ("samples", json!(88 * FRAME)),
        ("samples", json!(14 * FRAME)),
        ("shadow", json!(VOSEO)),
        ("score", json!(0.39)),
        ("extra", json!(0)),
        ("reads", json!([rows[0]["reads"][0]])),
    ] {
        let mut changed = fixture();
        changed[0][field] = value;
        assert!(decode(&lines(&changed)).is_err(), "{field}");
    }
    for (field, value) in [("unexpected", json!(1)), ("no_speech_prob", json!(1.01))] {
        let mut changed = fixture();
        changed[6]["reads"][1][field] = value;
        assert!(decode(&lines(&changed)).is_err(), "{field}");
    }
    Ok(())
}

#[test]
fn hf32_follow_up_has_one_link_and_no_wake_evidence() {
    let clip = follow_up(10_000);
    assert_eq!(clip.kind(), Kind::FollowUp);
    assert_eq!(clip.follow_up_of, "cut");
    assert_eq!(clip.room_id, "escritorio");
    assert_eq!(clip.audio_start_bound_unix_ms, 12_800);
    assert_eq!(clip.captured_at_unix_ms, 13_200);
    assert_eq!(clip.sample_rate, 16_000);
    assert_eq!(clip.pcm_f32le.len(), 11_520 * 4);
    assert_eq!(clip.wake_score, 0.0);
    assert!(clip.parakeet_shadow_text.is_empty());
    assert!(!clip.uncontested_wake && !clip.ambiguous_source && !clip.leading_speech_cut);
    for kind in [Event::Turn, Event::Tts] {
        let mut event = v1::LiveRuntimeEvent {
            kind: kind as i32,
            conversation_id: clip.utterance_id.clone(),
            ..Default::default()
        };
        assert!(check_event(&event).is_err());
        event.conversation_id = NEXT.into();
        assert!(check_event(&event).is_ok());
    }
}

#[tokio::test]
async fn hf32_expired_middle_preserves_the_next_read_and_single_observed_effect() -> Result {
    let clip: Clip = serde_json::from_value(fixture()[0].clone())?;
    let out = run(&clip, Series::Later).await?;
    assert_eq!(out["schema"], "nexa-hf32s-v1");
    assert_eq!(out["first_reason"], "preceding_speech_cut");
    assert_eq!(
        out["intermediate"],
        json!({
            "clip":1,"kind":3,"parent":true,"start_ms":2800,"captured_ms":3200,
            "delivery_ms":4160,"samples":11520,"skip":"expired_followups","turn":false,
            "reads_requested":0,"other_reads":0,"tail_queries":0,"tts":0,"frames":0,
            "cancel_calls":0,"llm_calls":0,"posts":0,"receipts":0,"changed":false
        })
    );
    assert_eq!(out["start_ms"], 2960);
    assert_eq!(out["wake_ms"], 4960);
    assert_eq!(out["delivery_ms"], 5520);
    assert_eq!(out["turn"], true);
    assert!(out["skip"].is_null());
    assert_eq!(out["admitted"], true);
    assert_eq!(out["reads_provided"], 2);
    assert_eq!(out["reads_requested"], 1);
    assert_eq!(out["reads_used"], 1);
    assert_eq!(out["other_reads"], 0);
    assert_eq!(out["missing_read"], false);
    assert_eq!(out["tail_queries"], 1);
    assert_eq!(out["llm_calls"], 0);
    assert_eq!(out["other_posts"], 0);
    assert_eq!(
        out["posts"],
        json!([{"path":"light/turn_off","body":{"entity_id":LAMP}}])
    );
    assert_eq!(
        out["receipts"],
        json!([{
            "entity_id":LIGHT,"operation":"turn_off","status":"confirmed",
            "effects":[{"entity_id":LAMP,"operation":"turn_off","status":"confirmed"}]
        }])
    );
    assert_eq!(out["confirmed"], true);
    assert_eq!(out["changed"], true);
    assert_eq!(
        out["after"],
        json!({"light":"off","group":"off","cosmos":"off"})
    );
    assert_eq!(out["playback"], "completed");
    assert_eq!(out["tts"]["replies"], json!(["light_off"]));
    assert_eq!(out["tts"]["completed_streams"], 1);
    assert_eq!(out["tts"]["cancel_calls"], 0);
    assert_eq!(out["tts"]["foreign_frames"], 0);
    Ok(())
}

#[tokio::test]
async fn hf32_last_capture_can_still_be_vetoed_or_withdrawn() -> Result {
    for (reason, tail, phrase, spoken) in [
        ("speech_continued", "continued", VOSEO, false),
        (
            "withdrawn_light_switch",
            "quiet",
            "Nexa, apagá la luz, mejor no",
            true,
        ),
    ] {
        let mut row = fixture()[1].clone();
        row["start"] = json!(38_400);
        row["samples"] = json!(24 * FRAME);
        row["command_tail"] = json!(tail);
        row["reads"][0]["text"] = json!(phrase);
        let clip: Clip = serde_json::from_value(row)?;
        let (mut h, ha, events) = lit_desk().await?;
        let mut out = observe(&mut h, &ha, events, &clip, Series::Later).await?;
        // Inspect the exact notice here only. HF31-E v2 deliberately groups
        // this wording under "other", which alone cannot prove a refusal.
        let notice = h.spoken.try_recv().ok();
        audit::audio(&mut h, &clip, &mut out);
        let history = audit::history(&mut h).await?;
        h.stop().await?;
        audit::finish(&ha, history, &mut out).await?;
        assert_eq!(out["start_ms"], 3040);
        assert_eq!(out["wake_ms"], 4960);
        assert_eq!(out["delivery_ms"], 4960);
        assert_eq!(out["turn"], true);
        assert!(out["skip"].is_null());
        assert_eq!(out["reason"], reason);
        assert_eq!(out["admitted"], spoken);
        assert_eq!(out["reads_requested"], 1);
        assert_eq!(out["missing_read"], false);
        assert_eq!(out["llm_calls"], 0);
        assert_eq!(out["other_posts"], 0);
        assert_eq!(out["posts"], json!([]));
        assert_eq!(out["receipts"], json!([]));
        assert_eq!(out["confirmed"], false);
        assert_eq!(out["after"], out["before"]);
        assert_eq!(out["tts"]["cancel_calls"], 0);
        assert_eq!(
            notice.as_deref(),
            spoken.then_some("No hice cambios en la casa.")
        );
        assert_eq!(
            out["tts"]["replies"],
            json!([]),
            "unexpected additional reply"
        );
        assert_eq!(out["tts"]["completed_streams"], usize::from(spoken));
    }
    Ok(())
}
