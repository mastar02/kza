//! FT63-B. Replay a single synthetic delivery in a fresh TR1 home.
//! Preserve the speech evidence and its age at publication. The fixed clock
//! does not simulate ASR latency. The input key never enters Brain or HA.
//! The two private JSONL paths are NEXA_LAB_ECHO63 and NEXA_LAB_ECHO63_OUT.
//! Run the ignored test echo63::synthetic_echo with no special features.

use super::*;
use nexa_household::Clock;
use std::path::Path;

#[path = "echo63/input.rs"]
mod input;
#[path = "echo63/tests.rs"]
mod tests;

const ID: &str = "synthetic-echo";
// TestClock's fixed epoch plus prepare()'s 90 seconds of consent history.
// Validate all ages before running the first case and guard against drift.
const DELIVERY_MS: u64 = 1_800_000_090_000;
type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

// A fresh harness has no admission history. A timeout is never a skip.
async fn skip(h: &mut Harness) -> Result<Option<&'static str>> {
    let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
    let mut changed = None;
    for name in [
        "duplicate_captures",
        "stale_captures",
        "expired_followups",
        "invalid_audio",
        "queue_full",
    ] {
        let count = detail
            .split("; ")
            .filter_map(|s| s.split_once('='))
            .find_map(|(k, v)| (k == name).then_some(v));
        match count {
            Some("0") => (),
            Some("1") if changed.is_none() => changed = Some(name),
            _ => return Err("invalid FT63 admission counters".into()),
        }
    }
    Ok(changed)
}

async fn signal(events: &mut Events) -> Result<(Event, Value)> {
    loop {
        let msg = events.message().await?.ok_or("FT63 event stream ended")?;
        let kind = msg.kind();
        if !matches!(kind, Event::Turn | Event::Tts) {
            continue;
        }
        if msg.room_id != ROOM || msg.conversation_id != ID {
            return Err("misattributed FT63 event".into());
        }
        let data: Value = serde_json::from_str(&msg.payload_json)?;
        // A notification to refresh the view is not a second admission.
        if kind == Event::Turn && data["status"] == "action_recorded" {
            continue;
        }
        return Ok((kind, data));
    }
}

async fn verdict(h: &mut Harness, events: &mut Events) -> Result<(Value, Option<&'static str>)> {
    loop {
        if let Ok(next) = timeout(Duration::from_millis(20), signal(events)).await {
            let (Event::Turn, data) = next? else {
                return Err("FT63 playback before decision".into());
            };
            if !data["admitted"].is_boolean()
                && !(data["status"] == "failed" && data["code"].is_string())
            {
                return Err("unrecognized FT63 decision".into());
            }
            return Ok((data, None));
        }
        if let Some(name) = skip(h).await? {
            return Ok((Value::Null, Some(name)));
        }
    }
}

async fn playback(events: &mut Events, out: &mut Value) -> Result {
    let admitted = out["admitted"] == true;
    let mut wait = if admitted {
        Duration::from_secs(5)
    } else if !out["skip"].is_null() {
        Duration::from_millis(10)
    } else {
        Duration::from_millis(250)
    };
    let mut count = 0;
    let mut status = if !out["failure"].is_null() {
        "failed"
    } else if admitted {
        "timeout"
    } else {
        "silent"
    };
    while let Ok(next) = timeout(wait, signal(events)).await {
        let (kind, data) = next?;
        if kind == Event::Turn {
            if data["status"] != "failed" || !data["code"].is_string() || !out["failure"].is_null()
            {
                return Err("multiple FT63 verdicts".into());
            }
            out["failure"] = data["code"].clone();
            status = "failed";
            break;
        }
        count += 1;
        status = match data["status"].as_str() {
            Some("started") => {
                wait = Duration::from_secs(5);
                "timeout"
            }
            Some("completed") => "completed",
            Some("cancelled") => "cancelled",
            Some("unconfirmed") => "unconfirmed",
            _ => return Err("unknown FT63 playback phase".into()),
        };
        if status != "timeout" {
            // A failed TURN can follow an unconfirmed playback. Retain
            // the terminal event count and any subsequent failure code.
            wait = Duration::from_millis(10);
        }
    }
    out["playback"] = json!(status);
    out["tts_events"] = json!(count);
    Ok(())
}

async fn revision(h: &mut Harness) -> Result<String> {
    let state = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    if !state.enabled
        || !state.private_mode
        || state.persistence_failed
        || state.revision.is_empty()
        || h.config.core.audio.voice_evaluation_only
        || state.voice_evaluation_only == Some(true)
    {
        return Err("FT63 requires ordinary private dispatch".into());
    }
    Ok(state.revision)
}

async fn observe(h: &mut Harness, row: &input::Case) -> Result<Value> {
    prepare(h).await?;
    let initial = revision(h).await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    if skip(h).await?.is_some() {
        return Err("nonempty FT63 admission history".into());
    }
    let now = u64::try_from(h.clock.now())?;
    if now != DELIVERY_MS {
        return Err("unexpected FT63 household clock".into());
    }
    let packet = row.delivery(now)?;
    let reads = row.script();
    let available = reads.len();
    h.tail.answer(ID, row.command_tail.into()).await;
    // The helper sends zeros of the original length, and the mock pops the
    // real script only for Command. Exhaustion returns Unavailable. Bound
    // the observation before the 5 s idle worker can issue private padding
    // probes (also Command). A slow lab run must fail instead of charging them.
    let (turn, skipped) = timeout(Duration::from_secs(4), async {
        h.capture_scripted_at(packet, row.samples, reads).await?;
        verdict(h, &mut events).await
    })
    .await??;
    let mut requested = 0;
    while let Ok(mode) = h.modes.try_recv() {
        if mode == SttMode::Command {
            requested += 1;
        }
    }
    let mut out = json!({
        "schema":"ft63-echo-result-v1", "key":row.key,
        "status":if turn["admitted"].is_boolean() { "turn" } else { "no_turn" },
        "admitted":turn["admitted"], "reason":turn["reason"], "path":turn["path"],
        "wake_gate":turn["wake_gate"], "multi_rate_gate":turn["multi_rate_gate"],
        "failure":turn["code"], "skip":skipped, "command_tail":row.command_tail,
        "reads_used":requested.min(available), "reads_requested":requested,
        "missing_read":requested > available,
    });
    playback(&mut events, &mut out).await?;
    if skip(h).await? != skipped || revision(h).await? != initial {
        return Err("FT63 admission or consent changed".into());
    }
    let requests = h.tail.requests.lock().await;
    if requests.len() > 1
        || requests
            .iter()
            .any(|r| r.room_id != ROOM || r.utterance_id != ID || r.capture_epoch != 1)
    {
        return Err("misattributed FT63 tail query".into());
    }
    out["tail_checked"] = json!(!requests.is_empty());
    drop(requests);
    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(operator()),
            limit: 128,
        })
        .await?
        .into_inner()
        .receipts;
    if history.len() >= 128 {
        return Err("possibly truncated FT63 receipts".into());
    }
    out["receipts"] = Value::Array(history.iter().map(|r| {
        let effects: Vec<_> = r.effects.iter().map(|e| {
            json!({"entity_id":e.entity_id,"operation":e.operation,"status":e.status})
        }).collect();
        json!({"entity_id":r.entity_id,"operation":r.operation,"status":r.status,"effects":effects})
    }).collect());
    Ok(out)
}

fn snapshot(house: &Mutex<House>) -> Result<(Value, String)> {
    let h = house.lock().map_err(|_| "invalid FT63 house")?;
    Ok((
        json!({"light_on":h.light_on,"cosmos":h.cosmos,"brightness":h.brightness,"rgb":h.rgb}),
        h.mode.clone(),
    ))
}

// TR1 confirmation compares multisets of leaf targets. Retain POST order
// and the independent house observations even on a refusal or missing read.
fn confirmed(out: &Value, posts: &[Value]) -> Result<bool> {
    let receipts = out["receipts"].as_array().ok_or("missing FT63 receipts")?;
    if out["admitted"] != true || posts.is_empty() || receipts.is_empty() {
        return Ok(false);
    }
    let mut targets: Vec<_> = posts
        .iter()
        .map(|p| p["body"]["entity_id"].as_str())
        .collect();
    let mut observed = Vec::new();
    for r in receipts {
        let effects = r["effects"].as_array().ok_or("missing FT63 effects")?;
        if r["status"] != "confirmed" || effects.is_empty() {
            return Ok(false);
        }
        for e in effects {
            if e["status"] != "confirmed" || !e["entity_id"].is_string() {
                return Ok(false);
            }
            observed.push(e["entity_id"].as_str());
        }
    }
    targets.sort_unstable();
    observed.sort_unstable();
    Ok(targets == observed)
}

async fn run(hash: String, row: input::Case) -> Result<Value> {
    let (house, suggestion) = row.fixture();
    let server = serve_home(suggestion, house.clone()).await;
    let (before, mode) = snapshot(&house)?;
    let mut h = Harness::start_with_sync(|cfg| configure(cfg, &server)).await?;
    let result = observe(&mut h, &row).await;
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    let mut out = result?;
    let (after, final_mode) = snapshot(&house)?;
    let mut speech = Vec::new();
    while let Ok(part) = spoken.try_recv() {
        speech.push(part);
    }
    let mut posts = Vec::new();
    let mut calls = 0;
    for req in server
        .received_requests()
        .await
        .ok_or("missing FT63 journal")?
    {
        if req.method != "POST" {
            continue;
        }
        if let Some(path) = req.url.path().strip_prefix("/api/services/") {
            posts.push(json!({"path":path, "body":req.body_json::<Value>()?}));
        } else if req.url.path() == "/local/v1/chat/completions" {
            calls += 1;
        } else {
            return Err("unknown FT63 POST destination".into());
        }
    }
    out["input_sha256"] = json!(hash);
    out["speech_parts"] = json!(speech.len());
    out["reply"] = json!(speech.join(" "));
    out["confirmed"] = json!(confirmed(&out, &posts)?);
    out["posts"] = Value::Array(posts);
    out["llm_calls"] = json!(calls);
    out["suggestion"] = json!(suggestion.map(Suggestion::operation));
    out["transition"] = json!({"before":before, "after":after});
    out["climate"] = json!({"before":mode, "after":final_mode});
    Ok(out)
}

async fn batch(input: &Path, output: &Path) -> Result {
    let rows = input::load(input, output).await?;
    let mut data = Vec::new();
    for (hash, row) in rows {
        let result = timeout(Duration::from_secs(30), run(hash, row)).await??;
        serde_json::to_writer(&mut data, &result)?;
        data.push(b'\n');
    }
    let mut file = tokio::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(output)
        .await?;
    file.write_all(&data).await?;
    file.flush().await?;
    Ok(())
}

#[tokio::test]
#[ignore = "requires private FT63 synthetic JSONL and a new output path"]
async fn synthetic_echo() -> Result {
    let input = env::var_os("NEXA_LAB_ECHO63").ok_or("missing FT63 input")?;
    let output = env::var_os("NEXA_LAB_ECHO63_OUT").ok_or("missing FT63 output")?;
    batch(input.as_ref(), output.as_ref()).await
}
