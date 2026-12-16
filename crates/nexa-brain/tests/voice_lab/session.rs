//! Serial, synthetic WAV sessions. Real command admission, only local mocks.

use super::*;
use prost::Message;

#[path = "session/audit.rs"]
mod audit;
#[path = "session/observe.rs"]
mod observe;
#[path = "session/onset.rs"]
mod onset;
#[path = "session/tests.rs"]
mod tests;

use audit::{Audit, Skips};
use observe::Observer;

#[derive(Deserialize)]
struct Bounds {
    start: usize,
    end: usize,
    paired_source: Source,
}

#[derive(Deserialize)]
struct Source {
    method: String,
}

struct Slot {
    row: Clip,
    start_ms: u64,
    end_ms: u64,
}

impl Slot {
    fn packet(&self, base: u64) -> v1::AudioUtterance {
        let row = &self.row;
        v1::AudioUtterance {
            room_id: ROOM.into(),
            utterance_id: format!("{}-{}", row.id, row.clip),
            capture_epoch: 1,
            sample_rate: 16_000,
            pcm_f32le: vec![0; row.samples * 4],
            kind: row.kind,
            wake_score: row.score,
            uncontested_wake: row.solo,
            rms: row.rms,
            parakeet_shadow_text: row.shadow.clone(),
            leading_speech_cut: row.leading_speech_cut,
            audio_start_bound_unix_ms: base + self.start_ms,
            captured_at_unix_ms: base + self.end_ms.min(self.start_ms + 2_000),
            ..Default::default()
        }
    }
}

fn sessions(raw: &str, policy: &str) -> Result<Vec<Vec<Slot>>> {
    if policy == "onset" {
        return onset::sessions(raw);
    }
    if !matches!(policy, "current" | "h90" | "subordinate") {
        return Err("session requires a native policy".into());
    }
    let mut groups: Vec<Vec<Slot>> = vec![];
    for (line, row) in raw.lines().zip(parse(raw)?) {
        let b: Bounds = serde_json::from_str(line).map_err(|_| "invalid synthetic bounds")?;
        let valid_id = row
            .id
            .strip_prefix("tune-90-")
            .and_then(|suffix| suffix.split_once('-'))
            .is_some_and(|(n, g)| {
                n.len() == 3
                    && n.bytes().all(|b| b.is_ascii_digit())
                    && n < "072"
                    && matches!(g, "0" | "1" | "2" | "3" | "4")
            });
        if !valid_id
            || b.paired_source.method != policy
            || b.end.checked_sub(b.start) != Some(row.samples)
            || !b.start.is_multiple_of(1_280)
            || row.reads.len() != 1
        {
            return Err("invalid session recording".into());
        }
        if row.clip == 0 {
            if groups.last().is_some_and(|g| g[0].row.id >= row.id) {
                return Err("reordered session recording".into());
            }
            groups.push(vec![]);
        }
        let group = groups.last_mut().ok_or("missing first clip")?;
        if row.clip != group.len() || group.first().is_some_and(|s| s.row.id != row.id) {
            return Err("wrong session ordinal".into());
        }
        group.push(Slot {
            row,
            start_ms: u64::try_from(b.start / 16)?,
            end_ms: u64::try_from(b.end.div_ceil(16))?,
        });
    }
    Ok(groups)
}

async fn session(
    h: &mut Harness,
    server: &MockServer,
    slots: &[Slot],
    repeat: bool,
    dispatches: &Dispatches,
) -> Result<(Value, Audit)> {
    prepare(h).await?;
    let base = h.session_now()?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(2))
        .build()?;
    let mut observer = Observer::new(h).await?;
    let mut audit = Audit::read(h, &client, server).await?;
    if audit.counts() != json!({"posts":0,"llm_calls":0,"receipts":0}) {
        return Err("unclean session fixture".into());
    }
    let mut steps = vec![];
    let mut now = base;
    for slot in slots {
        now = now.max(base + slot.end_ms);
        let packet = slot.packet(base);
        let encoded = packet.encode_to_vec();
        for replay in [false, true].into_iter().take(1 + usize::from(repeat)) {
            let mut receipt = observer
                .deliver(h, &slot.row, &packet, now, dispatches)
                .await?;
            receipt["session"]["replay"] = json!(replay);
            receipt["session"]["wire_sha256"] = json!(digest(&SHA256, &encoded).as_ref());
            let next = Audit::read(h, &client, server).await?;
            next.add_delta(&audit, &mut receipt)?;
            steps.push(receipt);
            audit = next;
        }
    }
    observer.finish(h).await?;
    if Audit::read(h, &client, server).await? != audit {
        return Err("unattributed late session change".into());
    }
    let report = json!({
        "id":slots[0].row.id,"base_ms":base,"deliveries":steps,
        "skips":observer.skips.totals(),"totals":audit.counts(),"final":audit.house,
    });
    Ok((report, audit))
}

fn closed<T>(measurement: Result<T>, shutdown: Result) -> Result<T> {
    let value = measurement?;
    shutdown?;
    Ok(value)
}

async fn run_session(
    slots: Vec<Slot>,
    suggestion: Option<Suggestion>,
    repeat: bool,
    dispatches: &Dispatches,
) -> Result<Value> {
    let server = mock_home(suggestion).await;
    let mut h = Harness::start_with_sync(|cfg| configure(cfg, &server)).await?;
    let outcome = session(&mut h, &server, &slots, repeat, dispatches).await;
    let (report, audit) = closed(outcome, h.stop().await)?;
    audit.verify_closed(&server).await?;
    Ok(report)
}

#[tokio::test]
#[ignore = "requires synthetic paired decisions and a fresh output path"]
async fn synthetic_voice_sessions() -> Result {
    let input = env::var_os("NEXA_LAB_DECISIONS").ok_or("missing decisions")?;
    let dest = env::var_os("NEXA_LAB_RECEIPTS").ok_or("missing receipts")?;
    let raw = tokio::fs::read_to_string(input).await?;
    let sha = digest(&SHA256, raw.as_bytes());
    let policy = env::var("NEXA_LAB_POLICY")?;
    let treatment = env::var("NEXA_LAB_TREATMENT")?;
    let repeat = match treatment.as_str() {
        "single" => false,
        "repeat" => true,
        _ => return Err("invalid session treatment".into()),
    };
    let suggestion = match env::var("NEXA_LAB_SUGGESTION").as_deref() {
        Ok("turn_on") => Some(Suggestion::On),
        Ok("turn_off") => Some(Suggestion::Off),
        Err(env::VarError::NotPresent) => None,
        _ => return Err("invalid profile".into()),
    };
    if env::var("NEXA_LAB_CONCURRENCY")? != "4" {
        return Err("wrong session concurrency".into());
    }
    let dispatches = Dispatches::default();
    let mut runs = stream::iter(sessions(&raw, &policy)?)
        .map(|slots| {
            timeout(
                Duration::from_secs(30 * u64::try_from(slots.len()).unwrap_or(1)),
                run_session(slots, suggestion, repeat, &dispatches),
            )
        })
        .buffered(4);
    let mut file = tokio::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(dest)
        .await?;
    while let Some(result) = runs.next().await {
        let mut row = result??;
        row["policy"] = json!(policy);
        row["treatment"] = json!(treatment);
        // One run-wide high-water mark per published wave, not per playback.
        let peak = dispatches.peak.load(Ordering::Relaxed);
        for step in row["deliveries"]
            .as_array_mut()
            .ok_or("missing deliveries")?
        {
            step["input_sha256"] = json!(sha.as_ref());
            step["suggestion"] = json!(suggestion.map(Suggestion::operation));
            step["concurrency"] = json!(4);
            step["max_in_flight"] = json!(peak);
        }
        let mut output = serde_json::to_vec(&row)?;
        output.push(b'\n');
        file.write_all(&output).await?;
    }
    file.flush().await?;
    Ok(())
}
