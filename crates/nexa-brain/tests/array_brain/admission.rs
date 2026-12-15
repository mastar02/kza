//! The first delivery must produce a TURN. The second must produce exactly
//! one duplicate skip, with no command read, tail query, speech or effect.
use super::*;
use std::sync::atomic::Ordering;

type Events = tonic::Streaming<v1::LiveRuntimeEvent>;
const ROOM_PROMPT: &str = "Repetí mi nombre y el pedido con la habitación.";
const RECOVERY_PROMPT: &str = "Repetí el pedido diciendo Nexa y el nombre de la habitación.";

async fn prepare(h: &mut Harness) -> Result<Events> {
    h.ambient_ready.store(true, Ordering::SeqCst);
    let initial = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    let review = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: Some(operator()),
            enabled: Some(true),
            consent_confirmed: true,
            conversation_consent_confirmed: true,
            expected_revision: initial.revision,
        })
        .await?
        .into_inner();
    if !review.enabled || !review.private_mode {
        return Err("private array laboratory required".into());
    }
    h.clock.advance(90);
    timeout(Duration::from_secs(4), async {
        loop {
            let view = h
                .client
                .get_home_catalog(v1::GetHomeCatalogRequest {
                    actor: Some(actor(Role::Home, &[P::HomeRead])),
                })
                .await?
                .into_inner();
            if !view.stale {
                return Ok::<_, tonic::Status>(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    Ok(h.client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner())
}

fn commands(h: &mut Harness) -> usize {
    let mut count = 0;
    while let Ok(mode) = h.modes.try_recv() {
        count += usize::from(mode == SttMode::Command);
    }
    count
}

async fn duplicates(h: &mut Harness) -> Result<usize> {
    let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
    let count = |name: &str| -> Result<usize> {
        Ok(detail
            .split("; ")
            .filter_map(|s| s.split_once('='))
            .find_map(|(k, v)| (k == name).then_some(v))
            .ok_or("missing skip counter")?
            .parse()?)
    };
    for name in [
        "queue_full",
        "stale_captures",
        "expired_followups",
        "invalid_audio",
    ] {
        if count(name)? != 0 {
            return Err("unexpected array admission skip".into());
        }
    }
    count("duplicate_captures")
}

async fn signal(events: &mut Events, id: &str) -> Result<(Event, Value)> {
    loop {
        let item = events.message().await?.ok_or("array event stream ended")?;
        let kind = item.kind();
        if !matches!(kind, Event::Turn | Event::Tts) {
            continue;
        }
        let data: Value = serde_json::from_str(&item.payload_json)?;
        if kind == Event::Turn && data["status"] == "action_recorded" {
            continue;
        }
        if item.conversation_id != id {
            return Err("unexpected array turn ID".into());
        }
        return Ok((kind, data));
    }
}

async fn playback(events: &mut Events, id: &str, admitted: bool) -> Result<String> {
    // A refusal may speak. A silent rejection should not pay the full TTS wait.
    let grace = Duration::from_secs(5);
    let wait = if admitted {
        grace
    } else {
        Duration::from_millis(250)
    };
    let Ok(first) = timeout(wait, signal(events, id)).await else {
        return Ok(if admitted { "timeout" } else { "silent" }.into());
    };
    let (Event::Tts, mut frame) = first? else {
        return Err("second decision before playback".into());
    };
    if frame["status"] == "started" {
        let Ok(last) = timeout(grace, signal(events, id)).await else {
            return Ok("timeout".into());
        };
        let (Event::Tts, result) = last? else {
            return Err("second decision during playback".into());
        };
        frame = result;
    }
    match frame["status"].as_str() {
        Some(status @ ("completed" | "cancelled" | "unconfirmed")) => Ok(status.to_owned()),
        _ => Err("invalid array playback result".into()),
    }
}

async fn check_duplicate(
    h: &mut Harness,
    events: &mut Events,
    fixture: &Fixture,
    packet: v1::AudioUtterance,
    audit: &Audit,
) -> Result<usize> {
    if duplicates(h).await? != 0 {
        return Err("premature duplicate".into());
    }
    // Keep the first packet's identity, bounds, and sample bytes. Re-enter
    // through the mock audio stream, without resetting any admission state.
    h.capture.send(Ok(packet)).await?;
    let skips = timeout(Duration::from_secs(3), async {
        loop {
            let count = duplicates(h).await?;
            if count > 0 {
                return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(count);
            }
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
    })
    .await??;
    if skips != 1
        || timeout(Duration::from_millis(10), signal(events, ""))
            .await
            .is_ok()
        || duplicates(h).await? != skips
        || commands(h) != 0
        || !h.tail.requests.lock().await.is_empty()
        || !h.spoken.is_empty()
        || !h.played.is_empty()
        || !h.cancelled.is_empty()
        || &Audit::read(h, fixture).await? != audit
    {
        return Err("duplicate delivery changed the array session".into());
    }
    Ok(skips)
}

pub(super) async fn observe(h: &mut Harness, f: &Fixture, clip: &Clip) -> Result<(Value, Audit)> {
    let mut events = prepare(h).await?;
    if !Audit::read(h, f).await?.clean(clip.initial_on) {
        return Err("unclean array fixture".into());
    }
    let packet = clip.packet(h.session_now()?)?;
    let wire = sha256(&packet.encode_to_vec());
    let reads = clip.script();
    let budget = reads.len();
    h.tail.answer(&clip.id, clip.command_tail.into()).await;
    let started = Instant::now();
    h.capture_scripted(packet.clone(), clip.samples, reads)
        .await?;
    let (Event::Turn, turn) =
        timeout(Duration::from_secs(5), signal(&mut events, &clip.id)).await??
    else {
        return Err("array playback before admission".into());
    };
    let decision_ms = started.elapsed().as_millis();
    if !turn["admitted"].is_boolean() && turn["status"] != "failed" {
        return Err("missing array verdict".into());
    }
    let admitted = turn["admitted"] == true;
    let playback = playback(&mut events, &clip.id, admitted).await?;
    let mut speech = vec![];
    while let Ok(part) = h.spoken.try_recv() {
        speech.push(part);
    }
    let mut played = false;
    while let Ok(chunk) = h.played.try_recv() {
        played |= chunk.is_final;
    }
    while h.cancelled.try_recv().is_ok() {}
    // A recovered command with an explicit room has the same reason as a
    // recovered request for clarification. Require the actual prompt.
    let prompt = match (packet.kind(), turn["reason"].as_str()) {
        (v1::UtteranceKind::Command, Some("ask_explicit_room")) => Some(ROOM_PROMPT),
        (v1::UtteranceKind::RecoveredCommand, Some("recovered_room")) => Some(RECOVERY_PROMPT),
        _ => None,
    };
    let clarification = admitted
        && prompt.is_some_and(|text| speech.join(" ") == text)
        && playback == "completed"
        && played;

    let requested = commands(h);
    let requests = std::mem::take(&mut *h.tail.requests.lock().await);
    if requested == 0
        || requests.len() > 1
        || requests.iter().any(|q| {
            q.room_id != packet.room_id
                || q.utterance_id != packet.utterance_id
                || q.capture_epoch != packet.capture_epoch
        })
    {
        return Err("missing read or unrelated tail evidence".into());
    }
    let audit = Audit::read(h, f).await?;
    let skips = check_duplicate(h, &mut events, f, packet, &audit).await?;
    let mut result = json!({
        "schema": "nexa-array-brain-result-v1", "id": clip.id, "wire_sha256":wire,
        "admitted": admitted, "reason": turn["reason"], "path": turn["path"],
        "failure": turn["code"], "clarification":clarification, "reads_requested": requested,
        "missing_read": requested > budget, "tail_checked": !requests.is_empty(),
        "playback":playback, "duplicate_skips":skips, "decision_ms":decision_ms,
    });
    audit.append(&mut result, clip)?;
    Ok((result, audit))
}
