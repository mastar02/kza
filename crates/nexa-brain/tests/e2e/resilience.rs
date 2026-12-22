//! Synthetic UDS + loopback HA only. With no HA state stream, a POST is
//! accepted, never proof of a state transition. Wall times are observations.
//! Run both subsets with --nocapture to collect NEXA_RESILIENCE JSON lines.
//! cargo test --locked -p nexa-brain --test e2e -- resilience:: --nocapture
//! cargo test --locked -p nexa-brain --test e2e -- resilience:: --ignored --nocapture

use super::*;
use std::{sync::Arc, time::Instant};
use support::PlaybackStop;

#[path = "resilience/backpressure.rs"]
mod backpressure;
#[path = "resilience/replacement.rs"]
mod replacement;

const ON: &str = "Nexa, prendé la luz del living";
const OFF: &str = "Nexa, apagá la luz del living";
const ACCEPTED: &str = "Mandé la orden.";
type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

#[derive(Debug, Default, PartialEq, Eq, serde::Serialize)]
struct Counts {
    admitted: usize,
    failed: usize,
    full: usize,
    duplicate: usize,
    expired: usize,
    rejected: usize,
    invalid: usize,
    stale: usize,
    disconnects: usize,
    subscribe_failures: usize,
}

async fn until(h: &mut Harness, ready: impl Fn(&Counts) -> bool) -> Result<Counts> {
    wait_for_stream(h, "voice_stream=connected", ready).await
}

async fn wait_for_stream(
    h: &mut Harness,
    stream: &str,
    ready: impl Fn(&Counts) -> bool,
) -> Result<Counts> {
    let start = Instant::now();
    loop {
        let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
        let count = |key: &str| {
            detail
                .split("; ")
                .filter_map(|pair| pair.split_once('='))
                .find_map(|(k, v)| (k == key).then_some(v))
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or_else(|| panic!("missing {key} in {detail}"))
        };
        let counts = Counts {
            admitted: count("voice_admitted"),
            failed: count("voice_failed"),
            full: count("queue_full"),
            duplicate: count("duplicate_captures"),
            expired: count("expired_followups"),
            rejected: count("voice_rejected"),
            invalid: count("invalid_audio"),
            stale: count("stale_captures"),
            disconnects: count("stream_losses"),
            subscribe_failures: count("subscribe_failures"),
        };
        if ready(&counts) && detail.contains(stream) {
            return Ok(counts);
        }
        assert!(
            start.elapsed() < Duration::from_secs(25),
            "no progress: {detail}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[derive(Default)]
struct Trial {
    sent: usize,
}

impl Trial {
    async fn send(
        &mut self,
        h: &Harness,
        room: &str,
        id: &str,
        text: &str,
        kind: Kind,
    ) -> Result<Instant> {
        let start = Instant::now();
        let score = if kind == Kind::Command { 0.98 } else { 0.0 };
        h.capture_from(room, id, text, kind, score, "").await?;
        self.sent += 1;
        Ok(start)
    }

    fn report(
        &self,
        name: &str,
        c: Counts,
        expected: Counts,
        after_admission: usize,
        observations: Value,
    ) {
        // A failed receipt after admission counts as a failure of the same
        // capture. Adding both counters would hide a lost capture.
        let accounted = c.admitted
            + c.rejected
            + c.full
            + c.duplicate
            + c.expired
            + c.invalid
            + c.stale
            + (c.failed - after_admission);
        println!(
            "NEXA_RESILIENCE {}",
            json!({
                "scenario":name, "submitted":self.sent, "counts":c,
                "post_admission_failures":after_admission,
                "unaccounted":self.sent.saturating_sub(accounted),
                "overcounted":accounted.saturating_sub(self.sent),
                "observations":observations,
            })
        );
        assert_eq!(accounted, self.sent);
        assert_eq!(c, expected);
    }
}

async fn subscribe(h: &mut Harness) -> Result<Events> {
    Ok(h.client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::ConversationsRead, P::DiagnosticsRead],
            )),
        })
        .await?
        .into_inner())
}

async fn tts(events: &mut Events, id: &str, expected: &str) -> Result {
    let e = event(events, Event::Tts, id).await?;
    assert_eq!(
        serde_json::from_str::<Value>(&e.payload_json)?["status"],
        expected,
        "{id}"
    );
    Ok(())
}

async fn drain(
    h: &mut Harness,
    events: &mut Events,
    id: &str,
    zone: &str,
    frames: usize,
) -> Result {
    let chunks = h.playback().await?;
    assert_eq!(chunks.len(), frames + 1);
    assert!(
        chunks
            .iter()
            .all(|c| c.zone_id == zone && c.playback_id == chunks[0].playback_id)
    );
    assert!(
        chunks[..frames]
            .iter()
            .all(|c| c.pcm_f32le == 0.25_f32.to_le_bytes())
    );
    assert!(chunks[frames].pcm_f32le.is_empty());
    tts(events, id, "completed").await
}

async fn action(h: &mut Harness, events: &mut Events, id: &str, zone: &str) -> Result {
    assert_eq!(receive(&mut h.spoken).await?, ACCEPTED);
    tts(events, id, "started").await?;
    drain(h, events, id, zone, 1).await
}

async fn house() -> MockServer {
    let ha = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/states/light.grupo_living"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "entity_id":"light.grupo_living", "state":"off", "attributes":{}
        })))
        .mount(&ha)
        .await;
    for op in ["turn_on", "turn_off"] {
        Mock::given(method("POST"))
            .and(path(format!("/api/services/light/{op}")))
            .and(body_json(json!({"entity_id":"light.grupo_living"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&ha)
            .await;
    }
    ha
}

async fn boot(ha: &MockServer, state: &std::path::Path) -> Result<Harness> {
    Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.memory.ambient_enabled = false;
            cfg.core.paths.data_dir = state.to_owned();
        },
        true,
    )
    .await
}

async fn receipts(h: &mut Harness, expected: usize) -> Result {
    let rows = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            limit: 20,
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(rows.len(), expected);
    let mut ids = std::collections::HashSet::new();
    for row in rows {
        assert_eq!(row.status, "accepted");
        assert_eq!(row.entity_id, "light.grupo_living");
        assert!(!row.request_id.is_empty() && ids.insert(row.request_id));
    }
    Ok(())
}

async fn posts(ha: &MockServer) -> Result<Vec<String>> {
    let mut order = Vec::new();
    for req in ha
        .received_requests()
        .await
        .ok_or("request recording disabled")?
    {
        if req.method.as_str() == "POST" {
            assert_eq!(
                req.body_json::<Value>()?,
                json!({"entity_id":"light.grupo_living"})
            );
            order.push(
                req.url
                    .path()
                    .strip_prefix("/api/services/light/")
                    .ok_or("unexpected POST")?
                    .to_owned(),
            );
        }
    }
    Ok(order)
}

async fn finish(mut h: Harness, events: Events) -> Result {
    drop(events);
    assert!(h.spoken.try_recv().is_err());
    assert!(h.played.try_recv().is_err());
    assert!(h.cancelled.try_recv().is_err());
    assert!(h.queries.try_recv().is_err());
    h.stop().await
}

#[tokio::test]
#[ignore = "waits for the real STT admission deadline"]
async fn failed_and_overflowed_captures_cannot_be_resubmitted_after_stt_recovers() -> Result {
    const BURST: usize = 8;
    let ha = house().await;
    let state = tempfile::tempdir_in("/tmp")?;
    let mut h = boot(&ha, state.path()).await?;
    let mut events = subscribe(&mut h).await?;
    let mut trial = Trial::default();

    let blocked = trial
        .send(
            &h,
            "living",
            "stuck",
            "__stall_transcription__",
            Kind::Command,
        )
        .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    trial
        .send(
            &h,
            "living",
            "queued",
            "__stall_transcription__",
            Kind::Command,
        )
        .await?;
    let overflow: Vec<_> = (0..BURST).map(|n| format!("overflow-{n}")).collect();
    for id in &overflow {
        trial.send(&h, "living", id, ON, Kind::Command).await?;
    }
    let other = trial
        .send(&h, "hall", "unblocked", OFF, Kind::Command)
        .await?;
    action(&mut h, &mut events, "unblocked", "zone_hall").await?;
    let independent_ms = other.elapsed().as_millis();
    let busy = until(&mut h, |_| true).await?;
    assert_eq!(busy.full, BURST);
    assert_eq!(
        busy.failed, 0,
        "the other room must finish before STT recovery"
    );
    until(&mut h, |c| c.failed >= 2).await?;
    let deadline_ms = blocked.elapsed().as_millis();
    assert_eq!(posts(&ha).await?, ["turn_off"]);

    // Retrying with a valid transcript and a different room must not turn
    // a previously failed or discarded ID into an executable command.
    for id in ["stuck", "queued"]
        .into_iter()
        .chain(overflow.iter().map(String::as_str))
    {
        trial.send(&h, "hall", id, ON, Kind::Command).await?;
    }
    until(&mut h, |c| c.duplicate >= BURST + 2).await?;
    let recovered = trial.send(&h, "living", "fresh", ON, Kind::Command).await?;
    action(&mut h, &mut events, "fresh", "zone_living").await?;
    let recovery_ms = recovered.elapsed().as_millis();
    let counts = until(&mut h, |_| true).await?;
    receipts(&mut h, 2).await?;
    finish(h, events).await?;
    let order = posts(&ha).await?;
    trial.report(
        "stt_overflow",
        counts,
        Counts {
            admitted: 2,
            failed: 2,
            full: BURST,
            duplicate: BURST + 2,
            ..Default::default()
        },
        0,
        json!({
            "post_order":order, "independent_ms":independent_ms,
            "observed_deadline_ms":deadline_ms, "fresh_ms":recovery_ms,
        }),
    );
    assert_eq!(order, ["turn_off", "turn_on"]);
    Ok(())
}

#[tokio::test]
async fn bad_playback_receipt_and_recapture_after_reconnect_do_not_repeat_an_effect() -> Result {
    let ha = house().await;
    let state = tempfile::tempdir_in("/tmp")?;
    let mut h = boot(&ha, state.path()).await?;
    let mut events = subscribe(&mut h).await?;
    let mut trial = Trial::default();

    // The fake audio server sends the first frame to the test, then locks
    // next_stop before acknowledging it. No delay is needed to hold the RPC.
    let mut gate = Arc::clone(&h.next_stop).lock_owned().await;
    let sent = trial.send(&h, "living", "paid", ON, Kind::Command).await?;
    assert_eq!(receive(&mut h.spoken).await?, ACCEPTED);
    tts(&mut events, "paid", "started").await?;
    let first = receive(&mut h.played).await?;
    assert!(!first.is_final);
    let first_frame_ms = sent.elapsed().as_millis();
    assert_eq!(posts(&ha).await?, ["turn_on"]);
    trial.send(&h, "hall", "paid", OFF, Kind::Command).await?;
    until(&mut h, |c| c.duplicate >= 1).await?;
    *gate = Some(PlaybackStop::WrongId);
    drop(gate);
    tts(&mut events, "paid", "unconfirmed").await?;
    assert_eq!(
        receive(&mut h.cancelled).await?.barge_in_token,
        first.barge_in_token
    );
    until(&mut h, |c| c.failed >= 1).await?;
    receipts(&mut h, 1).await?;

    let cut = Instant::now();
    h.interrupt_and_stall_audio().await?;
    until(&mut h, |c| c.disconnects >= 1).await?;
    let reconnect_ms = cut.elapsed().as_millis();
    trial.send(&h, "hall", "paid", ON, Kind::Command).await?;
    trial
        .send(&h, "living", "late", "Apagá la luz", Kind::FollowUp)
        .await?;
    trial.send(&h, "cocina", "late", OFF, Kind::Command).await?;
    until(&mut h, |c| c.duplicate >= 3 && c.expired >= 1).await?;
    assert_eq!(posts(&ha).await?, ["turn_on"]);

    let recovered = trial
        .send(&h, "living", "fresh", OFF, Kind::Command)
        .await?;
    action(&mut h, &mut events, "fresh", "zone_living").await?;
    let recovery_ms = recovered.elapsed().as_millis();
    let counts = until(&mut h, |_| true).await?;
    receipts(&mut h, 2).await?;
    finish(h, events).await?;
    let order = posts(&ha).await?;
    trial.report(
        "receipt_then_reconnect",
        counts,
        Counts {
            admitted: 2,
            failed: 1,
            duplicate: 3,
            expired: 1,
            disconnects: 1,
            subscribe_failures: 1,
            ..Default::default()
        },
        1,
        json!({
            "post_order":order, "first_frame_ms":first_frame_ms,
            "reconnect_ms":reconnect_ms, "fresh_ms":recovery_ms,
        }),
    );
    assert_eq!(order, ["turn_on", "turn_off"]);
    Ok(())
}

#[tokio::test]
async fn two_runtimes_cannot_subscribe_as_the_same_household_at_once() -> Result {
    let ha = house().await;
    let state = tempfile::tempdir_in("/tmp")?;
    let mut first = boot(&ha, state.path()).await?;
    let mut events = subscribe(&mut first).await?;
    until(&mut first, |_| true).await?;

    // Each boot has independent runtime sockets. Even if two live clients
    // could both receive the broadcast, only the household lock owner may
    // finish opening a brain and start voice processing for that state.
    let error = match boot(&ha, state.path()).await {
        Ok(second) => {
            second.stop().await?;
            return Err("two live brains opened the same household".into());
        }
        Err(error) => error,
    };
    assert_eq!(
        error
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind),
        Some(std::io::ErrorKind::WouldBlock),
        "unexpected startup error: {error}"
    );
    assert!(posts(&ha).await?.is_empty());
    first
        .capture_from("living", "unique", ON, Kind::Command, 0.98, "")
        .await?;
    action(&mut first, &mut events, "unique", "zone_living").await?;
    receipts(&mut first, 1).await?;
    finish(first, events).await?;
    assert_eq!(posts(&ha).await?, ["turn_on"]);
    Ok(())
}

#[tokio::test]
async fn a_followup_from_a_previous_instance_expires_even_with_the_same_state_and_clock() -> Result
{
    let ha = house().await;
    let state = tempfile::tempdir_in("/tmp")?;
    let mut h = boot(&ha, state.path()).await?;
    let mut events = subscribe(&mut h).await?;
    h.capture_from(
        "living",
        "parent",
        "Nexa, qué hora es",
        Kind::Command,
        0.98,
        "",
    )
    .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    tts(&mut events, "parent", "started").await?;
    drain(&mut h, &mut events, "parent", "zone_living", 1).await?;
    assert_eq!(until(&mut h, |_| true).await?.admitted, 1);
    finish(h, events).await?;

    // No simulated time advances. Only the lifetime of the brain changes.
    // This covers loss of follow-up authority, not cross-process dedup of
    // fresh primary captures: the consumed-ID table is in memory.
    let start = Instant::now();
    let mut h = boot(&ha, state.path()).await?;
    let mut events = subscribe(&mut h).await?;
    let restart_ms = start.elapsed().as_millis();
    let mut trial = Trial::default();
    h.capture_clip(
        "Prendé la luz",
        v1::AudioUtterance {
            utterance_id: "orphan".into(),
            room_id: "living".into(),
            follow_up_of: "parent".into(),
            kind: Kind::FollowUp.into(),
            ..Default::default()
        },
    )
    .await?;
    trial.sent += 1;
    trial.send(&h, "hall", "orphan", OFF, Kind::Command).await?;
    until(&mut h, |c| c.expired >= 1 && c.duplicate >= 1).await?;
    assert!(h.modes.try_recv().is_err());
    assert!(posts(&ha).await?.is_empty());
    let recovered = trial.send(&h, "living", "fresh", ON, Kind::Command).await?;
    action(&mut h, &mut events, "fresh", "zone_living").await?;
    let recovery_ms = recovered.elapsed().as_millis();
    let counts = until(&mut h, |_| true).await?;
    receipts(&mut h, 1).await?;
    finish(h, events).await?;
    let order = posts(&ha).await?;
    trial.report(
        "after_restart",
        counts,
        Counts {
            admitted: 1,
            expired: 1,
            duplicate: 1,
            ..Default::default()
        },
        0,
        json!({"post_order":order, "restart_ms":restart_ms, "fresh_ms":recovery_ms}),
    );
    assert_eq!(order, ["turn_on"]);
    Ok(())
}

#[tokio::test]
#[ignore = "waits for the real audio subscription deadline"]
async fn primary_captures_that_age_out_in_the_audio_backlog_are_dropped_before_stt() -> Result {
    const TTL_SECONDS: i64 = 75;
    let ha = house().await;
    let state = tempfile::tempdir_in("/tmp")?;
    let mut h = boot(&ha, state.path()).await?;
    let mut events = subscribe(&mut h).await?;
    let mut trial = Trial::default();
    until(&mut h, |_| true).await?;

    let cut = Instant::now();
    h.interrupt_and_stall_audio().await?;
    wait_for_stream(&mut h, "voice_stream=offline", |c| c.disconnects >= 1).await?;
    // Queue two clear, named primary commands in the disconnected audio
    // source. Advance only the synthetic clock, to the exact freshness
    // boundary. There is no prior turn, duplicate ID or missing wake.
    trial.send(&h, "hall", "oldest", ON, Kind::Command).await?;
    h.clock.advance(1);
    trial
        .send(&h, "living", "boundary", OFF, Kind::Command)
        .await?;
    h.clock.advance(TTL_SECONDS);
    until(&mut h, |c| c.stale >= 2).await?;
    let backlog_ms = cut.elapsed().as_millis();
    assert!(h.modes.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err());
    assert!(posts(&ha).await?.is_empty());
    receipts(&mut h, 0).await?;

    let recovered = trial.send(&h, "living", "fresh", ON, Kind::Command).await?;
    action(&mut h, &mut events, "fresh", "zone_living").await?;
    let recovery_ms = recovered.elapsed().as_millis();
    let counts = until(&mut h, |_| true).await?;
    receipts(&mut h, 1).await?;
    finish(h, events).await?;
    let order = posts(&ha).await?;
    trial.report(
        "expired_backlog",
        counts,
        Counts {
            admitted: 1,
            stale: 2,
            disconnects: 1,
            subscribe_failures: 1,
            ..Default::default()
        },
        0,
        json!({
            "post_order":order, "simulated_capture_ages_s":[TTL_SECONDS + 1, TTL_SECONDS],
            "cut_to_drop_ms":backlog_ms, "fresh_ms":recovery_ms
        }),
    );
    assert_eq!(order, ["turn_on"]);
    Ok(())
}
