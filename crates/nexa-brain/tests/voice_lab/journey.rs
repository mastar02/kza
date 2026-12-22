//! FJ1-R. Native capture and ordinary Brain in one test process. Commands
//! alone use the isolated recognizer. The rest of the house is a fixture.
#[path = "journey/array.rs"]
mod array;
#[path = "journey/house.rs"]
mod house;
#[path = "journey/input.rs"]
mod input;
#[path = "journey/links.rs"]
mod links;
#[path = "journey/primary_verifier.rs"]
mod primary_verifier;
#[path = "journey/tail_probe.rs"]
mod tail_probe;

use super::{Event, Harness, Result, configure, operator, prepare, v1};
use array::Rig;
use futures_util::StreamExt;
use input::{Case, Source, Trial};
use links::{Audio, Speech, Trace};
use nexa_brain::clients::{UdsMl, channel};
use nexa_household::Clock;
use nexa_proto::v1::ml_service_client::MlServiceClient;
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};
use std::{collections::HashSet, io::Write, sync::Arc, time::Duration};
use tokio::time::{Instant, sleep_until, timeout};

fn sha(data: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for b in digest(&SHA256, data).as_ref() {
        let _ = write!(out, "{b:02x}");
    }
    out
}

async fn review(h: &mut Harness) -> Result<String> {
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
        return Err("expected ordinary synthetic private dispatch".into());
    }
    Ok(state.revision)
}

async fn catalog(h: &mut Harness) -> Result<Value> {
    let c = h
        .client
        .get_home_catalog(v1::GetHomeCatalogRequest {
            actor: Some(super::actor(super::Role::Home, &[super::P::HomeRead])),
        })
        .await?
        .into_inner();
    let entities: Vec<_> = c
        .entities
        .iter()
        .map(|e| {
            json!({
                "id":e.entity_id,"state":e.state,"available":e.available,
                "brightness_pct":e.brightness_pct,"at":e.observed_at_unix_ms,
            })
        })
        .collect();
    Ok(
        json!({"stale":c.stale,"entities":entities,"age_ms":c.snapshot_age_ms,
        "valid_for_ms":c.valid_for_ms,"observed_ms":c.observed_at_unix_ms}),
    )
}

async fn receipts(h: &mut Harness) -> Result<Value> {
    let items = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(operator()),
            limit: 128,
        })
        .await?
        .into_inner()
        .receipts;
    if items.len() >= 128 {
        return Err("possible truncation of synthetic actions".into());
    }
    let mut receipts = Vec::new();
    let mut roots = Vec::new();
    for r in items {
        let effects: Vec<_> = r
            .effects
            .iter()
            .map(|e| {
                json!({
                    "entity_id":e.entity_id,"operation":e.operation,"status":e.status,
                })
            })
            .collect();
        receipts.push(json!({"entity_id":r.entity_id,"operation":r.operation,"status":r.status,"effects":effects}));
        roots.push(json!({"request_id":r.request_id,"at":r.completed_at_unix_ms}));
    }
    Ok(json!({"receipts":receipts,"roots":roots}))
}

#[derive(Default)]
struct Events {
    turns: HashSet<String>,
    accepted: HashSet<String>,
    ended: HashSet<String>,
}

impl Events {
    fn note(&mut self, trace: &Trace, event: v1::LiveRuntimeEvent) -> Result {
        let kind = event.kind();
        if !matches!(kind, Event::Turn | Event::Tts | Event::Wake) {
            return Ok(());
        }
        let body: Value = serde_json::from_str(&event.payload_json)?;
        let id = event.conversation_id;
        let key = if kind == Event::Turn {
            self.turns.insert(id.clone());
            if body["admitted"] == true {
                self.accepted.insert(id.clone());
            }
            "turn"
        } else if kind == Event::Tts {
            // Closing an observation is distinct from proving successful playback.
            if matches!(
                body["status"].as_str(),
                Some("completed" | "cancelled" | "unconfirmed")
            ) {
                self.ended.insert(id.clone());
            }
            "tts"
        } else {
            "wake"
        };
        trace.record(key,json!({"id":id,"room":event.room_id,"emitted_ms":event.emitted_at_unix_ms,"value":body}));
        Ok(())
    }

    fn observed(&self, commands: &[String]) -> bool {
        commands.iter().all(|id| self.turns.contains(id)) && self.accepted.is_subset(&self.ended)
    }
}

// Read concurrently with the native feed, including control replies and
// rejected turns. A grace period is never used as evidence of a success.
async fn listen(
    rig: &Rig,
    service: Arc<array::Service>,
    waves: array::Waves,
    trace: &Trace,
    mut stream: tonic::Streaming<v1::LiveRuntimeEvent>,
) -> Result<(Value, bool)> {
    let feed = rig.play(service, waves);
    tokio::pin!(feed);
    let mut events = Events::default();
    let report = loop {
        tokio::select! {
            result = &mut feed => break result?,
            next = stream.next()=>events.note(trace,next.ok_or("disconnected listener")??)?,
        }
    };
    trace.record("feed_end", Value::Null);
    let drain_timeout = drain(trace, events, stream).await?;
    Ok((report, drain_timeout))
}

async fn drain(
    trace: &Trace,
    mut events: Events,
    mut stream: impl futures_util::Stream<
        Item = std::result::Result<v1::LiveRuntimeEvent, tonic::Status>,
    > + Unpin,
) -> Result<bool> {
    let deadline = Instant::now() + Duration::from_secs(7);
    let mut grace = Instant::now() + Duration::from_millis(275);
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Ok(true);
        }
        // Replies neither restart the stream grace nor extend the deadline.
        // After grace, wait for a real event rather than polling a past timer.
        if now >= grace && trace.drained(&events)? {
            return Ok(false);
        }
        let by = if now < grace {
            grace.min(deadline)
        } else {
            deadline
        };
        tokio::select! {
            _ = sleep_until(by)=>{},
            _ = trace.reply(), if now >= grace => {},
            next = stream.next()=>{
                let ev=next.ok_or("disconnected at drain")??;
                if matches!(ev.kind(), Event::Turn|Event::Tts|Event::Wake) {
                    grace=Instant::now()+Duration::from_millis(275);
                }
                events.note(trace,ev)?;
            },
        }
    }
}

async fn run(source: &Source, rig: &Rig, case: &Case) -> Result<Value> {
    let waves = source.input(case)?;
    let house = house::LabHouse::start(&case.initial, &case.model, &case.fault).await?;
    let server = house.server();
    let service = array::service();
    let trace = Arc::new(Trace::default());
    let command = UdsMl(MlServiceClient::new(channel(&source.socket())));
    let mut h = Harness::start_clients(
        |cfg| configure(cfg, server),
        true,
        Vec::new(),
        true,
        1,
        |playback, mock| {
            (
                Arc::new(Audio {
                    service: service.clone(),
                    playback,
                    trace: trace.clone(),
                }),
                Arc::new(Speech {
                    command,
                    mock,
                    trace: trace.clone(),
                }),
            )
        },
    )
    .await?;
    prepare(&mut h).await?;
    let rev = review(&mut h).await?;
    let before = catalog(&mut h).await?;
    let stream = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    trace.ready().await?;
    let offset = h.clock.start_ticking()?;
    trace.start(offset)?;
    let origin = h.clock.now();
    let (audio, drain_timeout) = listen(rig, service, waves, &trace, stream).await?;
    let clock_ms = h.clock.now();
    let still_valid = rev == review(&mut h).await?;
    let after = catalog(&mut h).await?;
    let history = receipts(&mut h).await?;
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    let mut speech = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    let mut chunks = Vec::new();
    while let Ok(c) = played.try_recv() {
        chunks.push(json!({"id":c.playback_id,"zone":c.zone_id,"samples":c.pcm_f32le.len()/4,"end":c.is_final,"rate":c.sample_rate}));
    }
    let mut spoken = Vec::new();
    while let Ok(part) = speech.try_recv() {
        spoken.push(part);
    }
    Ok(json!({
        "schema":source.trial.schema(rig.schema()), "case":case,
        "origin_ms":origin, "offset_ms":offset, "end_ms":clock_ms,
        "consent_continuous":still_valid, "drain_timeout":drain_timeout,
        "audio":audio, "events":trace.finish()?,
        "speech":spoken, "chunks":chunks, "history":history,
        "catalog":{"before":before,"after":after}, "house":house.report().await?,
    }))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "FJ1-R, locally verified synthetic audio and temporary ASR only"]
async fn live_synthetic_house() -> Result {
    acquire(Trial::Ba1(array::Prefix::Original)).await
}

#[cfg(feature = "journey-late-prefix")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "LP5-B, locally verified synthetic audio and temporary ASR only"]
async fn live_synthetic_margin() -> Result {
    acquire(Trial::Ba1(array::Prefix::Margin)).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "VD54-J, sealed synthetic design adapter and temporary ASR only"]
async fn live_synthetic_voice_design() -> Result {
    acquire(Trial::VoiceDesign).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "FJ620, sealed IN614 synthetic waves and temporary ASR only"]
async fn live_synthetic_switch() -> Result {
    // The late-prefix comparison disables quiet context for Prefix::Original.
    if cfg!(feature = "journey-late-prefix") {
        return Err("IN614 requires ordinary quiet context".into());
    }
    acquire(Trial::Switch).await
}

#[test]
#[ignore = "FT69-O: fixed BA1 synthetic command clips and CPU Parakeet only"]
fn synthetic_primary_verifier() -> Result {
    primary_verifier::run()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "FT68: sealed BA1 audio and local CPU models only, no Brain or ASR socket"]
async fn live_synthetic_tails() -> Result {
    let source = Source::open_tails()?;
    let models = source.models()?;
    nexa_audiod::hw::onnx::init_cpu()?;
    let rig = Rig::open(&models, array::Prefix::Original)?;
    let mut out = source.output()?;
    for (i, case) in source.rows.iter().enumerate() {
        let wave = source.input(case)?;
        let row = timeout(Duration::from_secs(55), tail_probe::run(&rig, case, wave)).await??;
        serde_json::to_writer(&mut out, &row)?;
        out.write_all(b"\n")?;
        out.flush()?;
        println!("FJ1 complete {}", i + 1);
    }
    out.sync_all()?;
    Ok(())
}

async fn acquire(trial: Trial) -> Result {
    let source = Source::open(trial)?;
    let models = source.models()?;
    nexa_audiod::hw::onnx::init_cpu()?;
    let rig = Rig::open(&models, trial.prefix())?;
    let mut out = source.output()?;
    for (i, case) in source.rows.iter().enumerate() {
        let row = timeout(Duration::from_secs(55), run(&source, &rig, case)).await??;
        serde_json::to_writer(&mut out, &row)?;
        out.write_all(b"\n")?;
        out.flush()?;
        println!("FJ1 complete {}", i + 1);
    }
    out.sync_all()?;
    Ok(())
}

#[test]
fn completion_needs_a_matching_response_and_every_turn() -> Result {
    let mut events = Events::default();
    let trace = Trace::default();
    let record = |id: &str, event: Event, payload: Value| v1::LiveRuntimeEvent {
        conversation_id: id.into(),
        kind: event.into(),
        payload_json: payload.to_string(),
        ..Default::default()
    };
    let first = String::from("a");
    let one = std::slice::from_ref(&first);
    assert!(events.observed(&[]));
    assert!(!events.observed(one));
    events.note(&trace, record("a", Event::Turn, json!({"admitted":true})))?;
    events.note(&trace, record("a", Event::Tts, json!({"status":"started"})))?;
    events.note(
        &trace,
        record("b", Event::Tts, json!({"status":"completed"})),
    )?;
    events.note(&trace, record("a", Event::Tts, json!({"status":"unknown"})))?;
    assert!(!events.observed(one));
    events.note(
        &trace,
        record("a", Event::Tts, json!({"status":"cancelled"})),
    )?;
    assert!(events.observed(one));
    assert!(!events.observed(&["b".to_owned()]));
    assert!(!events.observed(&[first, "b".to_owned()]));
    assert_eq!(trace.finish()?.len(), 5);
    Ok(())
}

#[cfg(test)]
mod drain_tests {
    use super::*;
    use tokio::time::sleep;

    // No more stream events after a completed turn. Only the instrumented
    // service calls can make progress. This clock is independent of the
    // host timestamps in the trace.
    async fn observe(trace: &Trace) -> Result<(bool, Instant)> {
        let mut events = Events::default();
        for (kind, body) in [
            (Event::Turn, json!({"admitted":true})),
            (Event::Tts, json!({"status":"completed"})),
        ] {
            events.note(
                trace,
                v1::LiveRuntimeEvent {
                    conversation_id: "a".into(),
                    kind: kind.into(),
                    payload_json: body.to_string(),
                    ..Default::default()
                },
            )?;
        }
        let expired = drain(trace, events, futures_util::stream::pending()).await?;
        Ok((expired, Instant::now()))
    }

    #[tokio::test(start_paused = true)]
    async fn idle_or_early_reply_keeps_original_grace() -> Result {
        for early in [false, true] {
            let trace = Trace::default();
            let (result, grace) = tokio::join!(observe(&trace), async {
                let by = Instant::now() + Duration::from_millis(275);
                if early {
                    let start = trace.record("asr", json!({"samples":56320}));
                    sleep(Duration::from_millis(100)).await;
                    trace.record("asr_end", json!({"start":start}));
                }
                sleep_until(by).await;
                Instant::now()
            });
            assert_eq!(result?, (false, grace));
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn waits_for_padding_after_turn_without_another_stream_event() -> Result {
        let trace = Trace::default();
        let start = trace.record("asr", json!({"samples":56320}));
        let (result, end) = tokio::join!(observe(&trace), async {
            sleep(Duration::from_millis(430)).await;
            trace.record("asr_end", json!({"start":start}));
            Instant::now()
        });
        assert_eq!(result?, (false, end));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn late_rpc_cancelled_by_server_keeps_its_error() -> Result {
        let trace = Trace::default();
        let cancelled = tonic::Code::Cancelled as i32;
        let (result, end) = tokio::join!(observe(&trace), async {
            sleep(Duration::from_millis(225)).await;
            let start = trace.record("asr", json!({"samples":56320}));
            sleep(Duration::from_millis(225)).await;
            trace.record("asr_end", json!({"start":start,"error":cancelled}));
            Instant::now()
        });
        assert_eq!(result?, (false, end));
        let rows = trace.finish()?;
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[3]["body"], json!({"start":2,"error":cancelled}));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn reversed_replies_wait_for_the_last_tail() -> Result {
        let trace = Trace::default();
        let tail = trace.record("tail", json!({}));
        let asr = trace.record("asr", json!({}));
        let (result, end) = tokio::join!(observe(&trace), async {
            sleep(Duration::from_millis(300)).await;
            trace.record("asr_end", json!({"start":asr}));
            sleep(Duration::from_millis(120)).await;
            trace.record("tail_end", json!({"start":tail,"state":1,"error":null}));
            Instant::now()
        });
        assert_eq!(result?, (false, end));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn dropped_rpc_times_out_at_original_deadline_without_fabricating_a_reply() -> Result {
        let trace = Trace::default();
        let (result, deadline, ()) = tokio::join!(
            observe(&trace),
            async {
                sleep(Duration::from_secs(7)).await;
                Instant::now()
            },
            async {
                sleep(Duration::from_millis(200)).await;
                let lost = timeout(Duration::from_millis(120), async {
                    trace.record("asr", json!({"samples":56320}));
                    std::future::pending::<()>().await;
                })
                .await;
                assert!(lost.is_err());
            }
        );
        assert_eq!(result?, (true, deadline));
        let rows = trace.finish()?;
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[2]["event"], "asr");
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn replies_between_snapshot_and_wait_are_observable() -> Result {
        let trace = Trace::default();
        let events = Events::default();
        let a = trace.record("asr", json!({}));
        let b = trace.record("asr", json!({}));
        assert!(!trace.drained(&events)?);
        for start in [b, a] {
            trace.record("asr_end", json!({"start":start}));
        }
        // A single coalesced permit is enough to recheck both references.
        timeout(Duration::from_millis(10), trace.reply()).await?;
        assert!(trace.drained(&events)?);
        Ok(())
    }

    #[test]
    fn invalid_reference_cannot_cancel_out_another_call() -> Result {
        for (kind, body) in [
            ("asr_end", json!({"start":0})),  // duplicate
            ("tail_end", json!({"start":1})), // wrong RPC
            ("asr_end", json!({"start":4})),  // unknown start
            ("asr_end", json!({})),
        ] {
            let trace = Trace::default();
            let first = trace.record("asr", json!({}));
            trace.record("asr", json!({}));
            trace.record("asr_end", json!({"start":first}));
            assert!(!trace.drained(&Events::default())?);
            trace.record(kind, body);
            assert!(trace.drained(&Events::default()).is_err());
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn wake_during_rpc_preserves_stream_grace() -> Result {
        let trace = Trace::default();
        let start = trace.record("asr", json!({}));
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);
        let ((result, stopped), grace) = tokio::join!(
            async {
                (
                    drain(&trace, Events::default(), stream).await,
                    Instant::now(),
                )
            },
            async {
                sleep(Duration::from_millis(320)).await;
                assert!(
                    tx.send(Ok(v1::LiveRuntimeEvent {
                        kind: Event::Wake.into(),
                        payload_json: "{}".into(),
                        ..Default::default()
                    }))
                    .is_ok()
                );
                let by = Instant::now() + Duration::from_millis(275);
                sleep(Duration::from_millis(80)).await;
                trace.record("asr_end", json!({"start":start}));
                sleep_until(by).await;
                Instant::now()
            }
        );
        assert!(!result?);
        assert_eq!(stopped, grace);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn deadline_wins_even_if_reply_is_now_available() -> Result {
        let trace = Trace::default();
        let start = trace.record("asr", json!({}));
        let (at_deadline, result) = tokio::join!(
            biased;
            async {
                sleep(Duration::from_secs(7)).await;
                trace.record("asr_end", json!({"start":start}));
                Instant::now()
            },
            observe(&trace)
        );
        assert_eq!(result?, (true, at_deadline));
        Ok(())
    }
}
