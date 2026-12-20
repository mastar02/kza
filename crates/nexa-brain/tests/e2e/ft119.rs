//! FT119-C. Stop the synthetic speaker with a full queue, then check the
//! incoming switch on both sides of the two distinct cancellation deadlines.
use super::*;
use futures_util::StreamExt;
use nexa_brain::clients::{AudioClient, StreamOf, UdsAudio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use tokio::sync::{Mutex, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;

type Rpc<T> = std::result::Result<T, Status>;
const FRAMES: u32 = 24;
const BEFORE: Duration = Duration::from_millis(349);
const CROSS: Duration = Duration::from_millis(2);
const ROOMS: [(&str, &str, &str); 2] = [
    ("living", "light.test_a", "el living"),
    ("cocina", "light.test_b", "la cocina"),
];

#[derive(Debug)]
struct First {
    close: bool,
    ready: oneshot::Sender<v1::PlayAudioChunk>,
    receipt: oneshot::Receiver<()>,
}

#[derive(Debug)]
struct Audio {
    inner: UdsAudio,
    first: Mutex<Option<First>>,
    ack: Mutex<Option<oneshot::Receiver<()>>>,
}

#[tonic::async_trait]
impl AudioClient for Audio {
    async fn wait_for_command_tail(
        &self,
        req: v1::WaitForCommandTailRequest,
    ) -> Rpc<v1::CommandTailResult> {
        self.inner.wait_for_command_tail(req).await
    }

    async fn subscribe(&self, ambient: bool) -> Rpc<StreamOf<Rpc<v1::AudioUtterance>>> {
        self.inner.subscribe(ambient).await
    }

    async fn cancel(&self, req: v1::CancelPlaybackRequest) -> Rpc<()> {
        self.inner.cancel(req).await?;
        let ack = self
            .ack
            .lock()
            .await
            .take()
            .ok_or_else(|| Status::internal("duplicate stop"))?;
        ack.await.map_err(|_| Status::cancelled("test ended"))
    }

    async fn play(
        &self,
        mut chunks: ReceiverStream<v1::PlayAudioChunk>,
    ) -> Rpc<v1::PlayAudioReceipt> {
        let first = self.first.lock().await.take();
        let Some(gate) = first else {
            return self.inner.play(chunks).await;
        };
        let chunk = chunks
            .next()
            .await
            .ok_or_else(|| Status::internal("empty playback"))?;
        let playback_id = chunk.playback_id.clone();
        // A reserved permit can exhaust capacity with only seven frames queued.
        while chunks.as_ref().len() < chunks.as_ref().max_capacity() {
            tokio::task::yield_now().await;
        }
        assert_eq!(chunks.as_ref().len(), 8);
        // Either keep the producer blocked or close the request body before
        // sending a receipt. Never forward the old stream to the second player.
        let _held = (!gate.close).then_some(chunks);
        gate.ready
            .send(chunk)
            .map_err(|_| Status::cancelled("test ended"))?;
        gate.receipt
            .await
            .map_err(|_| Status::cancelled("test ended"))?;
        Ok(v1::PlayAudioReceipt {
            playback_id,
            interrupted_by_barge_in: true,
            ..Default::default()
        })
    }
}

struct House {
    server: MockServer,
    lamps: Arc<[AtomicBool; 2]>,
}

impl House {
    async fn start() -> Self {
        let server = MockServer::start().await;
        let lamps = Arc::new([const { AtomicBool::new(true) }; 2]);
        let state = lamps.clone();
        Mock::given(method("GET"))
            .respond_with(move |r: &wiremock::Request| {
                let rows: Vec<_> = ROOMS
                    .iter()
                    .zip(state.iter())
                    .map(|((_, id, _), lamp)| {
                        let state = if lamp.load(Ordering::SeqCst) {
                            "on"
                        } else {
                            "off"
                        };
                        json!({"entity_id":id,"state":state,"attributes":{}})
                    })
                    .collect();
                let response = ResponseTemplate::new(200);
                match r.url.path() {
                    "/api/states" => response.set_body_json(rows),
                    p => rows
                        .into_iter()
                        .find(|row| p.strip_prefix("/api/states/") == row["entity_id"].as_str())
                        .map_or_else(
                            || ResponseTemplate::new(404),
                            |row| response.set_body_json(row),
                        ),
                }
            })
            .mount(&server)
            .await;
        for (i, (_, id, _)) in ROOMS.iter().enumerate() {
            let state = lamps.clone();
            Mock::given(method("POST"))
                .and(path("/api/services/light/turn_off"))
                .and(header("authorization", "Bearer ha-test-token"))
                .and(body_json(json!({"entity_id":id})))
                .respond_with(move |_: &wiremock::Request| {
                    state[i].store(false, Ordering::SeqCst);
                    ResponseTemplate::new(200).set_body_json(json!([]))
                })
                .mount(&server)
                .await;
        }
        Self { server, lamps }
    }

    async fn harness(&self, first: First, ack: oneshot::Receiver<()>) -> Result<Harness> {
        let mut h = Harness::start_options(
            |cfg| {
                let url = self.server.uri();
                cfg.core.home_assistant.url = url.clone();
                cfg.core.llm.fast_router_url = format!("{url}/fast/v1");
                cfg.core.llm.cloud_gateway_url = format!("{url}/cloud/v1");
                cfg.core.home_assistant.full_refresh_interval_s = 60;
                cfg.core.audio.wake_threshold = 0.4;
                cfg.ha_controls.entities.clear();
                for (key, id, _) in ROOMS {
                    let Some(room) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == key) else {
                        panic!("missing fixture room")
                    };
                    room.default_light = Some(id.into());
                    cfg.ha_controls
                        .entities
                        .insert(id.into(), vec!["turn_off".into()]);
                }
            },
            true,
            Vec::new(),
            true,
            FRAMES,
            |inner| {
                Arc::new(Audio {
                    inner,
                    first: Mutex::new(Some(first)),
                    ack: Mutex::new(Some(ack)),
                })
            },
        )
        .await?;
        private_review::private_mode(&mut h, true).await?;
        tokio::time::timeout(Duration::from_secs(5), async {
            while h
                .client
                .get_home_catalog(v1::GetHomeCatalogRequest {
                    actor: Some(actor(Role::Home, &[P::HomeRead, P::HomeControl])),
                })
                .await?
                .into_inner()
                .stale
            {
                tokio::task::yield_now().await;
            }
            Ok::<_, Status>(())
        })
        .await??;
        Ok(h)
    }

    async fn wait_for_dispatch(&self, target: usize) {
        while self.lamps[target].load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    }

    async fn check(&self, h: &mut Harness, target: Option<usize>) -> Result {
        let rows = h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
                limit: 10,
            })
            .await?
            .into_inner()
            .receipts;
        let requests = self
            .server
            .received_requests()
            .await
            .ok_or("missing journal")?;
        let posts: Vec<_> = requests
            .iter()
            .enumerate()
            .filter(|(_, req)| req.method.as_str() == "POST")
            .collect();
        assert_eq!(posts.len(), usize::from(target.is_some()));
        assert_eq!(rows.len(), posts.len());
        for (i, lamp) in self.lamps.iter().enumerate() {
            assert_eq!(lamp.load(Ordering::SeqCst), target != Some(i));
        }
        if let Some(i) = target {
            let id = ROOMS[i].1;
            let row = &rows[0];
            assert_eq!(row.entity_id, id);
            assert_eq!(row.operation, "turn_off");
            assert_eq!(row.status, "confirmed");
            assert_eq!(row.effects.len(), 1);
            assert_eq!(row.effects[0].entity_id, id);
            assert_eq!(row.effects[0].operation, "turn_off");
            assert_eq!(row.effects[0].status, "confirmed");
            assert!(
                requests[posts[0].0 + 1..]
                    .iter()
                    .any(|req| req.method.as_str() == "GET"
                        && req.url.path() == format!("/api/states/{id}"))
            );
        }
        Ok(())
    }
}

fn command(id: &str, room: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: id.into(),
        room_id: room.into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        uncontested_wake: true,
        capture_epoch: 7,
        ..Default::default()
    }
}

type Events = tonic::Streaming<v1::LiveRuntimeEvent>;
async fn events(h: &mut Harness) -> Result<Events> {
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

async fn status(stream: &mut Events, id: &str, expected: &str) -> Result {
    let msg = event(stream, Event::Tts, id).await?;
    assert_eq!(
        serde_json::from_str::<Value>(&msg.payload_json)?["status"],
        expected
    );
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Order {
    CommandFirst,
    CommandInGrace,
    ReceiptFirst,
    LateSwitch,
    MissingReceipt,
    OtherRoom,
}

async fn run(order: Order) -> Result {
    let house = House::start().await;
    let (ready, full) = oneshot::channel();
    let (mut release, receipt) = oneshot::channel();
    let (mut answer, ack) = oneshot::channel();
    let first = First {
        close: order != Order::CommandFirst,
        ready,
        receipt,
    };
    let mut h = house.harness(first, ack).await?;
    let mut old = events(&mut h).await?;
    let mut new = events(&mut h).await?;
    let target = usize::from(order == Order::OtherRoom);
    let (room, _, name) = ROOMS[target];
    h.tail.answer("off", v1::CommandTailState::Quiet).await;
    tokio::time::pause();
    let phase = std::cell::Cell::new("old capture");
    let exercise = async {
        h.capture_clip("Nexa, ¿qué hora es?", command("old", "living"))
            .await?;
        phase.set("queue full");
        let prior = full.await?;
        assert!(!prior.is_final);
        assert_eq!(prior.zone_id, "zone_living");
        assert_eq!(prior.barge_in_token, prior.playback_id);
        assert!(receive(&mut h.spoken).await?.starts_with("Son las"));
        phase.set("first playback");
        status(&mut old, "old", "started").await?;
        house.check(&mut h, None).await?;

        h.clock.advance(3);
        let command_first = matches!(order, Order::CommandFirst | Order::CommandInGrace);
        if matches!(order, Order::MissingReceipt | Order::CommandInGrace) {
            // PlayAudioStream's early-close timer is still live. In one
            // case the switch beats it, in the other the timer expires.
            tokio::time::advance(BEFORE).await;
            assert!(!release.is_closed());
            assert!(h.cancelled.try_recv().is_err());
        }
        if command_first || order == Order::MissingReceipt {
            if command_first {
                h.capture_clip("Nexa, apagá la luz", command("off", room))
                    .await?;
            } else {
                tokio::time::advance(CROSS).await;
            }
            phase.set("old playback closed");
            release.closed().await;
            assert!(release.send(()).is_err());
            if !command_first {
                status(&mut old, "old", "unconfirmed").await?;
            }
        } else {
            release.send(()).map_err(|_| "premature playback close")?;
            status(&mut old, "old", "cancelled").await?;
        }
        phase.set("cancel requested");
        let stop = receive(&mut h.cancelled).await?;
        assert_eq!(stop.barge_in_token, prior.playback_id);
        assert_eq!(stop.zone_id, prior.zone_id);
        let cancel_at = tokio::time::Instant::now();
        if order == Order::LateSwitch {
            tokio::time::advance(BEFORE).await;
        }
        if !command_first {
            h.capture_clip("Nexa, apagá la luz", command("off", room))
                .await?;
        }
        phase.set("off event");
        let msg = event(&mut new, Event::Turn, "off").await?;
        let turn: Value = serde_json::from_str(&msg.payload_json)?;
        assert_eq!(msg.room_id, room);
        assert_eq!(turn["admitted"], true);
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        assert_eq!(
            h.tail.requests.lock().await.as_slice(),
            [v1::WaitForCommandTailRequest {
                utterance_id: "off".into(),
                room_id: room.into(),
                capture_epoch: 7
            }]
        );

        if order == Order::OtherRoom {
            phase.set("other room dispatch");
            house.wait_for_dispatch(target).await;
        }
        if order != Order::LateSwitch {
            tokio::time::advance(BEFORE).await;
        }
        assert_eq!(cancel_at.elapsed(), BEFORE);
        assert!(!answer.is_closed());
        if order != Order::OtherRoom {
            phase.set("awaiting shared stop");
            house.check(&mut h, None).await?;
            assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
        }
        if matches!(
            order,
            Order::CommandFirst | Order::LateSwitch | Order::MissingReceipt
        ) {
            // A late switch inherits the original cancellation deadline.
            // A second 350 ms wait would never finish on this frozen clock.
            phase.set("stop ACK expired");
            tokio::time::advance(CROSS).await;
            answer.closed().await;
            assert!(answer.send(()).is_err());
        } else {
            answer.send(()).map_err(|_| "premature cancel timeout")?;
        }
        if command_first {
            status(&mut old, "old", "cancelled").await?;
        }
        if order == Order::MissingReceipt {
            phase.set("old failure");
            let failure = event(&mut old, Event::Turn, "old").await?;
            let error: Value = serde_json::from_str(&failure.payload_json)?;
            assert_eq!(error["status"], "failed");
            assert_eq!(error["code"], "DeadlineExceeded");
        }
        // Observe the actual POST before resuming time for the independent
        // HA confirmation grace period. The other room already sent its POST.
        phase.set("switch dispatch");
        house.wait_for_dispatch(target).await;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(prior.playback_id)
    };
    // Keep the current-thread reactor runnable while local sockets drain.
    // Only explicit advances move Tokio deadlines. Wall time guards deadlock.
    let watchdog = async {
        let start = std::time::Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            tokio::task::yield_now().await;
        }
    };
    let result = tokio::select! {
        result = exercise => result,
        () = watchdog => Err(phase.get().into()),
    };
    tokio::time::resume();
    let prior_id = result?;
    status(&mut new, "off", "started").await?;
    status(&mut new, "off", "completed").await?;
    assert_eq!(
        receive(&mut h.spoken).await?,
        format!("Luz apagada en {name}.")
    );

    let frames = h.playback().await?;
    assert_eq!(frames.len(), FRAMES as usize + 1);
    assert_ne!(frames[0].playback_id, prior_id);
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.playback_id, frames[0].playback_id);
        assert_eq!(frame.zone_id, format!("zone_{room}"));
        assert_eq!(frame.is_final, i == FRAMES as usize);
    }
    let failures = usize::from(order == Order::MissingReceipt);

    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(health.detail.contains(&format!("voice_failed={failures};")));
    house.check(&mut h, Some(target)).await?;
    assert!(h.cancelled.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    drop((old, new));
    h.stop().await
}

#[tokio::test]
async fn incoming_off_preempts_full_queue_and_survives_missing_cancel_ack() -> Result {
    run(Order::CommandFirst).await
}

#[tokio::test]
async fn interrupted_receipt_then_local_off_waits_for_shared_ack() -> Result {
    run(Order::ReceiptFirst).await
}

#[tokio::test]
async fn both_deadlines_expire_but_only_old_speech_fails() -> Result {
    run(Order::MissingReceipt).await
}

#[tokio::test]
async fn interrupted_speaker_does_not_hold_another_rooms_switch() -> Result {
    run(Order::OtherRoom).await
}

#[tokio::test]
async fn switch_inside_the_early_close_grace_preempts_a_missing_receipt() -> Result {
    run(Order::CommandInGrace).await
}

#[tokio::test]
async fn switch_at_349_ms_cannot_restart_the_stop_deadline() -> Result {
    run(Order::LateSwitch).await
}
