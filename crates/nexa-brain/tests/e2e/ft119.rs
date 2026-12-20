//! FT119-C. Stop the synthetic speaker with a full queue, then check the
//! incoming switch on both sides of the two distinct cancellation deadlines.
use super::*;
use futures_util::{FutureExt, StreamExt};
use nexa_brain::clients::{AudioClient, StreamOf, UdsAudio};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::{
    sync::{Mutex, Notify, oneshot},
    time::Instant,
};
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;

type Rpc<T> = std::result::Result<T, Status>;
const FRAMES: u32 = 24;
// FT119 deliberately saturates the eight-slot request body in tts::play_speech.
const QUEUED: usize = 8;
const AUTH: &str = "Bearer ha-test-token";
const SERVICE: &str = "/api/services/light/turn_off";
const BEFORE: Duration = Duration::from_millis(349);
const CROSS: Duration = Duration::from_millis(2);
const ROOMS: [(&str, &str, &str); 2] = [
    ("living", "light.test_a", "el living"),
    ("cocina", "light.test_b", "la cocina"),
];

#[derive(Debug)]
struct First {
    close: bool,
    ready: oneshot::Sender<Rpc<(String, Instant)>>,
    receipt: oneshot::Receiver<()>,
}

#[derive(Debug, Default)]
struct Progress {
    snapshot: Notify,
    attempts: AtomicUsize,
    entered: OnceLock<Instant>,
    waiting: Notify,
    settled: Notify,
    finished: OnceLock<Instant>,
    after_stop: OnceLock<bool>,
    dispatched: Notify,
}

// Dropped on either acknowledgement or expiry of the shared cancellation RPC.
struct Waiting<'a>(&'a Progress);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.finished.get_or_init(Instant::now);
        self.0.settled.notify_one();
    }
}

#[derive(Debug)]
struct Audio {
    progress: Arc<Progress>,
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
        if self.progress.attempts.fetch_add(1, Ordering::SeqCst) != 0 {
            return Err(Status::internal("duplicate stop"));
        }
        self.progress.entered.get_or_init(Instant::now);
        let ack = self
            .ack
            .lock()
            .await
            .take()
            .ok_or_else(|| Status::internal("duplicate stop"))?;
        self.inner.cancel(req).await?;
        let _guard = Waiting(&self.progress);
        self.progress.waiting.notify_one();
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
        let expected = |c: &v1::PlayAudioChunk| {
            !c.is_final
                && c.playback_id == playback_id
                && c.barge_in_token == playback_id
                && !playback_id.is_empty()
                && c.zone_id == "zone_living"
                && c.pcm_f32le == 0.25_f32.to_le_bytes()
        };
        let depth = chunks.as_ref().max_capacity();
        // A reserved permit can exhaust capacity with only seven frames queued.
        while chunks.as_ref().len() < depth && !chunks.as_ref().is_closed() {
            tokio::task::yield_now().await;
        }
        if !expected(&chunk)
            || depth != QUEUED
            || chunks.as_ref().is_closed()
            || chunks.as_ref().len() != depth
        {
            let error = Status::internal("expected eight queued chunks on an open stream");
            let _ = gate.ready.send(Err(error.clone()));
            return Err(error);
        }
        let held = if gate.close {
            let mut body = chunks.into_inner();
            body.close();
            for _ in 0..depth {
                assert!(body.try_recv().is_ok_and(|c| expected(&c)));
            }
            drop(body);
            // Force this poll of play() to return Pending. In the biased select
            // the producer or tx.closed() must then win. The next poll of play
            // is inside the early-close timeout, before we release the driver.
            let mut seen = false;
            std::future::poll_fn(|_| {
                if std::mem::replace(&mut seen, true) {
                    std::task::Poll::Ready(())
                } else {
                    std::task::Poll::Pending
                }
            })
            .await;
            None
        } else {
            Some(chunks)
        };
        gate.ready
            .send(Ok((playback_id.clone(), Instant::now())))
            .map_err(|_| Status::cancelled("test ended"))?;
        gate.receipt
            .await
            .map_err(|_| Status::cancelled("test ended"))?;
        if let Some(body) = held.as_ref() {
            assert_eq!(body.as_ref().len(), depth);
            assert!(!body.as_ref().is_closed());
        }
        Ok(v1::PlayAudioReceipt {
            playback_id,
            interrupted_by_barge_in: true,
            ..Default::default()
        })
    }
}

struct House {
    progress: Arc<Progress>,
    server: MockServer,
    lamps: Arc<[AtomicBool; 2]>,
}

impl House {
    async fn start() -> Self {
        let server = MockServer::start().await;
        let progress = Arc::new(Progress::default());
        let lamps = Arc::new([const { AtomicBool::new(true) }; 2]);
        let state = lamps.clone();
        let snapshot = progress.clone();
        Mock::given(method("GET"))
            .and(header("authorization", AUTH))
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
                    "/api/states" => {
                        snapshot.snapshot.notify_one();
                        response.set_body_json(rows)
                    }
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
            let witness = progress.clone();
            Mock::given(method("POST"))
                .and(path(SERVICE))
                .and(header("authorization", AUTH))
                .and(body_json(json!({"entity_id":id})))
                .respond_with(move |_: &wiremock::Request| {
                    // Sample the stop at actual arrival, even if the negative
                    // journal check raced with the asynchronous HA worker.
                    let _ = witness.after_stop.set(witness.finished.get().is_some());
                    state[i].store(false, Ordering::SeqCst);
                    witness.dispatched.notify_one();
                    ResponseTemplate::new(200).set_body_json(json!([]))
                })
                .mount(&server)
                .await;
        }
        Self {
            progress,
            server,
            lamps,
        }
    }

    async fn harness(&self, first: First, ack: oneshot::Receiver<()>) -> Result<Harness> {
        Harness::start_options(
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
                    progress: self.progress.clone(),
                    inner,
                    first: Mutex::new(Some(first)),
                    ack: Mutex::new(Some(ack)),
                })
            },
        )
        .await
    }

    async fn prime(&self, h: &mut Harness) -> Result {
        private_review::private_mode(h, true).await?;
        tokio::time::timeout(Duration::from_secs(5), async {
            self.progress.snapshot.notified().await;
            while h
                .client
                .get_home_catalog(v1::GetHomeCatalogRequest {
                    actor: Some(actor(Role::Home, &[P::HomeRead])),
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
        Ok(())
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
        // HA authenticates WebSocket sessions after the upgrade. The fake
        // declines this handshake. All REST requests require one bearer.
        let mut snapshots = 0;
        for req in &requests {
            assert!(req.url.query().is_none());
            let auth = req.headers.get_all("authorization");
            let route = req.url.path();
            let get = req.method.as_str() == "GET";
            if get && route == "/api/websocket" {
                assert!(req.headers.get("upgrade").is_some_and(|v| v == "websocket"));
                assert!(auth.iter().next().is_none() && req.body.is_empty());
                continue;
            }
            assert!(auth.iter().eq([AUTH]), "unexpected mock REST authorization");
            if get {
                assert!(req.body.is_empty());
                if route == "/api/states" {
                    snapshots += 1;
                } else {
                    assert!(target.is_some_and(|i| route == format!("/api/states/{}", ROOMS[i].1)));
                }
            } else {
                assert!(req.method.as_str() == "POST" && route == SERVICE);
                let body = serde_json::from_slice::<Value>(&req.body)?;
                assert!(target.is_some_and(|i| body == json!({"entity_id":ROOMS[i].1})));
            }
        }
        assert!(snapshots > 0);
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
    let (release, receipt) = oneshot::channel();
    let (answer, ack) = oneshot::channel();
    let first = First {
        close: !matches!(order, Order::CommandFirst | Order::OtherRoom),
        ready,
        receipt,
    };
    let mut h = house.harness(first, ack).await?;
    let driver = Driver {
        full,
        release,
        answer,
    };
    let checked = std::panic::AssertUnwindSafe(exercise(order, &house, &mut h, driver))
        .catch_unwind()
        .await;
    let stopped = h.stop().await;
    match checked {
        Ok(result) => result.and(stopped),
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

struct Driver {
    full: oneshot::Receiver<Rpc<(String, Instant)>>,
    release: oneshot::Sender<()>,
    answer: oneshot::Sender<()>,
}

struct Paused;
impl Drop for Paused {
    fn drop(&mut self) {
        tokio::time::resume();
    }
}

async fn exercise(order: Order, house: &House, h: &mut Harness, driver: Driver) -> Result {
    let Driver {
        full,
        mut release,
        mut answer,
    } = driver;
    house.prime(h).await?;
    let mut old = events(h).await?;
    let mut new = events(h).await?;
    let target = usize::from(order == Order::OtherRoom);
    let (room, _, name) = ROOMS[target];
    h.tail.answer("off", v1::CommandTailState::Quiet).await;
    tokio::time::pause();
    let paused = Paused;
    let phase = std::cell::Cell::new("old capture");
    let scenario = async {
        h.capture_clip("Nexa, ¿qué hora es?", command("old", "living"))
            .await?;
        phase.set("queue full");
        let (prior_id, ready_at) = full.await??;
        assert!(receive(&mut h.spoken).await?.starts_with("Son las"));
        phase.set("first playback");
        let first = event(&mut old, Event::Turn, "old").await?;
        assert_eq!(first.room_id, "living");
        assert_eq!(
            serde_json::from_str::<Value>(&first.payload_json)?["admitted"],
            true
        );
        status(&mut old, "old", "started").await?;
        house.check(h, None).await?;

        h.clock.advance(3);
        let command_first = matches!(order, Order::CommandFirst | Order::CommandInGrace);
        if matches!(order, Order::MissingReceipt | Order::CommandInGrace) {
            // PlayAudioStream's early-close timer is still live. In one
            // case the switch beats it, in the other the timer expires.
            tokio::time::advance(BEFORE).await;
            assert_eq!(ready_at.elapsed(), BEFORE);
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
            assert_eq!(
                ready_at.elapsed(),
                match order {
                    Order::MissingReceipt => BEFORE + CROSS,
                    Order::CommandInGrace => BEFORE,
                    _ => Duration::ZERO,
                }
            );
            if !command_first {
                status(&mut old, "old", "unconfirmed").await?;
            }
        } else {
            release.send(()).map_err(|_| "premature playback close")?;
            status(&mut old, "old", "cancelled").await?;
        }
        phase.set("cancel requested");
        let stop = receive(&mut h.cancelled).await?;
        assert_eq!(stop.barge_in_token, prior_id);
        assert_eq!(stop.zone_id, "zone_living");
        // The UDS mock publishes the request before its response reaches the
        // caller. Wait for the latter before moving either Tokio deadline.
        house.progress.waiting.notified().await;
        let cancel_at = *house.progress.entered.get().ok_or("missing cancel start")?;
        assert_eq!(cancel_at.elapsed(), Duration::ZERO);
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
        if order == Order::LateSwitch {
            assert_eq!(cancel_at.elapsed(), BEFORE);
        }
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
            house.progress.dispatched.notified().await;
            assert_eq!(house.progress.after_stop.get(), Some(&false));
        }
        if order != Order::LateSwitch {
            tokio::time::advance(BEFORE).await;
        }
        assert_eq!(cancel_at.elapsed(), BEFORE);
        assert!(!answer.is_closed());
        assert!(house.progress.finished.get().is_none());
        if order != Order::OtherRoom {
            phase.set("awaiting shared stop");
            house.check(h, None).await?;
            assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
        }
        let expire = matches!(
            order,
            Order::CommandFirst | Order::LateSwitch | Order::MissingReceipt
        );
        if expire {
            // Admit at 349 ms in LateSwitch and require the real POST to
            // arrive by 351 ms. This brackets the shared deadline to allow
            // timer tick rounding. A fresh 350 ms wait cannot finish here.
            phase.set("stop ACK expired");
            tokio::time::advance(CROSS).await;
            answer.closed().await;
            assert!(answer.send(()).is_err());
        } else {
            answer.send(()).map_err(|_| "premature cancel timeout")?;
        }
        house.progress.settled.notified().await;
        if command_first {
            status(&mut old, "old", "cancelled").await?;
        }
        // Observe the actual POST before resuming time for the independent
        // HA confirmation grace period. The other room already sent its POST.
        phase.set("switch dispatch");
        if order != Order::OtherRoom {
            house.progress.dispatched.notified().await;
            assert_eq!(house.progress.after_stop.get(), Some(&true));
        }
        // The HTTP callback observes arrival only. No public test hook
        // exposes the precise instant of the internal FIFO reservation.
        assert!(!house.lamps[target].load(Ordering::SeqCst));
        let end = house
            .progress
            .finished
            .get()
            .ok_or("missing cancel completion")?;
        assert_eq!(*end, Instant::now());
        assert_eq!(
            cancel_at.elapsed(),
            if expire { BEFORE + CROSS } else { BEFORE }
        );
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(prior_id)
    };
    // A pending blocking task inhibits automatic clock advances. Its real
    // deadline remains independent of all frozen virtual timers.
    let (guard, done) = std::sync::mpsc::channel::<()>();
    let watchdog = tokio::task::spawn_blocking(move || done.recv_timeout(Duration::from_secs(5)));
    let result = tokio::select! {
        result = scenario => result,
        _ = watchdog => Err(phase.get().into()),
    };
    drop(guard);
    drop(paused);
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
        assert_eq!(frame.barge_in_token, frame.playback_id);
        assert_eq!(frame.pcm_f32le.is_empty(), frame.is_final);
        assert_eq!(frame.zone_id, format!("zone_{room}"));
        assert_eq!(frame.is_final, i == FRAMES as usize);
    }
    // The first stream has consumed its terminal TTS event. Drain through
    // the new playback to catch a second old terminal or an unexpected error.
    let failures = usize::from(order == Order::MissingReceipt);
    let mut seen = 0;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let msg = old.message().await?.ok_or("event stream ended")?;
            if msg.conversation_id == "old" {
                assert_ne!(msg.kind(), Event::Tts);
                if msg.kind() == Event::Turn {
                    let error: Value = serde_json::from_str(&msg.payload_json)?;
                    assert_eq!(error["status"], "failed");
                    assert_eq!(error["code"], "DeadlineExceeded");
                    seen += 1;
                }
            } else if msg.conversation_id == "off"
                && msg.kind() == Event::Tts
                && serde_json::from_str::<Value>(&msg.payload_json)?["status"] == "completed"
            {
                return Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
            }
        }
    })
    .await??;
    assert_eq!(seen, failures);
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        health
            .detail
            .split("; ")
            .any(|v| v == format!("voice_failed={failures}"))
    );
    assert_eq!(house.progress.attempts.load(Ordering::SeqCst), 1);
    house.check(h, Some(target)).await?;
    assert!(h.cancelled.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    Ok(())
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
