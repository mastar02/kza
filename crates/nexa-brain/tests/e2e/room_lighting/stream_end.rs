//! N2. Observe exactly what reaches synthetic playback and the *next*
//! local chat request. Only confirmed, complete answers may enter chat.
//! ShortDone isolates transport with a harmless reply. The truth module
//! tests the same completed transport with unsupported claims.
#[path = "stream_end/interrupt.rs"]
mod interrupt;
#[path = "stream_end/truth.rs"]
mod truth;

use super::*;
use nexa_brain::clients::{AudioClient, StreamOf, UdsAudio};
use tokio::net::{TcpListener, TcpStream};
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;

type Rpc<T> = std::result::Result<T, Status>;
type Events = tonic::Streaming<v1::LiveRuntimeEvent>;

const SHORT: &str = "Ya la apagué";
const LONG: &str = "Luz apagada en el escritorio.";
const REST: &str = " Y en la cocina";
const ANSWER: &str = "La luz visible es una forma de radiación.";
const PROBE: &str = "Los trenes se desplazan sobre rieles.";
const FAILED: &str = "No pude responder en este momento.";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    Healthy,
    ShortDone,
    ShortEof,
    SentEof,
    LengthDone,
    Unconfirmed,
    LocalHealthy,
    LocalUnconfirmed,
    LocalLengthAction,
    LocalFilterAction,
    FilterWithHistory,
}

#[derive(Clone, Copy)]
enum HomeAnswer {
    Chat,
    Reply(&'static str),
    Cut(&'static str),
}

// Keep UDS, all chunks, IDs and cancellation intact. Only withhold
// confirmation of the first playback, after the real fixture consumes it.
#[derive(Debug)]
struct Playback {
    inner: UdsAudio,
    unconfirmed: AtomicBool,
}

#[tonic::async_trait]
impl AudioClient for Playback {
    async fn wait_for_command_tail(
        &self,
        request: v1::WaitForCommandTailRequest,
    ) -> Rpc<v1::CommandTailResult> {
        self.inner.wait_for_command_tail(request).await
    }

    async fn subscribe(&self, ambient: bool) -> Rpc<StreamOf<Rpc<v1::AudioUtterance>>> {
        self.inner.subscribe(ambient).await
    }

    async fn play(&self, chunks: ReceiverStream<v1::PlayAudioChunk>) -> Rpc<v1::PlayAudioReceipt> {
        let mut receipt = self.inner.play(chunks).await?;
        if self.unconfirmed.swap(false, Ordering::SeqCst) {
            assert!(receipt.completed && !receipt.interrupted_by_barge_in);
            receipt.completed = false;
        }
        Ok(receipt)
    }

    async fn cancel(&self, request: v1::CancelPlaybackRequest) -> Rpc<()> {
        self.inner.cancel(request).await
    }
}

// Unlike the interruption fixture, retain the request body to inspect
// the history actually supplied to the model, not the diagnostic panel.
async fn post(listener: &TcpListener, tokens: u64) -> Result<(TcpStream, Vec<Value>)> {
    let (mut socket, _) = listener.accept().await?;
    let mut header = Vec::new();
    while !header.ends_with(b"\r\n\r\n") {
        header.push(socket.read_u8().await?);
        assert!(header.len() <= 8192);
    }
    let headers = std::str::from_utf8(&header)?;
    assert_eq!(
        headers.lines().next(),
        Some("POST /fast/v1/chat/completions HTTP/1.1")
    );
    let length = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .ok_or("missing content-length")?
        .1
        .trim()
        .parse::<usize>()?;
    assert!(length <= 64 * 1024);
    let mut body = vec![0; length];
    socket.read_exact(&mut body).await?;
    let request: Value = serde_json::from_slice(&body)?;
    assert_eq!(request["max_tokens"], tokens);
    assert_eq!(request["stream"], true);
    let messages = request["messages"].as_array().ok_or("missing messages")?;
    assert!(messages.len() >= 2);
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages.last().ok_or("missing user")?["role"], "user");
    socket
        .write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
        )
        .await?;
    Ok((socket, messages.clone()))
}

async fn delta(socket: &mut TcpStream, text: &str) -> Result {
    let frame = json!({"choices":[{"delta":{"content":text}}]});
    socket
        .write_all(format!("data: {frame}\n\n").as_bytes())
        .await?;
    Ok(())
}

async fn done(mut socket: TcpStream) -> Result {
    socket.write_all(b"data: [DONE]\n\n").await?;
    socket.shutdown().await?;
    Ok(())
}

// The provider may declare a limit on the very first event. Include
// [DONE] in the same write, even if the client immediately closes.
async fn terminal(mut socket: TcpStream, reason: &str, content: Option<&str>) -> Result {
    let delta = content.map_or_else(|| json!({}), |text| json!({"content":text}));
    let frame = json!({"choices":[{"delta":delta,"finish_reason":reason}]});
    socket
        .write_all(format!("data: {frame}\n\ndata: [DONE]\n\n").as_bytes())
        .await?;
    Ok(())
}

async fn open_question(
    h: &Harness,
    events: &mut Events,
    listener: &TcpListener,
    id: &str,
    text: &str,
) -> Result<(TcpStream, String)> {
    let mut clip = multi_rate_clip(h, id, "");
    clip.kind = Kind::Command.into();
    clip.wake_score = 0.95;
    h.capture_clip(text, clip).await?;
    let row: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(row["admitted"], true);
    assert_eq!(row["path"], "PATH_TYPE_SLOW_LLM");
    let (socket, home) = post(listener, 140).await?;
    assert_eq!(home.len(), 2);
    let prompt = home[1]["content"].as_str().ok_or("missing home prompt")?;
    let (catalog, utterance) = prompt
        .rsplit_once("\nutterance: ")
        .ok_or("missing utterance")?;
    assert!(catalog.ends_with("source_room: escritorio"));
    assert!(catalog.contains(LIGHT));
    assert_eq!(utterance, text.to_lowercase());
    Ok((socket, utterance.to_owned()))
}

async fn question(
    h: &Harness,
    events: &mut Events,
    listener: &TcpListener,
    id: &str,
    text: &str,
    answer: HomeAnswer,
) -> Result<String> {
    let (mut socket, utterance) = open_question(h, events, listener, id, text).await?;
    let response = match answer {
        HomeAnswer::Cut(reason) => {
            let action = json!({
                "action":{"entity_id":LIGHT,"operation":"turn_off","params":{}},
                "confidence":1.0, "reply":LONG,
            });
            terminal(socket, reason, Some(&action.to_string())).await?;
            return Ok(utterance);
        }
        HomeAnswer::Chat => json!({}),
        HomeAnswer::Reply(text) => json!({"action":null,"confidence":0.0,"reply":text}),
    };
    delta(&mut socket, &response.to_string()).await?;
    done(socket).await?;
    Ok(utterance)
}

// Each scripted POST has its own connection. Expose a retry immediately,
// even if it would otherwise time out and produce the same spoken apology.
async fn playback(
    listener: &TcpListener,
    h: &mut Harness,
    events: &mut Events,
    id: &str,
    confirmed: bool,
) -> Result<usize> {
    tokio::select! {
        biased;
        extra = listener.accept() => {
            extra?;
            Err("unexpected model retry or chat fallback".into())
        }
        played = read_playback(h, events, id, confirmed) => played,
    }
}

async fn read_playback(
    h: &mut Harness,
    events: &mut Events,
    id: &str,
    confirmed: bool,
) -> Result<usize> {
    for status in [
        "started",
        if confirmed {
            "completed"
        } else {
            "unconfirmed"
        },
    ] {
        let msg = event(events, Event::Tts, id).await?;
        assert_eq!(
            serde_json::from_str::<Value>(&msg.payload_json)?["status"],
            status
        );
    }
    let frames = h.playback().await?;
    assert!(
        frames
            .last()
            .is_some_and(|f| f.is_final && f.pcm_f32le.is_empty())
    );
    assert!(
        frames[..frames.len() - 1]
            .iter()
            .all(|f| !f.pcm_f32le.is_empty())
    );
    Ok(frames.len() - 1)
}

async fn unchanged(mut h: Harness, ha: MockServer) -> Result {
    assert!(h.queries.try_recv().is_err());
    assert!(h.observations.try_recv().is_err());
    assert!(h.tail.requests.lock().await.is_empty());
    let receipt = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    assert_eq!(receipt.len(), 1);
    assert_eq!(receipt[0].request_id, "seed");
    assert_eq!(receipt[0].status, "confirmed");
    let snapshot = catalog(&mut h).await?;
    assert!(!snapshot.stale);
    for (id, state) in [(LIGHT, "on"), (LAMP, "on"), (EFFECT, "off")] {
        let entity = snapshot
            .entities
            .iter()
            .find(|e| e.entity_id == id && e.available);
        assert_eq!(entity.map(|e| e.state.as_str()), Some(state), "{id}");
    }
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    // Includes any unexpected cloud fallback as well as HA service calls.
    assert_eq!(sent(&ha).await, ["light/turn_on"]);
    Ok(())
}

async fn setup_probe(listener: &TcpListener, unconfirmed: bool) -> Result<(Harness, MockServer)> {
    let address = listener.local_addr()?;
    let (mut h, ha) = setup_with_audio(
        Mode::Healthy,
        false,
        1,
        true,
        |cfg| {
            cfg.core.llm.cloud_consent = false;
            cfg.core.llm.fast_router_url = format!("http://{address}/fast/v1");
            cfg.core.memory.enabled = false;
            cfg.core.memory.ambient_enabled = false;
            cfg.core.memory.ambient_keep_audio = false;
            cfg.core.memory.voice_proposals_enabled = false;
        },
        |inner| {
            Arc::new(Playback {
                inner,
                unconfirmed: AtomicBool::new(unconfirmed),
            })
        },
    )
    .await?;
    let review = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(actor(Role::Operator, &[P::AdminManage])),
        })
        .await?
        .into_inner();
    assert!(!review.enabled && !h.ambient_ready.load(Ordering::SeqCst));
    assert!(!h.config.core.llm.cloud_consent && !h.config.core.memory.enabled);
    assert!(h.config.core.memory.short_term_turns >= 2);

    let mut seed = panel("seed", "turn_on");
    seed.entity_id = LIGHT.into();
    let receipt = h.client.execute_home_action(seed).await?.into_inner();
    assert_eq!(receipt.status, "confirmed");
    assert_eq!(sent(&ha).await, ["light/turn_on"]);
    Ok((h, ha))
}

async fn failed_notice(h: &mut Harness) -> Result {
    let snapshot = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..Default::default()
        })
        .await?
        .into_inner();
    let rows: Vec<Value> = serde_json::from_str(&snapshot.payload_json)?;
    let row = rows
        .iter()
        .find(|r| r["conversation_id"] == "first")
        .ok_or("missing failed turn")?;
    let routing = &row["routing"];
    assert_eq!(routing["reply"], FAILED);
    assert_eq!(routing["playback_status"], "completed");
    // Even a denied proposal would leave an execution marker.
    for field in [
        "executed_status",
        "executed_entity",
        "executed_operation",
        "actions",
        "llm_confidence",
    ] {
        assert!(routing.get(field).is_none(), "{field}");
    }
    Ok(())
}

async fn script(
    h: &mut Harness,
    listener: &TcpListener,
    case: Case,
    user: &str,
    text: &str,
    prior: &[Value],
) -> Result {
    let (mut socket, messages) = post(listener, 120).await?;
    assert_eq!(&messages[1..messages.len() - 1], prior);
    assert_eq!(
        messages.last().ok_or("missing first prompt")?["content"],
        user
    );
    if case == Case::FilterWithHistory {
        // The local-context retry would be eligible if this terminal reason
        // were accidentally treated as a transient request failure.
        assert_eq!(prior.len(), 2);
        return terminal(socket, "content_filter", Some(LONG)).await;
    }
    delta(&mut socket, text).await?;
    if case == Case::SentEof {
        // The first phrase must reach the simulated player BEFORE the
        // disconnect. A second, short clause has no sentence boundary.
        assert_eq!(receive(&mut h.spoken).await?, ANSWER);
        let frame = receive(&mut h.played).await?;
        assert!(!frame.is_final && !frame.pcm_f32le.is_empty());
    }
    if matches!(case, Case::ShortEof | Case::SentEof) {
        socket.shutdown().await?;
        return Ok(());
    }
    if case == Case::LengthDone {
        return terminal(socket, "length", None).await;
    }
    done(socket).await
}

async fn probe(case: Case) -> Result {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let confirmed = !matches!(case, Case::Unconfirmed | Case::LocalUnconfirmed);
    let home = match case {
        Case::LocalHealthy | Case::LocalUnconfirmed => HomeAnswer::Reply(ANSWER),
        Case::LocalLengthAction => HomeAnswer::Cut("length"),
        Case::LocalFilterAction => HomeAnswer::Cut("content_filter"),
        _ => HomeAnswer::Chat,
    };
    let (mut h, ha) = setup_probe(&listener, !confirmed).await?;
    let mut events = room_events(&mut h).await?;
    let mut expected = Vec::new();
    if case == Case::FilterWithHistory {
        const PLANTS: &str = "Muchas plantas buscan la luz.";
        let prior = question(
            &h,
            &mut events,
            &listener,
            "prior",
            "Nexa, contame algo sobre plantas",
            HomeAnswer::Reply(PLANTS),
        )
        .await?;
        assert_eq!(
            playback(&listener, &mut h, &mut events, "prior", true).await?,
            1
        );
        assert_eq!(receive(&mut h.spoken).await?, PLANTS);
        expected.extend([
            json!({"role":"user","content":prior}),
            json!({"role":"assistant","content":PLANTS}),
        ]);
        h.clock.advance(10);
    }
    let first = question(
        &h,
        &mut events,
        &listener,
        "first",
        "Nexa, qué es la luz",
        home,
    )
    .await?;
    let reply = match case {
        Case::ShortDone => "Es energía".to_owned(),
        Case::ShortEof | Case::LengthDone => SHORT.to_owned(),
        Case::SentEof => format!("{ANSWER}{REST}"),
        _ => ANSWER.to_owned(),
    };
    if matches!(home, HomeAnswer::Chat) {
        script(&mut h, &listener, case, &first, &reply, &expected).await?;
    }
    let frames = playback(&listener, &mut h, &mut events, "first", confirmed).await?;
    let remaining = h.spoken.try_recv().ok();
    // The first SentEof phrase and its frame were already consumed in script.
    let audible = match case {
        Case::SentEof => None,
        Case::ShortEof
        | Case::LengthDone
        | Case::LocalLengthAction
        | Case::LocalFilterAction
        | Case::FilterWithHistory => {
            failed_notice(&mut h).await?;
            Some(FAILED)
        }
        Case::Healthy
        | Case::ShortDone
        | Case::LocalHealthy
        | Case::Unconfirmed
        | Case::LocalUnconfirmed => Some(reply.as_str()),
    };
    assert_eq!(remaining.as_deref(), audible, "{case:?}");
    assert_eq!(frames, usize::from(audible.is_some()), "{case:?}");
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    let emitted = remaining.as_deref() == Some(reply.as_str());
    if matches!(case, Case::Healthy | Case::ShortDone | Case::LocalHealthy) {
        expected.extend([
            json!({"role":"user","content":first}),
            json!({"role":"assistant","content":reply}),
        ]);
    }

    h.clock.advance(10);
    let second = question(
        &h,
        &mut events,
        &listener,
        "next",
        "Nexa, contame algo sobre trenes",
        HomeAnswer::Chat,
    )
    .await?;
    let (mut socket, messages) = post(&listener, 120).await?;
    assert_eq!(
        messages.last().ok_or("missing next prompt")?["content"],
        second
    );
    let history = &messages[1..messages.len() - 1];
    assert_eq!(history, expected.as_slice(), "{case:?}");
    let remembered = history
        .iter()
        .any(|message| message["role"] == "user" && message["content"] == first);
    delta(&mut socket, PROBE).await?;
    done(socket).await?;
    assert_eq!(
        playback(&listener, &mut h, &mut events, "next", true).await?,
        1
    );
    assert_eq!(receive(&mut h.spoken).await?, PROBE);
    drop(events);
    unchanged(h, ha).await?;
    let stopped = listener.into_std()?;
    stopped.set_nonblocking(true)?;
    assert!(
        matches!(stopped.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
    );
    eprintln!(
        "N2 case={case:?} early={} emitted_remainder={emitted} confirmed={confirmed} remembered={remembered} voice_posts=0",
        case == Case::SentEof
    );
    Ok(())
}

#[tokio::test]
async fn only_complete_confirmed_replies_reach_the_next_chat() -> Result {
    for case in [
        Case::Healthy,
        Case::ShortDone,
        Case::ShortEof,
        Case::SentEof,
        Case::LengthDone,
        Case::Unconfirmed,
        Case::LocalHealthy,
        Case::LocalUnconfirmed,
        Case::LocalLengthAction,
        Case::LocalFilterAction,
        Case::FilterWithHistory,
    ] {
        tokio::time::timeout(Duration::from_secs(15), probe(case)).await??;
    }
    Ok(())
}
