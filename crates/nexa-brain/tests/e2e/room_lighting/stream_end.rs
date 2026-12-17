//! N2. Observe exactly what reaches synthetic playback and the *next*
//! local chat request. Neither a partial stream nor a missing playback
//! confirmation is a successful answer. Characterize old and fixed code
//! with the same inputs, without requiring an undesirable observation.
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

async fn question(
    h: &Harness,
    events: &mut Events,
    listener: &TcpListener,
    id: &str,
    text: &str,
    local_answer: bool,
) -> Result<String> {
    let mut clip = multi_rate_clip(h, id, "");
    clip.kind = Kind::Command.into();
    clip.wake_score = 0.95;
    h.capture_clip(text, clip).await?;
    let row: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(row["admitted"], true);
    assert_eq!(row["path"], "PATH_TYPE_SLOW_LLM");
    let (mut socket, home) = post(listener, 140).await?;
    assert_eq!(home.len(), 2);
    let prompt = home[1]["content"].as_str().ok_or("missing home prompt")?;
    let (catalog, utterance) = prompt
        .rsplit_once("\nutterance: ")
        .ok_or("missing utterance")?;
    assert!(catalog.ends_with("source_room: escritorio"));
    assert!(catalog.contains(LIGHT));
    assert_eq!(utterance, text.to_lowercase());
    let response = if local_answer {
        json!({"action":null,"confidence":0.0,"reply":ANSWER})
    } else {
        json!({})
    };
    delta(&mut socket, &response.to_string()).await?;
    done(socket).await?;
    Ok(utterance.to_owned())
}

async fn playback(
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

async fn script(
    h: &mut Harness,
    listener: &TcpListener,
    case: Case,
    user: &str,
    text: &str,
) -> Result {
    let (mut socket, messages) = post(listener, 120).await?;
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1]["content"], user);
    delta(&mut socket, text).await?;
    if case == Case::SentEof {
        // The first phrase must reach the simulated player BEFORE the
        // disconnect. A second, short clause has no sentence boundary.
        assert_eq!(receive(&mut h.spoken).await?, LONG);
        let frame = receive(&mut h.played).await?;
        assert!(!frame.is_final && !frame.pcm_f32le.is_empty());
    }
    if matches!(case, Case::ShortEof | Case::SentEof) {
        socket.shutdown().await?;
        return Ok(());
    }
    if case == Case::LengthDone {
        let frame = json!({"choices":[{"delta":{},"finish_reason":"length"}]});
        socket
            .write_all(format!("data: {frame}\n\n").as_bytes())
            .await?;
    }
    done(socket).await
}

async fn probe(case: Case) -> Result {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let confirmed = !matches!(case, Case::Unconfirmed | Case::LocalUnconfirmed);
    let local = matches!(case, Case::LocalHealthy | Case::LocalUnconfirmed);
    let (mut h, ha) = setup_probe(&listener, !confirmed).await?;
    let mut events = room_events(&mut h).await?;
    let first = question(
        &h,
        &mut events,
        &listener,
        "first",
        "Nexa, qué es la luz",
        local,
    )
    .await?;
    let reply = match case {
        Case::ShortDone | Case::ShortEof | Case::LengthDone => SHORT.to_owned(),
        Case::SentEof => format!("{LONG}{REST}"),
        _ => ANSWER.to_owned(),
    };
    if !local {
        script(&mut h, &listener, case, &first, &reply).await?;
    }
    let frames = playback(&mut h, &mut events, "first", confirmed).await?;
    let remaining = h.spoken.try_recv().ok();
    // This fixture supplies exactly one frame for each synthesized text.
    assert_eq!(frames, usize::from(remaining.is_some()));
    let emitted = match case {
        Case::SentEof => {
            assert!(matches!(remaining.as_deref(), None | Some(REST)));
            remaining.is_some()
        }
        Case::ShortDone | Case::ShortEof | Case::LengthDone => {
            assert!(matches!(remaining.as_deref(), Some(SHORT | FAILED)));
            remaining.as_deref() == Some(SHORT)
        }
        _ => {
            assert_eq!(remaining.as_deref(), Some(reply.as_str()));
            true
        }
    };
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());

    h.clock.advance(10);
    let second = question(
        &h,
        &mut events,
        &listener,
        "next",
        "Nexa, contame algo sobre trenes",
        false,
    )
    .await?;
    let (mut socket, messages) = post(&listener, 120).await?;
    assert_eq!(
        messages.last().ok_or("missing next prompt")?["content"],
        second
    );
    let history = &messages[1..messages.len() - 1];
    if !history.is_empty() {
        assert_eq!(
            history,
            [
                json!({"role":"user","content":first}),
                json!({"role":"assistant","content":reply}),
            ]
        );
    }
    let remembered = !history.is_empty();
    if matches!(case, Case::Healthy | Case::LocalHealthy) {
        assert!(remembered);
    }
    delta(&mut socket, PROBE).await?;
    done(socket).await?;
    assert_eq!(playback(&mut h, &mut events, "next", true).await?, 1);
    assert_eq!(receive(&mut h.spoken).await?, PROBE);
    drop(events);
    unchanged(h, ha).await?;
    eprintln!(
        "N2 case={case:?} early={} emitted_remainder={emitted} confirmed={confirmed} remembered={remembered} voice_posts=0",
        case == Case::SentEof
    );
    Ok(())
}

#[tokio::test]
async fn compare_chat_after_protocol_and_playback_endings() -> Result {
    for case in [
        Case::Healthy,
        Case::ShortDone,
        Case::ShortEof,
        Case::SentEof,
        Case::LengthDone,
        Case::Unconfirmed,
        Case::LocalHealthy,
        Case::LocalUnconfirmed,
    ] {
        tokio::time::timeout(Duration::from_secs(15), probe(case)).await??;
    }
    Ok(())
}
