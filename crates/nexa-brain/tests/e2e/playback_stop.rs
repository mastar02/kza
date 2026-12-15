//! Only a matching, incomplete receipt from audiod confirms a barge-in.
use super::*;
use nexa_brain::clients::{AudioClient, StreamOf, UdsAudio};
use std::sync::Arc;
use support::PlaybackStop;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;

#[tokio::test]
async fn transport_cancellation_and_bad_receipts_are_still_failures() -> Result {
    let mut h = Harness::start(|_| {}, false).await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::ConversationsRead, P::DiagnosticsRead],
            )),
        })
        .await?
        .into_inner();
    for (id, stop, code) in [
        ("transport", PlaybackStop::TransportCancelled, "Cancelled"),
        ("wrong", PlaybackStop::WrongId, "DataLoss"),
        ("contradictory", PlaybackStop::Contradictory, "DataLoss"),
    ] {
        *h.next_stop.lock().await = Some(stop);
        h.utterance(id, "Nexa, qué hora es", Kind::Command).await?;
        let first = receive(&mut h.played).await?;
        assert_eq!(
            receive(&mut h.cancelled).await?.barge_in_token,
            first.barge_in_token
        );
        let started = event(&mut events, Event::Turn, id).await?;
        assert_eq!(
            serde_json::from_str::<Value>(&started.payload_json)?["admitted"],
            true
        );
        let failure = event(&mut events, Event::Turn, id).await?;
        let payload: Value = serde_json::from_str(&failure.payload_json)?;
        assert_eq!(payload["status"], "failed");
        assert_eq!(payload["code"], code);
    }
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        health.detail.contains("voice_failed=3;"),
        "{}",
        health.detail
    );
    h.stop().await
}

#[tokio::test]
async fn a_barge_in_receipt_cuts_the_unfinished_model_stream_without_a_failure() -> Result {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    let addr = listener.local_addr()?;
    let backend = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await?;
        read_http_request(&mut socket).await?;
        socket.write_all(concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Esta oración llega antes de que termine el modelo.\"}}]}\n\n"
        ).as_bytes()).await?;
        assert!(matches!(socket.read(&mut [0]).await, Ok(0) | Err(_)));
        Ok::<_, std::io::Error>(())
    });
    let mut h = Harness::start(
        |cfg| {
            cfg.core.llm.fast_router_url = format!("http://{addr}/v1");
        },
        false,
    )
    .await?;
    *h.next_stop.lock().await = Some(PlaybackStop::BargeIn);
    h.utterance("stream", "Por qué es azul el cielo", Kind::Command)
        .await?;
    let first = receive(&mut h.played).await?;
    assert!(!first.is_final);
    assert!(
        receive(&mut h.spoken)
            .await?
            .contains("antes de que termine")
    );
    assert_eq!(
        receive(&mut h.cancelled).await?.barge_in_token,
        first.barge_in_token
    );
    tokio::time::timeout(Duration::from_secs(5), backend).await???;
    h.utterance("after", "Nexa, qué hora es", Kind::Command)
        .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    assert!(
        h.playback()
            .await?
            .iter()
            .all(|c| c.barge_in_token != first.barge_in_token)
    );
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        health.detail.contains("voice_failed=0;"),
        "{}",
        health.detail
    );
    assert!(h.cancelled.try_recv().is_err());
    h.stop().await
}

type Rpc<T> = std::result::Result<T, Status>;

#[derive(Debug)]
enum LateReply {
    BargeIn,
    Unavailable,
    PrematureCompletion,
    SilentClose,
    SlowDrain,
}

#[derive(Debug)]
struct DelayedReceipt {
    inner: UdsAudio,
    result: LateReply,
}

#[tonic::async_trait]
impl AudioClient for DelayedReceipt {
    async fn wait_for_command_tail(
        &self,
        request: v1::WaitForCommandTailRequest,
    ) -> Rpc<v1::CommandTailResult> {
        self.inner.wait_for_command_tail(request).await
    }

    async fn subscribe(&self, ambient: bool) -> Rpc<StreamOf<Rpc<v1::AudioUtterance>>> {
        self.inner.subscribe(ambient).await
    }

    async fn cancel(&self, req: v1::CancelPlaybackRequest) -> Rpc<()> {
        self.inner.cancel(req).await
    }

    async fn play(
        &self,
        mut chunks: ReceiverStream<v1::PlayAudioChunk>,
    ) -> Rpc<v1::PlayAudioReceipt> {
        use futures_util::StreamExt;
        let first = chunks
            .next()
            .await
            .ok_or_else(|| Status::internal("empty test"))?;
        if matches!(self.result, LateReply::SlowDrain) {
            while let Some(chunk) = chunks.next().await {
                if chunk.is_final {
                    drop(chunks);
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    return Ok(v1::PlayAudioReceipt {
                        playback_id: first.playback_id,
                        completed: true,
                        ..Default::default()
                    });
                }
            }
            return Err(Status::internal("test missed the final chunk"));
        }
        // Make the sender wait for capacity. Closing the request body
        // wakes it before the response to the RPC becomes available.
        tokio::time::timeout(Duration::from_secs(2), async {
            while chunks.as_ref().capacity() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .map_err(|_| Status::deadline_exceeded("test queue never filled"))?;
        drop(chunks);
        if matches!(self.result, LateReply::SilentClose) {
            return std::future::pending().await;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        if matches!(self.result, LateReply::Unavailable) {
            return Err(Status::unavailable("audio link lost"));
        }
        Ok(v1::PlayAudioReceipt {
            playback_id: first.playback_id,
            interrupted_by_barge_in: matches!(self.result, LateReply::BargeIn),
            completed: matches!(self.result, LateReply::PrematureCompletion),
            ..Default::default()
        })
    }
}

#[tokio::test]
async fn a_full_audio_queue_closing_first_does_not_mask_the_receipt_or_transport_error() -> Result {
    for (result, expected) in [
        (LateReply::BargeIn, None),
        (LateReply::Unavailable, Some("Unavailable")),
        (LateReply::PrematureCompletion, Some("DataLoss")),
        (LateReply::SilentClose, Some("DeadlineExceeded")),
    ] {
        let mut h =
            Harness::with_audio_client(24, |inner| Arc::new(DelayedReceipt { inner, result }))
                .await?;
        let mut events = h
            .client
            .subscribe_live_events(v1::SubscribeLiveEventsRequest {
                actor: Some(actor(
                    Role::Operator,
                    &[P::ConversationsRead, P::DiagnosticsRead],
                )),
            })
            .await?
            .into_inner();
        h.utterance("pressure", "Nexa, ¿qué hora es?", Kind::Command)
            .await?;
        event(&mut events, Event::Turn, "pressure").await?;
        let start = event(&mut events, Event::Tts, "pressure").await?;
        assert_eq!(
            serde_json::from_str::<Value>(&start.payload_json)?["status"],
            "started"
        );
        let end = event(&mut events, Event::Tts, "pressure").await?;
        let status = serde_json::from_str::<Value>(&end.payload_json)?;
        receive(&mut h.cancelled).await?;
        if let Some(code) = expected {
            let failed = event(&mut events, Event::Turn, "pressure").await?;
            assert_eq!(
                serde_json::from_str::<Value>(&failed.payload_json)?["code"],
                code
            );
            assert_eq!(status["status"], "unconfirmed");
        } else {
            assert_eq!(status["status"], "cancelled");
            h.utterance_with_evidence("barrier", "Ruido de la sala", Kind::Command, 0.47, "")
                .await?;
            event(&mut events, Event::Turn, "barrier").await?;
        }
        let health = h.client.get_health(v1::Empty {}).await?.into_inner();
        let count = usize::from(expected.is_some());
        assert!(
            health.detail.contains(&format!("voice_failed={count};")),
            "{}",
            health.detail
        );
        h.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_complete_stream_allows_a_normal_drain_longer_than_the_early_close_deadline() -> Result {
    let mut h = Harness::with_audio_client(24, |inner| {
        Arc::new(DelayedReceipt {
            inner,
            result: LateReply::SlowDrain,
        })
    })
    .await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::ConversationsRead, P::DiagnosticsRead],
            )),
        })
        .await?
        .into_inner();
    h.utterance("drain", "Nexa, qué hora es", Kind::Command)
        .await?;
    for expected in ["started", "completed"] {
        let msg = event(&mut events, Event::Tts, "drain").await?;
        assert_eq!(
            serde_json::from_str::<Value>(&msg.payload_json)?["status"],
            expected
        );
    }
    assert!(h.cancelled.try_recv().is_err());
    h.stop().await
}
