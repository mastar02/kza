//! Hold the first playback receiver open without consuming it. Release only
//! after another room has played, then verify the original RPC drains in full.

use super::*;
use nexa_brain::clients::{AudioClient, StreamOf, UdsAudio};
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::Notify;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;

type Rpc<T> = std::result::Result<T, Status>;

#[derive(Debug, Default)]
struct Gate {
    held: AtomicBool,
    full: Notify,
    release: Notify,
}

#[derive(Debug)]
struct GatedAudio {
    inner: UdsAudio,
    gate: Arc<Gate>,
}

#[tonic::async_trait]
impl AudioClient for GatedAudio {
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

    async fn play(&self, chunks: ReceiverStream<v1::PlayAudioChunk>) -> Rpc<v1::PlayAudioReceipt> {
        if !self.gate.held.swap(true, Ordering::SeqCst) {
            tokio::time::timeout(Duration::from_secs(10), async {
                while chunks.as_ref().capacity() != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .map_err(|_| Status::deadline_exceeded("playback queue never filled"))?;
            self.gate.full.notify_one();
            self.gate.release.notified().await;
        }
        self.inner.play(chunks).await
    }
}

#[tokio::test]
async fn a_full_tts_queue_drains_once_without_blocking_another_room() -> Result {
    const FRAMES: usize = 24;
    const TIME: &str = "Nexa, qué hora es";
    let gate = Arc::new(Gate::default());
    let mut h = Harness::with_audio_client(FRAMES as u32, |inner| {
        Arc::new(GatedAudio {
            inner,
            gate: Arc::clone(&gate),
        })
    })
    .await?;
    let mut events = subscribe(&mut h).await?;
    let mut trial = Trial::default();
    let first = trial
        .send(&h, "living", "held", TIME, Kind::Command)
        .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    tts(&mut events, "held", "started").await?;
    tokio::time::timeout(Duration::from_secs(10), gate.full.notified()).await?;
    let full_ms = first.elapsed().as_millis();
    assert!(h.played.try_recv().is_err());

    trial.send(&h, "hall", "held", TIME, Kind::Command).await?;
    let other = trial.send(&h, "hall", "free", TIME, Kind::Command).await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    tts(&mut events, "free", "started").await?;
    drain(&mut h, &mut events, "free", "zone_hall", FRAMES).await?;
    let independent_ms = other.elapsed().as_millis();
    assert!(h.played.try_recv().is_err());

    let release = Instant::now();
    gate.release.notify_one();
    drain(&mut h, &mut events, "held", "zone_living", FRAMES).await?;
    let drain_ms = release.elapsed().as_millis();
    let recovered = trial
        .send(&h, "living", "fresh", TIME, Kind::Command)
        .await?;
    assert!(receive(&mut h.spoken).await?.contains("Son las"));
    tts(&mut events, "fresh", "started").await?;
    drain(&mut h, &mut events, "fresh", "zone_living", FRAMES).await?;
    let recovery_ms = recovered.elapsed().as_millis();
    let counts = until(&mut h, |_| true).await?;
    finish(h, events).await?;
    trial.report(
        "tts_backpressure",
        counts,
        Counts {
            admitted: 3,
            duplicate: 1,
            ..Default::default()
        },
        0,
        json!({
            "completed_in_order":["free","held","fresh"], "pcm_frames_per_reply":FRAMES,
            "queue_full_ms":full_ms, "independent_ms":independent_ms,
            "drain_ms":drain_ms, "fresh_ms":recovery_ms
        }),
    );
    Ok(())
}
