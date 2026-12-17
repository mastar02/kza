//! Instrument the synthetic services at the boundary used by Brain.
//! Keep the native PCM and timestamps. Never substitute a verdict or text.
use super::array::Service;
use super::{Result, sha, v1};
use futures_util::StreamExt;
use nexa_brain::clients::{AudioClient, MlClient, StreamOf, UdsAudio, UdsMl};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Status};
use v1::audio_service_server::AudioService as Rpc;

type Response<T> = std::result::Result<T, Status>;

#[derive(Debug, Default)]
pub(super) struct Trace {
    origin: OnceLock<(Instant, i64)>,
    rows: Mutex<Vec<Value>>,
    replies: tokio::sync::Notify,
    active: AtomicUsize,
    commands: Mutex<Vec<String>>,
}

impl Trace {
    pub(super) fn start(&self, skew: i64) -> Result {
        self.origin
            .set((Instant::now(), skew))
            .map_err(|_| "duplicate clock start")?;
        Ok(())
    }

    pub(super) async fn ready(&self) -> Result {
        tokio::time::timeout(Duration::from_secs(4), async {
            while self.active.load(Ordering::SeqCst) != 1 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await?;
        Ok(())
    }

    pub(super) fn record(&self, kind: &str, body: Value) -> usize {
        let mut rows = self
            .rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = rows.len();
        assert!(id < 2048, "unbounded journey log");
        let us = self
            .origin
            .get()
            .map(|(start, _)| start.elapsed().as_micros());
        rows.push(json!({"event":kind,"us":us,"body":body}));
        drop(rows);
        if matches!(kind, "asr_end" | "tail_end") {
            // One listener. A reply between its snapshot and select! leaves
            // a permit. Coalesced notifications are safe: we check all rows.
            self.replies.notify_one();
        }
        id
    }

    pub(super) fn finish(&self) -> Result<Vec<Value>> {
        let rows = self.rows.lock().map_err(|_| "poisoned journey log")?;
        Ok(rows.clone())
    }

    pub(super) async fn reply(&self) {
        self.replies.notified().await;
    }

    // Check publications and already emitted RPCs in one snapshot. The log
    // is bounded. An explicit error completes a call, but dropping the future
    // leaves its start unmatched all the way to the drain deadline.
    pub(super) fn drained(&self, events: &super::Events) -> Result<bool> {
        let commands = self
            .commands
            .lock()
            .map_err(|_| "invalid list of publications")?;
        if !events.observed(&commands) {
            return Ok(false);
        }
        let rows = self.rows.lock().map_err(|_| "poisoned journey log")?;
        let mut pending = HashSet::new();
        for (i, row) in rows.iter().enumerate() {
            match row["event"].as_str() {
                Some("asr") => {
                    pending.insert((i as u64, "asr_end"));
                }
                Some("tail") => {
                    pending.insert((i as u64, "tail_end"));
                }
                Some(kind @ ("asr_end" | "tail_end")) => {
                    let start = row["body"]["start"]
                        .as_u64()
                        .ok_or("missing RPC reference")?;
                    if !pending.remove(&(start, kind)) {
                        return Err("unmatched journey RPC reply".into());
                    }
                }
                _ => {}
            }
        }
        Ok(pending.is_empty())
    }

    fn inbound(&self, mut u: v1::AudioUtterance) -> Result<v1::AudioUtterance> {
        let &(_, delta) = self.origin.get().ok_or("no clock")?;
        if !matches!(
            u.kind(),
            v1::UtteranceKind::Ambient | v1::UtteranceKind::FollowUp
        ) {
            self.commands
                .lock()
                .map_err(|_| "invalid list of publications")?
                .push(u.utterance_id.clone());
        }
        let captured = u.captured_at_unix_ms;
        let lower = u.audio_start_bound_unix_ms;
        u.captured_at_unix_ms = shifted(captured, delta)?;
        u.audio_start_bound_unix_ms = shifted(lower, delta)?;
        self.record("publication", json!({
            "id": u.utterance_id, "room":u.room_id, "kind":u.kind,
            "capture_epoch":u.capture_epoch,"rate":u.sample_rate,
            "captured_ms":captured,"bound_ms":lower,"test_captured_ms":u.captured_at_unix_ms,
            "test_bound_ms":u.audio_start_bound_unix_ms, "pcm_sha256":sha(&u.pcm_f32le),
            "samples":u.pcm_f32le.len()/4, "wake":u.wake_score, "rms":u.rms,
            "solo":u.uncontested_wake, "ambiguous":u.ambiguous_source,
            "leading_speech_cut":u.leading_speech_cut,"continues":u.continues_segment,
            "parent":u.follow_up_of,"shadow":u.parakeet_shadow_text,"shadow_ms":u.parakeet_latency_ms
        }));
        Ok(u)
    }
}

// Zero is the sentinel for missing evidence. A translation may not invent
// evidence, wrap an age, or turn a known timestamp into the zero sentinel.
fn shifted(ms: u64, delta: i64) -> Result<u64> {
    if ms == 0 {
        return Ok(0);
    }
    ms.checked_add_signed(delta)
        .filter(|&n| n != 0)
        .ok_or_else(|| "impossible fixture timestamp".into())
}

struct Active(Arc<Trace>, bool);

impl Drop for Active {
    fn drop(&mut self) {
        if self.1 {
            self.0.active.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

#[derive(Debug)]
pub(super) struct Audio {
    pub(super) service: Arc<Service>,
    pub(super) playback: UdsAudio,
    pub(super) trace: Arc<Trace>,
}

#[tonic::async_trait]
impl AudioClient for Audio {
    async fn subscribe(&self, ambient: bool) -> Response<StreamOf<Response<v1::AudioUtterance>>> {
        let mut stream = self
            .service
            .subscribe_utterances(Request::new(v1::SubscribeUtterancesRequest {
                include_ambient: ambient,
            }))
            .await?
            .into_inner();
        let guard = Active(self.trace.clone(), ambient);
        if ambient {
            self.trace.active.fetch_add(1, Ordering::SeqCst);
        }
        self.trace.record("subscribe", json!(ambient));
        Ok(Box::pin(async_stream::stream! {
            let active = guard;
            while let Some(received) = stream.next().await {
                let packet = match received {
                    Ok(u) => active.0.inbound(u)
                        .map_err(|_|Status::out_of_range("invalid journey timestamp")),
                    Err(e) => Err(e),
                };
                if let Err(e) = &packet {
                    active.0.record("audio_error",json!(e.code() as i32));
                }
                yield packet;
            }
        }))
    }

    async fn wait_for_command_tail(
        &self,
        r: v1::WaitForCommandTailRequest,
    ) -> Response<v1::CommandTailResult> {
        let index = self.trace.record(
            "tail",
            json!({"id":r.utterance_id,"room":r.room_id,"epoch":r.capture_epoch}),
        );
        let response = self
            .service
            .wait_for_command_tail(Request::new(r))
            .await
            .map(tonic::Response::into_inner);
        self.trace.record("tail_end", json!({"start":index,"state":response.as_ref().ok().map(|v|v.state),"error":response.as_ref().err().map(|e|e.code() as i32)}));
        response
    }

    async fn play(
        &self,
        chunks: ReceiverStream<v1::PlayAudioChunk>,
    ) -> Response<v1::PlayAudioReceipt> {
        let response = self.playback.play(chunks).await;
        self.trace.record("play_end", match &response {
            Ok(r) => json!({"id":r.playback_id,"completed":r.completed,"interrupted":r.interrupted_by_barge_in}),
            Err(e) => json!({"error": e.code() as i32}),
        });
        response
    }

    async fn cancel(&self, r: v1::CancelPlaybackRequest) -> Response<()> {
        self.trace.record("cancel", json!(r.zone_id));
        self.playback.cancel(r).await
    }
}

#[derive(Debug)]
pub(super) struct Speech {
    pub(super) command: UdsMl,
    pub(super) mock: UdsMl,
    pub(super) trace: Arc<Trace>,
}

#[tonic::async_trait]
impl MlClient for Speech {
    async fn transcribe(&self, request: v1::TranscribeRequest) -> Response<v1::TranscribeResponse> {
        if request.mode() != v1::SttMode::Command {
            self.trace.record("excluded_mode", json!(request.mode));
            return Err(Status::unavailable("diagnostic inference outside FJ1-R"));
        }
        let index = self.trace.record(
            "asr",
            json!({
                "pcm_sha256":sha(&request.pcm_f32le), "samples":request.pcm_f32le.len()/4,
                "language": request.language, "rate":request.sample_rate, "beam":request.beam_size,
                "prompt_sha256":sha(request.initial_prompt.as_bytes()),
                "hotwords_sha256":sha(request.hotwords.as_bytes()),
            }),
        );
        let response = self.command.transcribe(request).await;
        self.trace.record(
            "asr_end",
            match &response {
                Ok(r) => json!({"start":index,"text":r.text,"avg_logprob":r.avg_logprob,
                "compression_ratio":r.compression_ratio,"no_speech_prob":r.no_speech_prob,
                "model":r.model_id,"latency_ms":r.latency_ms}),
                Err(e) => json!({"start":index,"error":e.code() as i32}),
            },
        );
        response
    }

    async fn synthesize(
        &self,
        r: v1::SynthesizeRequest,
    ) -> Response<StreamOf<Response<v1::TtsAudioChunk>>> {
        self.mock.synthesize(r).await
    }

    async fn embed_speaker(
        &self,
        _: v1::EmbedSpeakerRequest,
    ) -> Response<v1::SpeakerEmbeddingResponse> {
        Err(Status::unavailable("no speaker identity in FJ1-R"))
    }
    async fn embed_text(&self, r: v1::EmbedTextRequest) -> Response<v1::BatchEmbeddingResponse> {
        self.mock.embed_text(r).await
    }
}

#[test]
fn both_timestamps_keep_elapsed_age_and_unknowns_are_never_filled() -> Result {
    let trace = Trace::default();
    let packet = v1::AudioUtterance {
        kind: v1::UtteranceKind::Command.into(),
        pcm_f32le: vec![0; 128],
        captured_at_unix_ms: 10_000,
        audio_start_bound_unix_ms: 8_002,
        ..Default::default()
    };
    assert!(trace.inbound(packet.clone()).is_err());
    trace.start(5_790)?;
    assert!(trace.start(4).is_err());
    let got = trace.inbound(packet.clone())?;
    assert_eq!(
        got.captured_at_unix_ms - got.audio_start_bound_unix_ms,
        1_998
    );
    assert_eq!(got.captured_at_unix_ms, 15_790);
    assert_eq!(got.pcm_f32le, packet.pcm_f32le);
    assert_eq!(shifted(0, 5000)?, 0);
    assert_eq!(shifted(8123, -8000)?, 123);
    for (ms, d) in [(1, -1), (50, -60), (u64::MAX, 1)] {
        assert!(shifted(ms, d).is_err());
    }
    Ok(())
}
