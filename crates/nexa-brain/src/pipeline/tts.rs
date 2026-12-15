use std::{
    error::Error,
    fmt,
    sync::Arc,
    time::{Duration, Instant},
};

use futures_util::StreamExt;
use nexa_proto::v1::{
    self, CancelPlaybackRequest, LiveEventKind, PlayAudioChunk, SynthesizeRequest,
};
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;

use crate::{Brain, clients::StreamOf};

use super::{Turn, turns::Lease};

// Only for a request body closed before the final audio frame. A normal
// drain can take much longer and is still bounded by the caller's deadline.
const EARLY_CLOSE_TIMEOUT: Duration = Duration::from_millis(350);

// This marker is local to the response future. A Cancelled gRPC status
// (even with the same message) is not proof that audiod heard a barge-in.
#[derive(Debug)]
struct BargeIn;

impl fmt::Display for BargeIn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("playback interrupted by barge-in")
    }
}

impl Error for BargeIn {}

pub(super) fn is_barge_in(error: &Status) -> bool {
    error.code() == tonic::Code::Cancelled
        && error.source().is_some_and(|source| source.is::<BargeIn>())
}

impl Brain {
    pub(super) async fn cancel_playback(&self, zone: &str, lease: &Lease) {
        lease
            .cancel_rpc
            .get_or_init(|| async {
                let started = Instant::now();
                let zone_id = self.output_zone(zone);
                let cancelled = tokio::time::timeout(
                    Duration::from_millis(350),
                    self.audio.cancel(CancelPlaybackRequest {
                        zone_id: zone_id.clone(),
                        barge_in_token: lease.id.clone(),
                    }),
                )
                .await;
                let latency_ms = started.elapsed().as_millis();
                match cancelled {
                    Ok(Ok(())) => tracing::info!(%zone_id, latency_ms, status = "cancelled", "TTS playback cancellation acknowledged"),
                    result => {
                        let code = match result {
                            Ok(Err(error)) => error.code(),
                            _ => tonic::Code::DeadlineExceeded,
                        };
                        tracing::warn!(%zone_id, latency_ms, status = ?code, "TTS playback cancellation was not acknowledged");
                    }
                }
            })
            .await;
    }

    pub(crate) async fn say(
        &self,
        turn: &Turn,
        conversation: &str,
        text: impl Into<String>,
    ) -> Result<v1::PlayAudioReceipt, Status> {
        let text = text.into();
        self.speak(
            turn,
            conversation,
            Box::pin(futures_util::stream::iter([text])),
        )
        .await
    }

    pub(super) async fn speak(
        &self,
        turn: &Turn,
        conversation: &str,
        texts: StreamOf<String>,
    ) -> Result<v1::PlayAudioReceipt, Status> {
        let started = Instant::now();
        let result = self.play_speech(turn, conversation, texts).await;
        let zone_id = self.output_zone(&turn.zone);
        let latency_ms = started.elapsed().as_millis();
        let status = playback_status(&result);
        match &result {
            Ok(_) => {
                tracing::info!(%zone_id, utterance_id = %conversation, latency_ms, status, "TTS playback finished")
            }
            Err(error) if is_barge_in(error) => {
                tracing::info!(%zone_id, utterance_id = %conversation, latency_ms, status,
                    reason = "barge_in", "TTS playback interrupted")
            }
            Err(error) => {
                tracing::warn!(%zone_id, utterance_id = %conversation, latency_ms, status,
                code = ?error.code(), "TTS playback failed")
            }
        }
        result
    }

    async fn play_speech(
        &self,
        turn: &Turn,
        conversation: &str,
        mut texts: StreamOf<String>,
    ) -> Result<v1::PlayAudioReceipt, Status> {
        let Some(first) = texts.next().await else {
            return Err(Status::failed_precondition("no speech generated"));
        };
        // Private prompts have no conversation row. Only project these
        // literal notices to live operators, never arbitrary synthesis input.
        let notice = match first.as_str() {
            crate::events::ASK_ROOM_PROMPT => Some(crate::events::ASK_ROOM_PROMPT),
            crate::events::REPEAT_PROMPT => Some(crate::events::REPEAT_PROMPT),
            crate::events::ROOM_VERB_PROMPT => Some(crate::events::ROOM_VERB_PROMPT),
            crate::events::SCENE_NAME_PROMPT => Some(crate::events::SCENE_NAME_PROMPT),
            crate::events::NO_CHANGE_PROMPT => Some(crate::events::NO_CHANGE_PROMPT),
            _ => None,
        };
        let payload = |status: &str| match notice {
            Some(text) => json!({"status": status, "text": text}),
            None => json!({"status": status}),
        };
        let (tx, rx) = mpsc::channel(8);
        let sample_rate = self.config.core.audio.playback_sample_rate;
        let zone = &turn.zone;
        let chunk = |pcm, is_final| PlayAudioChunk {
            playback_id: turn.lease.id.clone(),
            zone_id: self.output_zone(zone),
            sample_rate,
            pcm_f32le: pcm,
            priority: 1,
            barge_in_token: turn.lease.id.clone(),
            is_final,
        };
        let produce = async {
            // Keep the upstream model channel alive until the playback RPC
            // resolves, even if its request body was closed first.
            let mut texts = futures_util::stream::iter([first]).chain(&mut texts);
            let mut sent = false;
            while let Some(text) = texts.next().await {
                if text.trim().is_empty() {
                    continue;
                }
                let mut audio = self
                    .ml
                    .synthesize(SynthesizeRequest {
                        text,
                        voice: self.config.core.ml.tts_voice.clone(),
                        lang_code: self.config.core.ml.tts_lang_code.clone(),
                        speed: 1.0,
                    })
                    .await?;
                let mut finished = false;
                while let Some(frame) = audio.next().await {
                    let frame = frame?;
                    if frame.sample_rate != sample_rate || !frame.pcm_f32le.len().is_multiple_of(4)
                    {
                        return Err(Status::data_loss("invalid TTS audio format"));
                    }
                    if !frame.pcm_f32le.is_empty() {
                        if tx.send(chunk(frame.pcm_f32le, false)).await.is_err() {
                            // A full queue can wake before the stop receipt.
                            // Leave its cause to play, but never report success.
                            return Ok(false);
                        }
                        sent = true;
                    }
                    if frame.is_final {
                        finished = true;
                        break;
                    }
                }
                if !finished {
                    return Err(Status::data_loss("incomplete TTS audio"));
                }
            }
            if !sent {
                return Err(Status::data_loss("TTS generated no audio"));
            }
            Ok(tx.send(chunk(Vec::new(), true)).await.is_ok())
        };
        self.event(LiveEventKind::Tts, zone, conversation, payload("started"));
        let result = async {
            let play = self.audio.play(ReceiverStream::new(rx));
            tokio::pin!(play);
            // Sending the final marker and returning true happen in one poll.
            // Only an early close gets a short grace period for the receipt.
            let (final_sent, early) = tokio::select! {
                biased;
                sent = produce => (sent?, None),
                receipt = &mut play => (false, Some(receipt?)),
                _ = tx.closed() => (false, None),
            };
            let receipt = match early {
                Some(receipt) => receipt,
                None if final_sent => play.await?,
                None => tokio::time::timeout(EARLY_CLOSE_TIMEOUT, play)
                    .await
                    .map_err(|_| Status::deadline_exceeded("missing playback stop receipt"))??,
            };
            if receipt.playback_id != turn.lease.id {
                return Err(Status::data_loss("playback receipt ID mismatch"));
            }
            if receipt.interrupted_by_barge_in {
                if receipt.completed {
                    return Err(Status::data_loss("contradictory playback receipt"));
                }
                // The error also stops a still streaming model in slow_llm.
                let mut stop = Status::cancelled(BargeIn.to_string());
                stop.set_source(Arc::new(BargeIn));
                turn.lease.cancel.cancel();
                return Err(stop);
            }
            if !final_sent {
                return Err(Status::data_loss(
                    "playback stream closed before final chunk",
                ));
            }
            Ok(receipt)
        }
        .await;
        self.event(
            LiveEventKind::Tts,
            zone,
            conversation,
            payload(playback_status(&result)),
        );
        result
    }

    pub(crate) fn output_busy(&self, zone: &str) -> bool {
        self.active.busy(zone)
    }

    pub(crate) async fn announce(
        &self,
        zone: &str,
        message: &str,
    ) -> nexa_household::intercom::Playback {
        use nexa_household::intercom::Playback;
        if !self.zone(zone) {
            return Playback::NotStarted;
        }
        let Some((turn, _)) = self.active.start(zone, &self.shutdown, false) else {
            return Playback::NotStarted;
        };
        let result = tokio::select! {
            biased;
            _ = turn.lease.cancel.cancelled() => None,
            result = tokio::time::timeout(Duration::from_secs(10), self.say(&turn, "", message)) => result.ok(),
        };
        match result {
            Some(Ok(receipt)) if receipt.completed => Playback::Confirmed,
            _ => {
                self.cancel_playback(zone, &turn.lease).await;
                Playback::Uncertain
            }
        }
    }
}

fn playback_status(result: &Result<v1::PlayAudioReceipt, Status>) -> &'static str {
    match result {
        Ok(receipt) if receipt.completed => "completed",
        Err(error) if error.code() == tonic::Code::Cancelled => "cancelled",
        _ => "unconfirmed",
    }
}
