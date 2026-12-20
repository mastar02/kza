//! FT68. One independent local tail lookup at subscriber receipt, never a
//! replacement for Brain's later lookup. Keep the original four-room clock,
//! ambient demand, EOF and shutdown. No delayed retry or synthetic silence.
use super::{Case, Result, Rig, array, sha, v1};
use futures_util::{Stream, StreamExt, stream::FuturesOrdered};
use serde_json::{Value, json};
use std::future::{Future, ready};
use std::time::Duration;
use tokio::time::{Instant, timeout};
use tonic::{Request, Response, Status};
use v1::audio_service_server::AudioService as Rpc;
use v1::{
    AudioUtterance, CommandTailResult, SubscribeUtterancesRequest, UtteranceKind,
    WaitForCommandTailRequest,
};

type Reply = std::result::Result<Response<CommandTailResult>, Status>;
const BUDGET: Duration = Duration::from_millis(2600);

fn micros(origin: Instant) -> Result<u64> {
    Ok(origin.elapsed().as_micros().try_into()?)
}

async fn observe<F: Future<Output = Reply>>(
    origin: Instant,
    received_us: u64,
    u: AudioUtterance,
    query: &impl Fn(WaitForCommandTailRequest) -> F,
) -> Result<Value> {
    let request = WaitForCommandTailRequest {
        utterance_id: u.utterance_id.clone(),
        room_id: u.room_id.clone(),
        capture_epoch: u.capture_epoch,
    };
    let started_us = micros(origin)?;
    // A stalled client is a failed measurement, not a server verdict.
    let reply = timeout(BUDGET, query(request)).await?;
    let ended_us = micros(origin)?;
    let (state, error) = match reply {
        Ok(r) if (0..=2).contains(&r.get_ref().state) => (Some(r.into_inner().state), None),
        Err(e) if e.code() != tonic::Code::Ok => (None, Some(e.code() as i32)),
        _ => return Err("invalid FT68 reply".into()),
    };
    Ok(json!({
        "id":u.utterance_id, "room":u.room_id, "kind":u.kind,
        "capture_epoch":u.capture_epoch, "rate":u.sample_rate,
        "captured_ms":u.captured_at_unix_ms, "bound_ms":u.audio_start_bound_unix_ms,
        "pcm_sha256":sha(&u.pcm_f32le), "samples":u.pcm_f32le.len()/4,
        "wake":u.wake_score, "rms":u.rms, "solo":u.uncontested_wake,
        "ambiguous":u.ambiguous_source, "leading_speech_cut":u.leading_speech_cut,
        "continues":u.continues_segment, "parent":u.follow_up_of,
        "shadow_sha256":sha(u.parakeet_shadow_text.as_bytes()), "shadow_ms":u.parakeet_latency_ms,
        "received_us":received_us, "started_us":started_us, "ended_us":ended_us,
        "state":state, "error":error,
    }))
}

async fn collect<F: Future<Output = Reply>>(
    case: &Case,
    mut events: impl Stream<Item = std::result::Result<AudioUtterance, Status>> + Unpin,
    play: impl Future<Output = Result<Value>>,
    query: impl Fn(WaitForCommandTailRequest) -> F,
) -> Result<Value> {
    let mut ambient = 0_usize;
    let mut followup = 0_usize;
    let mut commands: Vec<Value> = Vec::new();
    let mut pending = FuturesOrdered::new();
    let mut audio = None;
    tokio::pin!(play);
    let origin = Instant::now();
    loop {
        // Poll each newly queued RPC before accepting another item, even
        // during a burst. Later RPCs can finish first. On return or error
        // dropping this collection cancels every outstanding local reader.
        let packet = tokio::select! {
            biased;
            Some(done) = pending.next(), if !pending.is_empty() => {
                commands.push(done?);
                continue;
            }
            next = events.next() => next.ok_or("FT68 stream closed")?.map_err(|_| "FT68 stream error")?,
            result = &mut play, if audio.is_none() => {
                audio = Some(result?);
                continue;
            }
            // play has joined every producer. Drain only events already
            // buffered, including any queued by the last poll of play.
            () = ready(()), if audio.is_some() => break,
        };
        let received_us = micros(origin)?;
        match packet.kind() {
            UtteranceKind::Ambient => ambient += 1,
            UtteranceKind::FollowUp => followup += 1,
            UtteranceKind::Command | UtteranceKind::MultiRateWake => {
                if packet.pcm_f32le.is_empty()
                    || !packet.pcm_f32le.len().is_multiple_of(4)
                    || !packet.wake_score.is_finite()
                    || !packet.rms.is_finite()
                {
                    return Err("invalid FT68 publication".into());
                }
                pending.push_back(observe(origin, received_us, packet, &query));
            }
            _ => return Err("unexpected FT68 publication kind".into()),
        }
    }
    while let Some(done) = pending.next().await {
        commands.push(done?);
    }
    let elapsed_us = micros(origin)?;
    Ok(json!({
        "schema":"nexa-synthetic-ft68-tails-v1", "case":case,
        "audio":audio.ok_or("missing FT68 audio")?, "elapsed_us":elapsed_us,
        "ambient":ambient, "followup":followup, "commands":commands,
    }))
}

async fn listen(
    case: &Case,
    service: &array::Service,
    play: impl Future<Output = Result<Value>>,
) -> Result<Value> {
    let events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: true,
        }))
        .await?
        .into_inner();
    collect(case, events, play, |q| {
        service.wait_for_command_tail(Request::new(q))
    })
    .await
}

pub(super) async fn run(rig: &Rig, case: &Case, waves: array::Waves) -> Result<Value> {
    let service = array::service();
    listen(case, &service, rig.play(service.clone(), waves)).await
}

#[cfg(test)]
#[path = "tail_probe/tests.rs"]
mod tests;
