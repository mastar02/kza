//! HF76-E. Carry the actual winning synthetic waveform from two competing
//! capture pipelines into Brain. Only the recognizers, clocks and home are
//! doubles. The prefix, route, tail query and action receipt are observed.
//! No recognition accuracy or speaker identity can be inferred from tones.

#[path = "competing_cut/ft224.rs"]
mod ft224;

use super::*;
use futures_util::{FutureExt, StreamExt};
use nexa_audiod::{
    arbiter::WakeArbiter,
    capture_seal::{CaptureControl, CaptureState},
    dsp::FRAME_SAMPLES,
    grpc::AudioService,
    hw::{amp::Ma1260, simulation::Simulation},
    ring::CaptureProducer,
    runtime::{RoomPipeline, SharedShadow},
    traits::{AudioError, CaptureCounters, CaptureSource, ShadowStt, VadEngine, WakeEngine},
};
use nexa_config::Ma1260Connection;
use nexa_household::Clock;
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, watch};
use v1::audio_service_server::AudioService as AudioRpc;

type Audio = AudioService<Ma1260, Simulation>;
const Q: f32 = 0.001;
const TRIGGER: f32 = 0.09375;
const VOICE: f32 = 0.0625;
const BODY: f32 = 0.125;

struct Tone(mpsc::Receiver<f32>);
impl CaptureSource for Tone {
    async fn start(&mut self) -> std::result::Result<(), AudioError> {
        Ok(())
    }
    async fn run(
        &mut self,
        mut p: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> std::result::Result<(), AudioError> {
        while let Some(level) = self.0.recv().await {
            p.push(&[level; FRAME_SAMPLES])
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        Ok(())
    }
    async fn stop(&mut self) -> std::result::Result<(), AudioError> {
        Ok(())
    }
}

struct Script;
impl VadEngine for Script {
    fn speech_probability(&mut self, pcm: &[f32]) -> std::result::Result<f32, AudioError> {
        Ok(if pcm[0] >= 0.005 { 0.9 } else { 0. })
    }
}
impl WakeEngine for Script {
    fn wake_score(&mut self, pcm: &[f32]) -> std::result::Result<f32, AudioError> {
        Ok(if pcm[0] == -Q {
            0.99
        } else if pcm[0] == TRIGGER {
            0.90
        } else {
            0.
        })
    }
}
impl ShadowStt for Script {
    fn transcribe(&mut self, _: &[f32]) -> std::result::Result<String, AudioError> {
        Ok(String::new())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Peer {
    None,
    Weak,
    Close,
}

async fn through(service: &Audio, room: &str, target: u64) -> Result {
    loop {
        let snapshot = service
            .get_microphones(Request::new(v1::Empty {}))
            .await?
            .into_inner();
        if snapshot
            .microphones
            .iter()
            .any(|m| m.room_id == room && m.frames_captured >= target)
        {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

async fn elect(
    h: &Harness,
    rooms: &[&str],
    level: impl Fn(&str, usize) -> f32,
) -> Result<(v1::AudioUtterance, v1::CommandTailResult)> {
    let mut control = CaptureControl::restore(CaptureState::default(), true)?;
    control.acknowledge_resumed(0)?;
    let service = Arc::new(AudioService::new(
        Arc::new(Mutex::new(control)),
        Ma1260::new(Ma1260Connection::Simulation),
        Simulation,
        [],
    )?);
    let mut stream = service
        .subscribe_utterances(Request::new(v1::SubscribeUtterancesRequest::default()))
        .await?
        .into_inner();
    let arbiter = WakeArbiter::default();
    let (stop, shutdown) = watch::channel(false);
    let mut workers = Vec::new();
    for &id in rooms {
        let room = h
            .config
            .rooms
            .rooms
            .iter()
            .find(|r| r.room_id == id)
            .ok_or("room missing")?;
        let (tx, rx) = mpsc::channel(8);
        let worker = tokio::spawn(
            RoomPipeline::new(room, Tone(rx), Script, Script, 0.40)
                .with_arbiter(arbiter.clone())
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Script)),
                    shutdown.clone(),
                ),
        );
        for i in 0..65 {
            tx.send(level(id, i)).await?;
        }
        through(&service, id, 65).await?;
        workers.push((id, tx, worker));
    }
    // No room can finalize before both wake claims and all voiced frames.
    for (id, tx, _) in &workers {
        for _ in 65..73 {
            tx.send(Q).await?;
        }
        through(&service, id, 73).await?;
    }
    let clip = stream.next().await.ok_or("missing command")??;
    assert_eq!(clip.kind(), Kind::Command);
    assert!(
        0 < clip.audio_start_bound_unix_ms
            && clip.audio_start_bound_unix_ms <= clip.captured_at_unix_ms
    );
    for (id, tx, _) in &workers {
        for _ in 73..97 {
            tx.send(Q).await?;
        }
        through(&service, id, 97).await?;
    }
    let tail = service
        .wait_for_command_tail(Request::new(wait(&clip)))
        .await?
        .into_inner();
    assert_eq!(tail.state(), v1::CommandTailState::Quiet);
    stop.send_replace(true);
    for (_, _, worker) in workers {
        worker.await??;
    }
    assert!(stream.next().now_or_never().is_none());
    let snapshot = service
        .get_microphones(Request::new(v1::Empty {}))
        .await?
        .into_inner();
    assert_eq!(snapshot.microphones.len(), rooms.len());
    for mic in snapshot.microphones {
        let w = mic.wake.ok_or("missing wake counters")?;
        let won = u64::from(mic.room_id == clip.room_id);
        assert_eq!(w.detected, 1 + w.no_speech);
        assert_eq!((w.selected, w.published, w.yielded), (won, won, 1 - won));
        assert_eq!(w.incomplete + w.dropped + w.recovered, 0);
    }
    Ok((clip, tail))
}

async fn record(
    h: &Harness,
    lost: usize,
    peer: Peer,
) -> Result<(v1::AudioUtterance, v1::CommandTailResult)> {
    // The initial failed wake retains exactly the previous 0/1/2 speech
    // frames on the winning channel. The next 19 frames are identical.
    let mut pattern = [Q; 72];
    pattern[20] = -Q;
    pattern[53 - lost..53].fill(0.03125);
    pattern[53..57].fill(VOICE);
    pattern[57] = TRIGGER;
    pattern[58..64].fill(BODY);
    let rooms: &[&str] = if peer == Peer::None {
        &["escritorio"]
    } else {
        &["escritorio", "hall"]
    };
    let (clip, tail) = elect(h, rooms, |id, i| match (id, pattern[i]) {
        ("hall", _) if i < 53 => Q,
        ("hall", level) if level == VOICE || level == BODY => {
            level * if peer == Peer::Weak { 0.25 } else { 0.875 }
        }
        (_, level) => level,
    })
    .await?;
    assert_eq!(clip.room_id, "escritorio");
    assert_eq!(clip.uncontested_wake, peer == Peer::None);
    // A weak peer cannot clear a clipped prefix by losing the election.
    // Compute both expectations from the stimulus, never from the wire.
    assert_eq!(clip.leading_speech_cut, lost != 0);
    let disputed = match peer {
        Peer::None => false,
        Peer::Weak => lost != 0,
        Peer::Close => true,
    };
    assert_eq!(clip.ambiguous_source, disputed);
    assert!(clip.follow_up_of.is_empty() && clip.parakeet_shadow_text.is_empty());
    assert_eq!(clip.wake_score, 0.90);
    let expected: Vec<_> = pattern[53..72]
        .iter()
        .flat_map(|level| level.to_le_bytes().repeat(FRAME_SAMPLES))
        .collect();
    assert!(clip.pcm_f32le == expected);
    Ok((clip, tail))
}

fn wait(clip: &v1::AudioUtterance) -> v1::WaitForCommandTailRequest {
    v1::WaitForCommandTailRequest {
        utterance_id: clip.utterance_id.clone(),
        room_id: clip.room_id.clone(),
        capture_epoch: clip.capture_epoch,
    }
}

fn read(text: &str) -> v1::TranscribeResponse {
    v1::TranscribeResponse {
        text: text.into(),
        model_id: "whisper-v3-turbo".into(),
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    }
}

async fn submit(
    h: &Harness,
    mut clip: v1::AudioUtterance,
    tail: v1::CommandTailResult,
    text: &str,
) -> Result {
    // Translate the accelerated capture clock into TestClock's epoch.
    // Preserve the interval and place the wake 14 frames before closure.
    h.clock.advance(8);
    let at = u64::try_from(h.clock.now())? - 14 * 80;
    clip.audio_start_bound_unix_ms = at
        .checked_sub(clip.captured_at_unix_ms - clip.audio_start_bound_unix_ms)
        .ok_or("invalid clock")?;
    clip.captured_at_unix_ms = at;
    let answer = h.tail.hold(&clip.utterance_id).await;
    answer.send(Ok(tail)).map_err(|_| "unused native verdict")?;
    h.capture_synthetic_wire(clip, vec![read(text); 2]).await
}

async fn trial(lost: usize, peer: Peer, text: &str) -> Result<bool> {
    let (mut h, ha, mut events) = lit_desk().await?;
    let (clip, tail) =
        tokio::time::timeout(Duration::from_secs(5), record(&h, lost, peer)).await??;
    let expected = wait(&clip);
    let cut = clip.leading_speech_cut;
    let id = clip.utterance_id.clone();
    submit(&h, clip, tail, text).await?;
    let row = turn(&mut events, &id).await?;
    let requests = h.tail.requests.lock().await.clone();
    assert_eq!(row["kind"], Kind::Command.as_str_name());
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    eprintln!(
        "HF76-E lost={lost} peer={peer:?} local={} cut={cut} admitted={} reason={} tail={}",
        text == VOSEO,
        row["admitted"],
        row["reason"],
        requests.len()
    );
    if cut {
        assert!(row["transcript"].is_null() && row["normalized"].is_null());
        assert!(requests.is_empty());
        assert_eq!(row["admitted"], false);
        assert_eq!(row["reason"], "preceding_speech_cut");
        assert!(matches!(h.spoken.try_recv(), Err(Empty)));
        assert!(matches!(h.played.try_recv(), Err(Empty)));
        let history = h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
                limit: 10,
            })
            .await?
            .into_inner()
            .receipts;
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].request_id, "seed");
        drop(events);
        h.stop().await?;
        assert_eq!(sent(&ha).await, ["light/turn_on"]);
    } else {
        assert_eq!(requests, [expected]);
        confirmed_off(h, ha, events, row).await?;
    }
    Ok(!cut)
}

#[tokio::test]
async fn uncut_control_reaches_the_explicit_destination() -> Result {
    for peer in [Peer::None, Peer::Weak, Peer::Close] {
        assert!(trial(0, peer, "Nexa, apagá la luz del escritorio").await?);
    }
    assert!(trial(0, Peer::Weak, VOSEO).await?);
    Ok(())
}

#[tokio::test]
async fn another_room_cannot_turn_a_clipped_prefix_into_a_light_action() -> Result {
    for lost in 1..=2 {
        for peer in [Peer::None, Peer::Weak, Peer::Close] {
            assert!(
                !trial(lost, peer, "Nexa, apagá la luz del escritorio").await?,
                "explicit destination with {lost} missing frames and {peer:?}"
            );
        }
        for peer in [Peer::None, Peer::Weak, Peer::Close] {
            assert!(
                !trial(lost, peer, VOSEO).await?,
                "local destination with {lost} missing frames and {peer:?}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn invalid_synthetic_wires_never_reach_the_script_or_the_home() -> Result {
    let (h, ha, events) = lit_desk().await?;
    for (sample_rate, n) in [(8_000, 4), (16_000, 0), (16_000, 6), (16_000, 4_194_308)] {
        let clip = v1::AudioUtterance {
            sample_rate,
            pcm_f32le: vec![0; n],
            ..Default::default()
        };
        let error = h.capture_synthetic_wire(clip, vec![]).await.unwrap_err();
        assert_eq!(error.to_string(), "invalid synthetic wire capture");
    }
    drop(events);
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_on"]);
    Ok(())
}
