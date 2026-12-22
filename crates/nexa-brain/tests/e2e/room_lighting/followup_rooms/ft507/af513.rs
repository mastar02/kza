//! AF513. Two paced AF509 synthetic inputs in one live RoomPipeline. Only the
//! detector scores, both transcripts, playback and house are scripted. The UDS
//! harness relays the original protobuf requests to that pipeline's service.
use super::*;
use futures_util::{FutureExt, StreamExt};
use nexa_audiod::{
    capture_seal::{CaptureControl, CaptureState},
    dsp::FRAME_SAMPLES,
    grpc::AudioService,
    hw::{amp::Ma1260, simulation::Simulation},
    ring::CaptureProducer,
    runtime::{RoomPipeline, SharedShadow},
    traits::{AudioError, CaptureCounters, CaptureSource, ShadowStt, VadEngine, WakeEngine},
};
use nexa_config::Ma1260Connection;
use std::sync::Mutex;
use tokio::sync::{oneshot, watch};
use v1::{
    CommandTailState::{Continued, Quiet},
    audio_service_server::AudioService as AudioRpc,
};

type Audio = AudioService<Ma1260, Simulation>;
type CaptureResult<T> = std::result::Result<T, AudioError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    Bank,
    Omitted,
    Late,
    Unnamed,
    Conflict,
    MoreSpeech,
    Primary,
    Follow,
}

impl Case {
    fn second(self) -> Kind {
        match self {
            Self::Omitted | Self::Late | Self::Follow => Kind::FollowUp,
            Self::Primary => Kind::Command,
            _ => Kind::MultiRateWake,
        }
    }

    fn witness(self) -> &'static str {
        match self {
            Self::Conflict => "Nexa, prendé la luz",
            Self::Unnamed => BARE,
            _ => OFF,
        }
    }
}

// First endpoint at 13. Ticks 14..=37 are the 24 quiet frames.
// At tick 51 (+38 * 80ms) start the same independent 25-frame voice.
fn level(tick: u64, case: Case) -> f32 {
    match tick {
        0 => 0.8,
        1..=4 => 0.2,
        61 => 0.3,
        51..=75 => 0.04,
        89 | 90 if case == Case::MoreSpeech => 0.04,
        _ => 0.001,
    }
}

struct Tone(Case);

impl CaptureSource for Tone {
    async fn start(&mut self) -> CaptureResult<()> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut sink: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> CaptureResult<()> {
        let start = tokio::time::Instant::now();
        for tick in 0..116 {
            tokio::time::sleep_until(start + Duration::from_millis((tick + 1) * 80)).await;
            sink.push(&[level(tick, self.0); FRAME_SAMPLES])
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        std::future::pending().await
    }

    async fn stop(&mut self) -> CaptureResult<()> {
        Ok(())
    }
}

struct Scores(Case, f32);

impl VadEngine for Scores {
    fn speech_probability(&mut self, pcm: &[f32]) -> CaptureResult<f32> {
        Ok(if pcm[0] > 0.01 { 1. } else { 0. })
    }
}

impl WakeEngine for Scores {
    fn wake_score(&mut self, pcm: &[f32]) -> CaptureResult<f32> {
        let marker = pcm[0] == 0.3;
        self.1 = if marker && self.0 != Case::Primary {
            0.81
        } else {
            0.
        };
        Ok(if pcm[0] == 0.8 || marker && self.0 == Case::Primary {
            0.9
        } else {
            0.
        })
    }

    fn additional_score(&self) -> Option<f32> {
        Some(self.1)
    }
}

struct Witness(Case, Arc<Mutex<Vec<Vec<f32>>>>);

impl ShadowStt for Witness {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, pcm: &[f32]) -> CaptureResult<String> {
        self.1
            .lock()
            .map_err(|_| AudioError::Unavailable)?
            .push(pcm.to_vec());
        Ok(self.0.witness().into())
    }
}

fn check_capture(lab: &Lab, case: Case, clip: &v1::AudioUtterance, first: bool) {
    let kind = if first { Kind::Command } else { case.second() };
    assert_eq!(clip.kind(), kind, "{case:?}");
    let (span, score) = match kind {
        Kind::Command if first => (0..14, 0.9),
        Kind::Command => (46..84, 0.9),
        Kind::MultiRateWake => (45..84, 0.81),
        Kind::FollowUp => (47..76, 0.),
        _ => unreachable!(),
    };
    assert_eq!(clip.wake_score, score);
    assert_eq!(clip.capture_epoch, 2);
    assert_eq!(clip.sample_rate, 16_000);
    assert_eq!(clip.room_id, ROOMS[DESK].0);
    assert!(!clip.utterance_id.is_empty());
    assert!(!clip.leading_speech_cut && !clip.ambiguous_source);
    assert_eq!(clip.uncontested_wake, kind != Kind::FollowUp);
    assert!(
        0 < clip.audio_start_bound_unix_ms
            && clip.audio_start_bound_unix_ms <= clip.captured_at_unix_ms
    );
    assert!(clip.captured_at_unix_ms <= lab.h.clock.now() as u64);
    assert_eq!(
        clip.pcm_f32le.len(),
        (span.end - span.start) as usize * FRAME_SAMPLES * 4,
        "{case:?} {kind:?}"
    );
    for (i, frame) in span.zip(clip.pcm_f32le.as_chunks::<{ FRAME_SAMPLES * 4 }>().0) {
        assert!(
            frame
                .as_chunks::<4>()
                .0
                .iter()
                .all(|s| *s == level(i, case).to_le_bytes()),
            "{case:?} {i}"
        );
    }
}

fn request(u: &v1::AudioUtterance) -> v1::WaitForCommandTailRequest {
    v1::WaitForCommandTailRequest {
        utterance_id: u.utterance_id.clone(),
        room_id: u.room_id.clone(),
        capture_epoch: u.capture_epoch,
    }
}

async fn declined(lab: &mut Lab, audio: &Audio, case: Case, first: &v1::AudioUtterance) -> Result {
    let mut events = room_events(&mut lab.h).await?;
    let (entered, arrived) = oneshot::channel();
    let (respond, acknowledgement) = oneshot::channel();
    *lab.h.tail.next_release.lock().await = Some((entered, acknowledgement));
    let second = if case == Case::Unnamed { BARE } else { OFF };
    lab.h
        .capture_synthetic_wire(first.clone(), vec![read(BARE), read(second)])
        .await?;
    arrived.await?;
    let notice = lab
        .h
        .tail
        .releases
        .lock()
        .await
        .first()
        .cloned()
        .ok_or("missing release")?;
    assert_eq!(
        notice,
        v1::ReleaseRejectedWakeRequest {
            utterance_id: first.utterance_id.clone(),
            room_id: first.room_id.clone(),
            capture_epoch: first.capture_epoch,
        }
    );
    match case {
        Case::Late => (),
        Case::Omitted => respond
            .send(Err(tonic::Status::unimplemented("older receiver")))
            .map_err(|_| "release abandoned")?,
        _ => {
            audio
                .release_rejected_wake(Request::new(notice.clone()))
                .await?;
            respond.send(Ok(())).map_err(|_| "release abandoned")?;
        }
    }
    let step = lab.observe(first, false, [true; 4]).await?;
    silent(lab, &step, "voice_rejected", 1);
    missing_name(&mut events, &first.utterance_id).await?;
    let tail = audio
        .wait_for_command_tail(Request::new(request(first)))
        .await?
        .into_inner();
    assert_eq!(tail.state(), Quiet);
    // The first tail closed after 24 full quiet frames and before the
    // second voice. Use the live capture counter, never refresh either age.
    let progress = audio
        .get_microphones(Request::new(v1::Empty {}))
        .await?
        .into_inner();
    let mic = progress
        .microphones
        .iter()
        .find(|mic| mic.room_id == first.room_id)
        .ok_or("missing microphone")?;
    assert!((38..52).contains(&mic.frames_captured));
    if case == Case::Late {
        // Simulate delayed delivery, even after Brain has stopped waiting.
        audio.release_rejected_wake(Request::new(notice)).await?;
    }
    Ok(())
}

// Hold before forwarding. Only the positive arm waits for a request. Lab::observe
// drains the wire log after each turn and checks its length and all three fields.
async fn inspect(
    lab: &mut Lab,
    audio: &Audio,
    u: &v1::AudioUtterance,
    first: bool,
    expected: Option<v1::CommandTailState>,
    observed: &mut Vec<v1::WaitForCommandTailRequest>,
) -> Result<Step> {
    let reply = lab.h.tail.hold(&u.utterance_id).await;
    let before = lab.state();
    if first {
        lab.h
            .capture_synthetic_wire(u.clone(), vec![read("Nexa, prendé la luz"), read(BARE)])
            .await?;
    } else {
        lab.h.capture.send(Ok(u.clone())).await?;
    }
    if let Some(state) = expected {
        let req = loop {
            if let Some(req) = lab.h.tail.requests.lock().await.first().cloned() {
                break req;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        };
        assert_eq!(req, request(u));
        observed.push(req.clone());
        let verdict = audio
            .wait_for_command_tail(Request::new(req))
            .await?
            .into_inner();
        assert_eq!(verdict.state(), state);
        reply.send(Ok(verdict)).map_err(|_| "tail abandoned")?;
    } else {
        // No default Quiet for an unexpected call, even after this step ends.
        drop(reply);
    }
    let step = lab.observe(u, first, before).await?;
    assert_eq!(step.tail, expected.is_some());
    Ok(step)
}

async fn trial(case: Case) -> Result {
    let mut initial = [true; 4];
    initial[DESK] = case != Case::Follow;
    let mut lab = Lab::open_for(initial, Some(Default::default()), |cfg| {
        cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
            room_id: ROOMS[DESK].0.into(),
            verifier_model: "stt/verifier".into(),
        });
    })
    .await?;
    private_review::private_mode(&mut lab.h, false).await?;
    let mut control = CaptureControl::restore(CaptureState::default(), true)?;
    // Make an omitted epoch distinguishable from the true one on the wire.
    control.set_muted(true, 0)?;
    control.acknowledge_seal(1)?;
    control.set_muted(false, 1)?;
    control.acknowledge_resumed(2)?;
    let audio = Arc::new(AudioService::new(
        Arc::new(Mutex::new(control)),
        Ma1260::new(Ma1260Connection::Simulation),
        Simulation,
        [],
    )?);
    let mut stream = audio
        .subscribe_utterances(Request::new(v1::SubscribeUtterancesRequest::default()))
        .await?
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let calls = Arc::new(Mutex::new(vec![]));
    let desk = lab
        .h
        .config
        .rooms
        .rooms
        .iter()
        .find(|r| r.room_id == ROOMS[DESK].0)
        .ok_or("missing desk")?;
    let worker = tokio::spawn(
        RoomPipeline::new(desk, Tone(case), Scores(case, 0.), Scores(case, 0.), 0.4)
            .with_quiet_context()
            .with_follow_up_window(Duration::from_secs(30))
            .run(
                audio.clone(),
                Arc::new(SharedShadow::new(Witness(case, calls.clone()))),
                shutdown,
            ),
    );
    let first = stream.next().await.ok_or("missing first")??;
    check_capture(&lab, case, &first, true);
    assert!(first.follow_up_of.is_empty() && first.parakeet_shadow_text.is_empty());
    let mut observed = Vec::new();
    if case == Case::Follow {
        let on = inspect(&mut lab, &audio, &first, true, Some(Quiet), &mut observed).await?;
        assert!(on.switch(DESK, true) && on.completed && !on.permit);
    } else {
        declined(&mut lab, &audio, case, &first).await?;
    }
    let second = stream.next().await.ok_or("missing second")??;
    check_capture(&lab, case, &second, false);
    assert_eq!(first.capture_epoch, second.capture_epoch);
    assert_ne!(first.utterance_id, second.utterance_id);
    assert_eq!(
        second.follow_up_of,
        if case.second() == Kind::FollowUp {
            &first.utterance_id
        } else {
            ""
        }
    );
    assert!(second.audio_start_bound_unix_ms > first.captured_at_unix_ms);
    let mut events = room_events(&mut lab.h).await?;
    let tail = match case {
        Case::MoreSpeech => Some(Continued),
        Case::Primary | Case::Bank | Case::Follow => Some(Quiet),
        Case::Conflict | Case::Unnamed | Case::Omitted | Case::Late => None,
    };
    let off = inspect(&mut lab, &audio, &second, false, tail, &mut observed).await?;
    if case.second() == Kind::MultiRateWake {
        let msg = event(&mut events, Event::Turn, &second.utterance_id).await?;
        let turn: Value = serde_json::from_str(&msg.payload_json)?;
        assert_eq!(turn["kind"], Kind::MultiRateWake.as_str_name());
        assert_eq!(off.reads, 1);
        assert_eq!(
            turn["multi_rate_gate"],
            match case {
                Case::Conflict => "tokens_disagree",
                Case::Unnamed => "missing_name",
                _ => "matched",
            }
        );
        assert_eq!(
            turn["reason"],
            match case {
                Case::MoreSpeech => "speech_continued",
                Case::Bank => "verified_multi_rate_wake",
                _ => "unverified_multi_rate_wake",
            }
        );
    }
    match case {
        Case::Omitted | Case::Late => silent(&lab, &off, "expired_followups", 0),
        Case::Unnamed | Case::Conflict => silent(&lab, &off, "voice_rejected", 1),
        Case::MoreSpeech => {
            assert_eq!(off.decision, "voice_rejected");
            assert!(off.tail && !off.admitted && !off.activity() && off.effects.is_empty());
        }
        Case::Follow => assert!(off.hit(DESK, false)),
        Case::Primary | Case::Bank => {
            assert!(off.switch(DESK, false) && off.completed && !off.permit);
            let duplicate = deliver(&mut lab, second.clone(), false).await?;
            silent(&lab, &duplicate, "duplicate_captures", 0);
        }
    }
    // Count only UDS calls from Brain. The explicit first-tail probe in
    // declined() goes directly to the live pipeline, outside this log.
    let expected = match case {
        Case::Follow => vec![request(&first), request(&second)],
        Case::Bank | Case::Primary | Case::MoreSpeech => vec![request(&second)],
        Case::Conflict | Case::Unnamed | Case::Omitted | Case::Late => vec![],
    };
    let requests = lab.h.tail.requests.clone();
    let releases = lab.h.tail.releases.clone();
    stop.send_replace(true);
    worker.await??;
    assert!(stream.next().now_or_never().is_none());
    check_witness(
        case,
        second,
        calls.lock().map_err(|_| "witness poisoned")?.as_slice(),
    );
    lab.close().await?;
    // Include requests arriving after the last drain, through UDS shutdown.
    observed.append(&mut *requests.lock().await);
    assert_eq!(observed, expected, "{case:?}");
    assert_eq!(
        releases.lock().await.len(),
        usize::from(case != Case::Follow)
    );
    Ok(())
}

fn check_witness(case: Case, second: v1::AudioUtterance, calls: &[Vec<f32>]) {
    if case.second() == Kind::MultiRateWake {
        assert_eq!(calls.len(), 1);
        assert_eq!(second.parakeet_shadow_text, case.witness());
        let pad = 4 * FRAME_SAMPLES;
        assert_eq!(calls[0].len(), second.pcm_f32le.len() / 4 + 2 * pad);
        assert!(
            calls[0][..pad]
                .iter()
                .chain(&calls[0][calls[0].len() - pad..])
                .all(|v| *v == 0.)
        );
        assert!(
            calls[0][pad..calls[0].len() - pad]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .eq(second.pcm_f32le)
        );
    } else {
        assert!(calls.is_empty() && second.parakeet_shadow_text.is_empty());
    }
}

#[tokio::test]
async fn quiet_rejection_releases_only_an_independent_verified_wake() -> Result {
    tokio::time::timeout(Duration::from_secs(18), trial(Case::Bank)).await?
}

#[tokio::test]
async fn omitted_and_late_receipts_preserve_the_unusable_parent() -> Result {
    tokio::time::timeout(Duration::from_secs(18), async {
        tokio::try_join!(trial(Case::Omitted), trial(Case::Late))?;
        Ok(())
    })
    .await?
}

#[tokio::test]
async fn secondary_still_needs_a_name_agreement_and_a_quiet_tail() -> Result {
    tokio::time::timeout(Duration::from_secs(18), async {
        tokio::try_join!(
            trial(Case::Unnamed),
            trial(Case::Conflict),
            trial(Case::MoreSpeech)
        )?;
        Ok(())
    })
    .await?
}

#[tokio::test]
async fn primary_and_legitimate_followup_still_work() -> Result {
    tokio::time::timeout(Duration::from_secs(18), async {
        tokio::try_join!(trial(Case::Primary), trial(Case::Follow))?;
        Ok(())
    })
    .await?
}
