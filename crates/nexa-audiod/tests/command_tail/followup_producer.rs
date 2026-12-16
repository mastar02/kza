//! OF5-P. Actual per-room producer and Unix RPCs. No ASR, Brain or devices.
use super::*;
use nexa_audiod::dsp::frame_rms;
use serde_json::json;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::time::{Instant, sleep_until};

const PERIOD: Duration = Duration::from_millis(80);
const SHORT: u32 = 2;
const LONG: u32 = 14;
const VOICE: u32 = 15;
const CLOSE: u32 = 8;
const TAIL: u32 = 24;
const BEFORE: u64 = 14 + 24 + 3; // cue, verified parent tail, frames during reply
const FLOOR: f32 = 16.0 / 32768.0;
const RETIRED: f32 = 64.0 / 32768.0;

fn wall_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

struct CheckClock {
    stall: bool,
}

impl WakeEngine for CheckClock {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if self.stall && samples[0].to_bits() == RETIRED.to_bits() {
            // Room inference already runs on the blocking pool. Expire its
            // observation, not the source read, and never change a wire field.
            self.stall = false;
            std::thread::sleep(Duration::from_millis(2100));
        }
        Detector.wake_score(samples)
    }
}

async fn setup(resumed: bool, stall: bool) -> (Lab, Turn) {
    let mut control = CaptureControl::restore(CaptureState::default(), true).unwrap();
    control.acknowledge_resumed(0).unwrap();
    if resumed {
        control.set_muted(true, 0).unwrap();
        control.acknowledge_seal(1).unwrap();
        control.set_muted(false, 1).unwrap();
        control.acknowledge_resumed(2).unwrap();
    }
    let zones = [ZoneState {
        zone_id: "zone_living".into(),
        room_id: "living".into(),
        ma1260_zone: 1,
        ..Default::default()
    }];
    let mut lab = lab_with_control(true, zones, control).await;
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(64);
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("living"),
            Source(rx),
            Detector,
            CheckClock { stall },
            0.4,
        )
        .with_follow_up_window(Duration::from_secs(30))
        .run(
            lab.service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ),
    );
    cue(&tx).await;
    let command = lab.events.message().await.unwrap().unwrap();
    assert_eq!(command.kind(), UtteranceKind::Command);
    assert!(command.uncontested_wake && !command.ambiguous_source);
    assert!(command.follow_up_of.is_empty() && !command.utterance_id.is_empty());
    assert_eq!(command.room_id, "living");
    assert_eq!(command.capture_epoch, if resumed { 2 } else { 0 });
    room_tone(&tx, 24).await;
    assert_eq!(
        inspect(lab.client.clone(), query(&command)).await,
        State::Quiet
    );
    (
        lab,
        Turn {
            command,
            tx,
            stop,
            worker,
        },
    )
}

async fn completed_reply(lab: &mut Lab, tx: &mpsc::Sender<Input>) -> (Instant, u64) {
    let packet = PlayAudioChunk {
        playback_id: "of5-reply".into(),
        zone_id: "zone_living".into(),
        barge_in_token: "of5-token".into(),
        sample_rate: 24_000,
        pcm_f32le: (0..1920)
            .flat_map(|n| {
                let x = if n % 12 < 6 { 0.05_f32 } else { -0.05 };
                x.to_le_bytes()
            })
            .collect(),
        ..Default::default()
    };
    let (send, rx) = mpsc::channel(2);
    send.send(packet.clone()).await.unwrap();
    let mut client = lab.client.clone();
    let reply = tokio::spawn(async move {
        client
            .play_audio_stream(ReceiverStream::new(rx))
            .await
            .unwrap()
            .into_inner()
    });
    loop {
        assert!(!reply.is_finished());
        let zones = lab
            .client
            .get_zones(Empty {})
            .await
            .unwrap()
            .into_inner()
            .zones;
        if zones.iter().any(|z| z.room_id == "living" && z.speaking) {
            break;
        }
        tokio::task::yield_now().await;
    }
    room_tone(tx, 3).await;
    lab.processed("living", BEFORE).await;
    send.send(PlayAudioChunk {
        is_final: true,
        ..packet
    })
    .await
    .unwrap();
    let receipt = reply.await.unwrap();
    let start = (Instant::now(), wall_ms());
    assert!(receipt.completed && !receipt.interrupted_by_barge_in);
    assert_eq!(receipt.playback_id, "of5-reply");
    start
}

struct Timeline {
    start: Instant,
    paced: bool,
    sent: u32,
    worst: Duration,
}

impl Timeline {
    async fn push(&mut self, tx: &mpsc::Sender<Input>, input: Input) -> u64 {
        self.sent += 1;
        let deadline = self.start + PERIOD * self.sent;
        if self.paced {
            sleep_until(deadline).await;
        }
        let before = wall_ms();
        tx.send(input).await.unwrap();
        self.worst = self
            .worst
            .max(Instant::now().saturating_duration_since(deadline));
        before
    }
}

fn level(i: u32) -> f32 {
    (1024 + 32 * i) as f32 / 32768.0
}

fn check_data(parent: &AudioUtterance, follow: &AudioUtterance, gap: u32) {
    assert_eq!(follow.kind(), UtteranceKind::FollowUp);
    assert_eq!(follow.room_id, parent.room_id);
    assert_eq!(follow.capture_epoch, parent.capture_epoch);
    assert!(!follow.utterance_id.is_empty());
    assert_ne!(follow.utterance_id, parent.utterance_id);
    assert_eq!(follow.follow_up_of, parent.utterance_id);
    assert_eq!(follow.wake_score, 0.0);
    assert!(!follow.uncontested_wake && !follow.ambiguous_source);
    assert!(!follow.continues_segment && !follow.leading_speech_cut);
    assert!(follow.parakeet_shadow_text.is_empty());
    assert_eq!(follow.parakeet_latency_ms, 0);
    assert_eq!(follow.sample_rate, 16_000);
    let mut expected = vec![FLOOR; gap.min(4) as usize * FRAME_SAMPLES];
    for i in 0..VOICE {
        expected.extend(std::iter::repeat_n(level(i), FRAME_SAMPLES));
    }
    assert_eq!(follow.pcm_f32le.len(), expected.len() * 4);
    assert!(
        follow
            .pcm_f32le
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&expected)
            .all(|(&bytes, x)| bytes == x.to_le_bytes())
    );
    assert_eq!(follow.rms.to_bits(), frame_rms(&expected).to_bits());
    assert_eq!(follow.speech_ratio, VOICE as f32 / (VOICE + CLOSE) as f32);
}

async fn audit(lab: &mut Lab, turn: Turn, expected: u64) {
    let snapshot = lab
        .client
        .get_microphones(Empty {})
        .await
        .unwrap()
        .into_inner();
    let channel = snapshot
        .microphones
        .iter()
        .find(|m| m.room_id == "living")
        .unwrap();
    assert_eq!((channel.frames_captured, channel.recoveries), (expected, 0));
    let wake = channel.wake.as_ref().unwrap();
    assert_eq!(
        (wake.detected, wake.selected, wake.published, wake.dropped),
        (1, 1, 1, 0)
    );
    turn.stop().await;
    // No producer remains. Wake.published excludes FollowUp, so also check
    // the daemon-wide publication counters on this dedicated service.
    let health = lab.client.get_health(Empty {}).await.unwrap().into_inner();
    for item in [
        "utterances_published=2",
        "utterances_lagged=0",
        "utterances_dropped=0",
        "playbacks_failed=0",
    ] {
        assert!(
            health.detail.split("; ").any(|value| value == item),
            "{item}"
        );
    }
}

async fn contrast(gap: u32, paced: bool, resumed: bool, stall: bool) {
    let (mut lab, turn) = setup(resumed, stall).await;
    let (start, completed) = completed_reply(&mut lab, &turn.tx).await;
    let mut time = Timeline {
        start,
        paced,
        sent: 0,
        worst: Duration::ZERO,
    };
    if !paced {
        // Distinguish receipt and onset, even at millisecond resolution.
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    for n in 1..=gap {
        time.push(&turn.tx, Input::Frame(FLOOR)).await;
        if n == 2 {
            // Use the same barrier after two silent frames. This is the
            // end of the short gap and leaves twelve frames in the long gap.
            lab.processed("living", BEFORE + 2).await;
        }
    }
    let sent = time.push(&turn.tx, Input::Frame(level(0))).await;
    for i in 1..VOICE {
        time.push(&turn.tx, Input::Frame(level(i))).await;
    }
    for i in 1..=CLOSE {
        let value = if i == CLOSE { RETIRED } else { FLOOR };
        time.push(&turn.tx, Input::Frame(value)).await;
    }
    let follow = lab.events.message().await.unwrap().unwrap();
    let received = wall_ms();
    check_data(&turn.command, &follow, gap);
    let captured = follow.captured_at_unix_ms;
    let bound = follow.audio_start_bound_unix_ms;
    assert!(sent > completed && (sent..=received).contains(&captured));
    assert!(bound <= captured);
    assert_eq!(bound == 0, stall);
    assert_eq!(bound > completed, gap == LONG && !stall);

    let key = query(&follow);
    let mut wrong = key.clone();
    wrong.capture_epoch += 1;
    assert_eq!(inspect(lab.client.clone(), wrong).await, State::Unspecified);
    let send = async {
        for i in 0..TAIL {
            time.push(&turn.tx, Input::RoomTone(i)).await;
        }
    };
    let (tail, ()) = tokio::join!(
        timeout(
            Duration::from_millis(2600),
            inspect(lab.client.clone(), key)
        ),
        send
    );
    let resolved = wall_ms();
    let elapsed = start.elapsed();
    assert_eq!(tail.unwrap(), State::Quiet);
    assert!((received..completed + 8000).contains(&resolved));
    assert!(elapsed < Duration::from_secs(8) && resolved - captured < 10_000);
    assert_eq!(time.sent, gap + VOICE + CLOSE + TAIL);
    if paced {
        assert!(time.worst < PERIOD, "paced frame missed its period");
    }
    // Project both versions over the same message. Zero is audiod's
    // initial revision. Its equality to the parent was checked above.
    let transport = bound > completed;
    let first_candidate = follow.capture_epoch != 0 && transport;
    audit(&mut lab, turn, BEFORE + u64::from(time.sent)).await;
    lab.stop().await;
    println!(
        "{}",
        json!({
            "schema":"nexa.of5p.v1","paced":paced,"stall":stall,
            "epoch":follow.capture_epoch,"nominal_voice_ms":gap*80,
            "first_voiced_sent_ms":sent-completed,"capture_ms":captured-completed,
            "bound_ms":(bound!=0).then(|| i128::from(bound)-i128::from(completed)),
            "strictly_after":bound>completed,"prefix_frames":gap.min(4),
            "age_at_receive_ms":received-captured,"age_at_quiet_ms":resolved-captured,
            "quiet_after_ms":resolved-completed,"monotonic_quiet_ms":elapsed.as_millis(),
            "worst_lag_us":paced.then_some(time.worst.as_micros()),
            "published":2,"wakes":1,"quiet":true,"transport_checks":transport,
            "first_candidate_checks":first_candidate
        })
    );
}

#[tokio::test]
async fn accelerated_followup_metadata() {
    timeout(Duration::from_secs(10), async {
        contrast(SHORT, false, true, false).await;
        contrast(LONG, false, true, false).await;
        contrast(LONG, false, false, false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "OF5-P elapsed wall time after the synthetic playback receipt"]
async fn paced_followup_metadata() {
    timeout(Duration::from_secs(25), async {
        contrast(SHORT, true, true, false).await;
        contrast(LONG, true, true, false).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "OF5-P controlled 2.1 s model stall before the final stamp"]
async fn lost_clock_in_trimmed_tail() {
    timeout(Duration::from_secs(8), contrast(LONG, false, true, true))
        .await
        .unwrap();
}
