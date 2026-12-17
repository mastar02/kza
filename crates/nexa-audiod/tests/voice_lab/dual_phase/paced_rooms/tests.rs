use super::*;
use nexa_audiod::ring::capture_ring_with_frames;
use nexa_audiod::traits::DisabledShadow;
use nexa_proto::v1::WakeCounters;

#[tokio::test(start_paused = true)]
async fn producers_share_a_gate_and_absolute_deadlines_without_padding() {
    let gate = Arc::new(Launch::new());
    let mut feeds = JoinSet::new();
    let mut streams = Vec::new();
    for i in 0..4 {
        let (tx, rx) = capture_ring_with_frames(2);
        let meter = Meter::default();
        streams.push((rx, meter.clone()));
        let mut source = Feed {
            gate: gate.clone(),
            meter,
            pcm: vec![i as f32 / 4.; 2 * FRAME_SAMPLES].into(),
        };
        feeds.spawn(async move { source.run(tx, Arc::default()).await });
    }
    sleep(Duration::from_millis(300)).await;
    assert!(gate.origin.get().is_none());
    let mut frame = [0.; FRAME_SAMPLES];
    for (rx, _) in &mut streams {
        assert_eq!(rx.try_read(&mut frame), 0);
    }
    let origin = gate.start().await;
    for n in 1..=2 {
        for (i, (rx, _)) in streams.iter_mut().enumerate() {
            assert_eq!(rx.read(&mut frame).await, FRAME_SAMPLES);
            assert!(frame.iter().all(|&v| v == i as f32 / 4.));
            assert!(origin.elapsed() >= n * cadence::PERIOD);
        }
    }
    sleep(cadence::PERIOD).await;
    for (mut rx, meter) in streams {
        assert_eq!(rx.try_read(&mut frame), 0);
        let last = *meter.last.get().unwrap();
        assert!(last >= origin + 2 * cadence::PERIOD);
        assert!(last < origin + 3 * cadence::PERIOD);
        assert_eq!(
            meter.clock.report("test", 2)["late_us"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }
    assert!(feeds.try_join_next().is_none());
    feeds.shutdown().await;
}

fn completed() -> MicrophoneRoomStatus {
    MicrophoneRoomStatus {
        frames_captured: 1,
        wake: Some(WakeCounters {
            guard_normal_frames: 1,
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[tokio::test(start_paused = true)]
async fn disputed_selection_waits_from_the_first_end_even_if_other_drops_are_visible() {
    let service = service();
    let mut microphones = ROOMS.map(|id| MicrophoneRoomStatus {
        room_id: id.into(),
        ..completed()
    });
    let w = microphones[0].wake.as_mut().unwrap();
    w.selected = 1;
    w.dropped = 1;
    service.update_microphones(microphones.into()).unwrap();
    let meters: [Meter; 4] = Default::default();
    let first = Tick::now();
    for meter in meters.iter().rev() {
        meter.trace.lock().unwrap().push([0., 0., 0.125]);
        meter.last.set(Tick::now()).unwrap();
        sleep(Duration::from_millis(50)).await;
    }
    let end = closing_time(&service, &meters, 1).await;
    assert_eq!(end, first);
    assert!((STOP..Duration::from_secs(2)).contains(&first.elapsed()));
}

#[derive(Default)]
struct Voice {
    resets: u32,
    calls: usize,
}

impl VadEngine for Voice {
    fn reset(&mut self) {
        self.calls = 0;
        self.resets += 1;
    }

    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        self.calls += 1;
        Ok(if frame[0] > 0.1 { 1. } else { 0. })
    }
}

struct Trigger;

impl WakeEngine for Trigger {
    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        Ok(if frame[0] > 0.2 { 0.8 } else { 0. })
    }
}

#[tokio::test]
async fn real_pipelines_publish_one_aligned_primary_and_reset_for_the_next_case() {
    let models = std::array::from_fn(|i| Models::new(i, Voice::default(), || Trigger));
    let shadow = Arc::new(SharedShadow::new(DisabledShadow));
    let mut hall = vec![0.; 16 * FRAME_SAMPLES];
    hall[..FRAME_SAMPLES].fill(0.25);
    hall[FRAME_SAMPLES..5 * FRAME_SAMPLES].fill(0.125);
    let mut waves: Waves = std::array::from_fn(|_| vec![0.; hall.len()].into());
    waves[3] = hall.into();
    let first = run_rooms(&models, &shadow, waves, false).await;
    assert_eq!(first["rooms"].as_array().unwrap().len(), 4);
    for i in 0..4 {
        let r = &first["rooms"][i];
        assert_eq!(r["lag_us"].as_array().unwrap().len(), 16);
        assert_eq!(r["wake_us"].as_array().unwrap().len(), 16);
        assert_eq!(r["published"], u64::from(i == 3));
        assert_eq!(r["recoveries"], 0);
    }
    let clips = first["clips"].as_array().unwrap();
    assert_eq!(clips.len(), 1);
    assert_eq!(clips[0]["room"], 3);
    assert_eq!(clips[0]["kind"], 1);
    assert_eq!(clips[0]["start"], 0);
    assert_eq!(clips[0]["end"], 14 * FRAME_SAMPLES);
    assert_eq!(clips[0]["shadow"], "");
    let silence: Waves = std::array::from_fn(|_| vec![0.; 2 * FRAME_SAMPLES].into());
    let next = run_rooms(&models, &shadow, silence, false).await;
    assert_eq!(next["clips"], json!([]));
    for room in models {
        let vad = room.vad.lock().unwrap();
        assert_eq!((vad.resets, vad.calls), (2, 2));
    }
}

fn secondary() -> (AudioUtterance, Waves) {
    let mut samples = vec![0.; 3 * FRAME_SAMPLES];
    samples[FRAME_SAMPLES..2 * FRAME_SAMPLES].fill(0.125);
    let u = AudioUtterance {
        room_id: ROOMS[0].into(),
        utterance_id: "trial".into(),
        sample_rate: SAMPLE_RATE,
        kind: UtteranceKind::MultiRateWake as i32,
        pcm_f32le: (0.125_f32).to_le_bytes().repeat(FRAME_SAMPLES),
        parakeet_shadow_text: "sintético".into(),
        parakeet_latency_ms: 27,
        ..Default::default()
    };
    (u, std::array::from_fn(|_| samples.clone().into()))
}

#[test]
fn reception_is_exact_and_follow_up_is_not_a_wake() {
    let (mut u, waves) = secondary();
    let mut log = Log::default();
    log.record(u.clone(), &waves, Duration::from_micros(321_987));
    u.kind = UtteranceKind::FollowUp as i32;
    log.record(u, &waves, Duration::from_secs(1));
    assert_eq!(log.counts, [1, 0, 0, 0]);
    assert_eq!(
        log.clips,
        vec![json!({
            "kind":5, "room":0, "start":FRAME_SAMPLES, "end":2*FRAME_SAMPLES,
            "received_us":321987, "shadow":"sintético", "shadow_ms":27,
        })]
    );
}

#[test]
#[should_panic(expected = "ambiguous VT3 clip")]
fn repeated_intervals_are_not_guessed() {
    interval(&[0.; 2 * FRAME_SAMPLES], &[0; 4 * FRAME_SAMPLES]);
}

#[test]
#[should_panic(expected = "VT3 clip outside wave")]
fn pcm_must_match_even_the_sign_of_zero() {
    interval(&[-0.; FRAME_SAMPLES], &[0; 4 * FRAME_SAMPLES]);
}

#[test]
#[should_panic(expected = "VT3 incomplete final inference")]
fn a_capture_heartbeat_cannot_replace_the_last_observation() {
    let mut mic = completed();
    mic.wake.as_mut().unwrap().guard_normal_frames = 0;
    room_report(&mic, &Meter::default(), 1, 0);
}

#[test]
#[should_panic(expected = "VT3 subscriber missed a publication")]
fn missing_events_do_not_pass_as_empty_deliveries() {
    let mut mic = completed();
    let w = mic.wake.as_mut().unwrap();
    w.selected = 1;
    w.published = 1;
    room_report(&mic, &Meter::default(), 1, 0);
}

#[test]
#[should_panic(expected = "VT3 unsettled selection")]
fn missing_ack_is_not_reported_as_a_drop() {
    let mut mic = completed();
    mic.wake.as_mut().unwrap().selected = 1;
    room_report(&mic, &Meter::default(), 1, 0);
}

// Use the existing secondary_commit timing (source frames 21, 24 and 37),
// but trigger through the real 11/10 view rather than injecting a bank score.
struct ViewTrigger {
    active: bool,
    calls: usize,
}

impl WakeEngine for ViewTrigger {
    fn reset(&mut self) {
        self.calls = 0;
    }

    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        self.calls += 1;
        Ok(if self.active && self.calls == 24 {
            0.81
        } else {
            0.
        })
    }
}

struct CheckPadding(Arc<[f32]>);

impl ShadowStt for CheckPadding {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        let pad = 4 * FRAME_SAMPLES;
        assert_eq!(samples.len(), self.0.len() + 2 * pad);
        assert!(
            samples[..pad]
                .iter()
                .chain(&samples[samples.len() - pad..])
                .all(|&v| v == 0.)
        );
        assert!(samples[pad..samples.len() - pad] == *self.0);
        Ok("verified".into())
    }
}

#[tokio::test]
async fn secondary_can_arrive_after_the_final_frame_without_extending_its_pcm() {
    let models = std::array::from_fn(|i| {
        let mut opened = 0;
        Models::new(i, Voice::default(), || {
            opened += 1;
            ViewTrigger {
                active: i == 0 && opened == 2,
                calls: 0,
            }
        })
    });
    let mut desk = vec![0.001; 38 * FRAME_SAMPLES];
    desk[4 * FRAME_SAMPLES..29 * FRAME_SAMPLES].fill(0.125);
    let mut waves: Waves = std::array::from_fn(|_| vec![0.; desk.len()].into());
    waves[0] = desk.into();
    let verifier = Arc::new(SharedShadow::new(CheckPadding(waves[0].clone())));
    let result = run_rooms(&models, &verifier, waves, false).await;
    let clips = result["clips"].as_array().unwrap();
    assert_eq!(clips.len(), 1);
    let clip = &clips[0];
    assert_eq!(clip["room"], 0);
    assert_eq!(clip["kind"], 5);
    assert_eq!(clip["start"], 0);
    assert_eq!(clip["end"], 38 * FRAME_SAMPLES);
    assert_eq!(clip["shadow"], "verified");
    // 25 * 80 ms until opening, then the real 1,500 ms priority window.
    assert!(clip["received_us"].as_u64().unwrap() >= 3_500_000);
    let desk = &result["rooms"][0];
    assert_eq!(desk["frames"], 38);
    assert_eq!(desk["selected"], 1);
    assert_eq!(desk["published"], 1);
    assert_eq!(desk["dropped"], 0);
}

#[path = "tests/clash.rs"]
mod clash;
