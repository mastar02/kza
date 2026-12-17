//! No weights or network. Only the test client subscribes.
use super::*;
use futures_util::StreamExt;
use nexa_audiod::ring::capture_ring;
use nexa_audiod::traits::CaptureSource;
use nexa_proto::v1::{
    CommandTailState, SubscribeUtterancesRequest, UtteranceKind, WaitForCommandTailRequest,
    WakeCounters,
};

fn silence(samples: usize) -> Waves {
    std::array::from_fn(|_| vec![0.; samples].into())
}

#[test]
fn rejects_empty_partial_unequal_and_nonfinite_input() {
    for n in [0, FRAME_SAMPLES - 1, FRAME_SAMPLES + 1] {
        assert!(feed::validate(&silence(n)).is_err());
    }
    let mut waves = silence(FRAME_SAMPLES);
    waves[2] = vec![0.; 2 * FRAME_SAMPLES].into();
    assert!(feed::validate(&waves).is_err());
    for value in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        waves[2] = vec![value; FRAME_SAMPLES].into();
        assert!(feed::validate(&waves).is_err());
    }
}

#[tokio::test(start_paused = true)]
async fn first_final_insertion_starts_the_timer_even_when_another_room_lags() -> LabResult<()> {
    let launch = Arc::new(Launch::new());
    let mut inputs = Vec::new();
    let mut feeds = JoinSet::new();
    for i in 0..ROOMS.len() {
        let (tx, rx) = capture_ring();
        inputs.push(rx);
        let meter = Arc::<Meter>::default();
        meter.ready.notify_one();
        let pcm = vec![i as f32 / 4.; 2 * FRAME_SAMPLES].into();
        let mut feed = Feed::new(launch.clone(), meter, pcm);
        feeds.spawn(async move { feed.run(tx, Arc::default()).await });
    }
    let begin = Instant::now();
    let observer = tokio::spawn(async move { launch.observe(2).await });
    let mut frame = [0.; FRAME_SAMPLES];
    // Leave room four's one-slot ring full until the other three finish.
    for n in 1..=2 {
        for (i, input) in inputs.iter_mut().take(3).enumerate() {
            assert_eq!(input.read(&mut frame).await, FRAME_SAMPLES);
            assert!(frame.iter().all(|&v| v == i as f32 / 4.));
            assert!(begin.elapsed() >= feed::PERIOD * n);
        }
    }
    tokio::time::sleep(Duration::from_millis(120)).await;
    for _ in 0..2 {
        assert_eq!(inputs[3].read(&mut frame).await, FRAME_SAMPLES);
        assert!(frame.iter().all(|&v| v == 0.75));
    }
    let end = observer.await??;
    assert!(end.duration_since(begin).abs_diff(feed::PERIOD * 2) <= Duration::from_millis(1));
    assert!(end.elapsed().abs_diff(feed::DRAIN) <= Duration::from_millis(1));
    assert!(end.elapsed() < Duration::from_secs(2));
    assert!(feeds.try_join_next().is_none());
    assert!(inputs.iter_mut().all(|rx| rx.try_read(&mut frame) == 0));
    feeds.shutdown().await;
    Ok(())
}

#[test]
fn dropped_before_selection_cannot_certify_delivery_or_complete_observation() -> LabResult<()> {
    let mic = MicrophoneRoomStatus {
        frames_captured: 1,
        wake: Some(WakeCounters {
            detected: 2,
            selected: 1,
            dropped: 1,
            guard_normal_frames: 1,
            ..Default::default()
        }),
        ..Default::default()
    };
    let meter = Meter::default();
    let row = meter.report(&mic, 1, true)?;
    assert_eq!(row["frames_complete"], false);
    assert_eq!(row["selected_unpublished"], 1);
    assert_eq!(row["unresolved_min"], 1);
    Ok(())
}

#[derive(Default)]
struct Voice {
    calls: usize,
    resets: usize,
}

impl VadEngine for Voice {
    fn reset(&mut self) {
        self.resets += 1;
        self.calls = 0;
    }

    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        self.calls += 1;
        Ok(if pcm[0] > 0.1 { 1. } else { 0. })
    }
}

struct Trigger;

impl WakeEngine for Trigger {
    fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        Ok(if pcm[0] > 0.2 { 0.8 } else { 0. })
    }
}

#[derive(Default)]
struct Count(usize);

impl ShadowStt for Count {
    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.0 += 1;
        Ok(String::new())
    }
}

fn fixture() -> Sessions<Voice, Trigger, Count> {
    Sessions {
        prefix: Prefix::Original,
        rooms: std::array::from_fn(|i| {
            Models::new(
                Voice::default(),
                Trigger,
                (i == 0).then_some([Trigger, Trigger]),
            )
        }),
        verifier: Arc::new(Mutex::new(Count::default())),
        serial: tokio::sync::Mutex::new(()),
    }
}

#[cfg(feature = "journey-late-prefix")]
#[test]
fn margin_never_labels_a_reference_row() {
    let mut lab = fixture();
    assert_eq!(lab.prefix.schema(), "nexa-synthetic-journey-r1");
    lab.prefix = Prefix::Margin;
    assert_eq!(lab.prefix.schema(), "nexa-synthetic-journey-lp5-b-r1");
}

// Use real time for RoomPipeline. Its resets and model jobs run off the
// async executor, so advancing virtual time could race the native timeout.
async fn primary(
    rig: &Sessions<Voice, Trigger, Count>,
    trailing: usize,
    expected: CommandTailState,
) -> LabResult<Arc<Service>> {
    let home = service();
    let mut events = home
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: false,
        }))
        .await?
        .into_inner();
    // Wake + 13 post-wake frames. Nonzero quiet is measurable by CommandTails.
    const END: usize = 14;
    let frames = END + trailing;
    let mut waves = silence(frames * FRAME_SAMPLES);
    let mut hall = vec![0.0005; frames * FRAME_SAMPLES];
    hall[..FRAME_SAMPLES].fill(0.25);
    hall[FRAME_SAMPLES..5 * FRAME_SAMPLES].fill(0.125);
    waves[3] = hall.into();
    let client = async {
        let u = events.next().await.ok_or("FJ1 stream ended")??;
        assert_eq!(u.kind(), UtteranceKind::Command);
        assert_eq!(u.room_id, "hall");
        assert_eq!(u.capture_epoch, 0);
        assert_eq!(u.pcm_f32le.len(), END * FRAME_SAMPLES * 4);
        assert!(u.parakeet_shadow_text.is_empty());
        let query = WaitForCommandTailRequest {
            utterance_id: u.utterance_id,
            room_id: u.room_id,
            capture_epoch: u.capture_epoch,
        };
        let result = home
            .wait_for_command_tail(Request::new(query.clone()))
            .await?
            .into_inner();
        LabResult::Ok((query, result.state()))
    };
    let (run, tail) = timeout(Duration::from_secs(8), async {
        tokio::join!(rig.play(home.clone(), waves), client)
    })
    .await?;
    let report = run?;
    let (query, observed) = tail?;
    assert_eq!(observed, expected);
    // Retaining the service after shutdown cannot resurrect the reader.
    let late = home
        .wait_for_command_tail(Request::new(query))
        .await?
        .into_inner();
    assert_eq!(late.state(), CommandTailState::Unspecified);
    assert_eq!(report["eof_timeout"], false);
    assert_eq!(report["subscribers_at_start"], 1);
    assert_eq!(report["subscribers_at_stop"], 1);
    for (i, id) in ROOMS.iter().enumerate() {
        let r = &report["rooms"][i];
        assert_eq!(r["id"], *id);
        assert_eq!(r["frames_complete"], true);
        assert_eq!(r["frames"], frames);
        assert_eq!(r["extra_frames"], if i == 0 { frames } else { 0 });
        assert_eq!(r["published"], u64::from(i == 3));
        assert_eq!(r["unresolved_min"], 0);
    }
    Ok(home)
}

#[tokio::test]
async fn complete_quiet_requires_the_last_real_observation() -> LabResult<()> {
    primary(&fixture(), 24, CommandTailState::Quiet).await?;
    Ok(())
}

#[tokio::test]
async fn active_primary_short_tail_and_reentry_do_not_fabricate_frames() -> LabResult<()> {
    let rig = fixture();
    let home = primary(&rig, 23, CommandTailState::Unspecified).await?;
    assert!(rig.play(home, silence(FRAME_SAMPLES)).await.is_err());
    // A last-frame wake starts a real capture but cannot complete it.
    let mut next = silence(FRAME_SAMPLES);
    next[3] = vec![0.25; FRAME_SAMPLES].into();
    let last = rig.play(service(), next).await?;
    assert_eq!(last["subscribers_at_start"], 0);
    assert_eq!(last["subscribers_at_stop"], 0);
    assert_eq!(last["rooms"][3]["detected"], 1);
    assert_eq!(last["rooms"][3]["unresolved_min"], 1);
    assert_eq!(last["rooms"][3]["published"], 0);
    for model in &rig.rooms {
        let vad = model.vad.lock().map_err(|_| "VAD lock")?;
        assert_eq!((vad.resets, vad.calls), (2, 1));
    }
    assert_eq!(rig.verifier.lock().map_err(|_| "verifier lock")?.0, 0);
    Ok(())
}
