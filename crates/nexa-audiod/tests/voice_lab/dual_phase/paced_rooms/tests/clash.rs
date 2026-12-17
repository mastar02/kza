//! VT4-A. Force the order at the commit boundary, not a guessed model latency.
//! This characterizes publication, not speaker identity or an action.
use super::*;
use std::sync::mpsc as blocking;
use tokio::sync::oneshot;

const DESK_END: usize = 38;
const CROSS: usize = 44;
const LIVING_END: usize = CROSS + 14;
const FRAMES: usize = LIVING_END + 24 + 1; // Complete tail plus a fence.
const GUARD: Duration = Duration::from_secs(4);

fn signals(prefix: usize) -> Waves {
    let mut waves: Waves = std::array::from_fn(|_| vec![0.001; FRAMES * FRAME_SAMPLES].into());
    let desk = Arc::get_mut(&mut waves[0]).unwrap();
    desk[4 * FRAME_SAMPLES..29 * FRAME_SAMPLES].fill(0.125);
    let living = Arc::get_mut(&mut waves[1]).unwrap();
    living[prefix * FRAME_SAMPLES..(prefix + 3) * FRAME_SAMPLES].fill(0.1875);
    living[CROSS * FRAME_SAMPLES..(CROSS + 5) * FRAME_SAMPLES].fill(0.1875);
    waves
}

struct Verify {
    check: CheckPadding,
    entered: Option<oneshot::Sender<()>>,
    release: blocking::Receiver<()>,
}

impl ShadowStt for Verify {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, padded: &[f32]) -> Result<String, AudioError> {
        let text = self.check.transcribe(padded)?;
        self.entered.take().unwrap().send(()).unwrap();
        self.release.recv_timeout(GUARD).unwrap();
        Ok(text)
    }
}

enum Pulse {
    View(ViewTrigger),
    Living {
        next: usize,
        release: blocking::Receiver<()>,
        processed: Option<oneshot::Sender<()>>,
    },
}

impl Pulse {
    fn view(active: bool) -> Self {
        Self::View(ViewTrigger { active, calls: 0 })
    }
}

impl WakeEngine for Pulse {
    fn reset(&mut self) {
        match self {
            Self::View(view) => view.reset(),
            Self::Living { next, .. } => *next = 0,
        }
    }

    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        match self {
            Self::View(view) => view.wake_score(frame),
            Self::Living {
                next,
                release,
                processed,
            } => {
                let i = *next;
                *next += 1;
                if i == CROSS {
                    assert!(frame.iter().all(|&v| v == 0.1875));
                    release.recv_timeout(GUARD).unwrap();
                    return Ok(0.93);
                }
                // Inference for the next frame fences begin_with_lead, not
                // merely the return of the preceding detector score.
                if i == CROSS + 1 {
                    processed.take().unwrap().send(()).unwrap();
                }
                Ok(0.)
            }
        }
    }
}

async fn check_clip(service: &Service, u: &AudioUtterance) {
    assert!(u.uncontested_wake && !u.ambiguous_source && !u.leading_speech_cut);
    assert!(u.follow_up_of.is_empty());
    assert!((1..=u.captured_at_unix_ms).contains(&u.audio_start_bound_unix_ms));
    let desk = u.room_id == ROOMS[0];
    assert_eq!(
        u.kind(),
        if desk {
            UtteranceKind::MultiRateWake
        } else {
            UtteranceKind::Command
        }
    );
    assert_eq!(u.wake_score, if desk { 0.81 } else { 0.93 });
    let request = WaitForCommandTailRequest {
        utterance_id: u.utterance_id.clone(),
        room_id: u.room_id.clone(),
        capture_epoch: u.capture_epoch,
    };
    assert_eq!(tail_state(service, request, 500).await, "quiet");
}

fn counters(mic: &MicrophoneRoomStatus, meter: &Meter, i: usize, seen: u64) -> Value {
    let report = room_report(mic, meter, FRAMES, seen);
    let max_lag_us = report["lag_us"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .max()
        .unwrap();
    // An entire frame of source jitter could invalidate the intended geometry.
    assert!(max_lag_us < 80_000);
    for (j, &[primary, extra, _]) in meter.trace.lock().unwrap().iter().enumerate() {
        assert_eq!(primary, if i == 1 && j == CROSS { 0.93 } else { 0. });
        assert_eq!(extra, if i == 0 && j == 21 { 0.81 } else { 0. });
    }
    let w = mic.wake.as_ref().unwrap();
    assert_eq!((w.no_speech, w.incomplete, w.recovered), (0, 0, 0));
    json!({
        "room":i, "frames":mic.frames_captured, "max_lag_us":max_lag_us,
        "detected":w.detected, "selected":w.selected, "yielded":w.yielded,
        "published":w.published, "dropped":w.dropped,
    })
}

async fn exercise(contact: bool, desk_first: bool) {
    // The triggers are 1,600 ms apart (desk open 24, living 44). Only the
    // three voiced marks change: 35..=37 intersect desk, 39..=41 do not.
    // Unvoiced pre-roll still overlaps in both conditions.
    let prefix = if contact { 35 } else { 39 };
    let waves = signals(prefix);
    let (entered, verified_input) = oneshot::channel();
    let (allow_verify, verify) = blocking::channel();
    let verifier = Arc::new(SharedShadow::new(Verify {
        check: CheckPadding(Arc::from(&waves[0][..DESK_END * FRAME_SAMPLES])),
        entered: Some(entered),
        release: verify,
    }));
    let (allow_primary, primary) = blocking::channel();
    let (processed, fence) = oneshot::channel();
    let mut living = Some(Pulse::Living {
        next: 0,
        release: primary,
        processed: Some(processed),
    });
    let service = service();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let gate = Arc::new(Launch::new());
    let arbiter = WakeArbiter::default();
    let meters: [Meter; 4] = Default::default();
    let (stop, shutdown) = watch::channel(false);
    let mut workers = JoinSet::new();
    for (i, id) in ROOMS.into_iter().enumerate() {
        let definition = RoomDefinition {
            room_id: id.into(),
            name: id.into(),
            ma1260_zone: (i + 1) as u8,
            ..room()
        };
        let main = if i == 1 {
            living.take().unwrap()
        } else {
            Pulse::view(false)
        };
        let views = (i == 0).then(|| [Pulse::view(true), Pulse::view(false)]);
        let pipe = RoomPipeline::new(
            &definition,
            Feed {
                gate: gate.clone(),
                meter: meters[i].clone(),
                pcm: waves[i].clone(),
            },
            Voice::default(),
            Measured::<_, OpenWakeWord> {
                input: probe_input::Input::Mixed,
                delay: delayed_probe::Delay::new(0),
                engine: Arc::new(Mutex::new(WakeBank::new(main, views))),
                probe: None,
                additional: None,
                trace: meters[i].trace.clone(),
                cursor: None,
            },
            0.40,
        )
        .with_arbiter(arbiter.clone());
        workers.spawn(pipe.run(service.clone(), verifier.clone(), shutdown.clone()));
    }
    let origin = gate.start().await;
    let mut clips = Vec::new();
    verified_input.await.unwrap();
    let release = || {
        let time = origin.elapsed().as_micros();
        allow_verify.send(()).unwrap();
        time
    };
    let early = desk_first.then(release);
    if desk_first {
        let u = events.next().await.unwrap().unwrap();
        assert_eq!(u.room_id, ROOMS[0]);
        clips.push((u, origin.elapsed()));
        assert_eq!(
            snapshot(&service).await[1].wake.as_ref().unwrap().detected,
            0
        );
    }
    allow_primary.send(()).unwrap();
    fence.await.unwrap();
    let fence_us = origin.elapsed().as_micros();
    let at_fence = snapshot(&service).await;
    assert_eq!(
        at_fence[0].wake.as_ref().unwrap().published,
        u64::from(desk_first)
    );
    assert_eq!(at_fence[1].wake.as_ref().unwrap().detected, 1);
    let release_us = early.unwrap_or_else(release);

    // Drain through the same complete-frame barrier as VT3. Do not infer
    // which room won from an empty poll or wait for a presumed winner.
    {
        let end = closing_time(&service, &meters, FRAMES);
        tokio::pin!(end);
        loop {
            tokio::select! {
                biased;
                event = events.next() => clips.push((event.unwrap().unwrap(), origin.elapsed())),
                _ = &mut end => break,
            }
        }
    }
    let mut log = Log::default();
    for (u, received) in clips {
        check_clip(&service, &u).await;
        log.record(u, &waves, received);
        let entry = log.clips.last_mut().unwrap();
        let (start, end) = if entry["room"] == 0 {
            (0, DESK_END)
        } else {
            (CROSS - 15, LIVING_END)
        };
        assert_eq!(entry["start"], start * FRAME_SAMPLES);
        assert_eq!(entry["end"], end * FRAME_SAMPLES);
        entry.as_object_mut().unwrap().remove("shadow");
        entry["tail"] = json!("quiet");
    }
    stop.send_replace(true);
    while let Some(result) = workers.join_next().await {
        result.unwrap().unwrap();
    }
    let state = snapshot(&service).await;
    drop(service);
    assert!(
        events.next().await.is_none(),
        "unexpected additional delivery"
    );
    let rooms: Vec<_> = state
        .iter()
        .enumerate()
        .map(|(i, mic)| counters(mic, &meters[i], i, log.counts[i]))
        .collect();
    println!(
        "VT4A {}",
        json!({
            "contact":contact, "desk_first":desk_first, "prefix":prefix,
            "cross":CROSS, "release_us":release_us, "fence_us":fence_us,
            "rooms":rooms, "clips":log.clips,
        })
    );
    let yields = desk_first && contact;
    let observed = state.map(|m| {
        let w = m.wake.unwrap();
        [w.detected, w.selected, w.yielded, w.published, w.dropped]
    });
    assert_eq!(
        observed,
        [
            [1, 1, 0, u64::from(desk_first), u64::from(!desk_first)],
            [
                1,
                u64::from(!yields),
                u64::from(yields),
                u64::from(!yields),
                0
            ],
            [0; 5],
            [0; 5],
        ]
    );
}

#[tokio::test]
#[ignore = "VT4-A: four paced scenes, no devices or models"]
async fn synthetic_verifier_clash() {
    for contact in [true, false] {
        for desk_first in [false, true] {
            timeout(Duration::from_secs(14), exercise(contact, desk_first))
                .await
                .unwrap_or_else(|_| {
                    panic!("VT4-A timeout contact={contact} desk_first={desk_first}")
                });
        }
    }
}
