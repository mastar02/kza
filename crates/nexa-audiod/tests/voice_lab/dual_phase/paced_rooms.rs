//! VT3. Four real capture rings and one verifier, without a device or socket.
use super::*;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_audiod::dsp::SAMPLE_RATE;
use nexa_audiod::runtime::zone_id;
use nexa_proto::v1::{AudioUtterance, MicrophoneRoomStatus, ZoneState};
use std::sync::OnceLock;
use tokio::sync::Barrier;
use tokio::task::JoinSet;
use tokio::time::{Instant as Tick, sleep, sleep_until, timeout, timeout_at};

const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];
// FRAME_TIMEOUT is 2 s. Never create a synthetic restart by waiting on a
// finite waveform, nor append silence just to keep a source active.
const STOP: Duration = Duration::from_millis(1900);
const DRAIN: Duration = Duration::from_millis(2100);
type Waves = [Arc<[f32]>; 4];
type Service = AudioService<Ma1260, Simulation>;

struct Models<V, W> {
    vad: Arc<Mutex<V>>,
    wake: Arc<Mutex<WakeBank<W>>>,
}

impl<V, W: WakeEngine> Models<V, W> {
    fn new(index: usize, vad: V, mut open: impl FnMut() -> W) -> Self {
        let primary = open();
        let views = (index == 0).then(|| [open(), open()]);
        Self {
            vad: Arc::new(Mutex::new(vad)),
            wake: Arc::new(Mutex::new(WakeBank::new(primary, views))),
        }
    }
}

pub(super) struct Rig {
    rooms: [Models<Silero, OpenWakeWord>; 4],
    verifier: Arc<SharedShadow<Verifier>>,
    serial: tokio::sync::Mutex<()>,
}

impl Rig {
    // The caller verifies the files and initializes CPU ORT once.
    pub(super) fn open(models: &Path, threads: usize) -> Self {
        let path = models.join("stt/nemo-parakeet-tdt-0.6b-v3");
        let verifier = Verifier(Parakeet::lab_encoder_threads(&path, threads).unwrap());
        Self {
            rooms: std::array::from_fn(|i| {
                let vad = Silero::open(&models.join("vad/silero_vad.onnx")).unwrap();
                Models::new(i, vad, || {
                    OpenWakeWord::open(&models.join("wakeword/nexa.onnx")).unwrap()
                })
            }),
            verifier: Arc::new(SharedShadow::new(verifier)),
            serial: tokio::sync::Mutex::new(()),
        }
    }

    pub(super) async fn replay(&self, waves: Waves, guarded: bool) -> Value {
        // RoomPipeline resets both engines on entry. Never let another
        // case reset a detector still consuming its previous stream.
        let _case = self.serial.lock().await;
        run_rooms(&self.rooms, &self.verifier, waves, guarded).await
    }
}

struct Launch {
    ready: Barrier,
    origin: OnceLock<Tick>,
}

impl Launch {
    fn new() -> Self {
        Self {
            ready: Barrier::new(ROOMS.len() + 1),
            origin: OnceLock::new(),
        }
    }

    async fn start(&self) -> Tick {
        self.ready.wait().await;
        *self.origin.get_or_init(Tick::now)
    }
}

#[derive(Clone, Default)]
struct Meter {
    clock: cadence::Cadence,
    last: Arc<OnceLock<Tick>>,
    trace: Arc<Mutex<Vec<[f32; 3]>>>,
}

struct Feed {
    gate: Arc<Launch>,
    meter: Meter,
    pcm: Arc<[f32]>,
}

impl CaptureSource for Feed {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let origin = self.gate.start().await;
        for (i, frame) in self.pcm.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
            let due = cadence::Cadence::wait(origin, i).await;
            producer
                .push(frame)
                .await
                .map_err(|_| AudioError::Unavailable)?;
            if i + 1 == self.pcm.len() / FRAME_SAMPLES {
                self.meter.last.set(Tick::now()).unwrap();
            }
            self.meter.clock.published(due);
        }
        // EOF would abort pending verification and discard queued frames.
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

fn service() -> Arc<Service> {
    let mut control = CaptureControl::restore(CaptureState::default(), true).unwrap();
    control.acknowledge_resumed(0).unwrap();
    let zones = ROOMS.into_iter().enumerate().map(|(i, id)| ZoneState {
        zone_id: zone_id(id),
        room_id: id.into(),
        ma1260_zone: (i + 1) as u32,
        ..Default::default()
    });
    Arc::new(
        AudioService::new(
            Arc::new(Mutex::new(control)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            zones,
        )
        .unwrap(),
    )
}

async fn snapshot(service: &Service) -> [MicrophoneRoomStatus; 4] {
    let all = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner()
        .microphones;
    assert_eq!(all.len(), ROOMS.len());
    // Pipelines register concurrently. The service's order is not the wire order.
    ROOMS.map(|id| {
        let mic = all.iter().find(|m| m.room_id == id).unwrap();
        assert_eq!(mic.recoveries, 0, "VT3 source restarted: {id}");
        mic.clone()
    })
}

// Wait for the real final insertion in the earliest finishing room. A late
// insertion cannot shift the absolute deadlines of other frames or rooms.
async fn closing_time(service: &Service, meters: &[Meter; 4], frames: usize) -> Tick {
    let mut completed = None;
    loop {
        let state = snapshot(service).await;
        if let Some(first_end) = meters.iter().filter_map(|m| m.last.get().copied()).min() {
            let finished = state.iter().zip(meters).all(|(mic, meter)| {
                mic.frames_captured == frames as u64 && meter.trace.lock().unwrap().len() == frames
            });
            // The last model call precedes arbitration; allow its 20 ms
            // in-flight publication check before trusting a balanced snapshot.
            let settled = finished
                && completed.get_or_insert_with(Tick::now).elapsed() >= Duration::from_millis(40)
                && !unresolved(&state);
            if settled || Tick::now() >= first_end + STOP {
                return first_end;
            }
        }
        sleep(Duration::from_millis(2)).await;
    }
}

fn unresolved(state: &[MicrophoneRoomStatus; 4]) -> bool {
    state.iter().any(|m| {
        let w = m.wake.as_ref().unwrap();
        // Drops can precede selection, so don't use them to shortcut the drain.
        w.selected > w.published
    })
}

#[derive(Default)]
struct Log {
    clips: Vec<Value>,
    counts: [u64; 4],
    seen: HashSet<String>,
}

impl Log {
    fn record(&mut self, u: AudioUtterance, waves: &Waves, received: Duration) {
        let i = ROOMS.iter().position(|&id| id == u.room_id).unwrap();
        assert_eq!(u.capture_epoch, 0);
        assert_eq!(u.sample_rate, SAMPLE_RATE);
        match u.kind() {
            UtteranceKind::FollowUp => return, // not a wake publication
            UtteranceKind::Command => {
                assert!(u.parakeet_shadow_text.is_empty() && u.parakeet_latency_ms == 0);
            }
            UtteranceKind::MultiRateWake => {
                assert!(i == 0 && !u.parakeet_shadow_text.trim().is_empty());
            }
            _ => panic!("unexpected VT3 utterance kind"),
        }
        assert!(!u.utterance_id.is_empty() && self.seen.insert(u.utterance_id));
        let (start, end) = interval(&waves[i], &u.pcm_f32le);
        assert!(received >= cadence::PERIOD * u32::try_from(end / FRAME_SAMPLES).unwrap());
        self.counts[i] += 1;
        self.clips.push(json!({
            "room":i, "kind":u.kind, "start":start, "end":end,
            "shadow":u.parakeet_shadow_text, "shadow_ms":u.parakeet_latency_ms,
            "received_us":u64::try_from(received.as_micros()).unwrap(),
        }));
    }
}

fn interval(source: &[f32], wire: &[u8]) -> (usize, usize) {
    assert!(!wire.is_empty() && wire.len().is_multiple_of(4 * FRAME_SAMPLES));
    let samples = wire.as_chunks::<4>().0;
    let mut positions = source
        .windows(samples.len())
        .step_by(FRAME_SAMPLES)
        .enumerate()
        .filter(|(_, part)| {
            part.iter()
                .map(|v| v.to_le_bytes())
                .eq(samples.iter().copied())
        });
    let start = positions
        .next()
        .unwrap_or_else(|| panic!("VT3 clip outside wave"))
        .0
        * FRAME_SAMPLES;
    assert!(positions.next().is_none(), "ambiguous VT3 clip");
    (start, start + samples.len())
}

fn room_report(mic: &MicrophoneRoomStatus, meter: &Meter, frames: usize, seen: u64) -> Value {
    let w = mic.wake.as_ref().unwrap();
    assert_eq!(mic.frames_captured, frames as u64);
    // MicrophoneFrames flushes the last pending observation on stream close.
    // frames_captured alone is incremented before inference has even started.
    assert_eq!(
        w.guard_normal_frames + w.guard_strict_frames + w.guard_cooldown_frames,
        mic.frames_captured,
        "VT3 incomplete final inference"
    );
    assert_eq!(seen, w.published, "VT3 subscriber missed a publication");
    assert!(
        w.published <= w.selected && w.selected <= w.published + w.dropped,
        "VT3 unsettled selection"
    );
    let trace = meter.trace.lock().unwrap();
    assert_eq!(trace.len(), frames);
    let wake_us: Vec<_> = trace
        .iter()
        .map(|&[primary, secondary, ms]| {
            assert!((0.0..=1.0).contains(&primary) && (0.0..=1.0).contains(&secondary));
            assert!(ms.is_finite() && ms >= 0.);
            (f64::from(ms) * 1000.).round() as u64
        })
        .collect();
    let clock = meter.clock.clone().report(&mic.room_id, frames);
    json!({
        "frames":frames, "recoveries":mic.recoveries, "detected":w.detected,
        "selected":w.selected, "published":w.published, "dropped":w.dropped,
        "lag_us":clock["late_us"], "wake_us":wake_us,
    })
}

async fn run_rooms<V: VadEngine + 'static, W: WakeEngine + 'static, S: ShadowStt + 'static>(
    models: &[Models<V, W>; 4],
    verifier: &Arc<SharedShadow<S>>,
    waves: Waves,
    guarded: bool,
) -> Value {
    let samples = waves[0].len();
    assert!(samples > 0 && samples.is_multiple_of(FRAME_SAMPLES));
    assert!(
        waves
            .iter()
            .all(|wave| wave.len() == samples && wave.iter().all(|v| v.is_finite()))
    );
    let frames = samples / FRAME_SAMPLES;
    let duration = cadence::PERIOD * u32::try_from(frames).unwrap();
    let service = service();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: false,
        }))
        .await
        .unwrap()
        .into_inner();
    let arbiter = if guarded {
        WakeArbiter::synthetic_prefix_guard(&ROOMS)
    } else {
        WakeArbiter::default()
    };
    let gate = Arc::new(Launch::new());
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
        let pipe = RoomPipeline::new(
            &definition,
            Feed {
                gate: gate.clone(),
                meter: meters[i].clone(),
                pcm: waves[i].clone(),
            },
            Engine {
                model: models[i].vad.clone(),
                cursor: None,
            },
            Measured::<_, OpenWakeWord> {
                input: probe_input::Input::Mixed,
                delay: delayed_probe::Delay::new(0),
                engine: models[i].wake.clone(),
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
    let origin = tokio::select! {
        exited = workers.join_next() => panic!("VT3 worker exited during startup: {exited:?}"),
        start = timeout(Duration::from_secs(2), gate.start()) =>
            start.unwrap_or_else(|_| panic!("VT3 producer startup timeout")),
    };
    let last_due = origin + duration;
    let listen = async {
        let mut log = Log::default();
        while let Some(event) = events.next().await {
            let received = origin.elapsed();
            log.record(event.unwrap(), &waves, received);
        }
        log
    };
    let capture = async {
        let first_end = tokio::select! {
            exited = workers.join_next() => panic!("VT3 worker exited early: {exited:?}"),
            end = async {
                sleep_until(last_due).await;
                closing_time(&service, &meters, frames).await
            } => end,
        };
        stop.send_replace(true);
        while let Some(result) = workers.join_next().await {
            result.unwrap().unwrap();
        }
        let state = snapshot(&service).await;
        if unresolved(&state) {
            // Keep the subscriber alive through the full drain. The producers
            // have stopped; no new inference can be fabricated during this wait.
            sleep_until(first_end + DRAIN).await;
        }
        drop(service);
        state
    };
    let (state, log) = timeout_at(last_due + Duration::from_secs(5), async {
        tokio::join!(capture, listen)
    })
    .await
    .unwrap_or_else(|_| panic!("VT3 timeout consuming frames or draining workers"));
    let rooms: Vec<_> = state
        .iter()
        .enumerate()
        .map(|(i, mic)| {
            // WakeBank permanently retires the optional views on an inference
            // error. Such a run cannot stand for a completed multi-rate arm.
            assert_eq!(
                models[i].wake.lock().unwrap().additional_score().is_some(),
                i == 0,
                "VT3 missing or unexpected secondary detector"
            );
            assert!(meters[i].last.get().is_some(), "VT3 producer ended early");
            room_report(mic, &meters[i], frames, log.counts[i])
        })
        .collect();
    let mut row = json!({"rooms":rooms, "clips":log.clips});
    if guarded {
        row["prefix_waits"] = json!(arbiter.synthetic_prefix_waits());
    }
    row
}

#[cfg(test)]
#[path = "paced_rooms/tests.rs"]
mod tests;
