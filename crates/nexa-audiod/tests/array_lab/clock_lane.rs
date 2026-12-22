//! AR413. Four paced synthetic sources. The clocks do not drive arbitration.
use super::*;
use futures_util::FutureExt;
use nexa_audiod::capture_seal::CaptureError;
use nexa_audiod::runtime::LabClockFrame;
use nexa_proto::v1::{AudioUtterance, CapturePhase, MicCaptureState, WakeCounters};
use std::sync::OnceLock;
use tokio::sync::Barrier;
use tokio::task::{JoinError, JoinSet};
use tokio::time::{sleep_until, timeout};

const STALL: usize = 47;
const PERIOD: Duration = Duration::from_millis(80);

pub(crate) struct Played {
    /// Audio time zero. Frame i ends at start + (i + 1) * 80 ms.
    pub(crate) start: Instant,
    pub(crate) stall: (Instant, Instant),
    pub(crate) frames: [Vec<LabClockFrame>; 4],
    pub(crate) counts: Value,
    pub(crate) publications: Vec<AudioUtterance>,
}

fn plan(inputs: &[Input; 4], delay_ms: u64, observe: bool) -> usize {
    assert!(matches!(delay_ms, 0 | 40 | 240 | 640 | 800));
    assert!(observe || delay_ms == 0);
    let n = inputs[0].pcm.len() / FRAME_SAMPLES;
    assert!((80..=188).contains(&n));
    for input in inputs {
        assert!(input.feed.is_none());
        assert_eq!(input.pcm.len(), n * FRAME_SAMPLES);
        assert_eq!(input.voiced.len(), n);
        assert!(input.pcm.iter().all(|x| (-1.0..=1.0).contains(x)));
    }
    n
}

struct Launch {
    ready: Barrier,
    start: OnceLock<Instant>,
    stall: OnceLock<(Instant, Instant)>,
}

struct Paced {
    launch: Arc<Launch>,
    pcm: Arc<[f32]>,
    drain: Option<oneshot::Receiver<measured::Fence>>,
}

impl CaptureSource for Paced {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let drain = self.drain.take().unwrap();
        // The only rendezvous is before the first sample. Never wait for
        // space on the capture path or pace a room from inference progress.
        self.launch.ready.wait().await;
        let start = *self.launch.start.get_or_init(Instant::now);
        for (i, block) in self.pcm.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
            let deadline = start + PERIOD * (i as u32 + 1);
            sleep_until(deadline.into()).await;
            assert!(Instant::now() >= deadline);
            producer.try_push(block).unwrap();
        }
        // The final VAD call proves that the last full block left the ring.
        // Reuse AR369's one-scalar fence. It cannot become a model frame.
        measured::arm_fence(&mut producer, &self.pcm, drain).await?;
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct TimedVad<V> {
    engine: V,
    stall: Option<(Arc<Launch>, Duration)>,
    final_request: Option<(oneshot::Sender<measured::Fence>, measured::Fence)>,
    index: usize,
    n: usize,
}

impl<V: VadEngine> VadEngine for TimedVad<V> {
    fn reset(&mut self) {
        assert_eq!(self.index, 0);
        self.engine.reset();
    }

    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        assert!(self.index < self.n);
        if self.index == STALL
            && let Some((launch, delay)) = self.stall.take()
        {
            let before = Instant::now();
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            let after = Instant::now();
            launch.stall.set((before, after)).unwrap();
        }
        self.index += 1;
        if self.index == self.n {
            let (request, notify) = self.final_request.take().unwrap();
            assert!(request.send(notify).is_ok());
        }
        let vad = self.engine.speech_probability(samples)?;
        assert!((0.0..=1.0).contains(&vad));
        Ok(vad)
    }
}

// Only the primary model's public score participates, even for a model
// adapter that can supply additional evidence in other experiments.
struct PrimaryOnly<W>(W);

impl<W: WakeEngine> WakeEngine for PrimaryOnly<W> {
    fn reset(&mut self) {
        self.0.reset();
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let score = self.0.wake_score(samples)?;
        assert!((0.0..=1.0).contains(&score));
        Ok(score)
    }
}

fn room(id: usize) -> RoomDefinition {
    RoomDefinition {
        room_id: ROOMS[id].into(),
        name: ROOMS[id].into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: (id + 1) as u8,
        default_light: None,
        default_climate: None,
        xvf_tuning: XvfTuning {
            pp_agc_max_gain: 16.,
            pp_attns_mode: 1,
            pp_attns_slope: 1.,
            pp_min_nn: 0.51,
        },
    }
}

type Evidence<T> = Result<T, &'static str>;

async fn epoch(service: &Service, owners: u32) -> Evidence<u64> {
    let status = service
        .get_capture_control(Request::new(Empty {}))
        .await
        .map_err(|_| "capture status unavailable")?
        .into_inner();
    if status.phase() != CapturePhase::Running
        || status.ingress_sealed
        || status.live_capture_owners != owners
    {
        return Err("capture ownership mismatch");
    }
    Ok(status.revision)
}

// Only after the four fences, with no gaps, secondary or follow-up.
// Each primary detection ends once. Recovered is a subset of selected,
// and a drop can precede selection (expired claim) or follow it (queue).
fn settled(w: &WakeCounters) -> Evidence<bool> {
    let rejected = u128::from(w.no_speech) + u128::from(w.incomplete) + u128::from(w.yielded);
    let ended = rejected + u128::from(w.dropped) + u128::from(w.published);
    let detected = u128::from(w.detected);
    if w.recovered > w.selected
        || w.published > w.selected
        || ended > detected
        || rejected + u128::from(w.selected) > detected
    {
        return Err("inconsistent primary counters");
    }
    // A listening endpoint or undecided reserve would need another input
    // frame. Only the publisher can still finish without extending the wave.
    if detected - ended > u128::from(w.selected - w.published) {
        return Err("unresolved primary at end of wave");
    }
    Ok(ended == detected)
}

fn clock_channel(n: usize) -> (mpsc::Sender<LabClockFrame>, mpsc::Receiver<LabClockFrame>) {
    // A duplicate must survive try_send so the exact length check rejects it.
    mpsc::channel(n + 1)
}

async fn census(service: &Service, n: usize, stopped: bool) -> Evidence<(Value, [u64; 4])> {
    loop {
        let rows = service
            .get_microphones(Request::new(Empty {}))
            .await
            .map_err(|_| "room counters unavailable")?
            .into_inner()
            .microphones;
        if rows.len() != 4 {
            return Err("incomplete room census");
        }
        let mut counts = BTreeMap::new();
        let mut published = [0; 4];
        let mut ready = true;
        for m in rows {
            let id = ROOMS
                .iter()
                .position(|&name| name == m.room_id)
                .ok_or("unknown room")?;
            if m.frames_captured != n as u64 || m.recoveries != 0 {
                return Err("incomplete room stream");
            }
            let w = m.wake.ok_or("missing wake counters")?;
            if stopped {
                // Closing the room flushes the last observation even on
                // the uninstrumented arm. No model block may be missing.
                if w.guard_normal_frames + w.guard_strict_frames + w.guard_cooldown_frames
                    != n as u64
                {
                    return Err("incomplete frame census");
                }
            } else if m.state() != MicCaptureState::Receiving || m.stale {
                return Err("inactive room");
            }
            ready &= settled(&w)?;
            published[id] = w.published;
            counts.insert(
                m.room_id,
                json!({
                    "detected":w.detected, "no_speech":w.no_speech, "incomplete":w.incomplete,
                    "selected":w.selected, "yielded":w.yielded, "published":w.published,
                    "dropped":w.dropped, "recovered":w.recovered
                }),
            );
        }
        if counts.len() != 4 {
            return Err("duplicate room");
        }
        if ready {
            return Ok((json!(counts), published));
        }
        if stopped {
            return Err("unfinished publication");
        }
        tokio::task::yield_now().await;
    }
}

fn verify(frames: &[LabClockFrame], pcm: &[f32], epoch: u64, start: Instant) {
    assert_eq!(frames.len() * FRAME_SAMPLES, pcm.len());
    let mut last_queue = start;
    let mut last_done = start;
    for (i, (f, block)) in frames
        .iter()
        .zip(pcm.as_chunks::<FRAME_SAMPLES>().0)
        .enumerate()
    {
        assert_eq!((f.epoch, f.sequence), (epoch, i as u64 + 1));
        let queued = f.queued_at.unwrap();
        assert!(queued >= start + PERIOD * (i as u32 + 1) && queued >= last_queue);
        assert!(f.observed_at >= queued.max(last_done));
        last_queue = queued;
        last_done = f.dispatch_at.unwrap_or(f.observed_at);
        assert!(last_done >= f.observed_at && last_done <= Instant::now());
        assert!(!f.speaking);
        assert_eq!(f.rms.to_bits(), frame_rms(block).to_bits());
        assert!((0.0..=1.0).contains(&f.vad) && (0.0..=1.0).contains(&f.score));
    }
}

type RoomExit = Result<(), CaptureError>;

fn failure(exit: Result<RoomExit, JoinError>) -> Option<&'static str> {
    // A panic payload or a capture error can carry arbitrary details.
    Some(match exit {
        Ok(Ok(())) => return None,
        Err(error) if error.is_cancelled() => "room worker cancelled",
        Err(_) => "room worker panicked",
        Ok(Err(error)) => match error {
            CaptureError::Unsupported => "capture unsupported",
            CaptureError::RevisionConflict { .. } => "capture revision conflict",
            CaptureError::Busy => "capture busy",
            CaptureError::Sealed => "capture sealed",
            CaptureError::StaleAcknowledgment => "stale capture acknowledgement",
            CaptureError::ConfirmationRequired => "capture confirmation required",
            CaptureError::CarriedCountConflict { .. } => "capture count conflict",
            CaptureError::InvalidState => "invalid capture state",
            CaptureError::Exhausted => "capture capacity exhausted",
            CaptureError::Persistence => "capture persistence failure",
        },
    })
}

async fn supervise<T>(
    mut workers: JoinSet<RoomExit>,
    stop: watch::Sender<bool>,
    budget: Duration,
    drain: impl Future<Output = Evidence<T>>,
) -> Evidence<T> {
    // A failed room can also close its fence. Preserve the worker cause,
    // and reap all peers even on rejected evidence or timeout.
    let mut cause = None;
    let outcome = tokio::select! {
        biased;
        Some(exit) = workers.join_next() => {
            cause = failure(exit);
            Err("room exited before drain")
        }
        result = timeout(budget, drain) => result.unwrap_or(Err("room drain timeout")),
    };
    stop.send_replace(true);
    let joined = timeout(Duration::from_secs(5), async {
        while let Some(exit) = workers.join_next().await {
            cause = cause.or(failure(exit));
        }
    })
    .await;
    if joined.is_err() {
        workers.shutdown().await;
        return Err(cause.unwrap_or("room shutdown timeout"));
    }
    match cause {
        Some(reason) => Err(reason),
        None => outcome,
    }
}

pub(crate) async fn play<V: VadEngine + 'static, W: WakeEngine + 'static>(
    inputs: [Input; 4],
    models: [(V, W); 4],
    delay_ms: u64,
    observe: bool,
) -> Played {
    let n = plan(&inputs, delay_ms, observe);
    let delay = Duration::from_millis(delay_ms);
    let service = simulated_service();
    let revision = epoch(&service, 0).await.unwrap();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let launch = Arc::new(Launch {
        ready: Barrier::new(4),
        start: OnceLock::new(),
        stall: OnceLock::new(),
    });
    let (stop, shutdown) = watch::channel(false);
    let mut workers = JoinSet::new();
    let mut fences = Vec::new();
    let mut receivers = [const { None }; 4];
    for (id, (engine, wake)) in models.into_iter().enumerate() {
        let (request, drain) = oneshot::channel();
        let (notify, armed) = oneshot::channel();
        let source = Paced {
            launch: launch.clone(),
            pcm: inputs[id].pcm.clone(),
            drain: Some(drain),
        };
        let vad = TimedVad {
            engine,
            stall: (id == 0).then(|| (launch.clone(), delay)),
            final_request: Some((request, notify)),
            index: 0,
            n,
        };
        let mut pipe = RoomPipeline::new(&room(id), source, vad, PrimaryOnly(wake), 0.4)
            .with_arbiter(arbiter.clone())
            .with_quiet_context()
            .with_follow_up_window(Duration::ZERO);
        if observe {
            let (tx, rx) = clock_channel(n);
            pipe = pipe.with_lab_clock(tx);
            receivers[id] = Some(rx);
        }
        workers.spawn(pipe.run(
            service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown.clone(),
        ));
        fences.push(armed);
    }
    let drain = async {
        for armed in fences {
            armed
                .await
                .map_err(|_| "room fence closed")?
                .0
                .notified()
                .await;
        }
        if epoch(&service, 4).await? != revision {
            return Err("capture epoch changed");
        }
        let (counts, mut left) = census(&service, n, false).await?;
        let mut publications = Vec::new();
        for _ in 0..left.iter().sum::<u64>() {
            let event = events
                .next()
                .await
                .ok_or("missing publication")?
                .map_err(|_| "publication stream error")?;
            let id = ROOMS
                .iter()
                .position(|&name| name == event.room_id)
                .ok_or("unknown publisher")?;
            if !matches!(
                event.kind(),
                UtteranceKind::Command | UtteranceKind::RecoveredCommand
            ) || event.capture_epoch != revision
            {
                return Err("unexpected publication");
            }
            left[id] = left[id].checked_sub(1).ok_or("extra publication")?;
            publications.push(event);
        }
        if left != [0; 4] {
            return Err("incomplete publication census");
        }
        Ok((counts, publications))
    };
    let (counts, publications) = supervise(
        workers,
        stop,
        PERIOD * n as u32 + Duration::from_secs(5),
        drain,
    )
    .await
    .unwrap();
    assert_eq!(epoch(&service, 0).await.unwrap(), revision);
    assert_eq!(census(&service, n, true).await.unwrap().0, counts);
    assert!(events.next().now_or_never().is_none());
    let start = *launch.start.get().unwrap();
    let stall = *launch.stall.get().unwrap();
    assert!(stall.0 >= start + PERIOD * (STALL as u32 + 1));
    assert!(stall.1 >= stall.0 + delay && stall.1 <= Instant::now());
    let mut iter = receivers.into_iter().enumerate();
    let frames = std::array::from_fn(|_| {
        let (id, receiver) = iter.next().unwrap();
        let Some(mut rx) = receiver else {
            return vec![];
        };
        let mut rows = Vec::with_capacity(n);
        while let Ok(event) = rx.try_recv() {
            rows.push(event);
        }
        assert!(rx.is_closed());
        verify(&rows, &inputs[id].pcm, revision, start);
        if id == 0 {
            assert!(rows[STALL].queued_at.unwrap() <= stall.0);
            assert!(rows[STALL].observed_at >= stall.1);
        }
        rows
    });
    Played {
        start,
        stall,
        frames,
        counts,
        publications,
    }
}

#[cfg(test)]
#[path = "clock_lane/tests.rs"]
mod tests;
