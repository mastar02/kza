//! Synthetic schedule in SECONDARY_COMMIT.md. The only timeouts in the
//! harness guard against hangs. Release the engines on observed events.
use super::*;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_audiod::capture_seal::CaptureError;
use nexa_proto::v1::{AudioUtterance, CommandTailState, WaitForCommandTailRequest, WakeCounters};
use std::sync::mpsc as blocking;
use tokio::sync::oneshot;

type Service = AudioService<Ma1260, Simulation>;
const ROOMS: [&str; 2] = ["escritorio", "living"];
const CAPACITY: usize = 24;
const OPEN: usize = 24;
const END: usize = 38; // Exclusive. After the wake: 4 voiced + 9 quiet.
const QUEUED: usize = OPEN + 1 + 19;
const EPISODE: usize = END + 25; // Includes a full quiet tail + one fence.
const GUARD: Duration = Duration::from_secs(6);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    PrimaryFirst,
    BeforeCommit,
    TwoPrimaries,
    EmptyVerifier,
    NewEpisode,
    AfterCommit,
    StrongerBeforeCommit,
    StrongerAfterCommit,
    NewAfterYield,
}

#[derive(Clone, Copy)]
struct Signal {
    secondary: bool,
    later: bool,
    stronger: bool,
}

impl Signal {
    fn offset(self) -> usize {
        if self.later { EPISODE } else { 0 }
    }

    fn primary_at(self, index: usize) -> bool {
        !self.secondary && (index == self.offset() + OPEN || (self.stronger && index == OPEN))
    }

    fn sample(self, index: usize, position: usize) -> f32 {
        if self.stronger && index < EPISODE {
            // Same VAD mask and crossing, different per-sample noise, quieter
            // floor and louder speech. This is deliberately not a PCM clone.
            let n = (index * FRAME_SAMPLES + position) as u32;
            let bits = n.wrapping_mul(2_654_435_761).rotate_left(13);
            let noise = ((bits >> 16) as f32 - 32_768.) * 2.0e-9;
            let base = if (4..=28).contains(&index) {
                0.12
            } else {
                0.0007
            };
            return base + noise;
        }
        let base = match index.checked_sub(self.offset()) {
            Some(4..=28) if self.later => 0.06,
            Some(4..=28) => 0.04,
            _ => 0.001,
        };
        // All frames remain distinguishable, even during quiet.
        base + index as f32 * 0.000_001
    }
}

// A batch is acknowledged only after every complete frame has entered the
// bounded production ring. Wait for space without reordering or skipping.
type Batch = (std::ops::Range<usize>, oneshot::Sender<()>);
struct Source(Signal, mpsc::Receiver<Batch>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut sink: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        assert_eq!(sink.capacity(), CAPACITY * FRAME_SAMPLES);
        let mut next = 0;
        while let Some((range, ack)) = self.1.recv().await {
            assert_eq!(range.start, next);
            next = range.end;
            for i in range {
                let frame: [f32; FRAME_SAMPLES] = std::array::from_fn(|j| self.0.sample(i, j));
                sink.push(&frame).await.unwrap();
            }
            ack.send(()).unwrap();
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Wake {
    signal: Signal,
    progress: mpsc::UnboundedSender<usize>,
    next: usize,
    blocked: Option<blocking::Receiver<()>>,
}

impl WakeEngine for Wake {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let i = self.next;
        self.next += 1;
        assert_eq!(samples.len(), FRAME_SAMPLES);
        assert!(
            samples
                .iter()
                .enumerate()
                .all(|(j, v)| v.to_bits() == self.signal.sample(i, j).to_bits())
        );
        self.progress.send(i).unwrap();
        if i == OPEN
            && let Some(release) = self.blocked.take()
        {
            release.recv_timeout(GUARD).unwrap();
        }
        Ok(if self.signal.primary_at(i) { 0.93 } else { 0. })
    }

    fn additional_score(&self) -> Option<f32> {
        // Index 21, three frames of primary priority, then open at index 24.
        self.signal
            .secondary
            .then_some(if self.next == 22 { 0.81 } else { 0. })
    }
}

struct Verify {
    calls: Arc<AtomicUsize>,
    entered: Arc<Notify>,
    blocked: Option<blocking::Receiver<()>>,
    empty: bool,
}

impl ShadowStt for Verify {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        let pad = 4 * FRAME_SAMPLES;
        assert_eq!(samples.len(), END * FRAME_SAMPLES + 2 * pad);
        assert!(
            samples[..pad]
                .iter()
                .chain(&samples[samples.len() - pad..])
                .all(|v| *v == 0.)
        );
        self.entered.notify_one();
        if let Some(release) = self.blocked.take() {
            release.recv_timeout(GUARD).unwrap();
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(if self.empty { "" } else { "verified" }.into())
    }
}

struct Mic {
    input: mpsc::Sender<Batch>,
    progress: mpsc::UnboundedReceiver<usize>,
    sent: usize,
    seen: usize,
    task: tokio::task::JoinHandle<Result<(), CaptureError>>,
}

impl Mic {
    async fn enqueue(&mut self, end: usize) {
        // Only frames already taken by the detector release slots. This
        // remains true when the detector is deliberately held inside a call.
        assert!(self.sent < end && end <= self.seen + CAPACITY);
        let (ack, sent) = oneshot::channel();
        self.input.send((self.sent..end, ack)).await.unwrap();
        sent.await.unwrap();
        self.sent = end;
    }

    // On entry to inference for frame i, all decisions through i-1 are done.
    async fn fence(&mut self, end: usize) {
        assert!(end <= self.sent);
        while self.seen < end {
            assert_eq!(self.progress.recv().await, Some(self.seen));
            self.seen += 1;
        }
    }

    async fn advance(&mut self, end: usize) {
        self.enqueue(end).await;
        self.fence(end).await;
    }
}

async fn counters(service: &Service) -> [WakeCounters; 2] {
    let mut status = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    ROOMS.map(|id| {
        let i = status
            .microphones
            .iter()
            .position(|m| m.room_id == id)
            .unwrap();
        status.microphones.swap_remove(i).wake.unwrap_or_default()
    })
}

async fn check_clip(service: &Service, clip: &AudioUtterance, signal: Signal) {
    assert_eq!(clip.sample_rate, 16_000);
    assert_eq!(clip.capture_epoch, 0);
    assert!(!clip.utterance_id.is_empty() && clip.follow_up_of.is_empty());
    assert!(clip.uncontested_wake && !clip.ambiguous_source && !clip.leading_speech_cut);
    assert!((1..=clip.captured_at_unix_ms).contains(&clip.audio_start_bound_unix_ms));
    if signal.secondary {
        assert_eq!(clip.kind(), UtteranceKind::MultiRateWake);
        assert_eq!(clip.wake_score, 0.81);
        assert_eq!(clip.parakeet_shadow_text, "verified");
    } else {
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert_eq!(clip.wake_score, 0.93);
        assert!(clip.parakeet_shadow_text.is_empty());
    }
    assert_eq!(clip.pcm_f32le.len(), END * FRAME_SAMPLES * 4);
    for (i, frame) in clip
        .pcm_f32le
        .as_chunks::<{ FRAME_SAMPLES * 4 }>()
        .0
        .iter()
        .enumerate()
    {
        assert!(
            frame
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .all(|(j, v)| *v == signal.sample(i + signal.offset(), j).to_le_bytes())
        );
    }
    let tail = service
        .wait_for_command_tail(Request::new(WaitForCommandTailRequest {
            utterance_id: clip.utterance_id.clone(),
            room_id: clip.room_id.clone(),
            capture_epoch: clip.capture_epoch,
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(tail.state(), CommandTailState::Quiet);
}

fn check_stronger_pair([a, b]: [Signal; 2]) {
    // This check still runs when B yields and there is no B clip to inspect.
    // Strict sample-wise separation also implies strict per-frame RMS order.
    for i in 0..EPISODE {
        let voiced = (4..=28).contains(&i);
        let first = b.sample(i, 0);
        assert!((first - b.sample(i, 1)).abs() > 0.);
        for j in 0..FRAME_SAMPLES {
            let (x, y) = (a.sample(i, j), b.sample(i, j));
            assert_eq!((x > 0.01, y > 0.01), (voiced, voiced));
            assert!(if voiced { y > 2. * x } else { y > 0. && y < x });
        }
    }
}

async fn exercise(schedule: Schedule, quiet: bool) -> ([u64; 2], [u64; 2]) {
    use Schedule::*;
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Notify::new());
    let (allow_verify, verify) = blocking::channel();
    let shadow = Arc::new(SharedShadow::new(Verify {
        calls: calls.clone(),
        entered: entered.clone(),
        blocked: matches!(schedule, BeforeCommit | StrongerBeforeCommit).then_some(verify),
        empty: schedule == EmptyVerifier,
    }));
    let (stop, shutdown) = watch::channel(false);
    let signals = [0, 1].map(|i| Signal {
        secondary: i == 0 && schedule != TwoPrimaries,
        later: i == 1 && matches!(schedule, NewEpisode | NewAfterYield),
        stronger: i == 1
            && matches!(
                schedule,
                StrongerBeforeCommit | StrongerAfterCommit | NewAfterYield
            ),
    });
    if signals[1].stronger {
        check_stronger_pair(signals);
    }
    let (allow_primary, wait) = blocking::channel();
    let mut pause = (schedule != PrimaryFirst).then_some(wait);
    let [mut a, mut b] = [0, 1].map(|i| {
        let (input, rx) = mpsc::channel(1);
        let (steps, progress) = mpsc::unbounded_channel();
        let wake = Wake {
            signal: signals[i],
            progress: steps,
            next: 0,
            blocked: if i == 1 { pause.take() } else { None },
        };
        let pipeline =
            RoomPipeline::new(&room(ROOMS[i]), Source(signals[i], rx), Detector, wake, 0.4)
                .with_arbiter(arbiter.clone());
        let pipeline = if quiet {
            pipeline.with_quiet_context()
        } else {
            pipeline
        };
        Mic {
            input,
            progress,
            sent: 0,
            seen: 0,
            task: tokio::spawn(pipeline.run(service.clone(), shadow.clone(), shutdown.clone())),
        }
    });

    let mut clips = Vec::new();
    a.advance(OPEN).await;
    b.advance(OPEN).await;
    // Fence the 24-frame prefix before offering the trigger and its backlog.
    b.advance(OPEN + 1).await;
    b.enqueue(QUEUED).await;
    if schedule == PrimaryFirst {
        b.fence(QUEUED).await;
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.room_id, ROOMS[1]);
        clips.push(first);
    }
    a.advance(QUEUED).await;
    match schedule {
        PrimaryFirst => (),
        BeforeCommit | StrongerBeforeCommit => {
            entered.notified().await;
            let [x, y] = counters(&service).await;
            assert_eq!((x.selected, x.published, y.detected), (1, 0, 0));
            allow_primary.send(()).unwrap();
            b.fence(OPEN + 2).await;
            assert_eq!(counters(&service).await[1].detected, 1);
            allow_verify.send(()).unwrap();
        }
        EmptyVerifier => {
            while counters(&service).await[0].dropped == 0 {
                tokio::task::yield_now().await;
            }
            allow_primary.send(()).unwrap();
        }
        AfterCommit | TwoPrimaries | NewEpisode | StrongerAfterCommit | NewAfterYield => {
            let first = stream.next().await.unwrap().unwrap();
            assert_eq!(first.room_id, ROOMS[0]);
            assert_eq!(counters(&service).await[1].detected, 0);
            clips.push(first);
            allow_primary.send(()).unwrap();
        }
    }
    b.fence(QUEUED).await;
    a.advance(EPISODE).await;
    b.advance(EPISODE).await;
    if matches!(schedule, NewEpisode | NewAfterYield) {
        // Observe the first endpoint before starting a new request on the
        // same pipeline. A win on the old PCM cannot replace the new one.
        let b_first = counters(&service).await[1];
        if schedule == NewAfterYield {
            assert_eq!(
                (
                    b_first.detected,
                    b_first.yielded,
                    b_first.selected,
                    b_first.published
                ),
                (1, 1, 0, 0)
            );
        } else {
            assert_eq!(b_first.detected, 0);
        }
        // Stage a different onset after A's publication and the full
        // silence, not after a wall-clock guess.
        for end in [OPEN, QUEUED, EPISODE] {
            b.advance(EPISODE + end).await;
        }
    }

    // Close the ledger before counting deliveries. A short receive timeout
    // cannot prove that a verifier or a deferred publication is finished.
    let counts = loop {
        let c = counters(&service).await;
        assert_eq!(
            c.each_ref().map(|x| x.detected),
            [
                u64::from(schedule != PrimaryFirst),
                1 + u64::from(schedule == NewAfterYield)
            ]
        );
        if c.iter()
            .all(|x| x.detected == x.yielded + x.dropped + x.published + x.no_speech + x.incomplete)
        {
            break c;
        }
        tokio::task::yield_now().await;
    };
    for c in &counts {
        assert_eq!((c.no_speech, c.incomplete, c.recovered), (0, 0, 0));
        assert_eq!(c.detected, c.selected + c.yielded);
    }
    let published = counts.each_ref().map(|x| x.published);
    let dropped = counts.each_ref().map(|x| x.dropped);
    let yielded = counts.each_ref().map(|x| x.yielded);
    assert_eq!(
        dropped,
        [
            u64::from(matches!(
                schedule,
                BeforeCommit | StrongerBeforeCommit | EmptyVerifier
            )),
            0
        ]
    );
    assert_eq!(
        calls.load(Ordering::Relaxed),
        usize::from(!matches!(schedule, TwoPrimaries | PrimaryFirst))
    );
    let total = published.iter().sum::<u64>() as usize;
    while clips.len() < total {
        clips.push(stream.next().await.unwrap().unwrap());
    }
    let mut received = [0_u64; 2];
    for clip in &clips {
        let i = ROOMS.iter().position(|id| *id == clip.room_id).unwrap();
        received[i] += 1;
        check_clip(&service, clip, signals[i]).await;
    }
    assert_eq!(received, published);
    if let [first, second] = clips.as_slice() {
        assert!(first.utterance_id != second.utterance_id);
        assert_eq!(
            first.pcm_f32le == second.pcm_f32le,
            !signals[1].later && !signals[1].stronger
        );
    }
    stop.send_replace(true);
    a.task.await.unwrap().unwrap();
    b.task.await.unwrap().unwrap();
    eprintln!(
        "{schedule:?}: published={published:?} dropped={dropped:?} yielded={yielded:?} quiet={}",
        clips.len()
    );
    (received, yielded)
}

async fn check(schedule: Schedule, expected: [u64; 2]) {
    let duplicate = matches!(
        schedule,
        Schedule::TwoPrimaries
            | Schedule::AfterCommit
            | Schedule::StrongerAfterCommit
            | Schedule::NewAfterYield
    );
    for quiet in [false, true] {
        eprintln!("starting {schedule:?} quiet={quiet}");
        let (published, yielded) = tokio::time::timeout(GUARD, exercise(schedule, quiet))
            .await
            .unwrap();
        assert_eq!(published, expected, "{schedule:?} publications by room");
        assert_eq!(
            yielded,
            [0, u64::from(duplicate)],
            "{schedule:?} yields by room"
        );
    }
}

mod controls {
    use super::{Schedule, check};

    #[tokio::test]
    async fn primary_first() {
        check(Schedule::PrimaryFirst, [0, 1]).await;
    }

    #[tokio::test]
    async fn before_commit() {
        check(Schedule::BeforeCommit, [0, 1]).await;
    }

    #[tokio::test]
    async fn empty_verifier() {
        check(Schedule::EmptyVerifier, [0, 1]).await;
    }

    #[tokio::test]
    async fn two_primaries() {
        check(Schedule::TwoPrimaries, [1, 0]).await;
    }

    #[tokio::test]
    async fn new_episode() {
        check(Schedule::NewEpisode, [1, 1]).await;
    }
}

#[tokio::test]
async fn delayed_primary_cannot_publish_the_same_episode_again() {
    check(Schedule::AfterCommit, [1, 0]).await;
}

#[tokio::test]
async fn stronger_primary_before_commit_keeps_priority() {
    check(Schedule::StrongerBeforeCommit, [0, 1]).await;
}

#[tokio::test]
async fn stronger_primary_after_commit_cannot_replace_the_winner() {
    check(Schedule::StrongerAfterCommit, [1, 0]).await;
}

#[tokio::test]
async fn stronger_primary_yields_once_then_publishes_a_fresh_episode() {
    check(Schedule::NewAfterYield, [1, 1]).await;
}

#[path = "secondary_commit/silent_peer.rs"]
mod silent_peer;
