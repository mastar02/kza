//! HF28 / HF29. A reader renewal must not move a primary command to another room.
use super::*;
use nexa_audiod::arbiter::WakeArbiter;

#[path = "leader/late.rs"]
mod late;

const ROOMS: [(&str, i16); 2] = [("escritorio", 3072), ("living", 1024)];

struct Pattern {
    level: fn(i16, usize) -> i16,
    first: [usize; 2],
    winner: usize,
    end: usize,
    ambiguous: bool,
}

const ON_TIME: Pattern = Pattern {
    level,
    first: [W0 - 15; 2], // Ordinary 1.2 s prefix.
    winner: 0,
    end: END,
    ambiguous: false,
};

// Only the three-frame window ending on the trigger distinguishes the rooms.
fn level(peak: i16, i: usize) -> i16 {
    if (W0 - 2..=W0).contains(&i) {
        peak
    } else if (W0 + 1..=W0 + 3).contains(&i) {
        256
    } else {
        32
    }
}

struct Voice;

impl VadEngine for Voice {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] >= 256. / 32768. {
            0.95
        } else {
            0.
        })
    }
}

struct Trigger(Wake, usize);

impl WakeEngine for Trigger {
    fn reset(&mut self) {
        self.0.reset();
        self.1 = 0;
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.0.wake_score(samples)?;
        self.1 += 1;
        Ok(if self.1 == W0 + 1 { 0.9 } else { 0. })
    }
}

struct Input {
    peak: i16,
    level: fn(i16, usize) -> i16,
    writer: CaptureProducer,
    pending: usize,
    seen: mpsc::UnboundedReceiver<Option<i16>>,
    _keep_open: mpsc::UnboundedSender<()>,
}

impl Input {
    fn begin_frame(&mut self, at: usize) {
        push(&mut self.writer, (self.level)(self.peak, at), PERIOD);
        self.pending = PERIOD;
    }

    async fn frames(&mut self, range: std::ops::Range<usize>) {
        for i in range {
            let sample = (self.level)(self.peak, i);
            let sent = std::mem::take(&mut self.pending);
            push(&mut self.writer, sample, FRAME_SAMPLES - sent);
            assert_eq!(self.seen.recv().await, Some(Some(sample)));
        }
    }
}

async fn election(
    pattern: &Pattern,
    at: usize,
    change: Change,
    trigger: usize,
    finish: usize,
) -> AudioUtterance {
    let (_, service) = services();
    let mut commands = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let arbiter = WakeArbiter::default();
    let (stop, shutdown) = watch::channel(false);
    let mut workers = Vec::new();
    let mut inputs = Vec::new();
    for (name, peak) in ROOMS {
        let (writers, mut sessions) = mpsc::unbounded_channel();
        let (hold, lost) = mpsc::unbounded_channel();
        let (progress, mut seen) = mpsc::unbounded_channel();
        let pipe = RoomPipeline::new(
            &room(name),
            Source(writers, lost),
            Voice,
            Trigger(Wake(progress), 0),
            0.4,
        )
        .with_arbiter(arbiter.clone());
        workers.push(tokio::spawn(pipe.run(
            service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown.clone(),
        )));
        let writer = sessions.recv().await.unwrap();
        assert_eq!(seen.recv().await, Some(None));
        inputs.push(Input {
            peak,
            level: pattern.level,
            writer,
            pending: 0,
            seen,
            _keep_open: hold,
        });
    }
    let start = inputs[0].writer.comparison_generation().unwrap();
    for input in &mut inputs {
        assert_eq!(input.writer.comparison_generation(), Some(start));
        input.frames(0..at).await;
    }
    // Split the same frame even in controls. Both workers see any renewal,
    // but only escritorio can have a period pending at the boundary.
    if change == Change::Inside {
        inputs[0].begin_frame(at);
    }
    if change != Change::Stable {
        review = renew(&service, &inputs[0].writer, review).await;
        let next = inputs[0].writer.comparison_generation().unwrap();
        assert_ne!(start, next);
        while inputs[1].writer.comparison_generation() != Some(next) {
            tokio::task::yield_now().await;
        }
    }
    if change != Change::Inside {
        inputs[0].begin_frame(at);
    }
    // Each detector ack proves the previous frame was processed. Include
    // one quiet frame after the voice window and one after the endpoint.
    for i in [trigger, 1 - trigger] {
        inputs[i].frames(at..W0 + 5).await;
    }
    for i in [finish, 1 - finish] {
        inputs[i].frames(W0 + 5..pattern.end + 1).await;
    }
    for input in &inputs {
        let generation = input.writer.comparison_generation().unwrap();
        assert_eq!(generation == start, change == Change::Stable);
    }
    let u = commands.next().await.unwrap().unwrap();
    let rich = review.next().await.unwrap().unwrap();
    let status = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(status.microphones.len(), 2);
    for mic in status.microphones {
        let wake = mic.wake.unwrap();
        let won = u64::from(mic.room_id == u.room_id);
        assert_eq!(
            (wake.detected, wake.selected, wake.published, wake.dropped),
            (1, won, won, 0)
        );
    }
    stop.send_replace(true);
    for worker in workers {
        worker.await.unwrap().unwrap();
    }
    assert!(commands.next().now_or_never().is_none());
    assert!(review.next().now_or_never().is_none());
    assert_eq!(u.kind(), UtteranceKind::Command);
    assert!(!u.uncontested_wake && !u.leading_speech_cut);
    assert_eq!(u.utterance_id, rich.utterance_id);
    assert_eq!(u.room_id, rich.room_id);
    assert_eq!(u.ambiguous_source, rich.ambiguous_source);
    assert!(u.pcm_f32le == rich.pcm_f32le);
    assert!(u.channels.is_none());
    assert_eq!(rich.channels.is_some(), change == Change::Stable);
    assert_eq!(u.audio_start_bound_unix_ms, rich.audio_start_bound_unix_ms);
    assert_eq!(
        u.audio_start_bound_unix_ms == 0,
        change == Change::Inside && u.room_id == ROOMS[0].0
    );
    u
}

async fn check(pattern: &Pattern, at: usize, changes: &[Change]) {
    tokio::time::timeout(Duration::from_secs(10), async {
        let expected = [0, 1].map(|i| {
            let (_, peak) = ROOMS[i];
            (pattern.first[i]..pattern.end)
                .flat_map(|i| {
                    (f32::from((pattern.level)(peak, i)) / 32768.)
                        .to_le_bytes()
                        .repeat(FRAME_SAMPLES)
                })
                .collect::<Vec<_>>()
        });
        let wanted = ROOMS[pattern.winner].0;
        let mut failures = Vec::new();
        for &change in changes {
            for trigger in 0..2 {
                for finish in 0..2 {
                    let u = election(pattern, at, change, trigger, finish).await;
                    let pcm = expected.iter().position(|bytes| *bytes == u.pcm_f32le);
                    if u.room_id != wanted
                        || u.ambiguous_source != pattern.ambiguous
                        || pcm != Some(pattern.winner)
                    {
                        failures.push((
                            change,
                            trigger,
                            finish,
                            u.room_id,
                            u.ambiguous_source,
                            pcm,
                        ));
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "frame {at}, expected {wanted}, ambiguous={}, PCM {} (0=escritorio, 1=living). \
             (change, trigger, finish, room, ambiguous, PCM): {failures:?}",
            pattern.ambiguous,
            pattern.winner
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn stable_and_between_frame_readers_keep_the_clear_leader() {
    check(&ON_TIME, W0 - 1, &[Change::Stable, Change::Between]).await;
}

#[tokio::test]
async fn renewing_during_the_leaders_last_pre_trigger_frame_keeps_the_clear_leader() {
    check(&ON_TIME, W0 - 1, &[Change::Inside]).await;
}
