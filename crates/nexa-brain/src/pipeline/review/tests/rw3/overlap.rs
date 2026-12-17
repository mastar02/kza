//! RW12. Only the virtual Review RPC can lend part of its wait to a
//! second read. Dropping both virtual futures says nothing about
//! cancellation of native inference, whose reservation is scored separately.
use super::*;

tokio::task_local! {
    static CANDIDATE: ();
    static CONSUMER: Arc<Brain>;
}

pub(super) async fn candidate<T>(work: impl Future<Output = T>) -> T {
    CANDIDATE.scope((), work).await
}

pub(super) fn enabled() -> bool {
    CANDIDATE.try_with(|_| ()).is_ok()
}

pub(super) async fn consumer(brain: &Arc<Brain>) {
    let run = brain.run_command_review();
    if enabled() {
        CONSUMER.scope(brain.clone(), run).await;
    } else {
        run.await;
    }
}

// The chooser sees neither the simulated duration nor the next arrival.
// No extra change.notified() waiter may steal the consumer's interrupt.
fn pick(brain: &Brain, generation: &str) -> Option<Work> {
    let review = &brain.review;
    let mut state = review.lock();
    state.paired_window(generation, &brain.shutdown)?;
    if brain.active.pending_admissions() || review.scope.iter().any(|room| brain.active.busy(room))
    {
        return None;
    }
    let now = brain.now();
    let window = state.window.as_mut()?;
    if window.purge(now) {
        review.interrupt_expired(true);
        return None;
    }
    let expiry = window.next_expiry(now)?;
    if expiry <= Instant::now() + ACTIVE_RPC
        || !window.rw9_no_padding()
        || !window.archive.as_ref()?.rw12_transcript_due(now)
    {
        return None;
    }
    let work = window.next_work(&brain.config.core.nlu.language, now, expiry)?;
    assert!(matches!(work.purpose, Purpose::Transcript));
    assert_eq!(work.input.mode(), SttMode::Ambient);
    Some(work)
}

struct Reading<'a> {
    brain: &'a Brain,
    generation: &'a str,
    id: u64,
    done: bool,
}

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        if self.done || self.brain.shutdown.is_cancelled() {
            return;
        }
        let mut state = self.brain.review.lock();
        if state.generation == self.generation
            && let Some(w) = state.window.as_mut()
            && !w.closed.is_cancelled()
            && let Some(a) = w.archive.as_mut()
        {
            a.interrupted(self.id);
        }
    }
}

// Protect even a reply that fails classification or unwinds in a test.
struct Reply(Result<Result<TranscribeResponse, Status>, tokio::time::error::Elapsed>);

impl Drop for Reply {
    fn drop(&mut self) {
        if let Ok(Ok(output)) = &mut self.0 {
            output.text.zeroize();
        }
    }
}

impl Reading<'_> {
    async fn complete(
        mut self,
        rpc: impl Future<Output = Result<TranscribeResponse, Status>>,
        now: impl FnOnce() -> u64,
    ) {
        let reply = Reply(tokio::time::timeout(ACTIVE_RPC, rpc).await);
        let review = &self.brain.review;
        let mut state = review.lock();
        if state
            .paired_window(self.generation, &self.brain.shutdown)
            .is_none()
        {
            return;
        }
        let window = state.window.as_mut().unwrap();
        // A wall-clock step can expire an unrelated row or padding clip.
        // Interrupt the outer read but finish this completed RPC if its own
        // row survived. Archive::finish never recreates a purged row.
        review.interrupt_expired(window.purge(now()));
        if let Some(a) = &mut window.archive {
            a.finish(self.id, archive::classify(&reply.0));
        }
        self.done = true;
    }
}

async fn opportunity(brain: &Brain, start: Instant) {
    let generation = brain.review.lock().generation.clone();
    sleep_until(start + MIN_GAP).await;
    let Some(work) = pick(brain, &generation) else {
        return;
    };
    let lease = Reading {
        brain,
        generation: &generation,
        id: work.id,
        done: false,
    };
    lease
        .complete(brain.ml.transcribe(work.input), || brain.now())
        .await;
}

async fn bounded(due: Instant, read: impl Future<Output = ()>) {
    tokio::select! {
        biased;
        _ = sleep_until(due) => (),
        _ = read => sleep_until(due).await,
    }
}

pub(super) async fn cpu_wait(start: Instant, due: Instant) {
    let Ok(brain) = CONSUMER.try_with(Arc::clone) else {
        sleep_until(due).await;
        return;
    };
    bounded(due, opportunity(&brain, start)).await;
}

pub(super) fn verify(calls: &[Call]) {
    for (i, c) in calls.iter().enumerate() {
        assert_ne!(c.result, "running");
        for (j, prior) in calls[..i].iter().enumerate() {
            if prior.end <= c.start {
                continue;
            }
            assert_eq!((prior.stage, c.stage), (CPU, 1));
            assert_ne!(prior.row, c.row);
            assert_eq!(j + 1, i);
            assert_eq!(c.start, prior.start + MIN_GAP);
            assert!(c.end <= prior.end);
        }
    }
}

// Move only the civil clock at completion. Older audio exists in both
// stores, while the active transcript has more than five seconds left.
fn pending_read(brain: &Brain) -> (String, u64, u64) {
    let now = brain.now();
    let mut state = brain.review.lock();
    let window = state.window.as_mut().unwrap();
    window
        .save("past", &[0; 4], "ensayo", now - 10_000)
        .unwrap();
    let jump = now + (window.next_expiry(now).unwrap() - Instant::now()).as_millis() as u64;
    let archive = window.archive.as_mut().unwrap();
    for (i, at) in [now - 12_000, now].into_iter().enumerate() {
        let u = AudioUtterance {
            utterance_id: utterance_id(i),
            audio_start_bound_unix_ms: at - 80,
            captured_at_unix_ms: at,
            ..command()
        };
        assert!(archive.insert(0, window.since_ms, &u, now, None));
    }
    let (old, mut input) = archive.next("es").unwrap();
    input.pcm_f32le.zeroize();
    archive.finish(old, Err(archive::Failure::Quality));
    let (id, mut input) = archive.next("es").unwrap();
    input.pcm_f32le.zeroize();
    assert_eq!((old, id), (1, 2));
    (state.generation.clone(), id, jump)
}

#[tokio::test(start_paused = true)]
async fn rw12_partial_expiry_preserves_terminal_results_and_cpu_end_requeues()
-> Result<(), BrainError> {
    for cause in [
        "done",
        "timeout",
        "busy",
        "operation",
        "cpu_end",
        "shutdown",
    ] {
        let dir = tempfile::tempdir()?;
        let lane = Arc::new(Lane {
            clips: vec![],
            cost: [0; 4],
            residual: false,
            calls: Mutex::default(),
        });
        let brain = open(dir.path(), lane).await?;
        advance(Duration::from_secs(20)).await;
        let review = &brain.review;
        let (generation, id, jump) = pending_read(&brain);
        let lease = Reading {
            brain: &brain,
            generation: &generation,
            id,
            done: false,
        };
        let rpc = async {
            match cause {
                "cpu_end" | "timeout" => std::future::pending().await,
                "busy" => Err(Status::resource_exhausted("synthetic")),
                "operation" => Err(Status::unavailable("synthetic")),
                _ => Ok(TranscribeResponse {
                    text: "ensayo".into(),
                    compression_ratio: 1.0,
                    ..Default::default()
                }),
            }
        };
        let start = Instant::now();
        let read = lease.complete(rpc, || jump);
        if matches!(cause, "cpu_end" | "shutdown") {
            if cause == "shutdown" {
                brain.shutdown();
                read.await;
            } else {
                bounded(start + MIN_GAP, read).await;
                assert_eq!(start.elapsed(), MIN_GAP);
            }
            let state = review.lock();
            let a = state.window.as_ref().unwrap().archive.as_ref().unwrap();
            assert_eq!(a.rw12_requeued(id), cause == "cpu_end");
            assert_eq!(a.retained_rows(), 2);
            continue;
        }
        // Discard a possible configure() permit before checking this purge.
        let _ = review.change.notified().now_or_never();
        let changed = review.change.notified();
        read.await;
        assert!(changed.now_or_never().is_some());
        if cause == "timeout" {
            assert_eq!(start.elapsed(), ACTIVE_RPC);
        }
        let mut state = review.lock();
        let window = state.window.as_mut().unwrap();
        let mut out = CommandReviewStatus::default();
        window.summarize(&mut out);
        assert_eq!((out.saved_requests, out.retained), (1, 0));
        let page = window
            .archive
            .as_mut()
            .unwrap()
            .page(0, "living", 0, jump)
            .unwrap();
        let row = &page["rows"][0];
        assert_eq!(row["index"], id);
        if cause == "done" {
            assert_eq!(row["check"], "done");
        } else {
            assert_eq!(row["check"], "unavailable");
            assert_eq!(row["evaluation"]["second_failure"], cause);
        }
    }
    Ok(())
}
