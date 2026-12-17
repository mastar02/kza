//! RW12. Only the virtual Review RPC can lend part of its wait to a
//! second read. Cancellation of the outer RPC drops both futures.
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
        if self.done {
            return;
        }
        let mut state = self.brain.review.lock();
        if state.generation == self.generation
            && let Some(a) = state.window.as_mut().and_then(|w| w.archive.as_mut())
        {
            a.interrupted(self.id);
        }
    }
}

async fn opportunity(brain: &Brain, start: Instant) {
    let generation = brain.review.lock().generation.clone();
    sleep_until(start + MIN_GAP).await;
    let Some(work) = pick(brain, &generation) else {
        return;
    };
    let mut lease = Reading {
        brain,
        generation: &generation,
        id: work.id,
        done: false,
    };
    let mut result = tokio::time::timeout(ACTIVE_RPC, brain.ml.transcribe(work.input)).await;
    {
        let mut state = brain.review.lock();
        if state.paired_window(&generation, &brain.shutdown).is_some()
            && let Some(a) = state.window.as_mut().and_then(|w| w.archive.as_mut())
        {
            if a.purge(brain.now()) {
                brain.review.interrupt_expired(true);
            } else {
                a.finish(work.id, archive::classify(&result));
                lease.done = true;
            }
        }
    }
    if let Ok(Ok(output)) = &mut result {
        output.text.zeroize();
    }
}

pub(super) async fn cpu_wait(start: Instant, due: Instant) {
    let Ok(brain) = CONSUMER.try_with(Arc::clone) else {
        sleep_until(due).await;
        return;
    };
    tokio::select! {
        biased;
        _ = sleep_until(due) => (),
        _ = opportunity(&brain, start) => sleep_until(due).await,
    }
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
