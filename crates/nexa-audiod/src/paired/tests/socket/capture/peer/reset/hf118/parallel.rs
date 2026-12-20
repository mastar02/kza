//! HF123-P. Two scoped readers of one borrowed side. Only the worker owns
//! the non-Sync permission callback. Each request rendezvous invokes that
//! callback afresh, with no queued grants or copy of the PCM. The worker
//! finishes the peer before opening the active side, so four rooms use at
//! most eight scoped threads at a time. Only denials latch.
//!
//! Individual reader times include waiting for the owner. Wall time also
//! charges thread setup, joins and final validation. A raw return can still
//! lose credit to the deadline, a revoked grant or a mismatch.
use super::*;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread;

#[derive(Clone, Copy)]
pub(super) struct Timing {
    pub vad: Duration,
    pub wake: Duration,
    pub wall: Duration,
    pub overlap: Duration,
    pub checks: usize,
    pub voice_returned: bool,
    pub scores_returned: bool,
}

pub(super) struct Read {
    pub voice: Option<bool>,
    pub scores: Option<Scores>,
    pub stopped: bool,
    pub timing: Timing,
}

struct Timed<T> {
    result: T,
    start: Instant,
    end: Instant,
}

fn timed<T>(
    request: SyncSender<usize>,
    reader: usize,
    response: Receiver<bool>,
    operation: impl FnOnce(&dyn Fn() -> bool) -> T,
) -> Timed<T> {
    let valid = || request.send(reader).is_ok() && response.recv().unwrap_or(false);
    let start = Instant::now();
    let result = operation(&valid);
    Timed {
        result,
        start,
        end: Instant::now(),
    }
}

pub(super) fn measure(
    pcm: &[u8],
    valid: &dyn Fn() -> bool,
    vad: &PeerMeter,
    engine: &Wake,
) -> Read {
    let start = Instant::now();
    let mut checks = 0;
    let mut stopped = false;
    let (voice, wake) = thread::scope(|scope| {
        // All endpoints live inside this closure. Each child owns exactly
        // one request sender. Normal return or unwind drops it. If the owner
        // unwinds, both requests and replies disconnect before scope joins.
        let (tx, requests) = sync_channel(0);
        let (v, voice_reply) = sync_channel(0);
        let (w, wake_reply) = sync_channel(0);
        let replies = [v, w];
        let voice_tx = tx.clone();
        let voice = scope.spawn(move || timed(voice_tx, 0, voice_reply, |check| vad(pcm, check)));
        let wake = scope.spawn(move || {
            timed(tx, 1, wake_reply, |check| {
                cold(engine.try_lock().unwrap().as_mut(), pcm, check)
            })
        });
        for reader in requests {
            checks += 1;
            stopped |= !valid();
            let _ = replies[reader].send(!stopped);
        }
        (voice.join().unwrap(), wake.join().unwrap())
    });
    stopped |= !valid();
    let timing = Timing {
        vad: voice.end - voice.start,
        wake: wake.end - wake.start,
        wall: start.elapsed(),
        overlap: voice
            .end
            .min(wake.end)
            .saturating_duration_since(voice.start.max(wake.start)),
        checks,
        voice_returned: voice.result.is_some(),
        scores_returned: wake.result.is_some(),
    };
    // Only the real worker can commit Silero. Failed VAD or a revoked
    // callback cannot turn a concurrent OWW result into a credited pair.
    Read {
        voice: voice.result.filter(|_| !stopped),
        scores: wake.result.filter(|_| !stopped && voice.result.is_some()),
        stopped,
        timing,
    }
}
