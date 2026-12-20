//! HF123-P. Two scoped readers of one borrowed side. Only the worker owns
//! the non-Sync permission callback. Each request rendezvous invokes that
//! callback afresh, with no queued grants or copy of the PCM. The worker
//! finishes the peer before opening the active side, so four rooms use at
//! most eight scoped threads at a time within one batch.
//!
//! Reader intervals start at actual handoff after preflight. They include
//! subsequent validity checks. Wall time also charges setup, handoffs, joins
//! and final validation. A raw return can still lose credit to the deadline,
//! a revoked grant or a mismatch.
use super::*;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread;

#[derive(Clone, Copy)]
pub(super) struct Timing {
    pub vad: Option<Duration>,
    pub wake: Option<Duration>,
    pub wall: Duration,
    pub overlap: Duration,
    pub checks: usize,
    pub checks_by_reader: [usize; 2],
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
    result: Option<T>,
    interval: Option<(Instant, Instant)>,
}

// Reader failures never impersonate a withdrawal. A missing voice decision
// retires the optional reader at its next check. An ordinary wake error
// leaves Silero alone. A panic on either side stops the other before unwind.
struct Reader<'a> {
    request: SyncSender<usize>,
    index: usize,
    response: Receiver<bool>,
    abort: &'a AtomicBool,
}

impl Drop for Reader<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.abort.store(true, SeqCst);
        }
    }
}

impl Reader<'_> {
    fn current(&self) -> bool {
        !self.abort.load(SeqCst)
            && self.request.send(self.index).is_ok()
            && self.accepts(self.response.recv().unwrap_or(false))
    }

    fn accepts(&self, granted: bool) -> bool {
        granted && !self.abort.load(SeqCst)
    }

    fn timed<T>(
        self,
        pcm: &[u8],
        operation: impl FnOnce(&[u8], &dyn Fn() -> bool) -> Option<T>,
    ) -> Timed<T> {
        if !self.current() {
            return Timed {
                result: None,
                interval: None,
            };
        }
        let start = Instant::now();
        let result = operation(pcm, &|| self.current());
        if self.index == 0 && result.is_none() {
            self.abort.store(true, SeqCst);
        }
        Timed {
            result,
            interval: Some((start, Instant::now())),
        }
    }
}

// Drop runs before the owned endpoints are disconnected. In particular
// neither endpoint may be moved into a shorter-lived loop iterator.
struct Relay<'a> {
    abort: &'a AtomicBool,
    requests: Receiver<usize>,
    replies: [SyncSender<bool>; 2],
}

impl Drop for Relay<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.abort.store(true, SeqCst);
        }
    }
}

fn relay(
    valid: &dyn Fn() -> bool,
    abort: &AtomicBool,
    requests: Receiver<usize>,
    replies: [SyncSender<bool>; 2],
) -> (bool, [usize; 2]) {
    let owner = Relay {
        abort,
        requests,
        replies,
    };
    let mut checks = [0; 2];
    let mut stopped = false;
    for reader in &owner.requests {
        checks[reader] += 1;
        stopped |= !valid();
        if stopped {
            // The sibling might still be returning from a previous
            // rendezvous. Withdraw that answer too before replying.
            abort.store(true, SeqCst);
        }
        let _ = owner.replies[reader].send(!stopped);
    }
    (stopped, checks)
}

pub(super) fn measure(
    pcm: &[u8],
    valid: &dyn Fn() -> bool,
    vad: &PeerMeter,
    engine: &Wake,
) -> Option<Read> {
    let start = Instant::now();
    if !valid() {
        return None;
    }
    let abort = AtomicBool::new(false);
    let (voice, wake, mut stopped, checks_by_reader) = thread::scope(|scope| {
        // All endpoints live inside this closure. Each child owns exactly
        // one request sender. Normal return or unwind drops it. If the owner
        // unwinds, both requests and replies disconnect before scope joins.
        let (tx, requests) = sync_channel(0);
        let (v, voice_reply) = sync_channel(0);
        let (w, wake_reply) = sync_channel(0);
        let replies = [v, w];
        let voice_reader = Reader {
            request: tx.clone(),
            index: 0,
            response: voice_reply,
            abort: &abort,
        };
        let wake_reader = Reader {
            request: tx,
            index: 1,
            response: wake_reply,
            abort: &abort,
        };
        let voice = scope.spawn(move || voice_reader.timed(pcm, vad));
        let wake = scope.spawn(move || {
            // Contention costs wall time but never starts a model call.
            // No sample is handed to the detector before current().
            let mut locked = match engine.try_lock() {
                Ok(lock) => lock,
                Err(std::sync::TryLockError::WouldBlock) => {
                    return Timed {
                        result: None,
                        interval: None,
                    };
                }
                Err(std::sync::TryLockError::Poisoned(_)) => panic!("HF123 poisoned wake engine"),
            };
            wake_reader.timed(pcm, |borrowed, check| {
                assert!(std::ptr::eq(pcm, borrowed));
                cold(locked.as_mut(), borrowed, check)
            })
        });
        let (stopped, checks) = relay(valid, &abort, requests, replies);
        let joined = (voice.join(), wake.join());
        match joined {
            (Ok(v), Ok(w)) => (v, w, stopped, checks),
            (Err(_), Err(_)) => panic!("HF123 both readers failed"),
            (Err(_), _) => panic!("HF123 VAD failed"),
            (_, Err(_)) => panic!("HF123 wake failed"),
        }
    });
    stopped |= !valid();
    let timing = Timing {
        vad: voice.interval.map(|(a, b)| b - a),
        wake: wake.interval.map(|(a, b)| b - a),
        wall: start.elapsed(),
        overlap: voice
            .interval
            .zip(wake.interval)
            .map_or(Duration::ZERO, |((a, b), (c, d))| {
                b.min(d).saturating_duration_since(a.max(c))
            }),
        checks: checks_by_reader.iter().sum(),
        checks_by_reader,
        voice_returned: voice.result.is_some(),
        scores_returned: wake.result.is_some(),
    };
    Some(Read {
        voice: voice.result.filter(|_| !stopped),
        scores: wake.result.filter(|_| !stopped && voice.result.is_some()),
        stopped,
        timing,
    })
}

#[test]
fn hf123_sibling_cancellation_distinguishes_errors_and_panics() {
    for (index, panic) in [(0, false), (1, false), (0, true), (1, true)] {
        let abort = AtomicBool::new(false);
        thread::scope(|scope| {
            let (request, requests) = sync_channel(0);
            let (a, first) = sync_channel(0);
            let (b, second) = sync_channel(0);
            let failing = Reader {
                request: request.clone(),
                index,
                response: first,
                abort: &abort,
            };
            let sibling = Reader {
                request,
                index: 1 - index,
                response: second,
                abort: &abort,
            };
            scope.spawn(move || {
                for id in requests {
                    let reply = if id == index { &a } else { &b };
                    reply.send(true).unwrap();
                }
            });
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                failing.timed(&[], |_, _| {
                    assert!(!panic, "synthetic reader failure");
                    None::<bool>
                })
            }));
            assert_eq!(result.is_err(), panic);
            assert_eq!(sibling.current(), index == 1 && !panic);
            drop(sibling);
        });
    }
}

#[test]
fn hf123_sibling_abort_while_awaiting_a_reply_prevents_late_handoff() {
    let abort = AtomicBool::new(false);
    thread::scope(|scope| {
        let (request, requests) = sync_channel(0);
        let (reply, response) = sync_channel(0);
        let reader = Reader {
            request,
            index: 1,
            response,
            abort: &abort,
        };
        let stop = &abort;
        scope.spawn(move || {
            assert_eq!(requests.recv().unwrap(), 1);
            stop.store(true, SeqCst);
            reply.send(true).unwrap();
        });
        let measured = reader.timed::<bool>(&[], |_, _| panic!("late handoff"));
        assert!(measured.interval.is_none());
    });
}

#[test]
fn hf123_wire_replies_deny_the_request_and_the_other_reader_even_after_a_fresh_yes() {
    // Observe the raw replies independently of the abort guard and the
    // final filters. Those must not mask a grant sent over the channel.
    let abort = AtomicBool::new(false);
    let calls = std::cell::Cell::new(0);
    let valid = || {
        calls.set(calls.get() + 1);
        calls.get() != 2
    };
    thread::scope(|scope| {
        let (request, requests) = sync_channel(0);
        let (v, voice) = sync_channel(0);
        let (w, wake) = sync_channel(0);
        let readers = scope.spawn(move || {
            let replies = [voice, wake];
            [0, 1, 0].map(|id: usize| {
                request.send(id).unwrap();
                replies[id].recv_timeout(Duration::from_secs(2)).unwrap()
            })
        });
        assert_eq!(relay(&valid, &abort, requests, [v, w]), (true, [2, 1]));
        assert_eq!(readers.join().unwrap(), [true, false, false]);
    });
    assert_eq!(calls.get(), 3);
    assert!(abort.load(SeqCst));
}

#[test]
fn hf123_unwinding_owner_cancels_an_outstanding_reply() {
    // Hold a real affirmative answer just before the receiving reader
    // checks it. Force the other handoff to unwind in the meantime.
    let abort = AtomicBool::new(false);
    let (send, requests) = sync_channel(2);
    send.send(0).unwrap();
    send.send(1).unwrap();
    let (v, voice) = sync_channel(1);
    let (w, wake) = sync_channel(0);
    let reader = Reader {
        index: 0,
        request: send,
        response: voice,
        abort: &abort,
    };
    let result = std::panic::catch_unwind(|| {
        let first = std::cell::Cell::new(true);
        relay(
            &|| {
                assert!(first.replace(false), "owner lost");
                true
            },
            &abort,
            requests,
            [v, w],
        )
    });
    let error = result.expect_err("second handoff must fail");
    assert_eq!(error.downcast_ref::<&str>(), Some(&"owner lost"));
    let granted = reader.response.recv().unwrap();
    assert!(granted);
    assert!(!reader.accepts(granted));
    assert!(abort.load(SeqCst));
    assert!(reader.request.send(1).is_err());
    assert!(wake.recv().is_err());
}
