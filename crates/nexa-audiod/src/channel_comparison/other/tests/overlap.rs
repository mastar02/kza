//! Synthetic HF20 traffic must not consume a producer opportunity or vice versa.
use super::*;
use std::{sync::mpsc, thread};

const FRAMES: usize = 25;
// Only a deadlock watchdog. No timed sleeps, renewals or retries. Every
// 500 ms packet is opened in its own iteration, never across a barrier.
const WATCHDOG: Duration = Duration::from_secs(2);

fn prime(tx: &mut CaptureProducer, rx: &mut CaptureConsumer) -> Totals {
    let mut span = Totals::default();
    for _ in 0..FRAMES {
        span = span.append(write(tx, rx, -87), N).unwrap();
        assert!(rx.take_arrival().is_some());
    }
    assert!(span.other.is_some());
    span
}

fn active() -> Zeroizing<Vec<u8>> {
    Zeroizing::new(123_i16.to_le_bytes().repeat(FRAMES * N))
}

#[test]
fn producer_lock_cannot_prevent_live_sealing_or_opening() {
    let (ring, mut tx, mut rx) = setup();
    let span = prime(&mut tx, &mut rx);
    let pcm = active();
    // Opening is tested independently even when sealing under the lock fails.
    let previous = ring.seal_live(span, LEASE, pcm.clone()).unwrap();
    let producer = ring.0.state.lock().unwrap();
    let (done, received) = mpsc::channel();
    let (next, intact) = thread::scope(|scope| {
        scope.spawn(|| {
            let next = ring.seal_live(span, LEASE, pcm.clone());
            let opened = ring.open_live(span, LEASE, previous);
            let intact = opened.is_some_and(|bytes| bytes.as_slice() == pcm.as_slice());
            done.send((next, intact)).unwrap();
        });
        let result = received.recv_timeout(WATCHDOG);
        // Release before joining even if an implementation starts waiting
        // for the queue instead of using an independent lease path.
        drop(producer);
        result
    })
    .unwrap();
    assert_eq!((next.is_some(), intact), (true, true));
    let opened = ring.open_live(span, LEASE, next.unwrap()).unwrap();
    assert!(opened.as_slice() == pcm.as_slice());
}

// A two-sided barrier with a bounded wait even if the other side panics.
fn meet(signal: &mpsc::Sender<()>, wait: &mpsc::Receiver<()>) {
    signal.send(()).unwrap();
    wait.recv_timeout(WATCHDOG).unwrap();
}

#[test]
fn reset_pressure_preserves_tickets_and_every_fragment_of_the_next_peer_window() {
    const WINDOWS: usize = 4;
    const FRAGMENT: usize = N / 4; // Four 20 ms device reads per 80 ms frame.
    let (ring, mut tx, mut rx) = setup();
    let span = prime(&mut tx, &mut rx);
    let (capture, at_capture) = mpsc::channel();
    let (reset, at_reset) = mpsc::channel();
    let live = ring.clone();
    let worker = thread::spawn(move || {
        let pcm = active();
        let (mut seals_lost, mut opens_lost) = (0, 0);
        for _ in 0..WINDOWS {
            meet(&reset, &at_capture);
            for _ in 0..2 * FRAMES {
                let Some(packet) = live.seal_live(span, LEASE, pcm.clone()) else {
                    seals_lost += 1;
                    continue;
                };
                match live.open_live(span, LEASE, packet) {
                    Some(bytes) => assert!(bytes.as_slice() == pcm.as_slice()),
                    None => opens_lost += 1,
                }
            }
        }
        meet(&reset, &at_capture);
        (seals_lost, opens_lost)
    });

    let (mut tickets_lost, mut frames_lost) = (0, 0);
    let mut intervals = [Totals::default(); WINDOWS];
    let mut expected = Vec::with_capacity(WINDOWS * FRAMES * N * 2);
    let mut value = -500_i16;
    for next in &mut intervals {
        meet(&capture, &at_reset);
        for _ in 0..FRAMES {
            for _ in 0..4 {
                // StereoSnapshot is opaque. Count a separate ticket probe,
                // never substitute it for the real pre-read snapshot.
                tickets_lost += usize::from(ring.snapshot(0).is_none());
                let before = tx.stereo_snapshot(Some(0));
                push(&mut tx, before, value, FRAGMENT).unwrap();
                expected.extend_from_slice(&value.to_le_bytes().repeat(FRAGMENT));
                value += 1;
            }
            let frame = take(&mut rx);
            assert!(rx.take_arrival().is_some());
            frames_lost += usize::from(frame.other.is_none());
            *next = next.append(frame, N).unwrap();
        }
    }
    meet(&capture, &at_reset);
    let (seals_lost, opens_lost) = worker.join().unwrap();
    assert_eq!(
        (tickets_lost, frames_lost, seals_lost, opens_lost),
        (0, 0, 0, 0)
    );
    // All 125 frames fit in the ring. Reopen every interval written under
    // pressure after the worker finishes, without adding replacement frames.
    assert_eq!(expected.len(), WINDOWS * FRAMES * N * 2);
    for (interval, bytes) in intervals
        .into_iter()
        .zip(expected.as_chunks::<{ FRAMES * N * 2 }>().0)
    {
        let peer = ring.read(interval, LEASE).unwrap();
        assert!(peer.as_slice() == bytes);
    }
}
