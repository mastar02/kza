//! HF65-S. Count producer boundaries, not calls to the capture driver.
//! Start at the 75th identical frame. Only the real frozen-state observer
//! can consume the synthetic pin result. No device, driver or service runs.

use super::*;
use crate::ring::{CaptureConsumer, CaptureProducer};

const WIDTH: usize = FRAME_SAMPLES;
const FAULT: FrozenSignal = FrozenSignal::Repeated;

fn pattern() -> [f32; WIDTH] {
    std::array::from_fn(|i| (i as f32 - 640.) / 32_768.)
}

// The consumer takes a whole frame while one or more independent writes
// refill the ring. The stream from offset.. wraps to the start of the pattern.
fn cycle(
    tx: &mut CaptureProducer,
    rx: &mut CaptureConsumer,
    frame: &[f32; WIDTH],
    pending: usize,
    fragment: usize,
    corrupt: bool,
) {
    let before = rx.pending_samples();
    assert!(pending + WIDTH > before);
    let mut raw = Vec::with_capacity(WIDTH + pending - before);
    raw.extend(
        frame
            .iter()
            .copied()
            .cycle()
            .skip(before % WIDTH)
            .take(WIDTH + pending - before),
    );
    if corrupt {
        let last = raw.last_mut().unwrap();
        *last = f32::from_bits(last.to_bits() ^ 1);
    }
    for block in raw.chunks(fragment) {
        tx.try_push(block).unwrap();
    }
    let mut actual = [0.; WIDTH];
    assert_eq!(rx.try_read(&mut actual), WIDTH);
    assert_eq!(actual.map(f32::to_bits), frame.map(f32::to_bits));
    assert_eq!(rx.pending_samples(), pending);
    assert!(!rx.repeats_through_tail(frame, pending));
    assert_eq!(rx.matches_periodic_prefix(frame, pending), !corrupt);
    assert!(rx.live_at(pending));
}

async fn exercise(pending: usize, corrupt: bool) {
    let frame = pattern();
    let pins = Arc::new(Pins::default());
    let mut check = FreezeCheck::new(Some(pins.clone()));
    let (mut tx, mut rx) = capture_ring_with_frames(3);
    for (step, n) in [320, 640, 1279].into_iter().enumerate() {
        cycle(&mut tx, &mut rx, &frame, pending, n, step == 2 && corrupt);
        let result = check.on_capture(FAULT, true, &mut rx, &frame);
        assert_eq!(
            result,
            (step == 2 && !corrupt).then_some(pending),
            "pending={pending}, step={step}"
        );
        if step == 0 {
            pins.release.notify_one();
            pins.answered.notified().await;
            tokio::task::yield_now().await;
        }
        if step < 2 {
            advance(Duration::from_millis(80)).await;
        }
    }
    assert_eq!(rx.pending_samples(), pending);
    if corrupt {
        assert!(check.corroborated.is_none());
        assert!(check.shifted.is_none());
        assert_eq!(check.task.len(), 1);
    } else {
        assert!(check.task.is_empty());
        assert_eq!(check.shifted, None);
        tx.try_push(&frame[pending..=pending]).unwrap();
        assert!(!rx.live_at(pending));
    }
}

#[tokio::test(start_paused = true)]
async fn all_subframe_offsets_need_every_bit_of_the_last_write() {
    for offset in 1..WIDTH {
        exercise(offset, false).await;
        exercise(offset, true).await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_stable_remainder_cannot_skip_the_backlog_or_consume_the_previous_reply() {
    let frame = pattern();
    let pins = Arc::new(Pins::default());
    let mut check = FreezeCheck::new(Some(pins.clone()));
    let (mut tx, mut rx) = capture_ring_with_frames(7);
    // 3+ frames are queued at #76. Drain the original snapshot before
    // allowing a result even after two complete, shifted producer periods.
    let pending = 3 * WIDTH + 41;
    for step in 0..6 {
        cycle(&mut tx, &mut rx, &frame, pending, 257 + step, false);
        let result = check.on_capture(FAULT, true, &mut rx, &frame);
        if step == 0 {
            pins.release.notify_one();
            pins.answered.notified().await;
            tokio::task::yield_now().await;
        }
        assert_eq!(result, (step == 5).then_some(pending));
        advance(Duration::from_millis(10)).await;
    }
    assert!(check.task.is_empty());
    assert_eq!(check.shifted, None);
    assert!(rx.live_at(pending));
    check.clear();
    // New check on a new epoch, still no evidence for the first partial write.
    let (mut next_tx, mut next_rx) = capture_ring_with_frames(2);
    cycle(&mut next_tx, &mut next_rx, &frame, 41, 17, false);
    assert_eq!(check.on_capture(FAULT, true, &mut next_rx, &frame), None);
    assert_eq!(check.shifted, Some((41, 0)));
    assert_eq!(check.drain, None);
    assert_eq!(check.task.len(), 1);
    check.clear();
    assert!(check.task.is_empty());
    assert!(check.shifted.is_none());
}

#[tokio::test(start_paused = true)]
async fn an_unstable_frontier_must_not_spend_the_permit() {
    for fault in 0..4 {
        let frame = pattern();
        let pins = Arc::new(Pins::default());
        let mut check = FreezeCheck::new(Some(pins.clone()));
        let (mut tx, mut rx) = capture_ring_with_frames(3);
        for pending in [16, 16, 17, 17, 16, 16] {
            cycle(&mut tx, &mut rx, &frame, pending, 321, false);
            assert_eq!(check.on_capture(FAULT, true, &mut rx, &frame), None);
            if !check.task.is_empty() && check.drain.is_none() {
                pins.release.notify_one();
                pins.answered.notified().await;
                tokio::task::yield_now().await;
            }
            advance(Duration::from_millis(10)).await;
        }
        assert_eq!(check.task.len(), 1);
        cycle(&mut tx, &mut rx, &frame, 16, 1279, false);
        match fault {
            0 => tx.mark_discontinuity(),
            1 => drop(tx),
            2 => advance(Duration::from_millis(190)).await, // Exactly 250 ms.
            _ => (),
        }
        assert_eq!(check.on_capture(FAULT, fault != 3, &mut rx, &frame), None);
        assert!(check.shifted.is_none());
        assert!(check.corroborated.is_none());
        assert_eq!(check.task.is_empty(), fault >= 2);
        assert_eq!(
            rx.discard_if_discontinuous().unwrap(),
            (fault == 0).then_some(16)
        );
        check.clear();
    }
}
