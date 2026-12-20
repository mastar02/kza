//! A healthy producer can get ahead of the consumer blocked on frame inference.
//! Drive the same complete PCM and a successful preflight on a paused clock.
//! Stop at FreezeCheck, before any ownership, USB or firmware operation.

use super::*;
use crate::ring::capture_ring_with_frames;
use tokio::sync::Notify;
use tokio::time::advance;

mod backlog;
mod phase;
mod shifted;

#[derive(Default)]
struct Pins {
    release: Notify,
    answered: Notify,
}

#[tonic::async_trait]
impl DspProbe for Pins {
    async fn read_azimuth(&self) -> Option<f32> {
        None
    }

    async fn unmuted_for_recovery(&self) -> bool {
        self.release.notified().await;
        self.answered.notify_one();
        true
    }
}

// Return first permission frame and each (request frame, age at consumption in ms).
// Frame numbers are one-based. No busy turn, budget veto, playback or ring loss.
async fn first_permission(width: u32, between: bool) -> (u32, Vec<(u32, u128)>) {
    let pins = Arc::new(Pins::default());
    let mut check = FreezeCheck::new(Some(pins.clone()));
    let mut watchdog = SignalWatchdog::default();
    let mut totals = SignalFaultFrames::default();
    let (mut tx, mut rx) = capture_ring_with_frames(24);
    let mut frame = [0.; FRAME_SAMPLES];
    let mut pending: Option<(u32, Instant)> = None;
    let mut calls = Vec::new();
    let start = Instant::now();
    for produced in 1_u32..=2600 {
        // Regular 80 ms source. Only consumer scheduling changes. After
        // 144 s restore the ordinary cadence without resetting any state.
        let batch = if produced <= 1800 { width } else { 1 };
        advance(start + Duration::from_millis(80) * produced - Instant::now()).await;
        assert!(tx.try_push(&[0.; FRAME_SAMPLES]).is_ok());
        if !produced.is_multiple_of(batch) {
            continue;
        }
        assert_eq!(rx.pending_samples(), batch as usize * FRAME_SAMPLES);
        let mut reply = None;
        for n in produced - batch + 1..=produced {
            let (size, same) = rx.read_comparing(&mut frame, n > 1).await;
            assert_eq!((size, same), (FRAME_SAMPLES, n > 1));
            assert!(matches!(rx.discard_if_discontinuous(), Ok(None)));
            let frozen = watchdog.capture(&frame, same, &mut totals, true);
            assert_eq!(totals.frozen, u64::from(n.saturating_sub(74)));
            assert_eq!(totals.near_zero, totals.frozen);
            if n < 75 {
                assert_eq!(frozen, None);
                check.clear();
            } else {
                assert_eq!(frozen, Some(FrozenSignal::Zeros));
                let permitted = check.on_frozen(
                    FrozenSignal::Zeros,
                    true,
                    !between || rx.between_live_frames(),
                );
                if check.task.is_empty() {
                    if let Some((issued, at)) = pending.take() {
                        calls.push((issued, at.elapsed().as_millis()));
                    }
                } else if pending.is_none() {
                    pending = Some((n, Instant::now()));
                    reply = Some(Instant::now() + Duration::from_millis(20));
                }
                if permitted {
                    return (n, calls);
                }
            }
            // One millisecond between decisions while draining queued frames.
            advance(Duration::from_millis(1)).await;
        }
        if let Some(due) = reply {
            // Real asynchronous check, controlled completion 20 ms from dispatch.
            advance(due - Instant::now()).await;
            pins.release.notify_one();
            pins.answered.notified().await;
            assert_eq!(Instant::now(), due);
            if between && let Some(signal) = FreezeCheck::completed(Some(&mut check)).await {
                assert!(rx.between_live_frames());
                assert_eq!(signal, FrozenSignal::Zeros);
                let (issued, at) = pending.take().unwrap();
                assert!(issued < produced);
                calls.push((issued, at.elapsed().as_millis()));
                return (produced, calls);
            }
        }
    }
    panic!("no permission after restoring normal processing");
}

#[tokio::test(start_paused = true)]
async fn prompt_and_three_frame_processing_consume_a_fresh_positive() {
    for between in [false, true] {
        assert_eq!(first_permission(1, between).await, (76, vec![(75, 80)]));
    }
    assert_eq!(first_permission(3, false).await, (76, vec![(75, 238)]));
    // The candidate checks the two newer frames before using a still
    // valid positive. Neither frame is itself the GPIO time origin.
    assert_eq!(first_permission(3, true).await, (78, vec![(75, 240)]));
}

#[tokio::test(start_paused = true)]
async fn four_frame_processing_loses_every_positive_and_keeps_backoff_on_resume() {
    // Only the first processing pass of the next batch can collect the
    // successful probe. All six results during batching are then too old.
    let (frame, calls) = first_permission(4, false).await;
    assert_eq!(
        calls,
        [
            (75, 318),
            (137, 320),
            (265, 320),
            (517, 320),
            (1017, 320),
            (1769, 320),
            (2522, 80),
        ]
    );
    assert_eq!(frame, 2523);
}

#[tokio::test(start_paused = true)]
async fn an_idle_gap_after_corroboration_can_use_the_same_gpio_result() {
    assert_eq!(first_permission(4, true).await, (76, vec![(75, 20)]));
    // A five-frame burst ends exactly on 75. No self-authorization:
    // first check expires, then a normal retry may use its corroboration.
    let (frame, calls) = first_permission(5, true).await;
    assert_eq!(calls[0], (75, 400));
    assert_eq!(calls.len(), 2);
    assert!(frame > calls[1].0 && frame < 160);
    assert_eq!(calls[1].1, 20);
}

#[tokio::test(start_paused = true)]
async fn completion_cannot_create_or_extend_a_freeze_proof() {
    for (delay, expected) in [
        (249, Some(FrozenSignal::Repeated)),
        (250, None),
        (251, None),
    ] {
        let probe = Arc::new(Pins::default());
        let mut check = FreezeCheck::new(Some(probe.clone()));
        assert!(!check.on_frozen(FrozenSignal::Repeated, true, true));
        assert_eq!(FreezeCheck::completed(Some(&mut check)).await, None);
        assert!(!check.on_frozen(FrozenSignal::Repeated, true, true));
        advance(Duration::from_millis(delay)).await;
        probe.release.notify_one();
        assert_eq!(FreezeCheck::completed(Some(&mut check)).await, expected);
        assert_eq!(FreezeCheck::completed(Some(&mut check)).await, None);
        assert!(!check.on_frozen(FrozenSignal::Repeated, true, true));
        assert!(check.task.is_empty());
    }
}

#[test]
fn unread_data_gap_and_eof_all_precede_hardware_recovery() {
    let (mut tx, mut rx) = capture_ring_with_frames(24);
    assert!(rx.between_live_frames());
    tx.try_push(&[0.]).unwrap();
    assert!(!rx.between_live_frames());
    assert_eq!(rx.try_read(&mut [0.]), 1);
    assert!(rx.between_live_frames());
    tx.mark_discontinuity();
    assert!(!rx.between_live_frames());
    assert_eq!(rx.discard_if_discontinuous().unwrap(), Some(0));
    assert!(rx.between_live_frames());
    drop(tx);
    assert!(!rx.between_live_frames());
}
