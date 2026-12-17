//! A healthy producer can get ahead of the consumer blocked on frame inference.
//! Drive the same complete PCM and a successful preflight on a paused clock.
//! Stop at FreezeCheck, before any ownership, USB or firmware operation.

use super::*;
use crate::ring::capture_ring_with_frames;
use tokio::sync::Notify;
use tokio::time::advance;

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
async fn first_permission(width: u32) -> (u32, Vec<(u32, u128)>) {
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
                let permitted = check.permitted(true);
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
        }
    }
    panic!("no permission after restoring normal processing");
}

#[tokio::test(start_paused = true)]
async fn prompt_and_three_frame_processing_consume_a_fresh_positive() {
    assert_eq!(first_permission(1).await, (76, vec![(75, 80)]));
    assert_eq!(first_permission(3).await, (76, vec![(75, 238)]));
}

#[tokio::test(start_paused = true)]
async fn four_frame_processing_loses_every_positive_and_keeps_backoff_on_resume() {
    // Only the first processing pass of the next batch can collect the
    // successful probe. All six results during batching are then too old.
    let (frame, calls) = first_permission(4).await;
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
