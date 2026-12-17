//! Recover a producer faster than inference only on a verified, complete tail.
use super::*;

const FROZEN: FrozenSignal = FrozenSignal::Repeated;

fn samples() -> [f32; FRAME_SAMPLES] {
    std::array::from_fn(|i| {
        if i == 0 {
            -0.0
        } else {
            (i as f32 - 640.) / 32768.
        }
    })
}

#[test]
fn inspecting_a_wrapped_backlog_never_pops_or_conflates_signed_zero() {
    let frame = samples();
    let width = FRAME_SAMPLES;
    for offset in [0, 1, 319, 320, 1279] {
        for bad in [
            None,
            Some(0),
            Some(width - 1),
            Some(width),
            Some(width * 2 - 1),
        ] {
            let (mut tx, mut rx) = capture_ring_with_frames(3);
            tx.try_push(&frame[..offset]).unwrap();
            let mut skip = vec![0.; offset];
            assert_eq!(rx.try_read(&mut skip), offset);
            let mut data = frame.repeat(2);
            if let Some(i) = bad {
                data[i] = f32::from_bits(data[i].to_bits() ^ (1 << 31));
            }
            tx.try_push(&data).unwrap();
            let n = data.len();
            assert!(!rx.repeats_through_tail(&frame, width));
            assert_eq!(rx.repeats_through_tail(&frame, n), bad.is_none());
            assert_eq!(rx.pending_samples(), n);
            assert!(rx.live_at(n));
            tx.try_push(&frame[0..1]).unwrap();
            assert!(!rx.live_at(n));
            assert!(!rx.repeats_through_tail(&frame, n + 1));
            let mut actual = vec![0.; n];
            assert_eq!(rx.try_read(&mut actual), n);
            assert!(
                actual
                    .iter()
                    .zip(&data)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}

#[test]
fn every_frame_and_the_last_sample_matter_even_in_a_full_ring() {
    let frame = samples();
    for block in 0..24 {
        for index in [0, 319, 640, FRAME_SAMPLES - 1] {
            let (mut tx, mut rx) = capture_ring_with_frames(24);
            let mut raw = frame.repeat(24);
            let i = block * FRAME_SAMPLES + index;
            raw[i] = f32::from_bits(raw[i].to_bits() ^ 1);
            tx.try_push(&raw).unwrap();
            assert!(!rx.repeats_through_tail(&frame, raw.len()));
            assert_eq!(rx.pending_samples(), raw.len());
        }
    }
}

#[test]
fn end_and_gap_revoke_the_final_witness_without_stealing_the_flag() {
    let frame = samples();
    for gap in [false, true] {
        let (mut tx, mut rx) = capture_ring_with_frames(4);
        tx.try_push(&frame).unwrap();
        assert!(rx.repeats_through_tail(&frame, FRAME_SAMPLES));
        if gap {
            tx.mark_discontinuity();
        } else {
            drop(tx);
        }
        assert!(!rx.live_at(FRAME_SAMPLES));
        assert!(!rx.repeats_through_tail(&frame, FRAME_SAMPLES));
        assert_eq!(
            rx.discard_if_discontinuous().unwrap(),
            gap.then_some(FRAME_SAMPLES)
        );
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Tail {
    Still,
    Late,
    Changed,
    Fragment,
    Busy,
    Gap,
    Closed,
}

#[tokio::test(start_paused = true)]
async fn drain_one_snapshot_then_require_a_current_exact_tail_and_fresh_gpio() {
    let frame = samples();
    for n in [1usize, 2, 3, 7, 23] {
        for mode in [
            Tail::Still,
            Tail::Late,
            Tail::Changed,
            Tail::Fragment,
            Tail::Busy,
            Tail::Gap,
            Tail::Closed,
        ] {
            let pins = Arc::new(Pins::default());
            let mut check = FreezeCheck::new(Some(pins.clone()));
            let (mut tx, mut rx) = capture_ring_with_frames(24);
            // #75 starts the pin check. No positive is consumed by this frame.
            assert_eq!(check.on_capture(FROZEN, true, &mut rx, &frame), None);
            pins.release.notify_one();
            pins.answered.notified().await;
            tokio::task::yield_now().await;
            // #76 confirms and sees this original backlog.
            tx.try_push(&frame.repeat(n)).unwrap();
            assert_eq!(check.on_capture(FROZEN, true, &mut rx, &frame), None);
            assert_eq!(check.drain, Some(n * FRAME_SAMPLES));
            for j in 0..n {
                let mut block = [0.; FRAME_SAMPLES];
                assert_eq!(rx.try_read(&mut block), FRAME_SAMPLES);
                assert!(
                    block
                        .iter()
                        .zip(&frame)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                if j + 1 != n {
                    tx.try_push(&frame).unwrap();
                    assert_eq!(check.on_capture(FROZEN, true, &mut rx, &frame), None);
                }
            }
            let mut new = frame;
            if mode == Tail::Changed {
                new[FRAME_SAMPLES - 1] += 1. / 32768.;
            }
            let length = if mode == Tail::Fragment {
                320
            } else {
                FRAME_SAMPLES
            };
            tx.try_push(&new[..length]).unwrap();
            if mode == Tail::Gap {
                tx.mark_discontinuity();
            }
            if mode == Tail::Closed {
                drop(tx);
            }
            advance(Duration::from_millis(if mode == Tail::Late {
                250
            } else {
                249
            }))
            .await;
            let queued = rx.pending_samples();
            let result = check.on_capture(FROZEN, mode != Tail::Busy, &mut rx, &frame);
            assert_eq!(
                result,
                (mode == Tail::Still).then_some(queued),
                "{n} {mode:?}"
            );
            assert_eq!(rx.pending_samples(), queued);
            assert!(queued > 0);
            check.clear();
            assert_eq!(check.drain, None);
        }
    }
}
