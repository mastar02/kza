//! Monotonic arrival of the last sample of each complete capture frame.
//! Independent of comparison demand. Never wait or drop audio for a stamp.

use std::time::Instant;

use rtrb::{Consumer, Producer, RingBuffer};

use super::FRAME_SAMPLES;

#[derive(Debug)]
pub(super) struct Writer {
    ready: Producer<(u64, Instant)>,
    sent: u64,
}

#[derive(Debug)]
pub(super) struct Reader(Consumer<(u64, Instant)>);

pub(super) fn queue(frames: usize) -> (Writer, Reader) {
    // A complete frame may still be awaiting take_arrival when the producer
    // refills all the mono slots just freed by the consumer.
    let (ready, rx) = RingBuffer::new(frames + 1);
    (Writer { ready, sent: 0 }, Reader(rx))
}

impl Writer {
    // Called after the space check and before publishing the mono samples.
    // A whole write becomes available at once, including any partial tail.
    pub(super) fn record(&mut self, samples: usize, anchor: u64) {
        let start = self.sent;
        self.sent += samples as u64;
        let Some(offset) = start.checked_sub(anchor) else {
            return;
        };
        let first = FRAME_SAMPLES - (offset % FRAME_SAMPLES as u64) as usize;
        if samples < first {
            return;
        }
        let now = Instant::now();
        for end in (first..=samples).step_by(FRAME_SAMPLES) {
            if self.ready.push((start + end as u64, now)).is_err() {
                // Missing evidence must not shift the next frame's stamp.
                break;
            }
        }
    }
}

impl Reader {
    pub(super) fn realign(&mut self, anchor: u64) {
        let _ = self.take(anchor, anchor);
    }

    pub(super) fn take(&mut self, consumed: u64, anchor: u64) -> Option<Instant> {
        // A producer racing a reset can still finish a write on the old
        // grid. Ignore its off-grid ends even if a partial read lands on
        // one, but preserve aligned writes ahead of the discarded tail.
        while let Ok(&(end, _)) = self.0.peek() {
            if end > anchor && (end - anchor).is_multiple_of(FRAME_SAMPLES as u64) {
                if end > consumed {
                    return None;
                }
                if end == consumed {
                    return self.0.pop().ok().map(|(_, at)| at);
                }
            }
            self.0.pop().ok()?;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{PushError, capture_ring, capture_ring_with_frames};

    #[tokio::test]
    async fn only_the_completing_write_dates_frames_even_after_the_producer_closes() {
        let (mut tx, mut rx) = capture_ring_with_frames(3);
        let mut out = [0.; FRAME_SAMPLES];
        assert_eq!(tx.try_push(&[]), Ok(()));
        assert_eq!(tx.try_push(&[0.125; FRAME_SAMPLES - 7]), Ok(()));
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES - 7);
        assert_eq!(rx.take_arrival(), None);
        let lower = Instant::now();
        assert_eq!(tx.push(&[0.25; 2 * FRAME_SAMPLES + 7]).await, Ok(()));
        let upper = Instant::now();
        drop(tx);
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        assert_eq!(rx.read(&mut out[FRAME_SAMPLES - 7..]).await, 7);
        let first = rx.take_arrival();
        assert!(first.is_some_and(|at| (lower..=upper).contains(&at)));
        assert_eq!(rx.take_arrival(), None);
        for same in [false, true] {
            assert_eq!(
                rx.read_comparing(&mut out, true).await,
                (FRAME_SAMPLES, same)
            );
            assert_eq!(out, [0.25; FRAME_SAMPLES]);
            assert_eq!(rx.take_arrival(), first);
        }
        assert_eq!(rx.read(&mut out).await, 0);
        assert_eq!(rx.take_arrival(), None);
    }

    #[test]
    fn full_closed_and_refill_before_taking_the_stamp_do_not_shift_ends() {
        let (mut tx, mut rx) = capture_ring_with_frames(2);
        let mut out = [0.; FRAME_SAMPLES];
        assert_eq!(tx.try_push(&[0.125; 2 * FRAME_SAMPLES]), Ok(()));
        let first_end = Instant::now();
        assert_eq!(tx.try_push(&[1.]), Err(PushError::Full));
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
        let refill = Instant::now();
        assert_eq!(tx.try_push(&[0.25; FRAME_SAMPLES]), Ok(()));
        // Two frames queued plus the one just removed from the mono ring.
        let first = rx.take_arrival();
        assert!(first.is_some_and(|at| at <= first_end));
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
        assert_eq!(rx.take_arrival(), first);
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
        assert_eq!(out, [0.25; FRAME_SAMPLES]);
        assert!(rx.take_arrival().is_some_and(|at| at >= refill));
        drop(rx);
        assert_eq!(tx.try_push(&out), Err(PushError::Closed));
        assert_eq!(tx.arrival.sent, 3 * FRAME_SAMPLES as u64);
    }

    #[test]
    fn comparison_changes_retire_only_the_optional_channel_measurement() {
        let (mut tx, mut rx) = capture_ring_with_frames(2);
        let mono = [0.125; FRAME_SAMPLES];
        let raw = [4096, -1].repeat(FRAME_SAMPLES);
        let mut out = [0.; FRAME_SAMPLES];
        rx.compare_during(Some(1));
        assert_eq!(tx.try_push_stereo(&mono, &raw, 0, Some(1)), Ok(()));
        rx.compare_during(Some(2));
        assert_eq!(tx.try_push_stereo(&mono, &raw, 0, Some(2)), Ok(()));
        assert_eq!(
            tx.try_push_stereo(&mono, &raw, 0, Some(2)),
            Err(PushError::Full)
        );
        for measured in [false, true] {
            assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
            assert_eq!(out, mono);
            assert_eq!(rx.take_channels(Some(2)).is_some(), measured);
            assert!(rx.take_arrival().is_some());
        }
        rx.compare_during(None);
        assert_eq!(tx.try_push_stereo(&mono, &raw, 0, None), Ok(()));
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
        assert!(rx.take_arrival().is_some());
        assert!(rx.take_channels(None).is_none());
    }

    #[test]
    fn partial_gaps_retire_only_the_discarded_ends_and_recover_at_full_capacity() {
        let (mut tx, mut rx) = capture_ring_with_frames(2);
        let mut out = [0.; FRAME_SAMPLES];
        for n in [
            37,
            FRAME_SAMPLES + 77,
            2 * FRAME_SAMPLES,
            FRAME_SAMPLES + 23,
        ] {
            assert_eq!(tx.try_push(&vec![0.125; n]), Ok(()));
            assert_eq!(rx.try_read(&mut out[..37]), 37);
            tx.mark_discontinuity();
            assert_eq!(rx.discard_if_discontinuous(), Ok(Some(n - 37)));
            assert_eq!(rx.discard_if_discontinuous(), Ok(None));
            // The runtime never calls take_arrival for a discarded frame.
            assert_eq!(rx.arrival.0.slots(), 0);
        }
        for n in [319, 320, 641, FRAME_SAMPLES] {
            assert_eq!(tx.try_push(&vec![0.25; n]), Ok(()));
        }
        for _ in 0..2 {
            assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
            assert_eq!(out, [0.25; FRAME_SAMPLES]);
            assert!(rx.take_arrival().is_some());
        }
    }

    #[test]
    fn writes_straddling_a_reset_cannot_attach_an_old_grid_to_a_partial_read() {
        // The producer may see the old anchor and publish its stamp either
        // side of the reset. The mono snapshot ends 37 samples into a frame.
        let block = FRAME_SAMPLES as u64;
        for reset_first in [true, false] {
            let (mut tx, mut rx) = queue(1);
            tx.record(37, 0);
            if reset_first {
                rx.realign(37);
            }
            tx.record(FRAME_SAMPLES - 37, 0);
            if !reset_first {
                rx.realign(37);
            }
            assert_eq!(rx.take(block, 37), None);
            tx.record(37, 37);
            assert!(rx.take(block + 37, 37).is_some());
        }
        // If a concurrent write is aligned and beyond the snapshot, keep it.
        let (mut tx, mut rx) = queue(1);
        tx.record(FRAME_SAMPLES, 0);
        tx.record(FRAME_SAMPLES, 0);
        rx.realign(block);
        assert!(rx.take(2 * block, block).is_some());
    }

    #[test]
    fn reads_skipping_an_end_never_take_a_nearby_stamp() {
        let (mut tx, mut rx) = capture_ring_with_frames(3);
        assert_eq!(tx.try_push(&[0.25; 3 * FRAME_SAMPLES]), Ok(()));
        let mut out = [0.; 2 * FRAME_SAMPLES + 1];
        assert_eq!(rx.try_read(&mut out), out.len());
        assert_eq!(rx.take_arrival(), None);
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES - 1);
        assert!(rx.take_arrival().is_some());
        assert_eq!(rx.take_arrival(), None);
    }

    #[test]
    fn a_whole_write_using_the_old_anchor_has_no_evidence_on_the_new_grid() {
        let (mut tx, mut rx) = queue(1);
        tx.record(37, 0);
        rx.realign(37);
        tx.record(FRAME_SAMPLES, 0);
        assert_eq!(rx.take(37 + FRAME_SAMPLES as u64, 37), None);
        tx.record(FRAME_SAMPLES, 37);
        assert!(rx.take(37 + 2 * FRAME_SAMPLES as u64, 37).is_some());
    }

    #[test]
    fn saturated_side_queue_loses_only_the_stamp_and_recovers_on_the_next_frame() {
        let (mut tx, mut rx) = capture_ring();
        let mut out = [0.; FRAME_SAMPLES];
        for level in [0.125, 0.25, 0.5, 0.75] {
            let mono = [level; FRAME_SAMPLES];
            assert_eq!(tx.try_push(&mono), Ok(()));
            assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
            assert_eq!(out, mono);
            // Skip two takes to fill the side queue deliberately.
            if level == 0.5 {
                assert_eq!(rx.take_arrival(), None);
            } else if level == 0.75 {
                assert!(rx.take_arrival().is_some());
            }
        }
    }
}
