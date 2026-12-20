//! Bounded SPSC capture queue with a nonblocking producer and a sleeping consumer.

use std::future::poll_fn;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use std::task::Poll;

use futures_util::task::AtomicWaker;
use rtrb::{Consumer, Producer, RingBuffer};
use thiserror::Error;

use crate::channel_comparison;
use crate::dsp::FRAME_SAMPLES;

mod arrival;

#[derive(Debug, Default)]
struct Signal {
    readable: AtomicWaker,
    writable: AtomicWaker,
    consumer_closed: AtomicBool,
    producer_closed: AtomicBool,
    discontinuity: AtomicBool,
    source_bound_ms: AtomicU64,
    comparison_generation: AtomicU64,
    frame_anchor: AtomicU64,
    other: OnceLock<channel_comparison::OtherRing>,
}

impl Signal {
    fn invalidate_peer(&self) {
        if let Some(other) = self.other.get() {
            other.invalidate();
        }
    }
}

pub(crate) struct StereoSnapshot {
    generation: Option<u64>,
    ticket: Option<channel_comparison::Ticket>,
}

#[derive(Debug)]
pub struct CaptureProducer {
    ring: Producer<f32>,
    arrival: arrival::Writer,
    channels: channel_comparison::Writer,
    capacity: usize,
    signal: Arc<Signal>,
}

#[derive(Debug)]
pub struct CaptureConsumer {
    ring: Consumer<f32>,
    arrival: arrival::Reader,
    channels: channel_comparison::Reader,
    signal: Arc<Signal>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PushError {
    #[error("capture ring is full")]
    Full,
    #[error("capture consumer disconnected")]
    Closed,
}

/// Allocate the shared 80 ms queue once. Transfers use caller-owned slices.
#[must_use]
pub fn capture_ring() -> (CaptureProducer, CaptureConsumer) {
    capture_ring_with_frames(1)
}

/// Allocate a shared capture ring sized for `frames` whole 80 ms capture frames.
#[must_use]
pub fn capture_ring_with_frames(frames: usize) -> (CaptureProducer, CaptureConsumer) {
    assert!(frames >= 1, "capture ring requires at least 1 frame");
    let capacity = FRAME_SAMPLES * frames;
    let (producer, consumer) = RingBuffer::new(capacity);
    let (measure, measurements) = channel_comparison::queue(frames);
    let (arrival_tx, arrival_rx) = arrival::queue(frames);
    let signal = Arc::new(Signal {
        // No upstream buffering for synthetic sources. Hardware publishes
        // its own bound before starting capture and before each read.
        source_bound_ms: AtomicU64::new(u64::MAX),
        ..Default::default()
    });
    (
        CaptureProducer {
            ring: producer,
            arrival: arrival_tx,
            channels: measure,
            capacity,
            signal: Arc::clone(&signal),
        },
        CaptureConsumer {
            ring: consumer,
            arrival: arrival_rx,
            channels: measurements,
            signal,
        },
    )
}

impl CaptureProducer {
    /// Install once, before handing the producer to the capture thread.
    pub(crate) fn set_other(&mut self, ring: channel_comparison::OtherRing) {
        if self.signal.other.get().is_none() && ring.attach() {
            let _ = self.signal.other.set(ring);
        }
    }

    /// Earliest possible sample still upstream, even if this thread stalls
    /// between the read and the push. Zero means unknown.
    #[cfg(any(feature = "hardware", test))]
    pub(crate) fn set_source_bound(&self, unix_ms: u64) {
        self.signal
            .source_bound_ms
            .store(unix_ms, Ordering::Release);
    }

    /// The source lost samples. A full queue alone is not a loss if the write is retried.
    pub fn mark_discontinuity(&self) {
        self.signal.discontinuity.store(true, Ordering::Release);
        self.signal.invalidate_peer();
    }

    /// Total ring capacity in samples.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Wait for room for the complete slice. Dropping the wait leaves the ring intact.
    pub async fn push(&mut self, samples: &[f32]) -> Result<(), PushError> {
        if samples.len() > self.capacity {
            return Err(PushError::Full);
        }
        poll_fn(|cx| {
            self.signal.writable.register(cx.waker());
            let closed = self.signal.consumer_closed.load(Ordering::Acquire);
            let result = if closed {
                Err(PushError::Closed)
            } else {
                self.try_push(samples)
            };
            if result == Err(PushError::Full) {
                Poll::Pending
            } else {
                self.signal.writable.take();
                Poll::Ready(result)
            }
        })
        .await
    }

    /// Enqueue the entire block, or return immediately without writing if it does not fit.
    pub fn try_push(&mut self, samples: &[f32]) -> Result<(), PushError> {
        self.try_push_block(samples, None, None)
    }

    /// Snapshot before the device read. This is demand, never authorization
    /// to retain or act on anything. Zero deliberately means no comparison.
    pub fn comparison_generation(&self) -> Option<u64> {
        let generation = self.signal.comparison_generation.load(Ordering::Acquire);
        (generation != 0).then_some(generation)
    }

    /// Enqueue exactly the live mono PCM. Sum the original borrowed stereo
    /// pairs only when the same ambient demand spans the read.
    pub fn try_push_stereo(
        &mut self,
        mono: &[f32],
        stereo: &[i16],
        active: usize,
        before: Option<u64>,
    ) -> Result<(), PushError> {
        self.try_push_compared(
            mono,
            stereo,
            active,
            StereoSnapshot {
                generation: before,
                ticket: None,
            },
        )
    }

    #[cfg(any(test, all(target_os = "linux", feature = "hardware")))]
    pub(crate) fn stereo_snapshot(&self, margin_ms: Option<u64>) -> StereoSnapshot {
        let generation = self.comparison_generation();
        let ticket = generation.and_then(|_| {
            if self.signal.discontinuity.load(Ordering::Acquire) {
                return None;
            }
            self.signal.other.get()?.snapshot(margin_ms?)
        });
        StereoSnapshot { generation, ticket }
    }

    pub(crate) fn try_push_compared(
        &mut self,
        mono: &[f32],
        stereo: &[i16],
        active: usize,
        before: StereoSnapshot,
    ) -> Result<(), PushError> {
        let side = before
            .generation
            .filter(|_| before.generation == self.comparison_generation())
            .map(|generation| (stereo, active, generation));
        self.try_push_block(mono, side, before.ticket)
    }

    fn try_push_block(
        &mut self,
        samples: &[f32],
        side: Option<(&[i16], usize, u64)>,
        ticket: Option<channel_comparison::Ticket>,
    ) -> Result<(), PushError> {
        if self.ring.is_abandoned() || self.signal.consumer_closed.load(Ordering::Acquire) {
            return Err(PushError::Closed);
        }
        // A single writer owns this space until the mono commit. Neither
        // side queue may advance on a failed or retried write.
        if self.ring.slots() < samples.len() {
            return Err(PushError::Full);
        }
        let anchor = self.signal.frame_anchor.load(Ordering::Acquire);
        self.arrival.record(samples.len(), anchor);
        if let Some((stereo, active, generation)) = side {
            self.channels.record(
                samples,
                stereo,
                active,
                generation,
                anchor,
                self.signal.other.get().zip(ticket),
            );
        }
        self.ring
            .push_entire_slice(samples)
            .map_err(|_| PushError::Full)?;
        if side.is_none() {
            self.channels.skip(samples.len());
        }
        if !samples.is_empty() {
            self.signal.readable.wake();
        }
        Ok(())
    }
}

impl Drop for CaptureProducer {
    fn drop(&mut self) {
        self.signal.invalidate_peer();
        self.signal.producer_closed.store(true, Ordering::Release);
        self.signal.readable.wake();
    }
}

impl CaptureConsumer {
    pub(crate) fn compare_during(&mut self, generation: Option<u64>) {
        self.signal
            .comparison_generation
            .store(0, Ordering::Release);
        self.signal.invalidate_peer();
        self.channels.discard_queued();
        if let Some(next) = generation {
            self.signal
                .comparison_generation
                .store(next, Ordering::Release);
        }
    }

    /// Producer time of the write completing this exact mono frame, before
    /// any consumer backlog or inference. Not a device or wall-clock timestamp.
    pub(crate) fn take_arrival(&mut self) -> Option<std::time::Instant> {
        let anchor = self.signal.frame_anchor.load(Ordering::Acquire);
        self.arrival.take(self.channels.consumed, anchor)
    }

    pub(crate) fn take_channels(
        &mut self,
        generation: Option<u64>,
    ) -> Option<channel_comparison::Frame> {
        self.channels.take(generation)
    }

    pub(crate) fn source_bound(&self) -> u64 {
        self.signal.source_bound_ms.load(Ordering::Acquire)
    }

    pub(crate) fn pending_samples(&self) -> usize {
        self.ring.slots()
    }

    /// A GPIO result must not outrun a newer sample, capture gap or EOF.
    /// Do not take the discontinuity flag away from the regular read loop.
    pub(crate) fn between_live_frames(&self) -> bool {
        self.live_at(0)
    }

    /// The only consumer holds the read cursor still during a recovery
    /// decision. Without a read, any new write increases this count.
    pub(crate) fn live_at(&self, pending: usize) -> bool {
        self.pending_samples() == pending
            && !self.signal.producer_closed.load(Ordering::Acquire)
            && !self.signal.discontinuity.load(Ordering::Acquire)
    }

    /// Inspect a fixed snapshot without consuming a sample, timestamp,
    /// stereo measurement or wakeup. A partial period never proves a freeze.
    pub(crate) fn repeats_through_tail(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        pending: usize,
    ) -> bool {
        pending.is_multiple_of(FRAME_SAMPLES) && self.matches_periodic_prefix(frame, pending)
    }

    /// Compare all queued samples, including an incomplete last period.
    /// A matching prefix alone is never evidence of a complete repetition.
    pub(crate) fn matches_periodic_prefix(
        &mut self,
        frame: &[f32; FRAME_SAMPLES],
        pending: usize,
    ) -> bool {
        if !self.live_at(pending) {
            return false;
        }
        if pending == 0 {
            return true;
        }
        let Ok(chunk) = self.ring.read_chunk(pending) else {
            return false;
        };
        let (head, tail) = chunk.as_slices();
        head.iter()
            .chain(tail)
            .zip(frame.iter().cycle())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// A reported XRUN or dropped write can lie anywhere in the backlog.
    /// Retire exactly the observed queue, never chase the live producer.
    /// The caller also discards its partially assembled frame.
    pub(crate) fn discard_if_discontinuous(
        &mut self,
    ) -> Result<Option<usize>, rtrb::chunks::ChunkError> {
        if !self.signal.discontinuity.load(Ordering::Acquire)
            || !self.signal.discontinuity.swap(false, Ordering::AcqRel)
        {
            return Ok(None);
        }
        let pending = self.pending_samples();
        // Retire old stamps before freeing mono slots. The producer can be
        // preparing a later write already, so never flush the entire side queue.
        self.arrival
            .realign(self.channels.consumed + pending as u64);
        if pending != 0 {
            self.ring.read_chunk(pending)?.commit_all();
            self.channels.consumed += pending as u64;
            self.signal.writable.wake();
        }
        self.channels.take(None);
        self.signal
            .frame_anchor
            .store(self.channels.consumed, Ordering::Release);
        self.signal.invalidate_peer();
        Ok(Some(pending))
    }

    /// Drain whatever is immediately available into the supplied buffer.
    pub fn try_read(&mut self, samples: &mut [f32]) -> usize {
        let count = self.ring.pop_partial_slice(samples).0.len();
        if count != 0 {
            self.channels.consumed += count as u64;
            self.signal.writable.wake();
        }
        count
    }

    /// Wait for data, returning zero on a drained, disconnected queue or an empty output slice.
    /// The receive can be cancelled while waiting without consuming samples.
    pub async fn read(&mut self, samples: &mut [f32]) -> usize {
        self.read_comparing(samples, false).await.0
    }

    /// Compare with the unwritten tail of the last raw frame before copying.
    /// The caller passes the match flag on to the next partial read.
    pub(crate) async fn read_comparing(
        &mut self,
        samples: &mut [f32],
        compare: bool,
    ) -> (usize, bool) {
        if samples.is_empty() {
            return (0, false);
        }
        poll_fn(|cx| {
            self.signal.readable.register(cx.waker());
            // Read closure before data so the last producer write is visible at EOF.
            let closed = self.signal.producer_closed.load(Ordering::Acquire);
            let (read, same) = if compare {
                self.try_read_comparing(samples)
            } else {
                (self.try_read(samples), false)
            };
            if read != 0 || closed {
                self.signal.readable.take();
                Poll::Ready((read, same))
            } else {
                Poll::Pending
            }
        })
        .await
    }

    fn try_read_comparing(&mut self, samples: &mut [f32]) -> (usize, bool) {
        let count = self.pending_samples().min(samples.len());
        if count == 0 {
            return (0, false);
        }
        // Only this consumer can remove samples. If the snapshot somehow
        // becomes unavailable, keep reading but invalidate the comparison.
        let Ok(chunk) = self.ring.read_chunk(count) else {
            return (self.try_read(samples), false);
        };
        let (head, tail) = chunk.as_slices();
        let (first, last) = samples[..count].split_at_mut(head.len());
        let same = first
            .iter()
            .zip(head)
            .chain(last.iter().zip(tail))
            .all(|(old, new)| old.to_bits() == new.to_bits());
        first.copy_from_slice(head);
        last.copy_from_slice(tail);
        chunk.commit_all();
        self.channels.consumed += count as u64;
        self.signal.writable.wake();
        (count, same)
    }
}

impl Drop for CaptureConsumer {
    fn drop(&mut self) {
        self.compare_during(None);
        self.signal.consumer_closed.store(true, Ordering::Release);
        self.signal.writable.wake();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn partial_differences_survive_wraparound_and_a_matching_tail() {
        let (mut tx, mut rx) = capture_ring();
        // Put the read index near the end so the first piece wraps.
        let mut frame = [0.; FRAME_SAMPLES];
        assert!(tx.try_push(&frame[7..]).is_ok());
        assert_eq!(rx.try_read(&mut frame), FRAME_SAMPLES - 7);
        for changed in [None, Some(0), Some(7), Some(FRAME_SAMPLES - 1)] {
            let mut input = frame;
            if let Some(index) = changed {
                input[index] = -input[index]; // +0 and -0 have different bits.
            }
            let mut compare = true;
            let mut filled = 0;
            for piece in input.chunks(317) {
                assert!(tx.try_push(piece).is_ok());
                let (n, same) = rx.read_comparing(&mut frame[filled..], compare).await;
                assert_eq!(n, piece.len());
                filled += n;
                compare = same;
                assert_eq!(compare, changed.is_none_or(|pos| pos >= filled));
            }
            assert_eq!(frame.map(f32::to_bits), input.map(f32::to_bits));
        }
        drop(tx);
        assert_eq!(rx.read_comparing(&mut frame, true).await, (0, false));
    }
}
