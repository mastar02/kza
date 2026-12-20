//! Transient totals from the same interleaved read as the live mono PCM.
//! The separately authorized peer is sealed at source. Missing evidence
//! invalidates only diagnostics, never the live mono path.

mod other;
mod reset;
pub(crate) mod s16;
use other::Span;
pub(crate) use other::{OtherRing, RingMark, SealedLive, Ticket};

use nexa_proto::v1::ChannelComparison;
use rtrb::{Consumer, Producer, RingBuffer};

use crate::dsp::FRAME_SAMPLES;

#[derive(Clone, Copy)]
struct HalfEnergy([u64; 2]);

impl std::fmt::Debug for HalfEnergy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HalfEnergy")
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Frame {
    generation: u64,
    live: u8,
    energy: [u64; 2],
    clipped: [u16; 2],
    voice: bool,
    background: bool,
    // Set on the private meter's copy only. No mark means unknown.
    pub(crate) private_activity: Option<bool>,
    other: Option<Span>,
    raw: Option<s16::Reading>,
    // Only published for a completed, sealed stereo frame. Zero is evidence.
    half: Option<HalfEnergy>,
}

/// A single coarsened comparison, never a level or a retained PCM buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Floor {
    Above,
    QuietPeer,
    IntermediatePeer,
    RaisedPeer,
    StrongPeer,
}

impl Frame {
    const FULL: u64 = FRAME_SAMPLES as u64 * 32_768 * 32_768;

    /// The writer has verified each S16 sample against the active input.
    pub(crate) fn floor(self, active_low: bool) -> Floor {
        let level = if active_low {
            self.peer_floor()
        } else {
            Floor::Above
        };
        // S16 zero must agree with the original sums. A disagreement
        // with the independent watchdog bit remains a measurable outcome.
        debug_assert!(self.s16(level).is_none_or(|reading| {
            let live = usize::from(self.live);
            (reading.live.floor == s16::S16Floor::Zero) == (self.energy[live] == 0)
                && (reading.peer.floor == s16::S16Floor::Zero) == (self.energy[1 - live] == 0)
        }));
        level
    }

    /// HF9 is restricted to frames outside the instantaneous digital floor.
    /// A sparse outlier can exceed one LSB even when the frame RMS does not.
    pub(crate) fn soft_peer(self, level: Floor) -> Option<Floor> {
        (level == Floor::Above && self.energy[usize::from(self.live)] * 250 * 250 <= Self::FULL)
            .then(|| self.peer_floor())
    }

    // Compare energy directly: 0.004 = 1/250 and 0.012 = 3/250.
    fn peer_floor(self) -> Floor {
        const _: () = assert!(Frame::FULL <= u64::MAX / (250 * 250));
        let energy = self.energy[1 - usize::from(self.live)];
        if energy <= FRAME_SAMPLES as u64 {
            Floor::QuietPeer
        } else if energy * 250 * 250 >= 9 * Self::FULL {
            Floor::StrongPeer
        } else if energy * 250 * 250 >= Self::FULL {
            Floor::RaisedPeer
        } else {
            Floor::IntermediatePeer
        }
    }

    fn add(
        &mut self,
        mono: &[f32],
        stereo: &[[i16; 2]],
        generation: u64,
        live: usize,
        meter: &mut s16::Meter,
    ) -> bool {
        if self.generation != generation || usize::from(self.live) != live {
            return false;
        }
        // A read may end inside a 320-sample block, or cross several.
        let mut start = 0;
        while start < mono.len() {
            let end = (start + meter.remaining()).min(mono.len());
            for (transmitted, pair) in mono[start..end].iter().zip(&stereo[start..end]) {
                // A delayed or misaligned channel must not describe the live clip.
                if transmitted.to_bits() != (f32::from(pair[live]) / 32768.).to_bits() {
                    return false;
                }
                for (i, &sample) in pair.iter().enumerate() {
                    let magnitude = sample.unsigned_abs();
                    let value = u64::from(magnitude);
                    self.energy[i] += value * value;
                    self.clipped[i] += u16::from(value >= 32_441);
                    meter.sample(i, sample, magnitude);
                }
            }
            meter.advance(end - start, self.energy);
            start = end;
        }
        true
    }

    pub(crate) fn with_private_activity(mut self, peak: f32, echo: bool) -> Self {
        self.private_activity = (!echo && (0.0..=1.0).contains(&peak)).then_some(peak >= 0.5);
        self
    }

    pub(crate) fn classify(mut self, vad: f32, echo: bool) -> Option<Self> {
        if echo || !(0.0..=1.0).contains(&vad) {
            return None;
        }
        // HF12 belongs only to the current private coverage observation.
        // No per-frame summary follows the stamp into pre-roll or recordings.
        self.raw = None;
        self.private_activity = None;
        self.voice = vad >= 0.5;
        self.background = vad < 0.2;
        Some(self)
    }
}

#[derive(Debug)]
struct Completed {
    end: u64,
    frame: Frame,
}

#[derive(Debug)]
pub(crate) struct Writer {
    ready: Producer<Completed>,
    next: u64,
    anchor: u64,
    partial: Option<(Frame, s16::Meter)>,
}

#[derive(Debug)]
pub(crate) struct Reader {
    ready: Consumer<Completed>,
    pub(crate) consumed: u64,
}

pub(crate) fn queue(capacity: usize) -> (Writer, Reader) {
    // Include the frame the consumer has just removed for inference.
    let (tx, rx) = RingBuffer::new(capacity + 1);
    (
        Writer {
            ready: tx,
            next: 0,
            anchor: 0,
            partial: None,
        },
        Reader {
            ready: rx,
            consumed: 0,
        },
    )
}

impl Writer {
    pub(crate) fn skip(&mut self, samples: usize) {
        if samples != 0 {
            self.next += samples as u64;
            self.partial = None;
        }
    }

    /// Only called after reserving space for the mono samples. Publish
    /// complete totals before the corresponding mono write becomes visible.
    pub(crate) fn record(
        &mut self,
        mono: &[f32],
        raw: &[i16],
        live: usize,
        generation: u64,
        anchor: u64,
        other: Option<(&OtherRing, Ticket)>,
    ) {
        let (pairs, tail) = raw.as_chunks::<2>();
        if live > 1
            || !tail.is_empty()
            || pairs.len() != mono.len()
            || anchor > self.next
            || self.ready.is_full()
        {
            self.skip(mono.len());
            return;
        }
        // After a confirmed sample gap the consumer may resume on a different
        // boundary. Never complete a frame with pre-gap samples.
        if self.anchor != anchor {
            self.anchor = anchor;
            self.partial = None;
        }
        let mut begin = 0;
        while begin < mono.len() {
            let offset = ((self.next - anchor) % FRAME_SAMPLES as u64) as usize;
            if offset == 0 {
                self.partial = Some((
                    Frame {
                        generation,
                        live: live as u8,
                        ..Frame::default()
                    },
                    s16::Meter::default(),
                ));
            }
            let count = (FRAME_SAMPLES - offset).min(mono.len() - begin);
            let end = begin + count;
            if let Some((frame, meter)) = &mut self.partial {
                let chunk = &pairs[begin..end];
                if frame.add(&mono[begin..end], chunk, generation, live, meter) {
                    frame.other = other.and_then(|(ring, ticket)| {
                        ring.save(ticket, frame, self.next, offset, chunk)
                    });
                } else {
                    self.partial = None;
                }
            }
            self.next += count as u64;
            if offset + count == FRAME_SAMPLES
                && let Some((mut frame, meter)) = self.partial.take()
            {
                if let Some((reading, half)) = meter.finish() {
                    frame.raw = Some(reading);
                    frame.half = frame.other.map(|_| half);
                }
                // Full queue: drop just this measurement. Its missing end index
                // cannot shift the next measurement onto the wrong frame.
                let _ = self.ready.push(Completed {
                    end: self.next,
                    frame,
                });
            }
            begin = end;
        }
    }
}

impl Reader {
    pub(crate) fn discard_queued(&mut self) {
        let count = self.ready.slots();
        if count != 0
            && let Ok(chunk) = self.ready.read_chunk(count)
        {
            chunk.commit_all();
        }
    }

    pub(crate) fn take(&mut self, generation: Option<u64>) -> Option<Frame> {
        while self
            .ready
            .peek()
            .is_ok_and(|item| item.end <= self.consumed)
        {
            let item = self.ready.pop().ok()?;
            if item.end == self.consumed && Some(item.frame.generation) == generation {
                return Some(item.frame);
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Totals {
    pub(crate) generation: u64,
    live: u8,
    frames: u32,
    voice_frames: u32,
    background_frames: u32,
    energy: [u64; 2],
    voice_energy: [u64; 2],
    background_energy: [u64; 2],
    clipped_samples: [u32; 2],
    zero_frames: [u32; 2],
    other: Option<Span>,
}

impl Totals {
    /// The frame witnessing a transition must follow this exact span.
    /// Do not add it to the read or its levels. An unsealed boundary still
    /// costs an opportunity, but cannot authorize even a partial read.
    pub(crate) fn witnessed_by(mut self, witness: Frame) -> Option<Self> {
        if self.append(witness, FRAME_SAMPLES)?.other.is_none() {
            self.other = None;
        }
        Some(self)
    }

    pub(crate) fn append(mut self, frame: Frame, samples: usize) -> Option<Self> {
        if self.frames == 0 {
            self.generation = frame.generation;
            self.live = frame.live;
        }
        if samples != FRAME_SAMPLES
            || frame.live != self.live
            || frame.generation != self.generation
        {
            return None;
        }
        self.other = if self.frames == 0 {
            frame.other
        } else {
            self.other.and_then(|prev| prev.then(frame.other?))
        };
        self.frames += 1;
        self.voice_frames += u32::from(frame.voice);
        self.background_frames += u32::from(frame.background);
        for i in 0..2 {
            self.energy[i] += frame.energy[i];
            self.clipped_samples[i] += u32::from(frame.clipped[i]);
            self.zero_frames[i] += u32::from(frame.energy[i] == 0);
            if frame.voice {
                self.voice_energy[i] += frame.energy[i];
            } else if frame.background {
                self.background_energy[i] += frame.energy[i];
            }
        }
        Some(self)
    }

    /// HF25. Compute energy for the exact rejected interval without making
    /// a partial frame a regular comparison or opening any peer samples.
    /// The opaque marks prove continuity at capture, not a current permit.
    /// The caller must recheck source, grant, endpoint and generation.
    pub(crate) fn capped_energy(
        self,
        tail: Frame,
        previous_samples: usize,
        length: usize,
    ) -> Option<(u64, u8, [u64; 2])> {
        // Five seconds after wake = 62 full blocks and one half. Including
        // the 1..=25 initial blocks leaves exactly 63..=87 before the tail.
        if !(63..=87).contains(&self.frames)
            || previous_samples != self.frames as usize * FRAME_SAMPLES
            || length != FRAME_SAMPLES / 2
            || self.generation == 0
            || self.generation != tail.generation
            || self.live > 1
            || self.live != tail.live
        {
            return None;
        }
        self.other?.then(tail.other?)?;
        let mut sums = self.energy;
        for (total, half) in sums.iter_mut().zip(tail.half?.0) {
            if *total > u64::from(self.frames) * Frame::FULL || half > Frame::FULL / 2 {
                return None;
            }
            // Up to 112000 signed S16 squares, including i16::MIN.
            *total += half;
        }
        Some((self.generation, self.live, sums))
    }

    pub(crate) fn report(self, samples: usize) -> Option<ChannelComparison> {
        if self.frames == 0 || samples != self.frames as usize * FRAME_SAMPLES {
            return None;
        }
        Some(ChannelComparison {
            live_channel: Some(u32::from(self.live)),
            voice_frames: self.voice_frames,
            background_frames: self.background_frames,
            energy: self.energy.to_vec(),
            voice_energy: self.voice_energy.to_vec(),
            background_energy: self.background_energy.to_vec(),
            clipped_samples: self.clipped_samples.to_vec(),
            zero_frames: self.zero_frames.to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{PushError, capture_ring, capture_ring_with_frames};
    use std::time::Instant;

    #[test]
    fn peer_floor_uses_the_opposite_verified_s16_energy_and_exact_limits() {
        use Floor::{Above, IntermediatePeer, QuietPeer, RaisedPeer, StrongPeer};
        for live in [0_u8, 1] {
            for (peer, expected) in [
                (0, QuietPeer),
                (1, QuietPeer),
                (-1, QuietPeer),
                (2, IntermediatePeer),
                (-131, IntermediatePeer),
                (132, RaisedPeer),
                (-393, RaisedPeer),
                (394, StrongPeer),
                (i16::MIN, StrongPeer),
                (i16::MAX, StrongPeer),
            ] {
                let mut frame = Frame {
                    live,
                    ..Default::default()
                };
                let mut pair = [1_i16; 2];
                pair[1 - usize::from(live)] = peer;
                assert!(frame.add(
                    &[1. / 32768.; FRAME_SAMPLES],
                    &[pair; FRAME_SAMPLES],
                    0,
                    usize::from(live),
                    &mut s16::Meter::default(),
                ));
                assert_eq!(frame.floor(true), expected);
                assert_eq!(frame.floor(false), Above);
            }
        }
    }

    #[test]
    fn stereo_demand_changes_misalignment_and_bad_vad_only_veto_the_totals() {
        let (mut tx, mut rx) = capture_ring();
        let mut out = [0.; FRAME_SAMPLES];
        let live = [32_440. / 32768.; FRAME_SAMPLES];
        let raw = [32_440, -32_441].repeat(FRAME_SAMPLES);
        let mut mismatched = raw.clone();
        mismatched[2 * FRAME_SAMPLES - 2] = 0;
        assert!(tx.comparison_generation().is_none());
        rx.compare_during(Some(5));
        for (before, pair, active) in [
            (None, raw.as_slice(), 0),
            (Some(4), &raw, 0),
            (Some(5), &mismatched, 0),
            (Some(5), &raw[1..], 0),
            (Some(5), &raw, 1),
            (Some(5), &raw, 2),
        ] {
            assert!(tx.try_push_stereo(&live, pair, active, before).is_ok());
            assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
            assert_eq!(out, live);
            assert!(rx.take_channels(Some(5)).is_none());
        }
        for (i, generation) in [5, 6].into_iter().enumerate() {
            rx.compare_during(Some(generation));
            let n = FRAME_SAMPLES / 2;
            assert!(
                tx.try_push_stereo(&live[..n], &raw[..n * 2], 0, Some(generation))
                    .is_ok()
            );
            assert_eq!(rx.try_read(&mut out[i * n..]), n);
        }
        assert!(rx.take_channels(Some(6)).is_none());
        assert!(tx.try_push_stereo(&live, &raw, 0, Some(6)).is_ok());
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
        let Some(frame) = rx.take_channels(Some(6)) else {
            panic!("lost fresh totals")
        };
        assert_eq!(frame.clipped, [0, FRAME_SAMPLES as u16]);
        assert!(frame.classify(0.7, true).is_none());
        assert!(frame.classify(f32::NAN, false).is_none());
        let Some(mid) = frame.classify(0.2, false) else {
            panic!("lost mid-VAD totals")
        };
        assert!(!mid.voice && !mid.background);
        assert!(Totals::default().append(mid, 640).is_none());
        let Some(total) = Totals::default().append(mid, FRAME_SAMPLES) else {
            panic!("lost complete frame")
        };
        assert!(total.report(640).is_none());
        assert!(
            total
                .append(Frame { live: 1, ..mid }, FRAME_SAMPLES)
                .is_none()
        );
        assert!(
            total
                .append(
                    Frame {
                        generation: 7,
                        ..mid
                    },
                    FRAME_SAMPLES
                )
                .is_none()
        );
        // Drop even completed measurements not yet matched to PCM.
        assert!(tx.try_push_stereo(&live, &raw, 0, Some(6)).is_ok());
        rx.compare_during(None);
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
        assert!(rx.take_channels(Some(6)).is_none());
        assert!(tx.comparison_generation().is_none());
        assert!(tx.try_push_stereo(&live, &raw, 0, Some(6)).is_ok());
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
        assert!(rx.take_channels(Some(6)).is_none());
    }

    #[test]
    fn concurrent_stereo_and_mono_stay_aligned_across_in_flight_demand_changes() {
        use std::{sync::mpsc, thread, time::Duration};

        let (mut tx, mut rx) = capture_ring_with_frames(2);
        let (sampled, boundary) = mpsc::channel();
        let (resume, changed) = mpsc::channel();
        let mut generation = Some(1);
        rx.compare_during(generation);
        let limit = Duration::from_secs(8);
        let deadline = Instant::now() + limit;
        let writer = thread::spawn(move || {
            for index in 1..=320_i16 {
                let mono = [f32::from(index) / 32768.; FRAME_SAMPLES];
                let pairs = [index, -3 * index].repeat(FRAME_SAMPLES);
                for range in [0..319, 319..FRAME_SAMPLES] {
                    let before = tx.comparison_generation();
                    if index % 8 == 0 && range.start == 319 {
                        assert!(sampled.send((index, before)).is_ok());
                        assert_eq!(changed.recv_timeout(limit), Ok(index));
                    }
                    let raw = &pairs[2 * range.start..2 * range.end];
                    loop {
                        match tx.try_push_stereo(&mono[range.clone()], raw, 0, before) {
                            Ok(()) => break,
                            Err(PushError::Closed) => return,
                            Err(PushError::Full) => {
                                assert!(Instant::now() < deadline);
                                thread::yield_now();
                            }
                        }
                    }
                }
            }
        });
        let mut pcm = [0.; FRAME_SAMPLES];
        for index in 1..=320_i16 {
            let crossed = index % 8 == 0;
            if crossed {
                assert_eq!(boundary.recv_timeout(limit), Ok((index, generation)));
                generation = (index % 24 != 0).then_some(index as u64);
                rx.compare_during(generation);
                assert!(resume.send(index).is_ok());
            }
            let mut n = 0;
            while n < FRAME_SAMPLES {
                let read = rx.try_read(&mut pcm[n..]);
                if read == 0 {
                    assert!(Instant::now() < deadline);
                    thread::yield_now();
                }
                n += read;
            }
            assert_eq!(pcm, [f32::from(index) / 32768.; FRAME_SAMPLES]);
            let got = rx.take_channels(generation);
            if crossed || generation.is_none() {
                assert!(got.is_none());
            } else {
                let Some(frame) = got else {
                    panic!("missing stable frame {index}")
                };
                let energy = (index as u64).pow(2) * FRAME_SAMPLES as u64;
                assert_eq!(Some(frame.generation), generation);
                assert_eq!(frame.energy, [energy, 9 * energy]);
            }
        }
        assert!(writer.join().is_ok());
    }

    #[test]
    fn stereo_xrun_with_partial_queue_reanchors_the_next_frame() {
        let (mut tx, mut rx) = capture_ring_with_frames(2);
        rx.compare_during(Some(1));
        let mono = [1. / 32768.; FRAME_SAMPLES];
        let mut out = [0.; FRAME_SAMPLES];
        let lost = [1, i16::MAX].repeat(FRAME_SAMPLES);
        assert!(tx.try_push_stereo(&mono, &lost, 0, Some(1)).is_ok());
        assert_eq!(rx.try_read(&mut out[..311]), 311);
        tx.mark_discontinuity();
        assert!(
            tx.try_push_stereo(&mono[..77], &lost[..154], 0, Some(1))
                .is_ok()
        );
        assert_eq!(
            rx.discard_if_discontinuous(),
            Ok(Some(FRAME_SAMPLES - 311 + 77))
        );
        assert!(rx.take_channels(Some(1)).is_none());
        let clean = [1, -3].repeat(FRAME_SAMPLES);
        for n in [319, 320, 641] {
            assert!(
                tx.try_push_stereo(&mono[..n], &clean[..n * 2], 0, Some(1))
                    .is_ok()
            );
        }
        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
        assert_eq!(out, mono);
        let Some(frame) = rx.take_channels(Some(1)) else {
            panic!("lost aligned frame")
        };
        assert_eq!(
            frame.energy,
            [FRAME_SAMPLES as u64, 9 * FRAME_SAMPLES as u64]
        );
        assert_eq!(frame.clipped, [0, 0]);
    }

    #[test]
    fn stereo_overflow_never_blocks_pcm_or_shifts_future_totals() {
        let (mut tx, mut rx) = capture_ring();
        rx.compare_during(Some(1));
        let mono = [1. / 32768.; FRAME_SAMPLES];
        let mut out = [0.; FRAME_SAMPLES];
        for i in 1..=4 {
            let raw = [1, i].repeat(FRAME_SAMPLES);
            assert!(tx.try_push_stereo(&mono, &raw, 0, Some(1)).is_ok());
            assert_eq!(
                tx.try_push_stereo(&mono, &raw, 0, Some(1)),
                Err(PushError::Full)
            );
            assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
            assert_eq!(out, mono);
            if i == 3 {
                assert!(rx.take_channels(Some(1)).is_none());
            }
        }
        let Some(frame) = rx.take_channels(Some(1)) else {
            panic!("lost recovery")
        };
        assert_eq!(frame.energy[1], 16 * FRAME_SAMPLES as u64);
    }

    #[test]
    fn stereo_full_queue_cost_and_exact_delivery() {
        const BURSTS: usize = 32;
        const CAPACITY: usize = 24;
        for size in [320, FRAME_SAMPLES] {
            let data = [1, -7].repeat(size);
            let mono = vec![1. / 32768.; size];
            let mut out = [0.; FRAME_SAMPLES];
            for demand in [None, Some(1)] {
                let (mut tx, mut rx) = capture_ring_with_frames(CAPACITY);
                rx.compare_during(demand);
                let mut compared = 0;
                let start = Instant::now();
                for _ in 0..BURSTS {
                    for _ in 0..CAPACITY * FRAME_SAMPLES / size {
                        let before = tx.comparison_generation();
                        assert!(tx.try_push_stereo(&mono, &data, 0, before).is_ok());
                    }
                    for _ in 0..CAPACITY {
                        assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
                        std::hint::black_box(&out);
                        if let Some(frame) = rx.take_channels(demand) {
                            assert_eq!(frame.energy[1], 49 * FRAME_SAMPLES as u64);
                            compared += 1;
                        }
                    }
                }
                let duration = start.elapsed();
                assert_eq!(compared, usize::from(demand.is_some()) * BURSTS * CAPACITY);
                eprintln!(
                    "synthetic block={size} enabled={} frames={} ns_per_frame={} queue_bytes={}",
                    demand.is_some(),
                    BURSTS * CAPACITY,
                    duration.as_nanos() / (BURSTS * CAPACITY) as u128,
                    std::mem::size_of::<Completed>() * (CAPACITY + 1)
                );
            }
        }
    }
}

#[cfg(test)]
mod capped_tests;
