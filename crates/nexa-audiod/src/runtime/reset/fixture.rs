//! Synthetic pre-roll for HF20 contract and timing tests only.
use super::*;
use crate::channel_comparison::Frame;

#[derive(Default)]
pub(crate) struct ResetFixture {
    history: VecDeque<PrerollFrame>,
    current: Option<PrerollFrame>,
}

impl ResetFixture {
    pub(crate) fn push<'a>(
        &'a mut self,
        position: Position,
        channels: Option<Frame>,
        samples: &[f32; FRAME_SAMPLES],
    ) -> Option<LiveWindow<'a>> {
        if let Some(frame) = self.current.take() {
            if self.history.len() == WAKE_LOOKBACK_FRAMES {
                self.history.pop_front();
            }
            self.history.push_back(frame);
        }
        let origin = FrameOrigin {
            index: position.number,
            bound: position.bound,
            channels,
        };
        let (frame, _, end) = self.current.insert((*samples, false, Some(origin)));
        LiveWindow::at(&self.history, frame, *end)
    }
}

use crate::channel_comparison::OtherRing;
use crate::ring::capture_ring;
use std::time::Duration;

const GEN: Option<u64> = Some(13);

struct Sequence {
    data: ResetFixture,
    opened: AmbientStamp,
    position: Position,
    totals: Totals,
    first: usize,
}

impl Sequence {
    fn new(count: usize) -> Self {
        let mut data = super::ResetFixture::default();
        let (mut tx, mut rx) = capture_ring();
        let ring = OtherRing::default();
        tx.set_other(ring.clone());
        rx.compare_during(GEN);
        assert!(ring.grant(9));
        let opened = AmbientStamp::now();
        let mut totals = Totals::default();
        let first = count + 1 - FRAMES;
        let mut position = Position {
            span: 3,
            number: 0,
            bound: opened,
        };
        for i in 1..=count {
            let raw = std::array::from_fn::<_, FRAME_SAMPLES, _>(|j| [Self::value(i, j), -318i16]);
            let mono = raw.map(|x| f32::from(x[0]) / 32768.);
            let token = tx.stereo_snapshot(Some(0));
            assert!(
                tx.try_push_compared(&mono, raw.as_flattened(), 0, token)
                    .is_ok()
            );
            let mut received = [0.; FRAME_SAMPLES];
            assert_eq!(rx.try_read(&mut received), FRAME_SAMPLES);
            let frame = rx.take_channels(GEN).unwrap();
            if i >= first {
                totals = totals.append(frame, FRAME_SAMPLES).unwrap();
            }
            position.number += 1;
            let stamp = &mut position.bound;
            stamp.at += Duration::from_millis(80);
            stamp.unix_ms += 80;
            stamp.source_bound_ms = stamp.unix_ms - 36;
            assert_eq!(
                data.push(position, frame.classify(0.75, false), &received)
                    .is_some(),
                i >= FRAMES
            );
        }
        Self {
            data,
            opened,
            position,
            totals,
            first,
        }
    }

    fn value(i: usize, j: usize) -> i16 {
        (i * FRAME_SAMPLES + j) as i16
    }

    fn encode(&self) -> Option<Zeroizing<Vec<u8>>> {
        let (pcm, _, last) = self.data.current.as_ref()?;
        LiveWindow::at(&self.data.history, pcm, *last)?.encode(
            self.totals,
            self.position,
            self.opened,
            self.opened.unix_ms,
        )
    }
}

#[test]
fn original_order_across_pre_roll_rotation_and_s16_sign_boundary() {
    for n in [25, 26, 52, 77] {
        let sample = Sequence::new(n);
        let bytes = sample.encode().unwrap();
        assert_eq!(bytes.len(), FRAMES * BYTES);
        for (i, block) in bytes.as_chunks::<BYTES>().0.iter().enumerate() {
            assert!(
                block
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(i16::from_le_bytes)
                    .eq((0..FRAME_SAMPLES).map(|j| Sequence::value(i + sample.first, j)))
            );
        }
    }
}

#[test]
fn end_must_be_the_exact_granted_observation() {
    let sample = Sequence::new(FRAMES);
    let (pcm, _, last) = sample.data.current.as_ref().unwrap();
    let window = LiveWindow::at(&sample.data.history, pcm, *last).unwrap();
    let encode = |p, since| window.encode(sample.totals, p, sample.opened, since);
    let first = sample.data.history.front().unwrap().2.unwrap().bound;
    let pos = sample.position;
    assert!(encode(pos, first.source_bound_ms - 1).is_some());
    assert!(encode(pos, first.source_bound_ms).is_none());
    for marker in 0..4 {
        let mut end = pos;
        match marker {
            0 => end.number += 1,
            1 => end.bound.at += Duration::from_nanos(1),
            2 => end.bound.unix_ms += 1,
            _ => end.bound.source_bound_ms -= 1,
        }
        assert!(encode(end, sample.opened.unix_ms).is_none());
    }
}

#[test]
fn invalid_prior_provenance_or_clock_closes_the_window() {
    let mut sample = Sequence::new(51);
    for slot in [0, 11, WAKE_LOOKBACK_FRAMES - 1] {
        let saved = sample.data.history[slot];
        for marker in 0..9 {
            let entry = &mut sample.data.history[slot];
            let prev = entry.2.as_mut().unwrap();
            match marker {
                0 => prev.index += 1,
                1 => prev.channels = None,
                2 => prev.bound.source_bound_ms = sample.opened.unix_ms,
                3 => prev.bound.source_bound_ms = prev.bound.unix_ms + 1,
                4 => prev.bound.at += Duration::from_millis(6),
                5 => prev.bound = sample.opened,
                6 => entry.2 = None,
                7 => entry.0[FRAME_SAMPLES - 1] = -0.,
                _ => {
                    prev.bound.at += Duration::from_millis(96);
                    prev.bound.unix_ms += 96;
                }
            }
            assert!(sample.encode().is_none(), "slot {slot}, mutation {marker}");
            sample.data.history[slot] = saved;
        }
    }
    assert!(sample.encode().is_some());
}
