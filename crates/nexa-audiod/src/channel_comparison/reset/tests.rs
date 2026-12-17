//! Synthetic stereo through the actual capture queue and peer sealer.
use super::{FRAME_SAMPLES as N, Frame, Totals};
use crate::channel_comparison::{OtherRing, SealedLive};
use crate::ring::{CaptureConsumer, CaptureProducer, capture_ring};
use zeroize::Zeroizing;

const DEMAND: Option<u64> = Some(5);
const LEASE: u64 = 19;
const BYTES: usize = 2 * N;

#[track_caller]
fn present<T>(value: Option<T>) -> T {
    let Some(value) = value else {
        panic!("missing synthetic comparison")
    };
    value
}

struct Source {
    ring: OtherRing,
    tx: CaptureProducer,
    rx: CaptureConsumer,
}

impl Source {
    fn new() -> Self {
        let (mut tx, mut rx) = capture_ring();
        let ring = OtherRing::default();
        tx.set_other(ring.clone());
        rx.compare_during(DEMAND);
        assert!(ring.grant(LEASE));
        Self { ring, tx, rx }
    }

    fn frame(&mut self, side: usize, active: [i16; N]) -> (Frame, [f32; N]) {
        let mono = active.map(|x| f32::from(x) / 32768.);
        let stereo = active.map(|x| {
            let mut pair = [-123; 2];
            pair[side] = x;
            pair
        });
        // Cross each 320-sample boundary and finish with a short fragment.
        for (chunk, pairs) in mono.chunks(319).zip(stereo.chunks(319)) {
            let before = self.tx.stereo_snapshot(Some(0));
            assert!(
                self.tx
                    .try_push_compared(chunk, pairs.as_flattened(), side, before)
                    .is_ok()
            );
        }
        let mut received = [0.; N];
        assert_eq!(self.rx.try_read(&mut received), N);
        (present(self.rx.take_channels(DEMAND)), received)
    }
}

fn totals(frames: &[Frame]) -> Totals {
    present(
        frames
            .iter()
            .try_fold(Totals::default(), |sum, &f| sum.append(f, N)),
    )
}

#[test]
fn every_s16_code_on_either_side_survives_fragmentation_and_little_endian_copy() {
    let mut source = Source::new();
    for side in 0..2 {
        for first in (0..=usize::from(u16::MAX)).step_by(N) {
            let raw = std::array::from_fn(|i| (first + i) as i16);
            let (frame, pcm) = source.frame(side, raw);
            let mut out = [0; BYTES];
            present(frame.copy_active(&pcm, &mut out));
            assert!(
                out.as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(i16::from_le_bytes)
                    .eq(raw)
            );
        }
    }
}

#[test]
fn inexact_samples_fail_even_when_the_saturating_cast_matches_the_original() {
    let mut source = Source::new();
    for (raw, bad) in [
        (0, -0.0),
        (0, f32::NAN),
        (0, f32::from_bits(1)),
        (0, 0.5 / 32768.),
        (1, (1_f32 / 32768.).next_up()),
        (i16::MAX, 1.0),
        (i16::MAX, f32::INFINITY),
        (i16::MIN, (-1_f32).next_down()),
        (i16::MIN, f32::NEG_INFINITY),
    ] {
        assert_eq!((bad * 32768.) as i16, raw);
        let (frame, mut pcm) = source.frame(1, [raw; N]);
        let mut out = [0; BYTES];
        present(frame.copy_active(&pcm, &mut out));
        pcm[N - 1] = bad;
        assert!(frame.copy_active(&pcm, &mut out).is_none());
    }
}

#[test]
fn exact_extent_and_active_energy_and_clipping_are_required() {
    let mut source = Source::new();
    let mut raw = [0; N];
    raw[..6].copy_from_slice(&[32_440, -32_440, 32_441, -32_441, i16::MIN, i16::MAX]);
    for side in 0..2 {
        let (f, mut pcm) = source.frame(side, raw);
        assert_eq!(f.clipped[side], 4);
        let mut dest = [0; BYTES + 1];
        assert!(f.copy_active(&pcm, &mut dest).is_none());
        assert!(f.copy_active(&pcm, &mut dest[..BYTES - 1]).is_none());
        let out = &mut dest[..BYTES];
        present(f.copy_active(&pcm, out));
        let mut clipped = f;
        clipped.clipped[side] -= 1;
        for invalid in [
            clipped,
            Frame { other: None, ..f },
            Frame { live: 2, ..f },
            Frame { generation: 0, ..f },
            Frame {
                live: 1 - f.live,
                ..f
            },
        ] {
            assert!(invalid.copy_active(&pcm, out).is_none());
        }
        // A one-sample shift at the left edge changes energy, not clipping.
        pcm.copy_within(1.., 0);
        assert!(f.copy_active(&pcm, out).is_none());
    }
}

#[test]
fn equal_power_wrong_polarity_is_rejected_at_stereo_ingress() {
    let mut source = Source::new();
    let before = source.tx.stereo_snapshot(Some(0));
    assert!(
        source
            .tx
            .try_push_compared(&[-42. / 32768.; N], &[42, -123].repeat(N), 0, before)
            .is_ok()
    );
    assert_eq!(source.rx.try_read(&mut [0.; N]), N);
    assert!(source.rx.take_channels(DEMAND).is_none());
}

#[test]
fn constant_frames_still_need_the_same_25_ordered_coordinates_and_incarnation() {
    let mut source = Source::new();
    let frames: [_; 26] = std::array::from_fn(|_| source.frame(0, [42; N]).0);
    let t = totals(&frames[..25]);
    assert!(t.same_reset_span(t));
    // Identical aggregates, different end. A second source also starts at
    // sample zero under the same numeric lease and comparison generation.
    assert!(!t.same_reset_span(totals(&frames[1..])));
    let mut other = Source::new();
    let foreign: [_; 25] = std::array::from_fn(|_| other.frame(0, [42; N]).0);
    assert!(!t.same_reset_span(totals(&foreign)));
    let mut swapped = frames;
    swapped.swap(11, 12);
    let mut missing = frames;
    missing[0].other = None;
    let mut duplicate = frames;
    duplicate[23] = duplicate[22];
    for bad in [
        totals(&frames[..24]),
        totals(&frames),
        totals(&swapped[..25]),
        totals(&missing[..25]),
        totals(&duplicate[..25]),
        Totals { generation: 0, ..t },
        Totals { live: 2, ..t },
    ] {
        assert!(!t.same_reset_span(bad));
        assert!(!bad.same_reset_span(t));
        assert!(!bad.same_reset_span(bad));
    }
}

#[test]
fn actual_seal_accepts_reclassified_history_but_both_channel_totals_must_agree() {
    let mut source = Source::new();
    let mut history = Totals::default();
    let mut meter = Totals::default();
    let mut bytes = Zeroizing::new(vec![0; 25 * BYTES]);
    for (i, out) in bytes.as_chunks_mut::<BYTES>().0.iter_mut().enumerate() {
        let (frame, pcm) = source.frame(1, [i as i16; N]);
        let activity = if i % 2 == 0 { 0.8 } else { 0.1 };
        let stamp = present(frame.classify(activity, false));
        present(stamp.copy_active(&pcm, out));
        history = present(history.append(stamp, N));
        meter = present(meter.append(frame.with_private_activity(activity, false), N));
    }
    assert_ne!(history.voice_energy, meter.voice_energy);
    assert_ne!(history.background_energy, meter.background_energy);
    assert!(history.same_reset_span(meter) && meter.same_reset_span(history));
    let sealed: SealedLive = present(source.ring.seal_live(history, LEASE, bytes));
    let decoded = present(source.ring.open_live(meter, LEASE, sealed));
    for (i, chunk) in decoded.as_chunks::<BYTES>().0.iter().enumerate() {
        assert!(
            chunk
                .as_chunks::<2>()
                .0
                .iter()
                .all(|x| *x == (i as i16).to_le_bytes())
        );
    }
    for bad in [
        Totals { live: 0, ..history },
        Totals {
            generation: 6,
            ..history
        },
    ] {
        assert!(!bad.same_reset_span(meter));
    }
    for i in 0..2 {
        let mut bad = history;
        bad.energy[i] += 1;
        assert!(!bad.same_reset_span(meter));
        bad = history;
        bad.zero_frames[i] += 1;
        assert!(!bad.same_reset_span(meter));
        bad = history;
        bad.clipped_samples[i] += 1;
        assert!(!bad.same_reset_span(meter));
    }
}
