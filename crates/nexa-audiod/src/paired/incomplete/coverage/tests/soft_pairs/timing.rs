//! HF16-B. Fixed input streams for the same selector timing on both revisions.
use super::{N, floor, sample};
use std::hint::black_box;
use std::time::Instant;

#[test]
#[ignore = "HF16-B: explicit synthetic selector timing, compare across revisions"]
fn hf16_synthetic_transition_cost() {
    const FRAMES: usize = 20_000;
    const WINDOWS: usize = FRAMES / 25;

    // Generate metadata once. No ring access, peer reader or model in the loop.
    let metadata = |peak| {
        let pair = sample(0, [peak; N], 394);
        Some((pair.level, Some(pair.frame)))
    };
    let low = metadata(1);
    let soft = metadata(64);
    let alternating = [low, soft];
    let mut broken = [low; 25];
    broken[24] = metadata(132);
    let meter_bytes = std::mem::size_of::<floor::Meter>();

    for (pattern, period) in [
        ("floor", std::slice::from_ref(&low)),
        ("soft", std::slice::from_ref(&soft)),
        ("alternate", alternating.as_slice()),
        ("break", broken.as_slice()),
    ] {
        let frames = period.repeat(FRAMES / period.len());
        assert_eq!(frames.len(), FRAMES);
        let mut meter = floor::Meter::default();
        let mut some = 0;
        let start = Instant::now();
        for &pair in &frames {
            let result = black_box(meter.interval(black_box(pair)));
            some += usize::from(result.is_some());
        }
        black_box(&meter);
        let total_ns = start.elapsed().as_nanos();

        assert_eq!(meter.totals.paired_frames, FRAMES as u64);
        match pattern {
            // HF16 closes the preceding window on the next band change. The
            // final 25 pairs have no successor. Baseline has no such windows.
            "alternate" => assert!(some == 0 || some == WINDOWS - 1),
            "break" => assert_eq!(some, 0),
            _ => assert_eq!(some, WINDOWS),
        }
        println!(
            "HF16_COST pattern={pattern} frames={FRAMES} some={some} total_ns={total_ns} meter_bytes={meter_bytes}"
        );
    }
}
