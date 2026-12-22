//! HF281. Characterize the passive diagnostic, including its blind spots.
//! The synthetic source has no USB owner. Only the selected S16 lane goes
//! to the watchdog, even when both channels are present for comparison.
use super::*;

const PERIOD: usize = 320; // One possible 20 ms ALSA read at 16 kHz.
const FRAMES: usize = 3 * RUN_FRAMES;
const _: () = assert!(FRAME_SAMPLES == 4 * PERIOD);

#[derive(Clone, Copy)]
enum Evidence {
    Neither,
    Passive(usize),
    Frozen(FrozenSignal),
}

#[derive(Default)]
struct Muted(AtomicUsize);

#[tonic::async_trait]
impl DspProbe for Muted {
    async fn read_azimuth(&self) -> Option<f32> {
        unreachable!()
    }

    async fn unmuted_for_recovery(&self) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        false
    }
}

fn s16(frames: usize) -> Vec<i16> {
    microphone(frames)
        .as_flattened()
        .iter()
        .map(|x| (x * 32_768.) as i16)
        .collect()
}

async fn replay(pcm: &[i16], offset: usize, active: usize, expect: Evidence) {
    let reports = Reports::default();
    let _listener = reports.listen();
    let (mut tx, mut rx) = capture_ring_with_frames(2);
    rx.compare_during(Some(1));
    let mut frame = [0.; FRAME_SAMPLES];
    let mut watch = SignalWatchdog::default();
    let mut totals = SignalFaultFrames::default();
    let muted = Arc::new(Muted::default());
    let mut check = FreezeCheck::new(Some(muted.clone()));
    let mut sample = offset;
    for n in 1..=FRAMES {
        let mut same = n > 1;
        for part in frame.as_chunks_mut::<PERIOD>().0 {
            let before = tx.stereo_snapshot(None);
            // The other lane changes on every frame, including during mute.
            let mut raw = [[500 + n as i16; 2]; PERIOD];
            for pair in &mut raw {
                pair[active] = pcm[sample % pcm.len()];
                sample += 1;
            }
            let mono = raw.map(|pair| f32::from(pair[active]) / 32_768.);
            tx.try_push_compared(&mono, raw.as_flattened(), active, before)
                .unwrap();
            let (size, matched) = rx.read_comparing(part, same).await;
            assert_eq!(size, PERIOD);
            same = matched;
            assert_eq!(rx.discard_if_discontinuous().unwrap(), None);
        }
        assert!(rx.take_arrival().is_some());
        assert!(rx.take_channels(Some(1)).is_some());
        assert!(rx.between_live_frames());
        let signal = watch.capture(&frame, same, &mut totals, true);
        let expected = match expect {
            Evidence::Frozen(kind) if n >= RUN_FRAMES => Some(kind),
            _ => None,
        };
        assert_eq!(
            signal, expected,
            "frame {n}, offset {offset}, lane {active}"
        );
        assert_eq!(
            watch.freeze_started(),
            expected.is_some() && n == RUN_FRAMES
        );
        if let Some(kind) = signal {
            assert_eq!(check.on_capture(kind, true, &mut rx, &frame), None);
        } else {
            check.clear();
        }
        let sum = match expect {
            Evidence::Passive(lag) if n >= lag + RUN_FRAMES => lag,
            _ => 0,
        };
        assert_eq!(
            reports.sum(),
            sum,
            "frame {n}, offset {offset}, lane {active}"
        );
        tokio::time::advance(Duration::from_millis(80)).await;
    }
    let frozen = matches!(expect, Evidence::Frozen(_));
    let counted = (FRAMES - RUN_FRAMES + 1) as u64;
    assert_eq!(totals.frozen, if frozen { counted } else { 0 });
    assert_eq!(totals.clipping, 0);
    assert_eq!(totals.near_zero, if pcm == [0] { counted } else { 0 });
    assert_eq!(muted.0.load(Ordering::Relaxed) > 0, frozen);
}

#[tokio::test(start_paused = true)]
async fn the_same_four_frame_cycle_is_visible_even_with_an_aligned_reused_block() {
    let mut cycle = s16(4);
    cycle.copy_within(..FRAME_SAMPLES, 2 * FRAME_SAMPLES);
    // A B A C has a fundamental period of four, but the nearest match for
    // each A is two frames away. B and C differ at their first sample.
    assert_ne!(cycle[FRAME_SAMPLES], cycle[3 * FRAME_SAMPLES]);
    for lane in [0, 1] {
        // HF281-A missed only the aligned case by taking the nearest match.
        for shift in [0, 1, PERIOD] {
            replay(&cycle, shift, lane, Evidence::Passive(4)).await;
        }
    }
    // A recurring one-LSB notch makes the second A unique. Unlike a
    // transient glitch, it preserves the exact four-frame repeat.
    cycle[3 * FRAME_SAMPLES - 1] += 1;
    replay(&cycle, 0, 0, Evidence::Passive(4)).await;
}

#[tokio::test(start_paused = true)]
async fn time_to_the_next_matching_frame_depends_on_sample_alignment() {
    let cycle = s16(4);
    // For a cycle of p reads, whole frames match every p/gcd(p,4)
    // frames. The shorter 300 ms loop exceeds the eight-tag horizon.
    for (periods, expect) in [
        (14, Evidence::Passive(7)),
        (15, Evidence::Neither),
        (16, Evidence::Passive(4)),
    ] {
        replay(&cycle[..periods * PERIOD], 0, 1, expect).await;
    }
}

#[tokio::test(start_paused = true)]
async fn tone_veto_is_passive_only_and_muted_checks_cannot_grant_recovery() {
    // A single cycle of a synthetic digital tone. 96 samples yields three
    // distinct frames; 80 divides the frame exactly and exercises Repeated.
    for (samples, expect) in [
        (96, Evidence::Neither),
        (80, Evidence::Frozen(FrozenSignal::Repeated)),
    ] {
        let tone: Vec<_> = (0..samples)
            .map(|i| {
                (3000. * (std::f64::consts::TAU * i as f64 / samples as f64).sin()).round() as i16
            })
            .collect();
        replay(&tone, 0, 1, expect).await;
    }
    replay(&[0], 0, 0, Evidence::Frozen(FrozenSignal::Zeros)).await;
    let mut quiet = s16(FRAMES);
    for sample in &mut quiet {
        *sample /= 128;
    }
    assert!(quiet.iter().all(|x| x.unsigned_abs() < 128));
    replay(&quiet, 0, 0, Evidence::Neither).await;
}

#[test]
fn a_nearer_match_does_not_erase_another_lag_or_report_its_harmonic() {
    for lag in 4..=8 {
        let reports = Reports::default();
        let _listener = reports.listen();
        let mut input = microphone(lag);
        input[2] = input[0];
        let mut watch = SignalWatchdog::default();
        for (i, block) in input.iter().cycle().take(FRAMES).enumerate() {
            assert_eq!(watch.observe(block, false), None);
            let expected = if i + 1 >= lag + RUN_FRAMES { lag } else { 0 };
            assert_eq!(reports.sum(), expected, "lag {lag}, frame {}", i + 1);
        }
    }
}

#[test]
fn changing_the_period_preserves_only_the_shared_suffix() {
    let reports = Reports::default();
    let _listener = reports.listen();
    let [a, b, c, d]: [Block; 4] = microphone(4).try_into().unwrap();
    let mut watch = SignalWatchdog::default();
    feed(&mut watch, &[a, b, a, c], 84);
    assert_eq!(reports.sum(), 4); // No second event at lag eight.
    // The preceding A B A C is also the start of A B A C A D. D
    // mismatches the old cycle, then 75 consecutive lag-six matches follow.
    for (i, block) in [a, d, a, b, a, c].iter().cycle().take(FRAMES).enumerate() {
        assert_eq!(watch.observe(block, false), None);
        assert_eq!(reports.sum(), if i < 1 + RUN_FRAMES { 4 } else { 4 + 6 });
    }
}

#[test]
fn one_tonal_block_vetoes_the_whole_cycle_and_its_harmonic_until_it_changes() {
    let [a, b, c]: [Block; 3] = microphone(3).try_into().unwrap();
    let tone = blocks(1, |i| 0.1 * (std::f32::consts::TAU * i as f32 / 80.).sin())[0];
    for phase in 0..4 {
        let reports = Reports::default();
        let _listener = reports.listen();
        let mut watch = SignalWatchdog::default();
        let mut looped = [a, b, a, tone];
        looped.rotate_left(phase);
        feed(&mut watch, &looped, 160);
        assert_eq!(reports.sum(), 0);
        let mut clean = [a, b, a, c];
        clean.rotate_left(phase);
        feed(&mut watch, &clean, RUN_FRAMES + 8);
        assert_eq!(reports.sum(), 4);
    }
}

#[test]
fn one_exclusion_clears_every_partial_period() {
    let [a, b, c]: [Block; 3] = microphone(3).try_into().unwrap();
    let input = [a, b, a, c];
    let mut rail = a;
    rail[FRAME_SAMPLES - 1] = -1.;
    for (excluded, same) in [
        (rail, false),
        ([1. / 1024.; FRAME_SAMPLES], false),
        (b, true),
    ] {
        let reports = Reports::default();
        let _listener = reports.listen();
        // A single excluded block in every cycle also has to veto the
        // diagnostic: treating it as an ordinary mismatch would report four.
        let mut periodic = SignalWatchdog::default();
        for _ in 0..40 {
            feed(&mut periodic, &[a, b], 2);
            assert_eq!(periodic.observe(&excluded, same), None);
            assert_eq!(periodic.observe(&c, false), None);
        }
        assert_eq!(reports.sum(), 0);
        let mut watch = SignalWatchdog::default();
        feed(&mut watch, &input, 4 + RUN_FRAMES - 1); // Ends in B.
        assert_eq!(watch.observe(&excluded, same), None);
        feed(&mut watch, &input, 4 + RUN_FRAMES - 1);
        assert_eq!(reports.sum(), 0);
        assert_eq!(watch.observe(&a, false), None);
        assert_eq!(reports.sum(), 4);
    }
}

#[test]
fn one_block_cannot_impersonate_period_two_without_the_comparison_hint() {
    let reports = Reports::default();
    let _listener = reports.listen();
    let mut watch = SignalWatchdog::default();
    let input = microphone(1);
    for n in 1..=FRAMES {
        // feed deliberately omits the previous-frame comparison. Even then,
        // a single nonconstant block cannot establish a multi-block cycle.
        feed(&mut watch, &input, 1);
        assert_eq!(reports.sum(), 0, "frame {n}");
    }
}

#[tokio::test(start_paused = true)]
async fn one_block_on_the_stereo_ring_remains_an_active_freeze_only() {
    let pcm = s16(1);
    for lane in [0, 1] {
        replay(&pcm, 0, lane, Evidence::Frozen(FrozenSignal::Repeated)).await;
    }
}

#[test]
fn one_block_run_cannot_seed_a_later_two_block_cycle() {
    let input = microphone(2);
    for length in [2, 3, RUN_FRAMES - 1, RUN_FRAMES, RUN_FRAMES + 1] {
        for hint in [true, false] {
            let reports = Reports::default();
            let _listener = reports.listen();
            let mut watch = SignalWatchdog::default();
            for n in 1..=length {
                let signal = watch.observe(&input[0], hint && n > 1);
                assert_eq!(
                    signal,
                    (hint && n >= RUN_FRAMES).then_some(FrozenSignal::Repeated)
                );
            }
            // Start B A B A after the excluded A run. The final A of that
            // run cannot supply a match for the second block of this cycle.
            for n in 1..=RUN_FRAMES + 8 {
                assert_eq!(watch.observe(&input[n % 2], false), None);
                let expected = if n < RUN_FRAMES + 2 { 0 } else { 2 };
                assert_eq!(
                    reports.sum(),
                    expected,
                    "length {length}, hint {hint}, frame {n}"
                );
            }
        }
    }
}
