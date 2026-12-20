use super::worker::Condition;
use super::*;
use std::cell::Cell;

#[path = "hf123.rs"]
mod hf123;

// Scoring starts on frame sixteen, with prefix-dependent state beyond it.
// This exercises the observer, never stands in for the measured Linux run.
#[derive(Default)]
struct FakeWake {
    frames: usize,
    fail_at: Option<usize>,
}

impl WakeEngine for FakeWake {
    fn reset(&mut self) {
        self.frames = 0;
    }
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.frames += 1;
        if self.fail_at == Some(self.frames) {
            return Err(AudioError::Unavailable);
        }
        Ok(if self.frames < 16 {
            0.
        } else if self.frames > FRAMES {
            0.8
        } else if samples[0] < 0. {
            0.4
        } else {
            0.39
        })
    }
}

fn engines() -> Vec<Wake> {
    (0..4)
        .map(|_| {
            let reader: Box<dyn WakeEngine> = Box::<FakeWake>::default();
            Arc::new(Mutex::new(reader))
        })
        .collect()
}

fn data(n: usize) -> Study {
    let mut pcm = Zeroizing::new(Vec::new());
    let mut peaks = Vec::new();
    for i in 0..n {
        let negative = i % 2 == 0;
        let level = (i as i16 + 2) * if negative { -1 } else { 1 };
        pcm.extend(level.to_le_bytes().repeat(BYTES / 2));
        peaks.push([if negative { 0.5 } else { 0.49 }; FRAMES]);
    }
    let mut study = Study {
        pcm,
        peaks,
        reference: Vec::new(),
        vad: Arc::new(|p, valid| {
            valid().then_some(i16::from_le_bytes(*p.first_chunk().unwrap()) < 0)
        }),
    };
    let result = study.references(&mut FakeWake::default());
    assert_eq!(result["prefix_changed_16_25"], n);
    assert_eq!(result["prefix_changed_crossing"], n / 2);
    if n == 6 {
        for field in ["vad_low_peak_lt_eq_gt_high", "wake_low_peak_lt_eq_gt_high"] {
            assert_eq!(result[field], serde_json::json!([1, 0, 2]));
        }
    }
    study
}

#[test]
fn every_level_pair_is_inverted_and_preserves_the_source_and_crop() {
    assert_eq!(WINDOWS, 184);
    for i in 0..180 {
        let j = opposite(i);
        assert_ne!(j, i);
        assert_eq!(opposite(j), i);
        if i < 144 {
            assert_eq!((i / 6, i % 3), (j / 6, j % 3));
        } else {
            assert_eq!(i / 2, j / 2);
        }
    }
}

#[test]
fn incomplete_and_interrupted_passes_cannot_keep_an_early_hit() {
    let study = data(2);
    let pcm = study.raw(0);
    let mut engine = FakeWake::default();
    assert!(cold(&mut engine, &pcm[..BYTES - 1], &|| true).is_none());
    for checks in [0, 1, 34, 50, 51] {
        let counter = Cell::new(0);
        assert!(
            cold(&mut engine, pcm, &|| {
                let n = counter.get();
                counter.set(n + 1);
                n < checks
            })
            .is_none()
        );
        assert_eq!(engine.frames, 0);
    }
    engine.fail_at = Some(FRAMES);
    assert!(cold(&mut engine, pcm, &|| true).is_none());
    assert_eq!(engine.frames, 0);
    engine.fail_at = None;
    assert!(crossed(&cold(&mut engine, pcm, &|| true).unwrap()));
    assert!(!crossed(
        &cold(&mut engine, study.raw(1), &|| true).unwrap()
    ));
}

#[tokio::test]
async fn a_missing_side_or_expired_source_never_becomes_a_negative_pair() {
    let report = worker::controls(&Arc::new(data(4)), &engines()).await;
    assert_eq!(report.as_object().unwrap().len(), 4);
    assert_eq!(report["closed_during_wake"]["observed"], false);
    assert!(report["closed_during_wake"]["peer_assessed"].is_null());
    assert_eq!(report["closed_during_wake"]["stopped_in_callback"], true);
    assert_eq!(report["expired_at_entry"]["elapsed_ge_500ms"], true);
    assert_eq!(report["no_peer"]["observed"], true);
    assert_eq!(report["short"]["peer_assessed"], true);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn actual_sealed_window_preserves_both_directions_and_the_two_clocks() {
    let study = Arc::new(data(4));
    let readers = engines();
    let report = stats::compare::<4>(&study, &readers, Condition::Identity, 4).await;
    for name in ["baseline", "with_wake"] {
        let r = &report[name];
        assert_eq!(r["complete"], 16, "{r}");
        assert_eq!(r["rounds"], 4);
        assert_eq!(r["vad_calls"], 32);
        assert_eq!(r["stopped_in_callback"], 0);
        assert_eq!(r["mismatches"], 0);
        assert_eq!(r["unobserved_blocks"], 0);
        assert!(r["lower_live_voice_neither_peer_live_both"].is_null());
        assert_eq!(
            r["voice_neither_peer_live_both"],
            serde_json::json!([8, 0, 0, 8])
        );
        assert_eq!(r["wake_calls"], if name == "baseline" { 0 } else { 32 });
    }
    assert_eq!(
        report["with_wake"]["wake_neither_peer_live_both"],
        serde_json::json!([8, 0, 0, 8])
    );
    assert!(report["baseline"]["wake_us"].is_null());
    let study = Arc::new(data(6));
    let report = stats::compare::<1>(&study, &readers, Condition::Levels, 6).await;
    for detector in [
        "voice_neither_peer_live_both",
        "wake_neither_peer_live_both",
    ] {
        assert_eq!(
            report["with_wake"][detector],
            serde_json::json!([0, 3, 3, 0])
        );
        assert_eq!(
            report["with_wake"][format!("lower_live_{detector}")],
            serde_json::json!([0, 1, 2, 0])
        );
    }
}

#[tokio::test]
async fn failed_wake_does_not_consume_the_silero_result_or_get_credit() {
    let readers: Vec<Wake> = vec![Arc::new(Mutex::new(Box::new(FakeWake {
        frames: 0,
        fail_at: Some(24),
    })))];
    let row = stats::compare::<1>(&Arc::new(data(2)), &readers, Condition::Identity, 2).await;
    assert_eq!(row["with_wake"]["complete"], 0);
    assert_eq!(row["with_wake"]["reset_pairs"], 2);
    assert_eq!(row["with_wake"]["missing_lt_500ms"], 2);
    assert_eq!(row["lost_peer"], 0);
    assert_eq!(row["pass"], false);
}

#[test]
fn nearest_rank_includes_all_attempts_and_rounds_up_to_microseconds() {
    assert_eq!(stats::percentiles(&mut []), None);
    let mut values: Vec<_> = (1..=100)
        .rev()
        .map(|v| Duration::from_nanos(v * 1000 + 1))
        .collect();
    assert_eq!(stats::percentiles(&mut values), Some([51, 96, 100, 101]));
}

#[tokio::test]
async fn same_crossing_does_not_hide_a_single_wrong_score() {
    let mut study = data(2);
    // Frame 25 of the last crop remains below the crossing threshold.
    study.reference[1][FRAMES - 1] ^= 1;
    assert!(!crossed(&study.reference[1]));
    let report = stats::compare::<1>(&Arc::new(study), &engines(), Condition::Identity, 2).await;
    assert_eq!(report["baseline"]["complete"], 2);
    assert_eq!(report["with_wake"]["reset_pairs"], 2);
    assert_eq!(report["with_wake"]["complete"], 1);
    assert_eq!(report["with_wake"]["mismatches"], 1);
    assert_eq!(report["pass"], false);
}

#[test]
#[should_panic(expected = "invalid grid index")]
fn oversized_index_is_rejected_before_offset_arithmetic() {
    data(2).raw(usize::MAX);
}

#[test]
#[should_panic(expected = "missing twin")]
fn an_incomplete_asymmetric_grid_cannot_wrap_to_the_first_crop() {
    data(5).span(true);
}

#[tokio::test]
#[should_panic(expected = "invalid batch extent")]
async fn fewer_crops_than_rooms_cannot_silently_repeat_a_source() {
    worker::batch::<4>(
        &Arc::new(data(2)),
        None,
        0,
        Condition::Identity,
        &Arc::default(),
    )
    .await;
}

#[tokio::test]
#[should_panic(expected = "incomplete sweep")]
async fn a_partial_sweep_never_claims_coverage() {
    stats::compare::<1>(&Arc::new(data(4)), &engines(), Condition::Identity, 3).await;
}
