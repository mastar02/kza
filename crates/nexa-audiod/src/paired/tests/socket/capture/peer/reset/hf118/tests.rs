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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_single_split_refresh_and_a_missing_frame_have_distinct_seal_histories() {
    use worker::Condition::{Backdate, Identity, NoPeer};

    let study = Arc::new(data(4));
    let readers = engines();
    // Only the first room of the first batch is challenged. The two signs
    // simulate disagreement between accepted clock pairs. Either can
    // retire the ring even after all 25 frames were attached. Delays
    // within one sample are exercised separately by the sampler tests.
    // A single missing ticket instead leaves the original mark current.
    let shift = |after, ms| Backdate { after, ms };
    for (condition, seals, complete) in [
        (shift(9, [8, 8]), (25, true), 16),
        (shift(9, [8, 0]), (9, false), 15),
        (shift(9, [0, 8]), (9, false), 15),
        (shift(25, [0, 8]), (25, false), 15),
        (NoPeer, (24, true), 15),
    ] {
        let mut counts = [0; 3];
        for offset in 0..4 {
            let mut cases = [Identity; 4];
            if offset == 0 {
                cases[0] = condition;
            }
            let trials = worker::batch_cases(
                &study,
                Some(worker::Readers::Serial(&readers)),
                offset,
                cases,
                &Arc::default(),
            )
            .await;
            for t in trials {
                assert!(t.observed && t.worker);
                assert!(!t.trace.stopped && !t.trace.mismatch);
                let challenged = offset == 0 && t.index == 0;
                if challenged {
                    assert_eq!(t.trace.seals, Some(seals));
                }
                if challenged && complete == 15 {
                    assert!(t.elapsed < LIMIT);
                    assert!(!t.peer && !t.pair && !t.complete(true));
                    assert!(t.trace.vad.is_empty() && t.trace.oww.is_empty());
                } else {
                    assert!(t.complete(true));
                }
                counts[0] += usize::from(t.complete(true));
                counts[1] += t.trace.vad.len();
                counts[2] += t.trace.oww.len();
            }
        }
        assert_eq!(counts, [complete, 2 * complete, 2 * complete]);
    }
}

#[test]
fn a_retired_room_blocks_the_next_shared_renewal_but_not_live_pcm() {
    fn attached(room: &mut InputFrames) -> bool {
        let (frame, pcm) = room.stereo_samples(-123);
        assert_eq!(pcm, [-123. / 32768.; N]);
        crate::channel_comparison::Totals::default()
            .append(frame, N)
            .unwrap()
            .ring_mark()
            .is_some()
    }

    for split in [false, true] {
        let [mut a, mut b] = InputFrames::install([(ROOMS[0], 1), (ROOMS[1], 2)]);
        let hub = &a.source.hub;
        let ring = hub.sources.lock().unwrap()[ROOMS[0]].ring.clone();
        let mut lane = Window::new(hub.clone(), 0);
        let mut permit = ReviewGrant {
            room_ids: vec![ROOMS[0].into(), ROOMS[1].into()],
            ..grant()
        };
        lane.refresh(permit.clone(), permit.issued_at_unix_ms)
            .unwrap();
        assert!(attached(&mut a) && attached(&mut b));
        let age = Duration::from_millis(8);
        ring.backdate_refresh_for_test(age, if split { Duration::ZERO } else { age });
        assert_eq!(attached(&mut a), !split);
        assert!(attached(&mut b));

        permit.issued_at_unix_ms += 1;
        let now = permit.issued_at_unix_ms;
        assert_eq!(lane.refresh(permit, now).is_some(), !split);
        // The transport propagates refresh failure with '?', dropping
        // the window for all sources of this lease, even healthy B.
        if split {
            drop(lane);
        }
        assert_eq!(attached(&mut a), !split);
        assert_eq!(attached(&mut b), !split);
    }
}
