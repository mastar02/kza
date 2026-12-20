//! Inclusive wall times. The last clock includes scheduling, pin checks,
//! both reads, cleanup and joining. A slow join alone proves no lost credit.
use super::worker::{Condition, Load, Readers, Trial, batch};
use super::*;
use serde_json::{Value, json};

#[derive(Default)]
struct Stats {
    n: usize,
    unavailable: usize,
    peer: usize,
    pair: usize,
    complete: usize,
    mismatch: usize,
    stopped: usize,
    late: usize,
    missing_late: usize,
    prep: Vec<Duration>,
    elapsed: Vec<Duration>,
    vad: Vec<Duration>,
    oww: Vec<Duration>,
    voice: [usize; 4],
    wake: [usize; 4],
    low_voice: [usize; 4],
    low_wake: [usize; 4],
    load: Arc<Load>,
    rounds: usize,
    overlapping: usize,
    saturated: usize,
    peak: usize,
}

fn cell(bits: [Option<bool>; 2]) -> usize {
    let [peer, active] = bits.map(Option::unwrap);
    usize::from(peer) + 2 * usize::from(active)
}

impl Stats {
    fn add(&mut self, trial: &Trial, extra: bool, levels: bool) {
        self.n += 1;
        self.unavailable += usize::from(!trial.observed);
        self.peer += usize::from(trial.peer);
        self.pair += usize::from(trial.pair);
        self.stopped += usize::from(trial.trace.stopped);
        self.mismatch += usize::from(trial.trace.mismatch);
        self.prep.push(trial.prep);
        if trial.worker {
            self.elapsed.push(trial.elapsed);
        }
        self.vad.extend(&trial.trace.vad);
        self.oww.extend(&trial.trace.oww);
        let complete = trial.complete(extra);
        self.complete += usize::from(complete);
        self.late += usize::from(trial.elapsed >= LIMIT);
        self.missing_late += usize::from(!complete && trial.elapsed >= LIMIT);
        if complete {
            // Count the lower-level live side separately. The full sweep
            // also reverses every pair and would mask directional changes.
            let low = usize::from(levels && trial.index < opposite(trial.index));
            self.voice[cell(trial.trace.voice)] += 1;
            self.low_voice[cell(trial.trace.voice)] += low;
            if extra {
                self.wake[cell(trial.trace.wake)] += 1;
                self.low_wake[cell(trial.trace.wake)] += low;
            }
        }
    }

    // Take one maximum per joined batch. Overlap means at least two
    // callbacks in flight, not concurrent CPU execution throughout the batch.
    fn finish_round(&mut self, rooms: usize) {
        let peak = self.load.peak.swap(0, SeqCst);
        assert!(peak <= rooms);
        self.peak = self.peak.max(peak);
        self.rounds += 1;
        self.overlapping += usize::from(peak > 1);
        self.saturated += usize::from(peak == rooms);
    }

    fn report(&mut self, rooms: usize, extra: bool, levels: bool) -> Value {
        let init = percentiles(&mut self.prep);
        let worker = percentiles(&mut self.elapsed);
        let prep_ok = init.is_some_and(|p| p[2] <= 1_000);
        let worker_ok = worker.is_some_and(|p| p[2] <= 250_000);
        let pass = self.n > 0
            && self.complete == self.n
            && self.mismatch == 0
            && self.elapsed.len() == self.n
            && self.vad.len() == 2 * self.n
            && self.oww.len() == usize::from(extra) * 2 * self.n
            && self.rounds * rooms == self.n
            && self.peak == rooms
            && prep_ok
            && worker_ok
            && self.late == 0;
        json!({
            "opportunities":self.n, "no_job":self.n-self.elapsed.len(),
            "unobserved_blocks":self.unavailable,
            "peer_assessed":self.peer, "reset_pairs":self.pair,
            "complete":self.complete, "mismatches":self.mismatch,
            "stopped_in_callback":self.stopped, "elapsed_ge_500ms":self.late,
            "missing_ge_500ms":self.missing_late,
            "missing_lt_500ms":self.n-self.complete-self.missing_late,
            "rounds":self.rounds,"overlapping_rounds":self.overlapping,
            "full_concurrency_rounds":self.saturated,"peak_concurrency":self.peak,
            "vad_calls":self.vad.len(),"wake_calls":self.oww.len(),
            "prep_p99_le_1ms":prep_ok, "worker_p99_le_250ms":worker_ok,
            "voice_neither_peer_live_both":self.voice,
            "wake_neither_peer_live_both":extra.then_some(self.wake),
            "lower_live_voice_neither_peer_live_both":levels.then_some(self.low_voice),
            "lower_live_wake_neither_peer_live_both":(levels && extra).then_some(self.low_wake),
            "prep_us":init,"worker_us":worker,"vad_us":percentiles(&mut self.vad),
            "wake_us":percentiles(&mut self.oww), "pass":pass,
        })
    }
}

pub(super) fn percentiles(samples: &mut [Duration]) -> Option<[u128; 4]> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_unstable();
    Some([50, 95, 99, 100].map(|p| {
        samples[(samples.len() * p).div_ceil(100) - 1]
            .as_nanos()
            .div_ceil(1_000)
    }))
}

pub(super) async fn compare<const R: usize>(
    study: &Arc<Study>,
    engines: &[Wake],
    case: Condition,
    count: usize,
) -> Value {
    compare_with::<R>(study, Readers::Serial(engines), case, count).await
}

pub(super) async fn compare_with<const R: usize>(
    study: &Arc<Study>,
    engines: Readers<'_>,
    case: Condition,
    count: usize,
) -> Value {
    let scoped = matches!(engines, Readers::Scoped { .. });
    let mut calls = Vec::new();
    assert!(matches!(case, Condition::Identity | Condition::Levels));
    let levels = case == Condition::Levels;
    assert_eq!(count, study.span(levels), "incomplete sweep");
    let mut stats = [Stats::default(), Stats::default()];
    let (mut lost_peer, mut lost_reset, mut gained_reset) = (0, 0, 0);
    let mut exposures = vec![0usize; study.peaks.len()];
    for offset in 0..count {
        let mut arms = [Vec::new(), Vec::new()];
        for arm in [offset % 2, 1 - offset % 2] {
            let extra = arm == 1;
            let run = batch::<R>(
                study,
                extra.then_some(engines),
                offset,
                case,
                &stats[arm].load,
            );
            arms[arm] = timeout(Duration::from_secs(10), run).await.unwrap();
            stats[arm].finish_round(R);
            for trial in &arms[arm] {
                stats[arm].add(trial, extra, levels);
                if scoped && extra {
                    calls.extend_from_slice(&trial.trace.scoped);
                }
            }
        }
        for (a, b) in arms[0].iter().zip(&arms[1]) {
            assert_eq!(a.index, b.index);
            exposures[a.index] += 1;
            lost_peer += usize::from(a.peer && !b.peer);
            lost_reset += usize::from(a.pair && !b.pair);
            gained_reset += usize::from(!a.pair && b.pair);
        }
    }
    assert!(exposures[..count].iter().all(|&n| n == R));
    assert!(exposures[count..].iter().all(|&n| n == 0));
    let base = stats[0].report(R, false, levels);
    let mut extra = stats[1].report(R, true, levels);
    if let Readers::Scoped { vad_checks, .. } = engines {
        finish_scope(&mut extra, &calls, 2 * R * count, vad_checks);
    }
    json!({
        "rooms":R,"windows":count,"asymmetric":levels,
        "lost_peer":lost_peer, "lost_reset":lost_reset, "gained_reset":gained_reset,
        "pass":base["pass"]==true && extra["pass"]==true,
        "baseline":base, "with_wake":extra,
    })
}

// Two sides are scheduled per opportunity. One callback may be lost before
// its scope opens. Within a scope, count calls only after the reader passes
// its handoff check, and raw returns even when final validation vetoes them.
// Keep the timing budget on the joined worker, including both sides.
fn finish_scope(extra: &mut Value, calls: &[parallel::Timing], expected: usize, vad_checks: usize) {
    // Both handoffs plus the declared VAD contract and the cold OWW checks
    // before reset, around each frame and after the final reset.
    let by_reader = [1 + vad_checks, 1 + 2 + 2 * FRAMES];
    let mut wall: Vec<_> = calls.iter().map(|c| c.wall).collect();
    let mut overlap: Vec<_> = calls.iter().map(|c| c.overlap).collect();
    // Elapsed overlap includes checks and scheduler waits. It does not
    // prove simultaneous execution of model kernels on separate cores.
    let overlapping = overlap.iter().filter(|d| !d.is_zero()).count();
    let complete = calls.len() == expected
        && overlapping > 0
        && extra["vad_calls"] == expected
        && extra["wake_calls"] == expected
        && calls.iter().all(|c| {
            c.voice_returned
                && c.scores_returned
                && c.checks_by_reader == by_reader
                && c.checks == by_reader.iter().sum::<usize>()
                && c.vad
                    .zip(c.wake)
                    .is_some_and(|(v, w)| c.overlap <= v.min(w) && c.wall >= v.max(w))
        });
    extra["pass"] = json!(complete && extra["pass"] == true);
    extra["scoped"] = json!({
        "callbacks":calls.len(),
        "overlapping":overlapping,
        "vad_returned":calls.iter().filter(|c| c.voice_returned).count(),
        "wake_returned":calls.iter().filter(|c| c.scores_returned).count(),
        "both_returned":calls.iter().filter(|c| c.voice_returned && c.scores_returned).count(),
        "relayed_checks":calls.iter().map(|c| c.checks).sum::<usize>(),
        "vad_checks":calls.iter().map(|c| c.checks_by_reader[0]).sum::<usize>(),
        "wake_checks":calls.iter().map(|c| c.checks_by_reader[1]).sum::<usize>(),
        "wall_us":percentiles(&mut wall), "overlap_us":percentiles(&mut overlap),
    });
}

#[test]
fn hf123_requires_complete_calls_and_some_measured_overlap() {
    let t = Duration::from_micros(10);
    let good = parallel::Timing {
        vad: Some(t),
        wake: Some(t),
        wall: t,
        overlap: t,
        checks: 55,
        checks_by_reader: [2, 53],
        voice_returned: true,
        scores_returned: true,
    };
    let accepts = |calls: &[parallel::Timing], n: usize, before: bool| {
        let mut extra = json!({"pass":before,"vad_calls":n,"wake_calls":2});
        finish_scope(&mut extra, calls, 2, 1);
        extra["pass"] == true
    };
    let serial = parallel::Timing {
        overlap: Duration::ZERO,
        wall: t * 2,
        ..good
    };
    assert!(accepts(&[good, serial], 2, true));
    assert!(!accepts(&[good, good], 1, true));
    assert!(!accepts(&[good, good], 2, false));
    assert!(!accepts(&[serial, serial], 2, true));
    assert!(!accepts(&[], 2, true));
    assert!(!accepts(&[good], 2, true));
    for bad in [
        parallel::Timing { checks: 54, ..good },
        parallel::Timing { checks: 56, ..good },
        parallel::Timing {
            checks_by_reader: [1, 54],
            ..good
        },
        parallel::Timing {
            checks_by_reader: [3, 52],
            ..good
        },
        parallel::Timing { vad: None, ..good },
        parallel::Timing { wake: None, ..good },
        parallel::Timing {
            voice_returned: false,
            ..good
        },
        parallel::Timing {
            scores_returned: false,
            ..good
        },
        parallel::Timing {
            overlap: t * 2,
            ..good
        },
    ] {
        assert!(!accepts(&[good, bad], 2, true));
    }
}

fn credited() -> Trial {
    Trial {
        prep: Duration::from_micros(10),
        elapsed: LIMIT,
        worker: true,
        observed: true,
        trace: worker::Trace {
            voice: [Some(true); 2],
            vad: vec![Duration::from_micros(4); 2],
            ..Default::default()
        },
        peer: true,
        pair: true,
        index: 0,
    }
}

#[test]
fn a_late_join_is_separate_from_an_uncredited_or_unobserved_read() {
    let mut stats = Stats::default();
    let mut trial = credited();
    stats.add(&trial, false, false);
    trial.pair = false;
    stats.add(&trial, false, false);
    trial.elapsed = LIMIT - Duration::from_nanos(1);
    trial.peer = false;
    trial.observed = false;
    trial.worker = false;
    stats.add(&trial, false, false);
    let report = stats.report(1, false, false);
    assert_eq!(report["elapsed_ge_500ms"], 2);
    assert_eq!(report["complete"], 1);
    assert_eq!(report["missing_ge_500ms"], 1);
    assert_eq!(report["missing_lt_500ms"], 1);
    assert_eq!(report["no_job"], 1);
    assert_eq!(report["unobserved_blocks"], 1);
}

#[test]
fn empty_or_unstarted_work_cannot_pass_or_invent_a_worker_duration() {
    let mut stats = Stats::default();
    let empty = stats.report(1, false, false);
    assert_eq!(empty["pass"], false);
    for key in ["prep_us", "worker_us", "vad_us", "wake_us"] {
        assert!(empty[key].is_null());
    }
    let mut row = credited();
    row.worker = false;
    assert!(!row.complete(false));
    row.trace = worker::Trace::default();
    row.peer = false;
    row.pair = false;
    row.elapsed = Duration::from_micros(10);
    stats.add(&row, false, false);
    stats.finish_round(1);
    let none = stats.report(1, false, false);
    assert_eq!(none["pass"], false);
    assert_eq!(none["no_job"], 1);
    assert_eq!(none["complete"], 0);
    assert!(none["worker_us"].is_null());
    assert_eq!(none["worker_p99_le_250ms"], false);
    assert_eq!(none["rounds"], 1);
    assert_eq!(none["full_concurrency_rounds"], 0);
}

#[test]
fn both_room_counts_enforce_both_p99_limits_and_every_deadline() {
    for rooms in [1, 4] {
        let measure = |prep, worker, slow| {
            let mut stats = Stats::default();
            let mut row = credited();
            row.prep = prep;
            for i in 0..100 {
                row.elapsed = if i == 0 { slow } else { worker };
                stats.add(&row, false, false);
                if (i + 1) % rooms == 0 {
                    stats.load.peak.store(rooms, SeqCst);
                    stats.finish_round(rooms);
                }
            }
            stats.report(rooms, false, false)
        };
        let prep = Duration::from_millis(1);
        let work = Duration::from_millis(250);
        let tick = Duration::from_nanos(1);
        let valid = measure(prep, work, LIMIT - tick);
        assert_eq!(valid["pass"], true);
        assert_eq!(valid["elapsed_ge_500ms"], 0);
        assert_eq!(valid["full_concurrency_rounds"], 100 / rooms);
        for failed in [
            measure(prep + tick, work, work),
            measure(prep, work + tick, work),
        ] {
            assert_eq!(failed["pass"], false);
            assert_ne!(failed["prep_p99_le_1ms"], failed["worker_p99_le_250ms"]);
            assert_eq!(failed["elapsed_ge_500ms"], 0);
        }
        let late = measure(prep, work, LIMIT);
        assert_eq!(late["pass"], false);
        assert_eq!(late["elapsed_ge_500ms"], 1);
        assert_eq!(late["worker_p99_le_250ms"], true);
    }
}

#[test]
fn an_isolated_peak_cannot_hide_serial_rounds() {
    let mut stats = Stats::default();
    for peak in [1, 4, 2, 1] {
        stats.load.peak.fetch_max(peak, SeqCst);
        stats.finish_round(4);
    }
    let snapshot = stats.report(4, false, false);
    assert_eq!(snapshot["rounds"], 4);
    assert_eq!(snapshot["peak_concurrency"], 4);
    assert_eq!(snapshot["overlapping_rounds"], 2);
    assert_eq!(snapshot["full_concurrency_rounds"], 1);
}
