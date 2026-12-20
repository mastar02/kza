//! Inclusive wall times. The last clock includes scheduling, pin checks,
//! both reads, cleanup and joining. A slow join alone proves no lost credit.
use super::worker::{Condition, Load, Trial, batch};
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

    fn report(&mut self, rooms: usize, extra: bool, levels: bool) -> Value {
        let init = percentiles(&mut self.prep).unwrap();
        let worker = percentiles(&mut self.elapsed);
        let timing = rooms > 1 || (init[2] <= 1_000 && worker.is_some_and(|p| p[2] <= 250_000));
        let peak = self.load.peak.load(SeqCst);
        let pass = self.n > 0
            && self.complete == self.n
            && self.mismatch == 0
            && self.elapsed.len() == self.n
            && self.vad.len() == 2 * self.n
            && self.oww.len() == usize::from(extra) * 2 * self.n
            && peak == rooms
            && timing
            && self.late == 0;
        json!({
            "opportunities":self.n, "no_job":self.n-self.elapsed.len(),
            "unobserved_blocks":self.unavailable,
            "peer_assessed":self.peer, "reset_pairs":self.pair,
            "complete":self.complete, "mismatches":self.mismatch,
            "stopped_in_callback":self.stopped, "elapsed_ge_500ms":self.late,
            "missing_ge_500ms":self.missing_late,
            "missing_lt_500ms":self.n-self.complete-self.missing_late,
            "peak_concurrency":peak, "vad_calls":self.vad.len(),"wake_calls":self.oww.len(),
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
    let levels = case == Condition::Levels;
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
            for trial in &arms[arm] {
                stats[arm].add(trial, extra, levels);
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
    if matches!(case, Condition::Levels | Condition::Identity) {
        assert!(exposures[..count].iter().all(|&n| n == R));
        assert!(exposures[count..].iter().all(|&n| n == 0));
    }
    let base = stats[0].report(R, false, levels);
    let extra = stats[1].report(R, true, levels);
    json!({
        "rooms":R,"windows":count,"asymmetric":levels,
        "lost_peer":lost_peer, "lost_reset":lost_reset, "gained_reset":gained_reset,
        "pass":base["pass"]==true && extra["pass"]==true,
        "baseline":base, "with_wake":extra,
    })
}

#[test]
fn a_late_join_is_separate_from_an_uncredited_or_unobserved_read() {
    let mut stats = Stats::default();
    let mut trial = Trial {
        prep: Duration::from_micros(10),
        elapsed: LIMIT,
        worker: true,
        observed: true,
        trace: worker::Trace {
            voice: [Some(true); 2],
            ..Default::default()
        },
        peer: true,
        pair: true,
        index: 0,
    };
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
