//! Opt-in measurement. Run with NEXA_TAIL_REPEATS=25 cargo test --locked
//! -p nexa-audiod --test command_tail -- --ignored --exact
//! latency::paced_command_tail_latency --nocapture --test-threads=1.
//!
//! One synthetic source, real room task, real RPCs on the fixture's temporary
//! Unix socket. The clock starts at receipt of each publication, not at wake
//! or at daemon-side send. Only the 24 post-endpoint frames are paced.
//! Recognition is NOT run. Delayed readers stand in for ASR availability.
//! The monitor always starts at the endpoint, so the serial comparison is a
//! per-sample counterfactual addition, never a second or delayed audio feed.

use std::collections::HashSet;

use serde_json::{Value, json};
use tokio::time::{Instant, sleep_until};

use super::*;

const PERIOD: Duration = Duration::from_millis(80);
const ASR_MS: [u64; 4] = [250, 900, 1600, 2200];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Quiet,
    Continued23And24,
    Gap13,
    DigitalZeros,
}

impl Case {
    fn expected(self) -> State {
        match self {
            Self::Quiet => State::Quiet,
            Self::Continued23And24 => State::Continued,
            Self::Gap13 | Self::DigitalZeros => State::Unspecified,
        }
    }

    fn input(self, i: u32) -> Input {
        match self {
            Self::Continued23And24 if i >= 23 => Input::Frame(0.04),
            Self::Gap13 if i == 13 => Input::Gap,
            Self::DigitalZeros => Input::Frame(0.0),
            _ => Input::RoomTone(i),
        }
    }
}

#[derive(Default)]
struct Pacing {
    evidence_at: Duration,
    worst_lag: Duration,
    missed_periods: usize,
}

async fn pace(tx: &mpsc::Sender<Input>, start: Instant, case: Case) -> Pacing {
    let mut pacing = Pacing::default();
    let evidence_frame = if case == Case::Gap13 { 13 } else { 24 };
    // Absolute deadlines avoid accumulating timer rounding across the window.
    for i in 1..=24 {
        let target = start + PERIOD * i;
        sleep_until(target).await;
        if i == evidence_frame {
            pacing.evidence_at = start.elapsed();
        }
        tx.send(case.input(i)).await.unwrap();
        let lag = Instant::now().saturating_duration_since(target);
        pacing.worst_lag = pacing.worst_lag.max(lag);
        pacing.missed_periods += usize::from(lag >= PERIOD);
    }
    pacing
}

struct Reading {
    issued: Duration,
    completed: Duration,
    state: State,
}

async fn read(
    client: AudioServiceClient<Channel>,
    key: Query,
    start: Instant,
    delay_ms: u64,
) -> Reading {
    if delay_ms != 0 {
        sleep_until(start + Duration::from_millis(delay_ms)).await;
    }
    let issued = start.elapsed();
    // Same bound as the Brain client. An RPC failure must fail the run,
    // never turn a missed deadline into a successful Unspecified control.
    let state = timeout(Duration::from_millis(2600), inspect(client, key))
        .await
        .unwrap();
    Reading {
        issued,
        completed: start.elapsed(),
        state,
    }
}

struct Sample {
    case: Case,
    pacing: Pacing,
    immediate: Reading,
    delayed: [Reading; ASR_MS.len()],
}

impl Sample {
    fn readings(&self) -> impl Iterator<Item = &Reading> {
        std::iter::once(&self.immediate).chain(&self.delayed)
    }

    fn valid(&self) -> bool {
        self.readings()
            .all(|r| r.state == self.case.expected() && r.completed >= self.pacing.evidence_at)
    }
}

async fn measure(lab: &Lab, turn: &Turn, key: Query, start: Instant, case: Case) -> Sample {
    let reader = |ms| read(lab.client.clone(), key.clone(), start, ms);
    let [a, b, c, d] = ASR_MS.map(reader);
    let (pacing, immediate, a, b, c, d) =
        tokio::join!(pace(&turn.tx, start, case), reader(0), a, b, c, d);
    Sample {
        case,
        pacing,
        immediate,
        delayed: [a, b, c, d],
    }
}

// Nearest rank. At n <= 99 the reported p99 is just the largest observation.
fn distribution(values: impl Iterator<Item = Duration>) -> Value {
    let mut us = values.map(|d| d.as_micros()).collect::<Vec<_>>();
    us.sort_unstable();
    let rank = |p: usize| us[(us.len() * p).div_ceil(100) - 1];
    json!({"n": us.len(), "p50": rank(50), "p95": rank(95), "p99": rank(99)})
}

fn report(samples: &[Sample], case: Case) -> Value {
    let rows = || samples.iter().filter(|s| s.case == case);
    let count = |state| {
        rows()
            .flat_map(Sample::readings)
            .filter(|r| r.state == state)
            .count()
    };
    let delays: [Value; ASR_MS.len()] = std::array::from_fn(|i| {
        let pairs = || rows().map(|s| (&s.delayed[i], s.immediate.completed));
        json!({
            "injected_asr_ms": ASR_MS[i],
            "actual_issue_us": distribution(pairs().map(|(r, _)| r.issued)),
            "overlap_total_us": distribution(pairs().map(|(r, _)| r.completed)),
            "overlap_extra_us": distribution(pairs().map(|(r, _)| r.completed - r.issued)),
            "serial_model_total_us": distribution(pairs().map(|(r, full)| r.issued + full)),
        })
    });
    json!({
        "case": format!("{case:?}"),
        "expected": format!("{:?}", case.expected()),
        "samples": rows().count(),
        "valid": rows().filter(|s| s.valid()).count(),
        "rpc_states": {
            "quiet": count(State::Quiet),
            "continued": count(State::Continued),
            "unknown": count(State::Unspecified),
        },
        "early_results": rows().map(|s| s.readings().filter(|r|
            r.completed < s.pacing.evidence_at).count()).sum::<usize>(),
        "late_frames_by_at_least_one_period": rows().map(|s| s.pacing.missed_periods).sum::<usize>(),
        "worst_frame_lag_us": distribution(rows().map(|s| s.pacing.worst_lag)),
        "publication_to_result_us": distribution(rows().map(|s| s.immediate.completed)),
        "evidence_to_result_us": distribution(rows().map(|s|
            s.immediate.completed.saturating_sub(s.pacing.evidence_at))),
        "serial_model_extra_us": distribution(rows().map(|s| s.immediate.completed)),
        "simulated_asr": delays,
    })
}

#[tokio::test]
#[ignore = "wall-clock UDS benchmark with a synthetic frame clock and simulated ASR availability"]
async fn paced_command_tail_latency() {
    let repeats = std::env::var_os("NEXA_TAIL_REPEATS")
        .map_or(1, |s| s.to_str().unwrap().parse::<usize>().unwrap());
    assert!(
        (1..=120).contains(&repeats),
        "NEXA_TAIL_REPEATS must be 1..=120"
    );

    use Case::*;
    // Every fault is followed by a full independent quiet control on the
    // same live capture. No reopening the device or resetting the worker.
    let cycle = [Gap13, Quiet, DigitalZeros, Quiet, Continued23And24];
    let mut samples = Vec::with_capacity(cycle.len() * repeats);
    let mut ids = HashSet::new();
    let mut lab = lab().await;
    let limit = Duration::from_secs(5);
    let turn = timeout(limit, command(&mut lab)).await.unwrap();
    for case in cycle.into_iter().cycle().take(cycle.len() * repeats) {
        let (start, key) = if samples.is_empty() {
            (Instant::now(), query(&turn.command))
        } else {
            cue(&turn.tx).await;
            let event = timeout(limit, lab.events.message())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            let start = Instant::now();
            assert_eq!(event.kind(), UtteranceKind::Command);
            assert_eq!(event.capture_epoch, turn.command.capture_epoch);
            (start, query(&event))
        };
        ids.insert(key.utterance_id.clone());
        samples.push(measure(&lab, &turn, key, start, case).await);
    }
    let status = lab
        .client
        .get_microphones(Empty {})
        .await
        .unwrap()
        .into_inner();
    let mic = status
        .microphones
        .iter()
        .find(|m| m.room_id == "living")
        .unwrap();
    let wake = mic.wake.as_ref().unwrap();
    turn.stop().await;
    lab.stop().await;

    let recovered = samples
        .windows(2)
        .filter(|p| {
            p[0].case.expected() == State::Unspecified
                && p[0].valid()
                && p[1].case == Quiet
                && p[1].valid()
        })
        .count();
    let cases = [Quiet, Continued23And24, Gap13, DigitalZeros].map(|case| report(&samples, case));
    let timing_valid = samples.iter().all(|s| s.pacing.missed_periods == 0);
    println!(
        "{}",
        json!({
            "schema": "nexa.command-tail-latency.v1",
            "origin": "synthetic_command_received_uds",
            "clock": "real_monotonic",
            "quantiles": "nearest_rank",
            "period_ms": PERIOD.as_millis(),
            "tail_frames": 24,
            "repeats": repeats,
            "timing_valid": timing_valid,
            "utterances": samples.len(),
            "unique_utterances": ids.len(),
            "detected": wake.detected,
            "selected": wake.selected,
            "published": wake.published,
            "dropped": wake.dropped,
            "processed_frames": mic.frames_captured,
            "capture_restarts": mic.recoveries,
            "faults_followed_by_quiet": recovered,
            "cases": cases,
        })
    );
    let n = samples.len() as u64;
    assert_eq!(ids.len(), samples.len());
    assert_eq!(
        (wake.detected, wake.selected, wake.published, wake.dropped),
        (n, n, n, 0)
    );
    // 14 frames per cue plus 24 tail frames, minus the marked gap each cycle.
    assert_eq!(mic.frames_captured, n * 38 - repeats as u64);
    assert_eq!(mic.recoveries, 0);
    assert_eq!(recovered, repeats * 2);
    assert!(samples.iter().all(Sample::valid));
    assert!(
        timing_valid,
        "a synthetic frame missed its full 80 ms period"
    );
}
