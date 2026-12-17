//! HF20. One current review grant per trial. Each physical source sees
//! all 184 sealed windows, offset by one quarter-grid under pressure.
//! Use identical S16 on both sides. Cold peaks, not continuous microphone
//! estimates, provide the synthetic HF18 row. No network, devices or output
//! other than aggregates. No unsealed signal is sent to the peer worker.
#![allow(clippy::unwrap_used)]

use super::super::{Hub, Position, WARM};
use super::{AmbientStamp, Arc, Duration, Registration};
use crate::dsp::FRAME_SAMPLES;
use crate::hw::onnx::peer::Model;
use crate::paired::ROOMS;
use nexa_proto::v1::PrivateChannelFloor;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::time::Instant;
use tokio::sync::Barrier;
use tokio::task::JoinSet;
use zeroize::Zeroizing;

mod fixture;

const FRAMES: usize = 25;
const BYTES: usize = 2 * FRAME_SAMPLES;
const WINDOWS: usize = 184;

struct Study {
    model: Arc<Model>,
    pcm: Zeroizing<Vec<u8>>,
    peaks: Vec<[f32; FRAMES]>,
    reference: Vec<bool>,
}

impl Study {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let (model, pcm, peaks) = Model::reset_grid()?;
        assert_eq!(pcm.len(), WINDOWS * FRAMES * BYTES);
        assert_eq!(peaks.len(), WINDOWS);
        let mut reference = Vec::with_capacity(WINDOWS);
        for (raw, live) in pcm.as_chunks::<{ FRAMES * BYTES }>().0.iter().zip(&peaks) {
            let hf5 = model.assess(raw, &|| true).ok_or("missing HF5 reference")?;
            assert_eq!(hf5, live.windows(3).any(|r| r.iter().all(|&p| p >= 0.5)));
            reference.push(hf5);
        }
        assert!(reference.contains(&true) && reference.contains(&false));
        Ok(Self {
            model: Arc::new(model),
            pcm,
            peaks,
            reference,
        })
    }

    fn raw(&self, i: usize) -> &[u8] {
        &self.pcm[i * FRAMES * BYTES..(i + 1) * FRAMES * BYTES]
    }
}

#[derive(Default)]
struct Concurrency {
    active: AtomicUsize,
    peak: AtomicUsize,
}

struct Trial {
    room: usize,
    window: usize,
    prep: Duration,
    worker: Option<Duration>,
    calls: usize,
    mismatch: usize,
    floor: PrivateChannelFloor,
}

#[derive(Default)]
struct Stats {
    concurrency: Arc<Concurrency>,
    prep: Vec<Duration>,
    worker: Vec<Duration>,
    calls: usize,
    mismatch: usize,
    assessed: u64,
    reset: u64,
    positives: u64,
    both: u64,
}

impl Stats {
    fn add(&mut self, study: &Study, trial: Trial, with_window: bool) -> bool {
        let t = trial.floor;
        let early = t.early_voice.unwrap();
        let hf18 = t.voice_pairs.unwrap().early.unwrap();
        let reset = t.reset_pairs.unwrap().early.unwrap();
        assert_eq!(t.paired_frames, FRAMES as u64);
        assert_eq!(early.opportunities, 1);
        assert!(early.assessed <= 1 && early.speech_like <= early.assessed);
        if trial.worker.is_none() {
            assert_eq!((trial.calls, early.assessed), (0, 0));
        }
        assert_eq!(
            (hf18.known, hf18.peer_known),
            (early.assessed, early.speech_like)
        );
        let expected = study.reference[trial.window];
        let quiet = study.peaks[trial.window].iter().all(|&p| p < 0.5);
        assert_eq!(hf18.quiet, u64::from(quiet) * early.assessed);
        assert_eq!(hf18.sustained, u64::from(expected) * early.assessed);
        assert_eq!(hf18.peer_quiet, u64::from(quiet) * early.speech_like);
        assert_eq!(hf18.both, u64::from(expected) * early.speech_like);
        let cells = [
            reset.quiet.unwrap(),
            reset.brief.unwrap(),
            reset.sustained.unwrap(),
        ];
        let row = if quiet {
            0
        } else if expected {
            2
        } else {
            1
        };
        for (i, cell) in cells.into_iter().enumerate() {
            if i != row || !with_window {
                assert_eq!(cell, nexa_proto::v1::PrivateResetCell::default());
            }
            assert!(cell.known <= early.assessed);
            let bit = cell.known * u64::from(expected);
            self.mismatch +=
                usize::from((cell.peer_known, cell.active, cell.both) != (bit, bit, bit));
            self.reset += cell.known;
            self.both += cell.both;
        }
        self.mismatch +=
            trial.mismatch + usize::from(early.speech_like != early.assessed * u64::from(expected));
        self.assessed += early.assessed;
        self.positives += early.speech_like;
        self.prep.push(trial.prep);
        self.worker.extend(trial.worker);
        self.calls += trial.calls;
        assert!(trial.calls <= 1 + usize::from(with_window));
        early.assessed == 1
    }

    fn report(&mut self, rooms: usize, reset: bool) -> bool {
        let n = rooms * WINDOWS;
        assert_eq!(self.prep.len(), n);
        let prep = percentiles_us(&mut self.prep);
        let worker = (!self.worker.is_empty()).then(|| percentiles_us(&mut self.worker));
        let peak = self.concurrency.peak.load(SeqCst);
        let complete = self.worker.len() == n
            && self.assessed == n as u64
            && self.reset == u64::from(reset) * n as u64
            && self.calls == (1 + usize::from(reset)) * n;
        let timing = rooms > 1 || (prep[2] <= 1_000 && worker.is_some_and(|p| p[2] <= 250_000));
        let pass = complete && self.mismatch == 0 && peak == rooms && timing;
        let row = serde_json::json!({
            "rooms": rooms, "with_window": reset, "opportunities": n, "calls": self.calls,
            "no_job": n - self.worker.len(), "peak_concurrent_reads": peak,
            "peer_missing_after_job": self.worker.len() as u64 - self.assessed,
            "missing_reset_after_peer": u64::from(reset) * self.assessed - self.reset,
            "peer_assessed": self.assessed, "peer_positive": self.positives,
            "reset_assessed": self.reset, "both_positive": self.both,
            "mismatches": self.mismatch, "pass": pass,
            "prep_us_p50_p95_p99_max": prep, "worker_us_p50_p95_p99_max": worker
        });
        println!("HF20 {row}");
        pass
    }
}

fn percentiles_us(samples: &mut [Duration]) -> [u128; 4] {
    samples.sort_unstable();
    [50_usize, 95, 99, 100].map(|p| {
        let rank = (samples.len() * p).div_ceil(100);
        samples[rank - 1].as_nanos().div_ceil(1_000)
    })
}

async fn batch(
    study: &Arc<Study>,
    rooms: usize,
    offset: usize,
    reset: bool,
    stats: &mut Stats,
) -> [bool; 4] {
    let hub = Hub::default();
    let group = Arc::new(Barrier::new(rooms));
    let sources: Vec<_> = (0..rooms)
        .map(|room| {
            let window = (offset + (WINDOWS / 4) * room) % WINDOWS;
            fixture::Room::new(&hub, room, window, study, stats.concurrency.clone())
        })
        .collect();
    let _permit = fixture::open(&hub, rooms);
    let mut jobs = JoinSet::new();
    for source in sources {
        let study = study.clone();
        let group = group.clone();
        jobs.spawn(source.measure(study, group, reset));
    }
    let mut assessed = [false; 4];
    let mut seen = [false; 4];
    while let Some(result) = jobs.join_next().await {
        let trial = result.unwrap();
        let room = trial.room;
        assert!(room < rooms && !seen[room]);
        assert_eq!(trial.window, (offset + WINDOWS / 4 * room) % WINDOWS);
        seen[room] = true;
        assessed[room] = stats.add(study, trial, reset);
    }
    assert!(seen[..rooms].iter().all(|&done| done));
    assert_eq!(stats.concurrency.active.load(SeqCst), 0);
    assessed
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "HF20: sealed synthetic HF19 grid and local CPU Silero only"]
async fn measured_reset_pairs() -> Result<(), Box<dyn std::error::Error>> {
    let study = Arc::new(Study::new().map_err(|_| "HF20 unavailable synthetic reference")?);
    let positive = study.reference.iter().filter(|&&bit| bit).count();
    println!("HF20 windows={WINDOWS} hf5_positive={positive}");
    let mut pass = true;
    for rooms in [1, 4] {
        let mut stats = [Stats::default(), Stats::default()];
        let (mut lost, mut regained) = (0, 0);
        for offset in 0..WINDOWS {
            let mut paired = [[false; 4]; 2];
            let first = offset % 2;
            for arm in [first, 1 - first] {
                let run = batch(&study, rooms, offset, arm == 1, &mut stats[arm]);
                paired[arm] = tokio::time::timeout(Duration::from_secs(10), run)
                    .await
                    .unwrap();
            }
            for (before, after) in paired[0].into_iter().zip(paired[1]) {
                lost += usize::from(before && !after);
                regained += usize::from(!before && after);
            }
        }
        println!("HF20 rooms={rooms} peer_lost={lost} peer_regained={regained}");
        pass &= stats[0].report(rooms, false);
        pass &= stats[1].report(rooms, true);
        pass &= lost == 0;
    }
    assert!(pass, "HF20 incomplete, mismatched or over budget");
    Ok(())
}
